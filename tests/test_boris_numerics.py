"""Independent checks of the staggered Boris advance and HIDRA mesh conventions."""

import numpy as np
import pytest
import torch

from illiad.boris import Boris
from illiad.boris_diagnostics import impact_diagnostics
from illiad.mesh import TorchMesh
from illiad.particle import Ion
from illiad.utilities import point_generators as seeds
from illiad.utilities.physical_constants import JOULES_PER_EV, KG_PER_AMU
from illiad.workflows.transport import tracked_indices


def uniform_field(vector, periods=1):
    field = TorchMesh(0.72, 0.19)
    values = np.broadcast_to(np.array(vector)[:, None, None, None], (3, 5, 8, 10//periods))
    field.loadCartesianField(values, period_=[0, 1, periods], att_mult=1.0)
    return field


def simulate(bz, ex, velocity, dt, updates, *, position=(0.80, 0, 0), stride=1):
    ion = Ion(position, 6.941, 1)
    ion.initVelocity(velocity)
    solver = Boris()
    solver.setConditions([ion], dt=dt, tmax=dt*updates, max_time_levels=updates+1)
    return solver.integrate([ion], uniform_field([0, 0, bz], 5), uniform_field([ex, 0, 0]),
                            trace_IDs=[0], trace_stride=stride)


def test_warp_history_without_tracked_particles():
    from illiad.boris_warp import integrate_warp
    from illiad.mesh.warp_mesh import make_grid

    ion = Ion((0.80, 0, 0), 6.941, 1)
    solver = Boris()
    solver.setConditions([ion], max_time_levels=3)
    field = make_grid(np.zeros((2, 2, 2, 3)), R0=0.72, a=0.19, periods=1, device="cpu")
    history = integrate_warp(solver, [ion], field)

    assert history.positions.shape == history.velocities.shape == (3, 0, 3)
    assert history.positions.dtype == history.velocities.dtype == np.float64
    assert history.wall_xyz.shape == history.wall_velocity.shape == (0, 3)
    assert history.saved_steps == [0, 1, 2]


def test_uniform_e_acceleration_and_signed_polarity(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("collision calculation in a collisionless run")
    monkeypatch.setattr(Boris, "langevin", forbidden)
    monkeypatch.setattr(Boris, "fokker_planck", forbidden)
    q_m = Ion([0, 0, 0], 6.941, 1).charge_mass_ratio
    dt = 1e-7
    for ex in (-2.0, 2.0):
        h = simulate(0, ex, [10, 0, 0], dt, 7, stride=3)
        assert h.saved_steps == [0, 3, 6, 7]
        t = np.array(h.saved_steps) * dt
        np.testing.assert_allclose(h.positions.cpu()[:, 0, 0], 0.80 + 10*t + 0.5*q_m*ex*t*t,
                                   rtol=0, atol=2e-15)
        np.testing.assert_allclose(h.velocities.cpu()[:, 0, 0], 10 + q_m*ex*np.maximum(t - dt/2, 0))
        np.testing.assert_allclose(h.positions.cpu()[:, 0, 1:], 0, atol=1e-18)


def test_uniform_b_gyro_orbit_energy_and_refinement():
    bz = 0.01
    omega = Ion([0, 0, 0], 6.941, 1).charge_mass_ratio * bz
    speed = 1000
    errors = []
    for n in (12, 24, 48):
        dt = np.pi / (2*omega*n)
        h = simulate(bz, 0, [speed, 0, 0], dt, n)
        xyz = h.positions.cpu().numpy()[:, 0]
        velocity = h.velocities.cpu().numpy()[:, 0]
        gyrophase = omega * np.maximum(np.arange(n+1) - 0.5, 0) * dt
        expected_v = speed * np.column_stack((np.cos(gyrophase), -np.sin(gyrophase), np.zeros(n+1)))
        np.testing.assert_allclose(velocity, expected_v, rtol=0, atol=2e-11)
        np.testing.assert_allclose(np.sum(velocity**2, axis=1), speed**2, rtol=2e-14)
        phase = np.arange(n+1)*omega*dt
        orbit = speed/omega * np.column_stack((np.sin(phase), np.cos(phase)-1, np.zeros_like(phase)))
        errors.append(np.linalg.norm(xyz[-1] - xyz[0] - orbit[-1]))
        np.testing.assert_allclose(xyz - xyz[0], orbit, atol=(speed/omega)*(omega*dt)**2, rtol=0)
    assert min(np.array(errors[:-1]) / errors[1:]) > 3.9


def test_mid_push_collisions_use_full_dt_and_rotate_on_both_sides(monkeypatch):
    ion = Ion([0.80, 0, 0], 3.016029, 2)
    ion.initVelocity([1500, 200, 50])
    magnetic = uniform_field([0, 0, 0.0875], 5)
    electric = uniform_field([18, -9, 3])
    dt = 2e-7
    seen = []
    neutral_delta = np.array([100.0, -700.0, 80.0])
    ion_delta = np.array([350.0, 100.0, -20.0])

    def neutral(self, v, *, dt, **kwargs):
        seen.append(("neutral", dt, v.cpu().numpy()))
        return v + v.new_tensor(neutral_delta)

    def ion_ion(self, v, density, *, dt, **kwargs):
        seen.append(("ion-ion", dt, v.cpu().numpy()))
        assert density == 1e18
        return v + v.new_tensor(ion_delta)

    monkeypatch.setattr(Boris, "langevin", neutral)
    monkeypatch.setattr(Boris, "fokker_planck", ion_ion)
    solver = Boris()
    solver.setConditions([ion], dt=dt, max_time_levels=2)
    history = solver.integrate([ion], magnetic, electric, 1e18, trace_IDs=[0],
                               ion_neutral_collisions="langevin", ion_ion_collisions="fokker_planck")
    assert [(model, duration) for model, duration, _ in seen] == [("neutral", dt), ("ion-ion", dt)]

    angle = ion.charge_mass_ratio * 0.0875 * dt / 2
    kick = ion.charge_mass_ratio * dt / 2 * np.array([18, -9, 3])

    def rotate(v, theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1], v[2]])

    staggered = rotate(ion.vel0_XYZ - kick/2, -angle) - kick/2
    at_collision = rotate(staggered + kick, angle)
    np.testing.assert_allclose(seen[0][2][0], at_collision, rtol=0, atol=2e-12)
    np.testing.assert_allclose(seen[1][2][0], at_collision + neutral_delta, rtol=0, atol=2e-12)
    expected = rotate(at_collision + neutral_delta + ion_delta, angle) + kick
    np.testing.assert_allclose(history.velocities[1, 0].cpu(), expected, rtol=0, atol=2e-12)
    np.testing.assert_allclose(history.positions[1, 0].cpu(), ion.pos0_XYZ + dt*expected, rtol=0, atol=2e-15)


@pytest.mark.parametrize("mass,charge", [(7.016004, 1), (6.941, 2)])
def test_coulomb_boris_rejects_heterogeneous_test_ions(mass, charge):
    ions = [Ion([0.80, 0, 0], 6.941, 1), Ion([0.80, 0, 0], mass, charge)]
    magnetic = uniform_field([0, 0, 0])
    solver = Boris()
    solver.setConditions(ions, max_time_levels=2)
    with pytest.raises(ValueError, match="same mass and charge"):
        solver.integrate(ions, magnetic, ion_density=1e18, ion_ion_collisions="fokker_planck")
    assert solver.integrate(ions, magnetic).updates == 1


def test_two_half_rotations_match_full_rotation():
    ion = Ion([0.80, 0, 0], 6.941, 1)
    ion.initVelocity([1500, 200, 50])
    magnetic = uniform_field([0.03125, -0.0625, 0.125], 5)
    electric = uniform_field([18, -9, 3])
    solver = Boris()
    solver.setConditions([ion], dt=2e-7, n_gas=0.0, max_time_levels=8)
    full = solver.integrate([ion], magnetic, electric, trace_IDs=[0])
    split = solver.integrate([ion], magnetic, electric, trace_IDs=[0], ion_neutral_collisions="langevin")
    np.testing.assert_allclose(split.velocities.cpu(), full.velocities.cpu(), rtol=0, atol=3e-12)
    np.testing.assert_allclose(split.positions.cpu(), full.positions.cpu(), rtol=0, atol=2e-15)


def test_first_wall_update_and_final_off_stride_sample():
    dt = 1e-6
    h = simulate(0, 0, [3000, 0, 0], dt, 8, position=(0.905, 0, 0), stride=4)
    assert h.updates == 2 and h.saved_steps == [0, 2]
    assert h.impact_ids.tolist() == [0] and h.last_inside_step.tolist() == [1]
    mass = Ion([0, 0, 0], 6.941, 1).mass
    wall, energy, normal, toroidal = impact_diagnostics(h.wall_xyz.cpu().numpy(),
        h.wall_velocity.cpu().numpy(), h.last_inside_step.cpu().numpy(), mass, 0.72)
    np.testing.assert_allclose(wall[:, 0], [0.191, 0, 0, 3000, 0, 0, 1])
    assert energy[0] == pytest.approx(0.5 * mass * 3000**2 / JOULES_PER_EV)
    np.testing.assert_allclose([normal[0], toroidal[0]], [0, 90])


def test_first_shell_tracking_and_maxwellian_cosine_sampling(monkeypatch):
    sampling = dict(NPHI=4, DELTRS=[0, 0.002], NTHETA=5, NPARTICLES_PER_EMITTER=3)
    tracking = dict(NPHI=2, NTHETA=3, NPARTICLES_PER_EMITTER=2)
    np.testing.assert_array_equal(tracked_indices(sampling, tracking),
                                  [0, 2, 6, 8, 12, 14, 90, 92, 96, 98, 102, 104])
    rng = np.random.default_rng(487)
    monkeypatch.setattr(np.random, "uniform", rng.uniform)
    monkeypatch.setattr(np.random, "chisquare", rng.chisquare)
    normals = np.array([[0, 0, -1], [1, 0, 0]])
    n = 8000
    v = seeds.generate_MB_velocities(2*n, normals, 2, 6.941, n)
    speed = np.linalg.norm(v, axis=-1)
    mu = np.einsum("ij,ij->i", v, np.repeat(normals, n, axis=0)) / speed
    assert mu.min() >= 0 and mu.mean() == pytest.approx(2/3, abs=0.008)
    assert np.mean(speed**2) == pytest.approx(3 * JOULES_PER_EV * 2 / (6.941*KG_PER_AMU), rel=0.025)


def test_solver_uses_full_torus_corner_indices_for_electric_and_density(monkeypatch):
    # Values encode independent coordinates. Probe exact nodes on the magnetic
    # seam and on either side, including the full-torus endpoint at phi=0.
    magnetic = uniform_field([0, 0, 0], 5)
    r, th, ph = np.indices((5, 8, 10))
    electric = TorchMesh(0.72, 0.19)
    electric.loadCartesianField(np.stack((r, th, ph)), period_=[0, 1, 1], att_mult=-2.0)
    density = TorchMesh(0.72, 0.19)
    density.loadScalarField((1 + r + 10*th + 100*ph).T, att_mult=3.0)
    from illiad.utilities.coordtrans import RTP_to_XYZ
    angles = [0, 36, 72, 180, 324]
    ions = [Ion(RTP_to_XYZ([0.095, np.pi/2, np.deg2rad(phi)]), 6.941, 1) for phi in angles]
    scalar_values = []
    def capture(self, v, n_b, *, dt, **kwargs):
        scalar_values.append(n_b.cpu().numpy())
        return v
    monkeypatch.setattr(Boris, "fokker_planck", capture)
    dt = 1e-9
    solver = Boris()
    solver.setConditions(ions, dt=dt, tmax=dt)
    h = solver.integrate(ions, magnetic, electric, density, trace_IDs=list(range(5)), ion_ion_collisions="fokker_planck")
    iphi = (np.array(angles)//36 - 1) % 10
    expected_e = -2*np.column_stack((np.full(5, 2), np.ones(5), iphi))
    np.testing.assert_allclose(h.velocities[1].cpu(), expected_e * (0.5*ions[0].charge_mass_ratio*dt), atol=1e-13)
    density_at_step, = scalar_values
    np.testing.assert_allclose(density_at_step, 3 * (1 + 2 + 10 + 100*iphi))


def test_outer_radial_node_and_finite_axis_coordinates():
    from illiad.utilities.coordtrans import XYZ_to_RTP2

    electric = TorchMesh(0.72, 0.19)
    electric.loadCartesianField(np.indices((5, 8, 10)), period_=[0, 1, 1], att_mult=1.0)
    xyz = electric.interpField(torch.tensor([0.19, np.pi/2, np.pi], dtype=torch.float64), Cart=False)
    np.testing.assert_allclose(xyz.cpu(), [4, 1, 4], atol=1e-12)
    angles = np.linspace(0, 2*np.pi, 49)
    axis = np.column_stack((0.72*np.cos(angles), -0.72*np.sin(angles), 0*angles))
    np.testing.assert_allclose(XYZ_to_RTP2(axis)[:, 0].cpu(), 0, atol=2e-16)


def test_zero_updates_retains_only_launch_state():
    h = simulate(0, 1, [0, 0, 5], 1e-6, 0, stride=10)
    assert h.updates == 0 and h.saved_steps == [0] and h.impact_ids.numel() == 0
    np.testing.assert_array_equal(h.positions.cpu(), [[[0.80, 0, 0]]])
    np.testing.assert_array_equal(h.velocities.cpu(), [[[0, 0, 5]]])
