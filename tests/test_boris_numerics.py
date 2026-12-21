"""Independent checks of the staggered Boris advance and HIDRA mesh conventions."""

import numpy as np
import pytest
import warp as wp

from illiad.boris_solver import Boris, _collision_config
from illiad.collisions import CollisionConfig, collide
from illiad.mesh.warp_mesh import make_density_grid, make_grid, sample_vectors
from illiad.utilities.coordtrans import RTP_to_XYZ, XYZ_to_RTP_many
from illiad.boris_diagnostics import impact_diagnostics
from illiad.particle import Ion
from illiad.utilities import point_generators as seeds
from illiad.utilities.physical_constants import JOULES_PER_EV, KG_PER_AMU
from illiad.workflows.transport import tracked_indices


def uniform_field(vector, periods=1):
    values = np.broadcast_to(vector, (5, 8, 10//periods, 3))
    return make_grid(values, R0=0.72, a=0.19, periods=periods, device="cpu")


def simulate(bz, ex, velocity, dt, updates, *, position=(0.80, 0, 0), stride=1):
    ion = Ion(position, 6.941, 1)
    ion.initVelocity(velocity)
    solver = Boris()
    solver.setConditions([ion], dt=dt, tmax=dt*updates, max_time_levels=updates+1)
    return solver.integrate([ion], uniform_field([0, 0, bz], 5), uniform_field([ex, 0, 0]),
                            trace_IDs=[0], trace_stride=stride)


def test_warp_history_without_tracked_particles():
    ion = Ion((0.80, 0, 0), 6.941, 1)
    solver = Boris()
    solver.setConditions([ion], max_time_levels=3)
    field = make_grid(np.zeros((2, 2, 2, 3)), R0=0.72, a=0.19, periods=1, device="cpu")
    history = solver.integrate([ion], field)

    assert history.positions.shape == history.velocities.shape == (3, 0, 3)
    assert history.positions.dtype == history.velocities.dtype == np.float64
    assert history.wall_xyz.shape == history.wall_velocity.shape == (0, 3)
    assert history.saved_steps == [0, 1, 2]


def test_uniform_e_acceleration_and_signed_polarity():
    q_m = Ion([0, 0, 0], 6.941, 1).charge_mass_ratio
    dt = 1e-7
    for ex in (-2.0, 2.0):
        h = simulate(0, ex, [10, 0, 0], dt, 7, stride=3)
        assert h.saved_steps == [0, 3, 6, 7]
        t = np.array(h.saved_steps) * dt
        np.testing.assert_allclose(h.positions[:, 0, 0], 0.80 + 10*t + 0.5*q_m*ex*t*t,
                                   rtol=0, atol=2e-15)
        np.testing.assert_allclose(h.velocities[:, 0, 0], 10 + q_m*ex*np.maximum(t - dt/2, 0))
        np.testing.assert_allclose(h.positions[:, 0, 1:], 0, atol=1e-18)


def test_uniform_b_gyro_orbit_energy_and_refinement():
    bz = 0.01
    omega = Ion([0, 0, 0], 6.941, 1).charge_mass_ratio * bz
    speed = 1000
    errors = []
    for n in (12, 24, 48):
        dt = np.pi / (2*omega*n)
        h = simulate(bz, 0, [speed, 0, 0], dt, n)
        xyz = h.positions[:, 0]
        velocity = h.velocities[:, 0]
        gyrophase = omega * np.maximum(np.arange(n+1) - 0.5, 0) * dt
        expected_v = speed * np.column_stack((np.cos(gyrophase), -np.sin(gyrophase), np.zeros(n+1)))
        np.testing.assert_allclose(velocity, expected_v, rtol=0, atol=2e-11)
        np.testing.assert_allclose(np.sum(velocity**2, axis=1), speed**2, rtol=2e-14)
        phase = np.arange(n+1)*omega*dt
        orbit = speed/omega * np.column_stack((np.sin(phase), np.cos(phase)-1, np.zeros_like(phase)))
        errors.append(np.linalg.norm(xyz[-1] - xyz[0] - orbit[-1]))
        np.testing.assert_allclose(xyz - xyz[0], orbit, atol=(speed/omega)*(omega*dt)**2, rtol=0)
    assert min(np.array(errors[:-1]) / errors[1:]) > 3.9


@wp.kernel
def _apply_collisions(velocities: wp.array(dtype=wp.vec3d), density: wp.array(dtype=wp.float64),
                      config: CollisionConfig, dt: wp.float64, seed: int):
    i = wp.tid()
    state = wp.uint32(wp.rand_init(seed, i))
    scattered, _ = collide(velocities[i], density[i], config, dt, state)
    velocities[i] = scattered


def apply_collisions(velocities, density, config, dt, seed):
    density = np.broadcast_to(np.asarray(density, dtype=np.float64), (len(velocities),))
    samples = wp.array(velocities, dtype=wp.vec3d, device="cpu")
    densities = wp.array(density, dtype=wp.float64, device="cpu")
    wp.launch(_apply_collisions, len(samples), [samples, densities, config, dt, seed], device="cpu")
    return samples.numpy()


def test_mid_push_collisions_use_full_dt_and_rotate_on_both_sides():
    ion = Ion([0.80, 0, 0], 3.016029, 2)
    ion.initVelocity([1500, 200, 50])
    ions = [ion]
    magnetic = uniform_field([0, 0, 0.0875], 5)
    electric = uniform_field([18, -9, 3])
    dt = 2e-7
    seed = 37
    solver = Boris()
    solver.setConditions(ions, dt=dt, max_time_levels=2)
    history = solver.integrate(ions, magnetic, electric, 1e18, trace_IDs=[0], seed=seed,
                               ion_neutral_collisions="langevin", ion_ion_collisions="fokker_planck")
    config = _collision_config(solver, ions, magnetic, 1e18, "langevin", "fokker_planck")
    angle = ion.charge_mass_ratio * 0.0875 * dt / 2
    kick = ion.charge_mass_ratio * dt / 2 * np.array([18, -9, 3])

    def rotate(v, theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1], v[2]])

    staggered = rotate(ion.vel0_XYZ - kick/2, -angle) - kick/2
    at_collision = rotate(staggered + kick, angle)
    collided = apply_collisions(at_collision[None], 1e18, config, dt, seed)[0]
    expected = rotate(collided, angle) + kick
    np.testing.assert_allclose(history.velocities[1, 0], expected, rtol=0, atol=3e-11)
    np.testing.assert_allclose(history.positions[1, 0], ion.pos0_XYZ + dt*expected, rtol=0, atol=2e-15)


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
    np.testing.assert_allclose(split.velocities, full.velocities, rtol=0, atol=3e-12)
    np.testing.assert_allclose(split.positions, full.positions, rtol=0, atol=2e-15)


def test_first_wall_update_and_final_off_stride_sample():
    dt = 1e-6
    h = simulate(0, 0, [3000, 0, 0], dt, 8, position=(0.905, 0, 0), stride=4)
    assert h.updates == 2 and h.saved_steps == [0, 2]
    assert h.impact_ids.tolist() == [0] and h.last_inside_step.tolist() == [1]
    mass = Ion([0, 0, 0], 6.941, 1).mass
    wall, energy, normal, toroidal = impact_diagnostics(h.wall_xyz,
        h.wall_velocity, h.last_inside_step, mass, 0.72)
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


def test_solver_uses_full_torus_corner_indices_for_electric_and_density():
    magnetic = uniform_field([0, 0, 0], 5)
    r, th, ph = np.indices((5, 8, 10))
    electric = make_grid(-2.0 * np.stack((r, th, ph), axis=-1), R0=0.72, a=0.19, periods=1, device="cpu")
    density = make_density_grid((1 + r + 10*th + 100*ph).T, R0=0.72, a=0.19, scale=3.0, device="cpu")
    angles = [0, 36, 72, 180, 324]
    ions = [Ion(RTP_to_XYZ([0.095, np.pi/2, np.deg2rad(phi)]), 6.941, 1) for phi in angles]
    # Off-node in all coordinates, in the first radial cell of a later sector.
    ions.append(Ion(RTP_to_XYZ([0.19 / 8, np.deg2rad(112.5), np.deg2rad(126)]), 6.941, 1))
    dt = 1e-9
    solver = Boris()
    solver.setConditions(ions, dt=dt, max_time_levels=2)
    h = solver.integrate(ions, magnetic, electric, density, trace_IDs=list(range(len(ions))),
                         ion_ion_collisions="fokker_planck", seed=97)
    iphi = (np.array(angles)//36 - 1) % 10
    coords = np.column_stack((np.full(5, 2), np.ones(5), iphi))
    coords = np.vstack((coords, [0.5, 1.5, 2.5]))
    expected_e = -2 * coords
    expected_density = 3 * (1 + coords @ [1, 10, 100])
    config = _collision_config(solver, ions, magnetic, density, None, "fokker_planck")
    expected_scatter = apply_collisions(np.zeros_like(coords), expected_density, config, dt, 97)
    np.testing.assert_allclose(h.velocities[1], expected_scatter + expected_e * (0.5*ions[0].charge_mass_ratio*dt),
                               rtol=1e-13, atol=1e-13)


def test_outer_radial_node_and_finite_axis_coordinates():
    electric = make_grid(np.moveaxis(np.indices((5, 8, 10)), 0, -1), R0=0.72, a=0.19, periods=1, device="cpu")
    xyz = RTP_to_XYZ([0.19, np.pi/2, np.pi])[None]
    np.testing.assert_allclose(sample_vectors(electric, xyz, clamp_exterior=True)[0], [4, 1, 4], atol=1e-12)
    angles = np.linspace(0, 2*np.pi, 49)
    axis = np.column_stack((0.72*np.cos(angles), -0.72*np.sin(angles), 0*angles))
    np.testing.assert_allclose(XYZ_to_RTP_many(axis)[:, 0], 0, atol=2e-16)


def test_zero_updates_retains_only_launch_state():
    h = simulate(0, 1, [0, 0, 5], 1e-6, 0, stride=10)
    assert h.updates == 0 and h.saved_steps == [0] and h.impact_ids.size == 0
    np.testing.assert_array_equal(h.positions, [[[0.80, 0, 0]]])
    np.testing.assert_array_equal(h.velocities, [[[0, 0, 5]]])
