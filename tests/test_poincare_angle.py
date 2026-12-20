"""Small analytic meshes for clockwise toroidal-angle tracing."""

import numpy as np
import pytest

from illiad._poincare_angle import AngleField
from illiad.mesh import Mesh
from illiad.poincare_solver import Poincare, omitted_seed_planes, pack_plane


TAU = 2 * np.pi


def helical_mesh(slope=0., sign=1):
    """B_phi = sign, B_Z = sign * slope / R gives an exact linear Z(phi).

    Both derivatives are constant even after node interpolation. The 1e-12 m
    trajectory tolerance therefore covers FP64 projection and solver roundoff.
    """
    mesh = Mesh(R0=1., a=0.25)
    rho = np.linspace(0, mesh.a, 9)
    theta = TAU * np.arange(1, 13) / 12
    phi = TAU * np.arange(1, 9) / 40
    radius = mesh.R0 + rho[:, None] * np.cos(theta)
    basis = np.empty((3, len(rho), len(theta), len(phi)))
    basis[0], basis[1] = -sign * np.sin(phi), -sign * np.cos(phi)
    basis[2] = sign * slope / radius[..., None]
    mesh.loadCartesianField(basis, period=(0, 1, 5), att_mult=1.)
    return mesh


def tracer(mesh, *, workers=1, **options):
    return Poincare(mesh, trace_method="toroidal_angle", workers=workers, rtol=1e-10, atol=1e-12, **options)


def test_pure_toroidal_field_preserves_seed_over_default_block_boundary():
    seeds = [[0.15, 0.7, 0.], [0.04, 4., TAU]]
    result = tracer(helical_mesh()).run(seeds, 9, 7, double_line=True)
    assert result.connection_lengths is None
    np.testing.assert_array_equal(result.toroidal_turns, [18., 18.])
    np.testing.assert_array_equal(result.forward_counts, np.full((2, 7), 9))
    for plane in zip(*result.crossings, strict=True):
        packed = pack_plane(plane, 1.)
        assert packed.shape == (2, 2, 18) and packed.dtype == np.float64
        for row, (rho, theta, _) in zip(packed, seeds, strict=True):
            np.testing.assert_allclose(row[0], theta, rtol=0, atol=1e-12)
            np.testing.assert_allclose(row[1], rho, rtol=0, atol=1e-12)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("launch", [0., np.pi/2, TAU, 0.37, TAU - 1e-8])
def test_helical_hit_order_and_endpoints(sign, launch):
    slope = 0.004
    mesh = helical_mesh(slope, sign)
    seeds = [[0.08, 0., launch]]
    for block in (0, 2):
        traces = tracer(mesh, trace_block_spins=block, max_step_rad=0.4).trace_lines(
            seeds, 3, 4, double_line=True)
        for direction, trace in zip((sign, -sign), traces, strict=True):
            assert trace.reached_endpoint and trace.turns == 3 and trace.length is None
            for i, hits in enumerate(trace.crossings):
                phi = (i + 1) * TAU / 4
                first = direction * (phi - launch) % TAU or TAU
                delta = direction * (first + TAU * np.arange(3))
                expected = np.column_stack((np.full(3, 1.08 * np.cos(phi)),
                                            np.full(3, -1.08 * np.sin(phi)), slope * delta))
                np.testing.assert_allclose(hits, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("launch,nplanes,index", [(TAU, 25, 24), (np.pi/6, 12, 0)])
def test_roundoff_at_launch_plane_excludes_seed_in_both_directions(launch, nplanes, index):
    # The XYZ round trip or the division by spacing can land one ulp below a plane.
    mesh = helical_mesh(0.004)
    seeds = [[0.08, 0., launch]]
    np.testing.assert_array_equal(omitted_seed_planes(seeds, mesh.R0, nplanes, angular=True), [index])
    traces = tracer(mesh).trace_lines(seeds, 1, nplanes, double_line=True)
    for direction, trace in zip((1, -1), traces, strict=True):
        np.testing.assert_allclose(trace.crossings[index][:, 2], [direction * TAU * 0.004], atol=1e-12, rtol=0)


@pytest.mark.parametrize("hit_turn", [0., 0.04, 0.25, 1.35, 2.])
def test_reverse_wall_hit_and_double_line_lcfs(hit_turn):
    slope = 0.01 / TAU
    mesh = helical_mesh(slope)
    seeds = [[mesh.a - 0.01 * hit_turn, -np.pi/2, 0.], [0.1, 0., 0.]]
    traces = []
    result = tracer(mesh, trace_block_spins=1).run(seeds, 2, 4, double_line=True, on_trace=traces.append)
    assert [t.reached_endpoint for t in traces] == [True, True, False, True]
    wall = traces[2]
    assert wall.turns == pytest.approx(hit_turn, abs=1e-12)
    assert wall.wall_xyz[0, 2] == pytest.approx(-mesh.a, abs=1e-12)
    assert sum(map(len, wall.crossings)) == int(4 * hit_turn)
    assert result.available_surface_indices == [1] and result.detected_lcfs_index == 1
    np.testing.assert_allclose(result.toroidal_turns, [2 + hit_turn, 4], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(result.forward_counts, np.full((2, 4), 2))
    plane = pack_plane([surface[-1] for surface in result.crossings], mesh.R0)
    assert np.isnan(plane[0, :, 2 + int(hit_turn):]).all()


def test_outward_launch_rounded_outside_wall():
    mesh = helical_mesh(0.005)
    trace = next(tracer(mesh).trace_lines([[mesh.a, np.pi/4, 0.1]], 1, 4))
    assert trace.turns == 0 and not trace.reached_endpoint
    assert not any(map(len, trace.crossings))


def test_block_and_step_controls(monkeypatch):
    from illiad import poincare_solver

    solve = poincare_solver.solve_ivp
    blocks = []

    def record(rhs, span, state, **options):
        assert options["max_step"] == 0.2
        # Off-plane blocks end with one extra sample to restart the solver.
        assert options["t_eval"][-1] == span[-1]
        blocks.append(len(options["t_eval"]) - 1)
        return solve(rhs, span, state, **options)

    monkeypatch.setattr(poincare_solver, "solve_ivp", record)
    mesh = helical_mesh(0.001)
    mesh.setErrorField([0.0001, 0., 0.])
    traces = [next(tracer(mesh, trace_block_spins=b, max_step_rad=0.2).trace_lines([[0.1, 0., 0.2]], 3, 5))
              for b in (2, 0)]
    assert blocks == [10, 5, 15]
    # Restarts change adaptive steps across the interpolated field's cell faces.
    np.testing.assert_allclose(traces[0].crossings, traces[1].crossings, atol=2e-8, rtol=0)


@pytest.mark.parametrize("factor", [0., 1e-12, -1., np.nan, np.inf])
def test_invalid_toroidal_component(factor):
    mesh = helical_mesh()
    mesh.Bx[1, 2, 3] *= factor
    mesh.By[1, 2, 3] *= factor
    with pytest.raises(ValueError, match="B_phi"):
        tracer(mesh)


def test_error_field_can_invalidate_a_later_sector():
    mesh = helical_mesh()
    mesh.setErrorField([-1.1, 0., 0.])
    with pytest.raises(ValueError, match="changes sign"):
        tracer(mesh)


@pytest.mark.parametrize("error", [(0, 0, 0), (0, 0, 0.02), (0.03, -0.04, 0.02)])
def test_period_images_and_lab_error_at_nodes(error):
    mesh = helical_mesh(0.004)
    mesh.setErrorField(error)
    field = AngleField(mesh)
    assert field.nphi == mesh.nphi * (5 if any(error[:2]) else 1)
    # Compare to Cartesian projection only at nodes, where interpolation commutes.
    for phi in mesh.dphi * np.arange(-2, 43):
        radius = 1.125
        bx, by, bz = mesh.evaluate([radius, 0., phi], "cylindrical")
        br = bx * np.cos(phi) - by * np.sin(phi)
        bp = -bx * np.sin(phi) - by * np.cos(phi)
        np.testing.assert_allclose(field.rhs(phi, (radius, 0.)), radius * np.array([br, bz]) / bp,
                                   atol=2e-15, rtol=0)


def test_nodal_derivatives_use_mesh_volume_weights():
    mesh = helical_mesh()
    mesh.Bz[:] = np.random.default_rng(7).normal(size=mesh.Bz.shape)
    field = AngleField(mesh)
    # The Cartesian Z component is a scalar under sector rotations.
    mesh.Bz = field.fz
    for radius, height, phi in [(1., 0., 0.), (0.89, -0.08, -0.02), (1.1, 0.03, 1.29), (1.25, 0., TAU)]:
        expected = mesh.evaluate([radius, height, phi], "cylindrical")[2]
        assert field.rhs(phi, (radius, height))[1] == pytest.approx(expected, abs=2e-14)
    assert field.rhs(0., (1.25, 0.)) == field.rhs(0., (1.251, 0.))


def test_spawn_matches_serial_with_lab_error():
    mesh = helical_mesh(0.002, -1)
    mesh.setErrorField([0.001, 0.0004, 0.0002])
    seeds = [[0.1, 0., 0.2], [0.02, 0., 0.2]]
    serial, parallel = [tracer(mesh, workers=workers).run(seeds, 1, 7, double_line=True) for workers in (1, 2)]
    np.testing.assert_array_equal(serial.toroidal_turns, parallel.toroidal_turns, strict=True)
    np.testing.assert_array_equal(serial.forward_counts, parallel.forward_counts, strict=True)
    for left, right in zip(serial.crossings, parallel.crossings, strict=True):
        np.testing.assert_array_equal(left, right, strict=True)
