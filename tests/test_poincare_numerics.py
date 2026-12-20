"""Independent field-line solutions and properties, with no file I/O."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from illiad.particle import FieldLine
from illiad.poincare_solver import Poincare, _reached_endpoint, identify_inner_lcfs, omitted_seed_planes, pack_plane
from illiad.utilities.coordtrans import vessel_boundary_event


class HelicalField:
    # B = e_phi + pitch * e_z, with phi increasing clockwise.
    R0 = 0.72
    a = 0.19

    def __init__(self, pitch):
        self.pitch = pitch

    def interpField(self, xyz):
        x, y, z = xyz
        radius = np.hypot(x, y)
        return np.array([y / radius, -x / radius, self.pitch]), 0


def exact_crossings(radius, phi0, z0, pitch, length, direction, nplanes, index):
    """A helix of constant cylindrical radius advances one pitch*radius per radian."""
    target = 2 * np.pi * (index + 1) / nplanes
    delta = direction * length / (radius * np.hypot(1, pitch))
    # Count the unwrapped images of this plane strictly after the initial point.
    turns = int(np.ceil(abs(delta) / (2 * np.pi))) + 1
    offsets = target + 2 * np.pi * np.arange(-turns, turns + 1) - phi0
    hits = np.sort(offsets[(offsets / delta > 0) & (offsets / delta <= 1)])
    if direction < 0:
        hits = hits[::-1]
    return np.column_stack((np.full(len(hits), radius * np.cos(target)),
                            np.full(len(hits), -radius * np.sin(target)),
                            z0 + pitch * radius * hits))


@pytest.mark.parametrize("direction", [1, -1])
def test_helix_intersections_and_convergence(direction):
    radius, phi0, z0, pitch = 0.66, 0.19, 0.012, 0.003
    length = 2.35 * 2 * np.pi * radius * np.hypot(1, pitch)
    particle = FieldLine([radius * np.cos(phi0), -radius * np.sin(phi0), z0], length, direction)
    errors = []
    for tol in (1e-4, 1e-10):
        solver = Poincare(HelicalField(pitch), solver="RK45", rtol=tol, atol=0.01 * tol)
        trace = solver.trace_line(particle, nplanes=7)
        assert trace.reached_endpoint and not trace.wall_xyz.size
        assert trace.length == pytest.approx(length, abs=1e-12)
        error = 0
        for i, points in enumerate(trace.crossings):
            expected = exact_crossings(radius, phi0, z0, pitch, length, direction, 7, i)
            assert points.shape == expected.shape
            error = max(error, np.max(np.abs(points - expected)))
        errors.append(error)
    assert errors[1] < 2e-8
    assert errors[1] < errors[0] / 100


def test_both_directions_preserve_order_and_one_sided_hits():
    pitch, phi0 = 0.003, 0.2
    field = HelicalField(pitch)
    solver = Poincare(field, solver="DOP853", rtol=1e-10, atol=1e-12, workers=1)
    seeds = np.array([[0.10, 0, phi0], [0.05, 0, 0]])
    np.testing.assert_array_equal(omitted_seed_planes(seeds, field.R0, 8), [-1, 7])
    for spins in (0.3, 2.1):
        length = spins * 2 * np.pi * field.R0
        result = solver.run(seeds, spins, 8, double_line=True)
        assert result.available_surface_indices == [0, 1]
        assert result.detected_lcfs_index == 1  # historical all-complete convention
        np.testing.assert_allclose(result.connection_lengths, 2 * length)
        for seed, surface, counts in zip(seeds, result.crossings, result.forward_counts, strict=True):
            for i, points in enumerate(surface):
                expected = [exact_crossings(field.R0 + seed[0], seed[2], 0, pitch, length, d, 8, i)
                            for d in (1, -1)]
                assert counts[i] == len(expected[0])
                np.testing.assert_allclose(points, np.concatenate(expected), atol=2e-8, rtol=0)


@pytest.mark.parametrize("double_line, expected", [(False, 2), (True, 4)])
def test_parent_callback_preserves_results(double_line, expected, monkeypatch):
    # Spawn needs to import the module defining the custom field in each worker.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    from test_poincare_numerics import HelicalField as ImportableHelicalField

    solver = Poincare(ImportableHelicalField(0.003), workers=2)
    seeds = [[0.10, 0, 0.2], [0.05, 0, 0.2]]
    baseline = solver.run(seeds, 0.5, 4, double_line=double_line)
    consumed = []
    result = solver.run(seeds, 0.5, 4, double_line=double_line, on_trace=consumed.append)
    assert len(consumed) == expected
    assert result.available_surface_indices == baseline.available_surface_indices
    assert result.detected_lcfs_index == baseline.detected_lcfs_index
    np.testing.assert_array_equal(result.connection_lengths, baseline.connection_lengths, strict=True)
    for actual, reference in zip(result.crossings, baseline.crossings, strict=True):
        for plane, expected_plane in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(plane, expected_plane, strict=True)


def test_one_wall_terminated_direction_excludes_the_launch_surface():
    pitch = 0.005
    field = HelicalField(pitch)
    solver = Poincare(field, solver="RK45", rtol=1e-10, atol=1e-12, workers=1)
    # The outer seed starts 1 cm above the bottom of the vessel.
    seeds = np.array([[0.18, -np.pi / 2, 0.2], [0.10, 0, 0.2]])
    forward = solver.run(seeds, 1, 4)
    assert forward.available_surface_indices == [0, 1]
    reverse_wall_length = 0.01 * np.hypot(1, pitch) / pitch
    traces = list(solver.trace_lines(seeds, 1, 4, double_line=True))
    assert [t.reached_endpoint for t in traces] == [True, True, False, True]
    assert traces[2].length == pytest.approx(reverse_wall_length, abs=1e-8)
    assert traces[2].wall_xyz[0, 2] == pytest.approx(-field.a, abs=1e-9)
    both = solver.run(seeds, 1, 4, double_line=True)
    assert both.available_surface_indices == [1]
    assert both.detected_lcfs_index == 1
    np.testing.assert_allclose(both.connection_lengths, [2 * np.pi * field.R0 + reverse_wall_length,
                                                        4 * np.pi * field.R0])


@pytest.mark.parametrize("direction", [1, -1])
def test_explicit_vessel_event_stops_at_wall_after_custom_crossing(direction):
    field = HelicalField(0.1)
    solver = Poincare(field, solver="RK45", rtol=1e-10, atol=1e-12)
    particle = FieldLine([field.R0, 0, 0], 3.0, direction)

    def halfway(t, xyz, mesh):
        return xyz[2] - direction * mesh.a / 2

    trace = solver.trace_line(particle, nplanes=0, events=[vessel_boundary_event, halfway])
    assert not trace.reached_endpoint
    assert trace.length == pytest.approx(field.a * np.hypot(1, field.pitch) / field.pitch, abs=1e-8)
    np.testing.assert_allclose(trace.wall_xyz[:, 2], [direction * field.a], atol=1e-9, rtol=0)
    np.testing.assert_allclose(trace.crossings[0][:, 2], [direction * field.a / 2], atol=1e-9, rtol=0)


def test_inner_lcfs_inside_every_open_surface():
    assert identify_inner_lcfs([False, True, False, True, True]) == 3
    with pytest.raises(ValueError, match="No launch surface"):
        identify_inner_lcfs([False, False])
    with pytest.raises(ValueError, match="unresolved"):
        identify_inner_lcfs([True, False])


def test_solver_status_and_endpoint_tolerance():
    solution = SimpleNamespace(status=0, t=[2.0 - 1e-12], t_events=[[]], message="step failed")
    assert _reached_endpoint(solution, 2.0)
    solution.t[-1] -= 1e-8
    with pytest.raises(RuntimeError, match="endpoint"):
        _reached_endpoint(solution, 2.0)
    solution.t[-1] = 2.0
    solution.status = -1
    with pytest.raises(RuntimeError, match="step failed"):
        _reached_endpoint(solution, 2.0)
    solution.status = 1
    solution.t_events = [[2.0]]
    assert not _reached_endpoint(solution, 2.0)


def test_plane_channels_units_and_trailing_padding():
    points = [np.array([[0.78, 0, 0], [0.72, 0, -0.04]]), np.array([[0.65, 0, 0]]),
              np.empty((0, 3))]
    expected = [[[0, 1.5 * np.pi], [0.06, 0.04]],
                [[np.pi, np.nan], [0.07, np.nan]],
                [[np.nan, np.nan], [np.nan, np.nan]]]
    np.testing.assert_allclose(pack_plane(points, 0.72), expected, atol=1e-14)
    assert pack_plane([np.empty((0, 3))], 0.72).shape == (1, 2, 0)


def test_initial_plane_excluded_and_terminal_plane_included():
    from illiad.poincare_solver import _extract_plane_crossings

    # A quarter-circle from the periodic plane to 90 degrees.
    def solution(t):
        return np.array([np.cos(t), -np.sin(t), 0.0])

    times = np.linspace(0, np.pi / 2, 5)
    crossings = _extract_plane_crossings(solution, times, np.array([solution(t) for t in times]), 4)
    assert [len(plane) for plane in crossings] == [1, 0, 0, 0]
    np.testing.assert_allclose(crossings[0], [[0, -1, 0]], atol=1e-12)
