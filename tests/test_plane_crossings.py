"""Analytic coverage of the in-step diagnostics and their saved normalization."""

import numpy as np
import pytest

from illiad.boris_solver import Boris
from illiad.particle import Ion
from illiad.plane_crossing_plots import histogram_values, load_histogram
from illiad.utilities.physical_constants import JOULES_PER_EV

from test_boris_numerics import uniform_field


def _ion(position, drift_per_step):
    ion = Ion(position, 6.941, 1)
    ion.initVelocity(drift_per_step)
    return ion


def test_plane_directions_endpoints_time_bins_and_untracked_particles(tmp_path):
    ions = [_ion((.8, .02, 0), (0, -.02, 0)),       # positive, step 1 endpoint
            _ion((.8, -.05, .02), (0, .02, 0)),    # negative, halfway through step 3
            _ion((-.8, .01, 0), (0, -.02, 0)),    # opposite half-plane, negative at 180
            _ion((.8, 0, .01), (0, -.01, 0))]      # launch exactly on plane
    solver = Boris()
    solver.setConditions(ions, dt=1, max_time_levels=5)
    settings = dict(PHI_DEG=[0, 180], NR=4, NTHETA=8, TIME_BINS=2)
    history = solver.integrate(ions, uniform_field([0, 0, 0]), trace_IDs=[3], trace_stride=4,
                               compaction_interval=2, plane_crossings=settings)
    path = tmp_path / "Plane_crossings.npz"
    np.savez(path, **history.plane_crossings)
    data = load_histogram(path)
    counts = data["counts"]
    expected = np.zeros_like(counts)
    expected[0, 0, 0, 1, 0] = expected[0, 1, 1, 1, 0] = expected[1, 0, 1, 1, 0] = 1
    np.testing.assert_array_equal(counts, expected)
    np.testing.assert_array_equal(data["observation_intervals_s"], [[0, 2], [2, 4]])
    assert data["cell_area_m2"].sum() == pytest.approx(np.pi * .19**2)
    assert histogram_values(data, "count", "negative")[0][1, 0] == 1
    assert histogram_values(data, "per-launch")[0][1, 0] == .5
    assert histogram_values(data, "net-flux")[0][1, 0] == 0
    net = 1 / (4 * 2 * data["cell_area_m2"][1, 0])
    assert histogram_values(data, "flux", time_bin=0)[0][1, 0] == pytest.approx(net)
    assert histogram_values(data, "net-flux", time_bin=1)[0][1, 0] == pytest.approx(-net)
    assert histogram_values(data, "energy")[0][1, 0] == pytest.approx(.5 * ions[0].mass * .02**2 / JOULES_PER_EV)


def test_wall_filter_keeps_pre_impact_crossing_and_rejects_inner_wall_reentry():
    ions = [_ion((.88, .01, 0), (.04, -.02, 0)),    # crosses the plane before impact
            _ion((.88, .04, 0), (.06, -.05, 0)),    # plane intersection outside vessel
            _ion((-.65, .01, 0), (1.4, -.02, 0))]  # intersection inside, after crossing inner wall
    solver = Boris()
    solver.setConditions(ions, dt=1, max_time_levels=2)
    field = uniform_field([0, 0, 0])
    settings = dict(PHI_DEG=[0], NR=4, NTHETA=8, TIME_BINS=1)
    baseline = solver.integrate(ions, field, trace_IDs=[0, 1, 2])
    recorded = solver.integrate(ions, field, trace_IDs=[0, 1, 2], plane_crossings=settings)
    assert baseline.plane_crossings is None
    assert recorded.plane_crossings["counts"].sum() == 1
    assert recorded.impact_ids.tolist() == [0, 1]
    for key in ("wall_xyz", "wall_velocity", "last_inside_step", "impact_ids", "positions", "velocities"):
        np.testing.assert_array_equal(getattr(recorded, key), getattr(baseline, key))


def test_crossing_energy_uses_accelerated_drift_and_observation_stops_early():
    ion = _ion((.72, .005, 0), (0, 0, 0))
    dt = 1e-6
    # In the first step the drift is v(0) + qE*dt/(2m), so the plane
    # is reached at fraction 1/2. In the second step the ion hits the wall.
    # Include a radial kick to exercise early termination.
    delta = np.array([.06, -.01, 0])
    electric = 2 * delta / (dt**2 * ion.charge_mass_ratio)
    solver = Boris()
    solver.setConditions([ion], dt=dt, max_time_levels=5)
    history = solver.integrate([ion], uniform_field([0, 0, 0]), uniform_field(electric),
                               plane_crossings=dict(PHI_DEG=[0], NR=4, NTHETA=8, TIME_BINS=4))
    data = history.plane_crossings
    assert history.updates == 2 and history.impact_ids.tolist() == [0]
    assert data["counts"].sum() == data["counts"][0, 0, 0].sum() == 1
    assert data["energy_sum_eV"].sum() == pytest.approx(.5 * ion.mass * np.dot(delta, delta) / dt**2 / JOULES_PER_EV)
    np.testing.assert_allclose(data["observation_intervals_s"], [[0, dt], [dt, 2*dt], [2*dt, 2*dt], [2*dt, 2*dt]])
    with pytest.raises(ValueError, match="positive observation duration"):
        histogram_values(data, "flux", time_bin=2)
