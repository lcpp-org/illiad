"""Research straight-angle regressions and indexed v2 product checks."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pytest

from illiad.flux.calculator import FluxCalculator
from illiad.flux.straight_angle import basis, reconstruct
from illiad.flux.straight_angle_output import StraightAngleOutput


class StraightAngleTests(unittest.TestCase):
    def test_unreliable_return_estimate_is_diagnostic_only(self):
        phase = 2*np.pi*.3123456*np.arange(900)
        xy = np.column_stack((.1*np.cos(phase), .04*np.sin(phase)))
        with patch('illiad.flux.straight_angle.return_frequency', return_value=(.1, np.arange(8))):
            _, diag = reconstruct(xy)
        self.assertIn('bypassed', diag['return_frequency_note'])
        self.assertAlmostEqual(diag['frequency_per_return'], .3123456, places=7)
        with patch('illiad.flux.straight_angle.return_frequency', side_effect=ValueError('No minima')):
            _, diag = reconstruct(xy)
        self.assertIsNone(diag['coarse_eq4_frequency'])
        self.assertLess(diag['validation_rms_m'], 1e-6)

    def test_shared_frequency_does_not_require_local_distance_minima(self):
        frequency = .3123456
        phase = 2*np.pi*frequency*np.arange(900)
        xy = np.column_stack((.1*np.cos(phase), .04*np.sin(phase)))
        with patch('illiad.flux.straight_angle.return_frequency', side_effect=AssertionError('Must reuse frequency')):
            _, diag = reconstruct(xy, frequency=frequency)
        self.assertLess(diag['validation_rms_m'], 1e-6)
        self.assertIsNone(diag['coarse_eq4_frequency'])

    def test_known_nonuniform_geometric_angle_and_periodicity(self):
        frequency = .3123456
        phase = 2*np.pi*frequency*np.arange(900)
        xy = np.column_stack((.1*np.cos(phase)+.02*np.cos(2*phase), .06*np.sin(phase)))
        coeff, diag = reconstruct(xy, modes=4, regularization=1e-10)
        self.assertAlmostEqual(diag['frequency_per_return'], frequency, places=8)
        self.assertLess(diag['validation_rms_m'], 1e-6)
        angles = np.linspace(0, 2*np.pi, 128)
        expected = np.column_stack((.1*np.cos(angles)+.02*np.cos(2*angles), .06*np.sin(angles)))
        np.testing.assert_allclose(basis(angles, 4)@coeff, expected, atol=1e-6)
        np.testing.assert_allclose(basis([0, 2*np.pi], 4)@coeff, np.tile(expected[0], (2, 1)), atol=1e-6)

    def test_concave_island_uses_parametric_curve(self):
        phase = 2*np.pi*.043215*np.arange(900)
        # A crescent with two minima in its squared distance from a tip.
        xy = np.column_stack((.08*np.cos(phase)+.04*np.cos(2*phase), .02*np.sin(phase)))
        coeff, diag = reconstruct(xy, modes=4)
        self.assertAlmostEqual(diag['frequency_per_return'], .043215, places=7)
        self.assertLess(diag['validation_rms_m'], 1e-5)

    def test_unstable_and_sparse_maps_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Too few'):
            reconstruct(np.ones((9, 2)))
        rng = np.random.default_rng(123)
        phase = 2*np.pi*.12*np.arange(800)
        xy = np.column_stack((np.cos(phase), np.sin(phase)))
        xy[560:] += rng.normal(0, .15, (240, 2))
        with self.assertRaises(ValueError):
            reconstruct(xy)

    def test_repeated_phases_do_not_resolve_high_modes(self):
        phase = 2*np.pi*np.arange(240)/7
        xy = np.column_stack((.1*np.cos(phase), .04*np.sin(phase)))
        with self.assertRaisesRegex(ValueError, 'Training phases'):
            reconstruct(xy, frequency=1/7, modes=8)


@pytest.mark.parametrize(("double", "direction"), [(False, 1), (True, 1), (True, -1)])
def test_chart_identity_and_phase_on_multiple_planes(tmp_path, double, direction):
    phis = [90., 180., 270.]
    launch = 180.
    nested_freq = .3123456
    island_freq = .043215
    lobe_centers = .078*np.exp(2j*np.pi*np.arange(3)/3)

    def surfaces(integers, delta):
        turns = integers + delta
        theta = 2*np.pi*nested_freq*turns
        islands = 2*np.pi*island_freq*turns/3
        return np.array([.15*np.exp(1j*theta),
                         .12*np.cos(theta) + .013*np.cos(2*theta) + .088j*np.sin(theta),
                         lobe_centers[integers % 3] + .012*np.cos(islands) + .009j*np.sin(islands),
                         np.zeros_like(turns)])

    settings = dict(PHI_DEG=phis, LCFS_INDEX=0, NTHETA=48, MAX_SUBSETS=3, INTEGRATE_EPSABS=1e-6,
                    INTEGRATE_EPSREL=1e-4, PLOT_ALL=False, BIG_MESH=True, SL_NTHETA=12, SL_MODES=4,
                    SL_REGULARIZATION=1e-10, SL_MAX_REL_ERROR=.03, PLOT_STRAIGHT_ANGLE=True)
    sampling = dict(START_RADIUS=.15, END_RADIUS=0., IC_THETA_DEG=0., IC_PHI_DEG=launch, NLINES=4)

    def field_vector(point, Cart=True):
        phi = -np.arctan2(point[1], point[0]) if Cart else point[2]
        return direction*np.array([[-np.sin(phi), -np.cos(phi), 0.]])

    neighbors = np.arange(-800, 800)
    planes, info = [], {}
    for i, phi in enumerate(phis):
        delta = direction * (phi - launch) / 360
        forward = neighbors[neighbors + delta > 0][:360 - i]
        reverse = neighbors[neighbors + delta < 0][::-1][:191 + i] if double else []
        packed = np.r_[forward, np.array(reverse, dtype=int)]
        xy = surfaces(packed, delta)
        planes.append(np.stack((np.angle(xy), np.abs(xy)), axis=1))
        zero = surfaces(np.array([0]), 0.)[:, 0]
        seeds = np.column_stack((np.angle(zero), np.abs(zero)))
        info[phi] = (len(forward), seeds if delta == 0 else [None]*4)

    def crossing_info(surface, phi):
        count, seeds = info[phi]
        return count, seeds[surface]

    field = SimpleNamespace(R0=.72, a=.19, interpField=field_vector)
    calc = FluxCalculator(field, settings, crossing_info=crossing_info if double else None)
    paths = SimpleNamespace(data=tmp_path/"data", plots=tmp_path/"plots")
    paths.data.mkdir()
    paths.plots.mkdir()
    output = StraightAngleOutput(paths, calc, settings, sampling, 4, toroidal_direction=direction)
    calc.process_all_phi_angles(planes, on_reconstruction=output)
    results = output.finish()

    charts = {}
    for i, phi in enumerate(phis):
        with np.load(output.data/f"Coordinates_{i:04d}.npz") as product:
            assert product["phi_deg"] == phi
            for row, (surface, q, lobe) in enumerate(product["surface_lobe"]):
                f = island_freq if surface == 2 else nested_freq
                assert product["frequency_per_return"][row] == pytest.approx(f, abs=2e-8)
                assert product["iota_sl"][row] == pytest.approx(direction*f/q, abs=2e-8)
                if surface == 2:
                    assert product["rational_iota"][row] == pytest.approx(1/3)
                key = (surface, product["return_offset"][row])
                points = product["coordinate_points"][row]
                charts.setdefault(key, points)
                np.testing.assert_allclose(points, charts[key], atol=1e-6)
                lo, hi = product["sample_offsets"][row:row+2]
                turns = product["toroidal_turns"][lo:hi]
                phase = product["crossing_theta_sl"][lo:hi]
                expected = (2*np.pi*direction*f*turns/q - product["phase_origin_rad"][row])
                np.testing.assert_allclose(np.exp(1j*phase), np.exp(1j*expected), atol=2e-5)
                assert np.all(np.diff(turns)*direction > 0)
                if double and phi == launch and (q == 1 or key[1] == 0):
                    assert 2*q in np.diff(turns)*direction
                    assert 0 not in turns
    assert len(charts) == 5
    report = json.loads((paths.data/results["STRAIGHT_ANGLE_DIAGNOSTICS_FILE"]).read_text())
    assert report["complete_surfaces"] == [0, 1, 2]
    for plane in report["planes"]:
        accepted = [r for r in plane["surfaces"] if r["status"] == "accepted"]
        assert len(accepted) == 5
        assert max(r["validation_rms_m"] for r in accepted) < 1e-6
    assert (output.plots/"island_diagnostics.png").is_file()
