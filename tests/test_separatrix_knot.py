"""Known-invariant recovery and projected knot/link topology, without tracing."""

import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from misc_scripts.fit_separatrix_knot import (
    TAU, evaluate, fit_model, fourier, island_groups, knot_curves, xy_from_polar,
    ordered_boundary, polyline_metrics, raw_boundary_diagnostics,
)
from misc_scripts.island_o_points import extrapolate_o_point, straight_angle_o_points


def synthetic_case(m):
    axis = np.array([-.02, .003])
    model = dict(m=m, axis=axis, scale=.06,
                 centre_coefficients=np.array([.06, .003, -.002, .001, 0.]),
                 log_width_coefficients=np.array([np.log(.18), .08, -.05, 0., 0.]),
                 phase_coefficients=np.array([-.06, .03, .05, 0., 0.]))
    u_o = TAU*np.arange(m)/m
    theta, c, _ = evaluate(model, u_o)
    o_xy = axis+xy_from_polar(theta, c)
    surfaces, chains = [], {}
    u = np.linspace(0, TAU, 200, endpoint=False)
    for sign, level in [(-1, .15), (1, .2)]:
        theta, c, a = evaluate(model, u)
        surfaces.append(axis+xy_from_polar(theta, c+sign*a*np.sqrt(np.cos(m*u/2)**2+level)))
    for level in [-.08, -.95]:
        groups = []
        t = np.linspace(0, TAU, 120, endpoint=False)
        for u0 in u_o:
            u = u0+2/m*np.arcsin(np.sqrt(1+level)*np.sin(t))
            theta, c, a = evaluate(model, u)
            groups.append(axis+xy_from_polar(theta, c+a*np.sqrt(1+level)*np.cos(t)))
        chains[len(surfaces)] = (groups, o_xy)
        surfaces.append(np.stack(groups, axis=1).reshape(-1, 2))
    return model, surfaces, chains, o_xy


class SeparatrixKnotTests(unittest.TestCase):
    def test_uncertain_o_points_move_but_remain_model_minima(self):
        truth, surfaces, chains, o_xy = synthetic_case(3)
        biased = o_xy+np.array([.001, -.0008])
        fit = fit_model(surfaces, truth['axis'], biased, 0, 1, [2], 3,
                        chains, modes=2, regularization=0., o_sigma=np.full(3, .002))
        np.testing.assert_allclose(fit['o_point_estimates'], biased, atol=1e-12)
        self.assertLess(np.linalg.norm(fit['o_points']-o_xy), np.linalg.norm(biased-o_xy))
        self.assertTrue(np.all(np.abs(fit['o_points']-biased) < .006))
        theta, c, _ = evaluate(fit, TAU*np.arange(3)/3)
        np.testing.assert_allclose(fit['axis']+xy_from_polar(theta, c), fit['o_points'], atol=1e-8)
        with self.assertRaisesRegex(ValueError, 'uncertainties'):
            fit_model(surfaces, truth['axis'], biased, 0, 1, [2], 3,
                      chains, o_sigma=np.array([.001, 0, .001]))

    def test_odd_and_even_recovery(self):
        for m in (3, 4):
            with self.subTest(m=m):
                truth, surfaces, chains, o_xy = synthetic_case(m)
                fit = fit_model(surfaces, truth['axis'], o_xy, 0, 1, [2], 3,
                                chains, modes=2, regularization=0.)
                grid = np.linspace(0, TAU, 1000)
                for fitted, expected in zip(evaluate(fit, grid), evaluate(truth, grid)):
                    np.testing.assert_allclose(fitted, expected, atol=2e-6)
                np.testing.assert_allclose(fit['levels'], [.15, .2, -.08, -.95], atol=2e-5)
                curves = knot_curves(fit)
                self.assertEqual(len(curves), 1 if m % 2 else 2)
                np.testing.assert_allclose(curves[:, 0], curves[:, -1], atol=1e-12)
                # At every analytic crossing, the two traversals/branches coincide.
                ux = (2*np.arange(m)+1)*np.pi/m
                theta, c, a = evaluate(fit, ux)
                plus = xy_from_polar(theta, c+a*np.cos(m*ux/2))
                minus = xy_from_polar(theta, c-a*np.cos(m*ux/2))
                np.testing.assert_allclose(plus, minus, atol=1e-12)
                # O-points remain exact anchors after fitting all coefficients.
                theta, c, _ = evaluate(fit, TAU*np.arange(m)/m)
                np.testing.assert_allclose(fit['axis']+xy_from_polar(theta, c),
                                           fit['o_points'], atol=1e-8)
                raw, _ = raw_boundary_diagnostics(curves, surfaces, truth['axis'], 0, 1, [2], chains, o_xy)
                self.assertTrue(all(d['intersecting_segment_pairs'] == 0 for d in raw))
                self.assertTrue(all(d['max_candidate_vertex_violation_mm'] == 0 for d in raw))

    def test_raw_polygon_distance_and_sides(self):
        square = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.], [-1., -1.]])
        # Unordered saved samples retain their exact corners after ordering.
        boundary = ordered_boundary(square[[2, 0, 3, 1, 0]], np.zeros(2))
        outer = polyline_metrics(2*square, boundary, keep_inside=False)
        self.assertEqual(outer['intersecting_segment_pairs'], 0)
        self.assertAlmostEqual(outer['minimum_distance_mm'], 1000.)
        self.assertEqual(outer['max_candidate_vertex_violation_mm'], 0.)
        inner = polyline_metrics(.5*square, boundary, keep_inside=False)
        self.assertAlmostEqual(inner['max_candidate_vertex_violation_mm'], 500.)
        self.assertEqual(inner['candidate_vertex_violation_fraction'], 1.)
        self.assertEqual(polyline_metrics(.5*square, boundary, True)['max_candidate_vertex_violation_mm'], 0.)
        # Segment crossings must be found even when no candidate vertex is inside.
        triangle = np.array([[-2., 0.], [2., 0.], [2., 2.], [-2., 0.]])
        crossing = polyline_metrics(triangle, boundary, keep_inside=False)
        self.assertGreater(crossing['intersecting_segment_pairs'], 0)
        self.assertEqual(crossing['minimum_distance_mm'], 0.)
        self.assertEqual(crossing['candidate_vertex_violation_fraction'], 0.)
        # Collinear, disjoint edges do not count as a contact.
        separated = polyline_metrics(square + [3., 0.], boundary, keep_inside=False)
        self.assertEqual(separated['intersecting_segment_pairs'], 0)
        self.assertAlmostEqual(separated['minimum_distance_mm'], 1000.)

    def test_unresolved_raw_boundary_is_not_checked(self):
        model, surfaces, chains, o_xy = synthetic_case(3)
        surfaces[0] = surfaces[0][::50]  # Four points cannot resolve this bound.
        records, _ = raw_boundary_diagnostics(knot_curves(model), surfaces, model['axis'],
                                              0, 1, [2], chains, o_xy)
        self.assertEqual(records[0]['geometry_status'], 'unresolved')
        self.assertNotIn('minimum_distance_mm', records[0])

    def test_saved_order_classification(self):
        _, surfaces, _, _ = synthetic_case(3)
        axis = np.array([-.02, .003])
        self.assertIsNone(island_groups(surfaces[0], axis, 3))
        self.assertIsNotNone(island_groups(surfaces[2], axis, 3))
        self.assertIsNone(island_groups(surfaces[2], axis, 6))

    def test_fourier_derivative(self):
        u = np.array([.13, 1.2, 5.4])
        delta = 1e-6
        np.testing.assert_allclose(fourier(u, 4, 1),
                                   (fourier(u+delta, 4)-fourier(u-delta, 4))/(2*delta), atol=1e-8)


class OPointCorrectionTests(unittest.TestCase):
    def test_zero_area_extrapolation_and_sensitivity(self):
        areas = np.array([1., 2., 3., 4., 5.])*1e-4
        truth = np.array([.08, -.02])
        centres = truth+areas[:, None]*[2., -3.]
        estimate, sigma, _ = extrapolate_o_point(areas, centres, np.zeros(5), 5e-5)
        np.testing.assert_allclose(estimate, truth, atol=1e-15)
        self.assertEqual(sigma, 5e-5)
        self.assertGreater(np.linalg.norm(centres[0]-truth), 0.)
        curved = centres+areas[:, None]**2*[5e4, 0.]
        _, sigma, diagnostic = extrapolate_o_point(areas, curved, np.zeros(5), 5e-5)
        self.assertGreater(sigma, 5e-5)
        self.assertGreater(diagnostic['subset_sensitivity_m'], 5e-5)
        for a in ([1e-4, 2e-4], [1e-4]*5, np.linspace(1e-4, 1.01e-4, 5)):
            with self.assertRaisesRegex(ValueError, 'three distinct'):
                extrapolate_o_point(a, centres[:len(a)], np.zeros(len(a)), 5e-5)

    def saved_loops(self, directory):
        """Asymmetric two-harmonic loops with known area and permuted lobe IDs."""
        truth = xy_from_polar(np.array([.2, 2.3, 4.4]), np.full(3, .08))
        chains, keys, coefficients, rows = {}, [], [], []
        for surface, radius in enumerate([.004, .005, .006, .007, .008]):
            area = np.pi*radius**2*(.7+2*.1*.05)
            centres = truth+area*np.array([2., -3.])
            groups = []
            for lobe in range(3):
                coeff = np.array([centres[lobe], [radius, 0.], [.1*radius, 0.],
                                  [0., .7*radius], [0., .05*radius]])
                phase = TAU*.031*(np.arange(200)+(lobe+.5)/3)-.2
                points = np.column_stack((np.ones(200), np.cos(phase), np.cos(2*phase),
                                          np.sin(phase), np.sin(2*phase)))@coeff
                groups.append(points)
                saved_lobe = (lobe+1) % 3
                keys.append([surface, 3, saved_lobe])
                coefficients.append(coeff)
                rows.append(dict(surface=surface, lobe=saved_lobe, subsets=3, status='accepted',
                    sample_count=200, frequency_per_return=.031, crossing_offset=lobe,
                    phase_origin_rad=.2, fit_rms_m=0., validation_rms_m=0.))
            # The loader must match spatially rather than by either raw/saved order.
            chains[surface] = ([groups[i] for i in [2, 0, 1]], centres[[2, 0, 1]])
        path = directory/'Coordinates_180.npz'
        np.savez(path, phi_deg=180., surface_lobe=np.asarray(keys), coefficients=coefficients)
        (directory/'diagnostics.json').write_text(json.dumps(dict(launch_phi_deg=0., options={},
                    planes=[dict(phi_deg=180, surfaces=rows)])))
        return path, chains, truth

    def test_saved_coefficients_matching_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path, chains, truth = self.saved_loops(Path(directory))
            reference = truth[[1, 2, 0]]
            estimate, sigma, report = straight_angle_o_points(path, 180, chains, reference)
            np.testing.assert_allclose(estimate, reference, atol=1e-14)
            np.testing.assert_allclose(sigma, 5e-5)
            self.assertEqual(len(report['source_sha256']), 64)
            self.assertEqual([p['surface'] for p in report['lobes'][0]['loops']], list(range(5)))
            with self.assertRaisesRegex(ValueError, 'matching plane'):
                straight_angle_o_points(path, 179, chains, reference)
            chains[0][0][0][0] += .01
            with self.assertRaisesRegex(ValueError, 'raw crossings'):
                straight_angle_o_points(path, 180, chains, reference)

    def test_rejected_and_missing_loops_cannot_supply_correction(self):
        with tempfile.TemporaryDirectory() as directory:
            path, chains, truth = self.saved_loops(Path(directory))
            with np.load(path) as saved:
                keys, coeff = saved['surface_lobe'], saved['coefficients']
            # Only two complete accepted surfaces remain; partial chains are skipped.
            keep = (keys[:, 0] < 2) | (keys[:, 2] != 0)
            np.savez(path, phi_deg=180., surface_lobe=keys[keep], coefficients=coeff[keep])
            with self.assertRaisesRegex(ValueError, 'three distinct'):
                straight_angle_o_points(path, 180, chains, truth)


if __name__ == '__main__':
    unittest.main()
