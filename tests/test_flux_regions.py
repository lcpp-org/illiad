import unittest
from illiad.flux.regions import classify_regions, region_value, validate_regions


class RegionTests(unittest.TestCase):
    def test_domains_and_overrides(self):
        self.assertEqual(classify_regions([1, 1, 3, 3, 1, 1]).tolist(),
                         ['outer', 'outer', 'island', 'island', 'inner', 'inner'])
        self.assertEqual(classify_regions([1, 1]).tolist(), ['inner', 'inner'])
        params = dict(FOURIER_MODES=24, FOURIER_MODES_OUTER=16,
                      SL_MAX_POINTS=200, SL_MAX_POINTS_ISLAND=600)
        self.assertEqual(region_value(params, 'FOURIER_MODES', 'island'), 48)
        self.assertEqual(region_value(params, 'FOURIER_MODES', 'outer'), 16)
        self.assertEqual(region_value(params, 'SL_MAX_POINTS', 'inner'), 200)
        self.assertEqual(region_value(params, 'SL_MAX_POINTS', 'island'), 600)
        validate_regions(params)
        for key in ('FOURIER_MODES_ISLAND', 'SL_MAX_POINTS_OUTER'):
            with self.assertRaises(ValueError):
                validate_regions({key: 0})

    def test_profile_winding_uses_magnetic_axis_frame(self):
        import numpy as np
        from types import SimpleNamespace
        from illiad.cli.flux_calc import DEFAULT_INPUTS
        from illiad.flux.calculator import FluxCalculator
        calc = FluxCalculator(SimpleNamespace(), None,
                              dict(DEFAULT_INPUTS, PHI_GENs=[180], MAX_SUBSETS=1))
        phase = 2*np.pi*.1*np.arange(1001)
        xy = np.column_stack((.1+.02*np.cos(phase), .02*np.sin(phase)))
        tr = np.column_stack((np.arctan2(xy[:, 1], xy[:, 0]), np.linalg.norm(xy, axis=1)))
        # This loop does not encircle the magnetic origin: its global winding is zero.
        iota = calc.find_subsets(tr, np.zeros(2))[2]
        self.assertAlmostEqual(iota, 0., places=10)

    def test_elongated_loop_winding_does_not_alias_geometric_steps(self):
        import numpy as np
        from illiad.flux.regions import winding_phase
        from illiad.flux.straight_angle import reconstruct
        t = 2*np.pi*.360123*np.arange(1200)
        xy = np.column_stack((.06+.1*np.cos(t), .015*np.sin(t)))
        theta = np.arctan2(xy[:, 1], xy[:, 0])
        self.assertGreater(abs(np.polyfit(np.arange(len(t)), np.unwrap(theta), 1)[0]/(2*np.pi)-.360123), .05)
        estimated = np.polyfit(np.arange(len(t)), winding_phase(theta), 1)[0]/(2*np.pi)
        self.assertAlmostEqual(estimated, .360123, places=4)
        _, diag = reconstruct(xy, axis_xy=[0, 0])
        self.assertAlmostEqual(diag['frequency_per_return'], .360123, places=7)

    def test_axis_estimate_stays_at_centroid_not_contour_edge(self):
        import numpy as np
        from types import SimpleNamespace
        from illiad.flux.calculator import FluxCalculator
        t = np.linspace(0, 2*np.pi, 500, endpoint=False)
        xy = np.column_stack((.1+.02*np.cos(t), .01*np.sin(t)))
        calc = FluxCalculator.__new__(FluxCalculator)
        axis = calc.find_axis(np.arctan2(xy[:, 1], xy[:, 0]), np.linalg.norm(xy, axis=1), SimpleNamespace(R0=.72))
        np.testing.assert_allclose(axis[1]*np.array([np.cos(axis[0]), np.sin(axis[0])]), [.1, 0], atol=1e-12)

    def test_island_geometry_matches_axes_spatially_after_lobe_permutation(self):
        import logging
        import numpy as np
        from types import SimpleNamespace
        from illiad.cli.flux_calc import DEFAULT_INPUTS
        from illiad.flux.calculator import FluxCalculator
        calc = FluxCalculator(SimpleNamespace(log=logging.getLogger('test')), None,
                              dict(DEFAULT_INPUTS, PHI_GENs=[180], SURFACE_FIT='fourier', NTHETA=180))
        centers = np.array([[0., .1], [2*np.pi/3, .1], [4*np.pi/3, .1]])
        permuted = centers[[2, 0, 1]]
        def circles(cs, radius):
            t = np.linspace(0, 2*np.pi, 400, endpoint=False)
            result=[]
            for angle, distance in cs:
                xy=distance*np.array([np.cos(angle), np.sin(angle)])+radius*np.column_stack((np.cos(t), np.sin(t)))
                result.append(np.column_stack((np.arctan2(xy[:,1],xy[:,0]), np.linalg.norm(xy,axis=1))))
            return result
        calc.smallest_island_indices={3:0}
        geo, _, saved_centers, _, valid = calc.fit_and_integrate_surface_subsets(
            [circles(centers,.005),circles(permuted,.01)], [centers,permuted], 1,0,3,
            [False,False],np.array([np.pi,0.]),180,integrate=False)
        self.assertTrue(valid)
        actual=np.stack((geo[...,1]*np.cos(geo[...,0]),geo[...,1]*np.sin(geo[...,0])),axis=-1).mean(axis=1)
        expected=permuted[:,1,None]*np.column_stack((np.cos(permuted[:,0]),np.sin(permuted[:,0])))
        np.testing.assert_allclose(actual,expected,atol=1e-8)
