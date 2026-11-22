"""Saved-coordinate joins, topology gaps, and interactive height controls."""

import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from misc_scripts.plot_straight_field_mesh import load_mesh, MeshViewer


class StraightFieldMeshTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(plt.close, 'all')
        self.root = Path(self.directory.name)
        (self.root/'straight_angle').mkdir()
        (self.root/'surface_parameter').mkdir()
        # 0->1 joins; missing 2, changed offset 3->4, nonnested 4->5,
        # and changed multiplicity 5->6 must all remain open.
        ids = np.array([[0, 1, 0], [1, 1, 0], [3, 1, 0], [4, 1, 0],
                        [5, 1, 0], [6, 2, 0]])
        coefficients = np.zeros((6, 3, 2))
        coefficients[:, 1, 0] = [.15, .13, .11, .09, .08, .07]
        coefficients[:, 2, 1] = coefficients[:, 1, 0]
        coefficients[4, 0, 0] = .12
        np.savez(self.root/'straight_angle/Coordinates_180.npz',
                 surface_lobe=ids, coefficients=coefficients)
        self.report = dict(planes=[dict(phi_deg=180., vessel_radius_m=.19,
                          surfaces=[dict(surface=int(s), subsets=int(q), lobe=int(lobe),
                                         status='accepted', crossing_offset=offset)
                                    for (s, q, lobe), offset in zip(ids, [0, 0, 0, 1, 1, 1])])])
        self.write_diagnostics()
        # Reversed rows and a different plane order require metadata-based joins.
        surface_ids = np.arange(8)[::-1]
        flux = np.column_stack((np.full(8, .91), surface_ids/8))
        np.savez(self.root/'surface_parameter/profiles.npz', surface_index=surface_ids,
                 phi_deg=[90., 180.], flux=flux, iota=.2+.1*flux,
                 iota_normalized=1-flux, iota_weight=.4)

    def write_diagnostics(self):
        (self.root/'straight_angle/diagnostics.json').write_text(json.dumps(self.report))

    def test_metadata_join_periodic_seam_and_topology_gaps(self):
        mesh = load_mesh(self.root, 180, n_theta=8, samples=32)
        np.testing.assert_allclose(mesh.flux, np.array([0, 1, 3, 4, 5, 6])/8)
        np.testing.assert_array_equal(mesh.links, [[0, 1]])
        np.testing.assert_allclose(mesh.rings[:, 0], mesh.rings[:, -1], atol=1e-15)
        self.assertEqual(mesh.spokes.shape, (6, 8, 2))
        with self.assertRaisesRegex(ValueError, 'available planes'):
            load_mesh(self.root, 179.9)

    def test_stale_diagnostics_rejected(self):
        self.report['planes'][0]['surfaces'].pop()
        self.write_diagnostics()
        with self.assertRaisesRegex(ValueError, 'disagree'):
            load_mesh(self.root, 180)

    def test_slider_endpoints_radio_and_camera_preservation(self):
        mesh = load_mesh(self.root, 180, n_theta=8, samples=32)
        viewer = MeshViewer(mesh)
        viewer.ax.view_init(elev=41, azim=27)
        for weight in (0., .25, 1.):
            viewer.slider.set_val(weight)
            expected = (1-weight)*mesh.flux + weight*mesh.normalized_iota
            actual = np.array(viewer.contours._segments3d)[:, 0, 2]
            np.testing.assert_allclose(actual, expected)
            self.assertEqual((viewer.ax.elev, viewer.ax.azim), (41, 27))
        viewer.radio.set_active(1)
        self.assertEqual(viewer.quantity, 'iota')
        self.assertFalse(viewer.slider.active)
        np.testing.assert_allclose(np.array(viewer.contours._segments3d)[:, 0, 2], mesh.iota)
        viewer.radio.set_active(3)
        self.assertTrue(viewer.slider.active)

    def test_missing_component_leaves_pure_endpoint_visible(self):
        mesh = load_mesh(self.root, 180, samples=16)
        mesh.normalized_iota[:] = np.nan
        viewer = MeshViewer(mesh, weight=0.)
        self.assertEqual(len(viewer.contours._segments3d), len(mesh.flux))
        viewer.slider.set_val(.5)
        self.assertEqual(len(viewer.contours._segments3d), 0)
        self.assertIn('No finite heights', viewer.status.get_text())
        viewer.slider.set_val(0.)
        self.assertEqual(len(viewer.contours._segments3d), len(mesh.flux))
        viewer.fig.canvas.draw()


if __name__ == '__main__':
    unittest.main()
