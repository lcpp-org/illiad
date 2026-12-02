import tempfile
import unittest
from pathlib import Path
import numpy as np
from illiad.flux.storage import GeometryRows
from misc_scripts.export_flux_surface import build_mesh, straight_contour, write_stl


class StorageExportTests(unittest.TestCase):
    def test_geometry_eviction_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = GeometryRows(3, surfaces=4, directory=directory)
            rows[0][2] = np.arange(24).reshape(2, 6, 2)
            rows[1][1] = np.ones((1, 5, 2))
            np.testing.assert_array_equal(rows[0][2], np.arange(24).reshape(2, 6, 2))
            self.assertIsNone(rows[0][0])
            rows.flush()
            self.assertIsNone(rows.row)
            rows.directory.cleanup()
            mesh = GeometryRows(3, shape=(4, 8, 2), directory=directory)
            mesh[1][2] = 5
            mesh[0][0] = 3
            np.testing.assert_array_equal(mesh[1][2], np.full((8, 2), 5))
            self.assertTrue(np.isnan(mesh[1][0]).all())
            mesh.flush()
            mesh.directory.cleanup()

    def test_straight_sampling_and_closed_export(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            # x=.1cos(t)+.02cos(2t), z=.06sin(t): uniform t is not geometric angle.
            coeff = np.array([[0, 0], [.1, 0], [.02, 0], [0, .06], [0, 0]])
            for phi in (90, 180, 270, 360):
                np.savez(directory/f'Coordinates_{phi:03d}.npz', phi_deg=phi,
                         surface_lobe=[[7, 1, 0]], coefficients=coeff[None])
            t = 2*np.pi*np.arange(16)/16
            xy = straight_contour(directory/'Coordinates_180.npz', 7, 16)
            np.testing.assert_allclose(xy, np.column_stack((.1*np.cos(t)+.02*np.cos(2*t), .06*np.sin(t))))
            vertices, faces = build_mesh(directory, 7, nphi=4, ntheta=16, cad_rotation_deg=0)
            self.assertEqual(vertices.shape, (64, 3))
            edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
            _, counts = np.unique(edges, axis=0, return_counts=True)
            self.assertTrue((counts == 2).all())
            self.assertGreater(write_stl(directory/'surface.stl', vertices, faces), 0)
            with self.assertRaisesRegex(ValueError, 'accepted q=1'):
                build_mesh(directory, 8, nphi=4, ntheta=16)
            (directory/'Coordinates_090.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                build_mesh(directory, 7, nphi=4, ntheta=16)
