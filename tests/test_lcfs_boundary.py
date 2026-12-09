"""Regression checks for LCFS reconstruction from indexed Poincaré planes."""

import numpy as np
import pytest

from illiad.poincare_io import PHI_FILENAME, plane_path
from illiad.sol import load_lcfs_boundary, minimum_boundary_distance


@pytest.mark.parametrize("save_closure_point", [False, True])
def test_periodic_fit_preserves_every_sparse_surface_point(tmp_path, save_closure_point):
    # The sparse, irregular ellipse exposes the loss of the final sorted point.
    angles = np.array([-2.9, -2.1, -1.2, -0.2, 0.6, 1.1, 1.8, 2.6])
    points = np.column_stack((0.14 * np.cos(angles), 0.08 * np.sin(angles)))
    theta = np.arctan2(points[:, 1], points[:, 0])
    rho = np.linalg.norm(points, axis=1)
    crossings = np.stack((theta, rho))
    if save_closure_point:
        crossings = np.column_stack((crossings, crossings[:, 0]))

    saved = np.full((2, 2, crossings.shape[1] + 3), np.nan)
    saved[1, :, :crossings.shape[1]] = crossings
    np.save(tmp_path / PHI_FILENAME, [28.75, 29.25, 360.0])
    path = plane_path(tmp_path, 1)
    np.save(path, saved)

    boundary, source = load_lcfs_boundary(
        tmp_path, 29.25, 1, spline_smoothing=0, boundary_points=8192)

    assert source == path
    assert boundary.shape == (8192, 2)
    assert np.isfinite(boundary).all()
    # Allow 100 nm for discretizing the periodic spline into line segments.
    assert minimum_boundary_distance(points, boundary).max() < 1e-7
