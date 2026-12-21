"""Poincaré surface classification and crossing storage."""

import numpy as np
import pytest

from illiad.poincare_solver import identify_inner_lcfs, pack_plane


def test_inner_lcfs_inside_every_open_surface():
    assert identify_inner_lcfs([False, True, False, True, True]) == 3
    with pytest.raises(ValueError, match="No launch surface"):
        identify_inner_lcfs([False, False])
    with pytest.raises(ValueError, match="unresolved"):
        identify_inner_lcfs([True, False])


def test_plane_channels_units_and_trailing_padding():
    points = [np.array([[0.78, 0, 0], [0.72, 0, -0.04]]), np.array([[0.65, 0, 0]]),
              np.empty((0, 3))]
    expected = [[[0, 1.5 * np.pi], [0.06, 0.04]],
                [[np.pi, np.nan], [0.07, np.nan]],
                [[np.nan, np.nan], [np.nan, np.nan]]]
    np.testing.assert_allclose(pack_plane(points, 0.72), expected, atol=1e-14)
    assert pack_plane([np.empty((0, 3))], 0.72).shape == (1, 2, 0)
