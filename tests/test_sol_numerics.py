"""Exercise the SOL profile kernels on a circular LCFS with a radial core."""

import numpy as np
import pytest

from illiad.sol import density, potential, stitching


@pytest.mark.parametrize(
    ("construct", "levels"),
    [
        (density.construct_density_plane, (1.0, 0.2, 0.0)),
        (potential.construct_plane, (0.0, 1.0, 0.2)),
    ],
)
def test_radial_profile_plane(construct, levels):
    rho = np.linspace(0.0, 0.18, 19)
    theta = np.arange(1, 33) * (2 * np.pi / 32)
    _, _, _, points = stitching.make_grid(rho, theta)
    boundary = 0.1 * np.column_stack((np.cos(theta), np.sin(theta)))
    core = np.broadcast_to(np.maximum(1 - rho / 0.1, 0), (theta.size, rho.size))
    connection = np.full_like(core, 5.0)

    field, diagnostics = construct(
        connection, core, theta, rho, points, boundary, rho[-1], 5.0,
        *levels, 1.0, 0.5,
    )

    assert field.shape == core.shape
    assert field.dtype == np.float64
    np.testing.assert_allclose(field[:, :10], 0.2 + 0.8 * core[:, :10])
    np.testing.assert_allclose(field[:, -1], 0.0, atol=1e-12)
    assert np.all(np.isfinite(field))
    assert np.all(diagnostics["chi_wall"] > 0)
