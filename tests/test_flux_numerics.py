"""Analytic flux, interpolation, shaping and field checks."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import splrep

from illiad.flux import FluxCalculator, FluxGradientor, FluxInterpolator, shape_profile


def grid(ntheta=32, nr=6):
    return SimpleNamespace(R0=0.72, r_min=0, r_max=0.19, nr=nr, ntheta=ntheta,
                           theta_min=2*np.pi/ntheta, theta_max=2*np.pi)


def test_integrated_flux_of_displaced_disk():
    # For B_phi = 2 + x, the linear offset about the disk centre integrates to zero.
    def field_at(point, Cart):
        r, theta, phi = point
        strength = 2 + r*np.cos(theta)
        return -strength*np.array([np.sin(phi), np.cos(phi), 0]), 0
    theta = np.linspace(0, 2*np.pi, 24)
    radius, offset, angle = 0.07, 0.024, 0.31
    spline = splrep(theta, np.full_like(theta, radius))
    flux = FluxCalculator.integrate_flux(None, spline, [angle, offset], 1.73,
                                         SimpleNamespace(interpField=field_at))
    assert flux == pytest.approx(np.pi*radius**2*(2 + offset*np.cos(angle)), rel=1e-12)


def test_shaping_domain_and_preservation():
    raw = np.array([0, 0.25, 1, 1.21])
    np.testing.assert_allclose(shape_profile(raw, 0.5), [1, 0.5, 0, -0.1])
    np.testing.assert_array_equal(raw, [0, 0.25, 1, 1.21])
    assert shape_profile(np.array([-0.1]), 1)[0] == pytest.approx(1.1)
    with pytest.raises(ValueError, match="negative"):
        shape_profile(np.array([-0.1]), 0.5)
    for alpha in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            shape_profile(raw, alpha)


@pytest.mark.parametrize("mode", ["2d", "3d"])
def test_rbf_target_grid_and_periodic_seam(mode, monkeypatch):
    mesh = grid(8, 5)
    source = np.arange(1, 13)*30.0
    targets = np.arange(1, 25)*15.0
    fit = FluxInterpolator(None, mesh, {"LCFS_INDEX": 0, "PHI_GENs": targets,
        "FLUX_INTERPOLATION_MODE": mode, "RBF_PHI_HALF_WINDOW": 1,
        "RBF_KERNEL": "cubic", "RBF_SMOOTHING": 0.0, "RBF_EPSILON": 1.0}, source_phi=source)
    theta = np.arange(1, 9)*np.pi/4
    points = np.column_stack((np.tile(theta, 2), np.repeat([0.095, 0.19], 8)))
    def samples(i, max_points=None):
        phi = np.radians(source[i])
        return points, 0.4 + points[:, 1]*np.cos(points[:, 0]) + 0.03*np.cos(phi), phi
    monkeypatch.setattr(fit, "load_plane_samples", samples)
    fit.perform_interpolation()
    actual = fit.interpolated_surface_parm.cpu().numpy()
    # The source rings coincide with radial nodes 2 and 4. Node 3 is between them.
    r = np.linspace(0, 0.19, 5)[None, None, 2:]
    expected = 0.4 + np.cos(theta[None, :, None])*r + 0.03*np.cos(np.radians(targets[:, None, None]))
    errors = np.abs(actual[:, :, 2:] - expected)
    assert actual.shape == (24, 8, 5)
    assert np.max(errors[1::2, :, ::2]) < 1e-10
    assert np.max(errors) < 0.002  # Includes the target between 360 and 30 degrees.
    np.testing.assert_allclose(np.ptp(actual[:, :, 0], axis=1), 0)


def test_cartesian_negative_gradient_of_potential():
    mesh = grid()
    phi = np.arange(1, 49)*2*np.pi/48
    theta = np.arange(1, 33)*2*np.pi/32
    p, t, r = np.meshgrid(phi, theta, np.linspace(0, mesh.r_max, mesh.nr), indexing="ij")
    volts = 3*r*r + 2*r*np.cos(t) + 0.2*np.sin(p)
    grad = FluxGradientor(None, mesh, {"LCFS_INDEX": 1, "PHI_GENs": np.degrees(phi)})
    xyz = grad.electric_field(volts)
    er = -6*r - 2*np.cos(t)
    et = 2*np.sin(t)
    et[:, :, 0] = 0  # coordinate-axis convention
    ep = -0.2*np.cos(p)/(mesh.R0 + r*np.cos(t))
    np.testing.assert_allclose(grad.flux_grad_radial, er, atol=1e-13)
    np.testing.assert_allclose(grad.flux_grad_poloidal, et, atol=0.013)
    np.testing.assert_allclose(grad.flux_grad_toroidal, ep, atol=0.0011)
    horizontal = er*np.cos(t) - et*np.sin(t)
    expected = np.array([horizontal*np.cos(p) - ep*np.sin(p),
                         -horizontal*np.sin(p) - ep*np.cos(p), er*np.sin(t) + et*np.cos(t)])
    np.testing.assert_allclose(xyz, expected.transpose(0, 3, 2, 1), atol=0.014)


def test_alpha_scan_from_saved_grid(tmp_path):
    mesh = grid(8, 8)
    radii = np.linspace(0, mesh.r_max, mesh.nr)
    target = np.arange(1, 5)*90
    raw = np.broadcast_to(radii / mesh.r_max, (len(target), mesh.ntheta, mesh.nr))
    np.save(tmp_path / "raw.npy", raw)
    raw = np.load(tmp_path / "raw.npy", mmap_mode="r")
    gradient = FluxGradientor(None, mesh, {"LCFS_INDEX": 0, "PHI_GENs": target})
    for alpha in (1, 2):
        # At theta=phi=2pi, Ex is the outward radial component.
        ex = gradient.electric_field(shape_profile(raw, alpha))[0, :, -1, -1]
        expected = alpha/mesh.r_max * (radii/mesh.r_max)**(alpha - 1)
        np.testing.assert_allclose(ex, expected, atol=1e-13)
