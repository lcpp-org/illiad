"""Independent Cartesian references for the Fourier ion source."""
from types import SimpleNamespace

import numpy as np
import pytest

from illiad.flux.fourier import FourierContour
from illiad.utilities import point_generators as seeds


def test_periodic_fourier_derivative():
    contour = FourierContour(np.array([0.1, 0.002, 0.003, -0.005, 0.004]))
    t = np.linspace(-2, 4, 17)
    expected = -0.002*np.sin(t) + 0.003*np.cos(t) + 0.010*np.sin(2*t) + 0.008*np.cos(2*t)
    np.testing.assert_allclose(contour.derivative(t + 2*np.pi), expected)
    np.testing.assert_allclose(contour(t + 2*np.pi), contour(t))


@pytest.mark.parametrize("a,b,cx,cz", [(0.08, 0.08, 0, 0), (0.08, 0.08, -0.03, 0.02),
                                       (0.10, 0.075, 0.03, -0.02)])
@pytest.mark.parametrize("straight", [False, True], ids=["geometric", "straight"])
def test_emitter_geometry_and_directions(a, b, cx, cz, straight, monkeypatch, tmp_path):
    monkeypatch.setattr(np.random, "uniform", np.random.default_rng(17).uniform)
    monkeypatch.setattr(np.random, "chisquare", np.random.default_rng(18).chisquare)
    # Parameterize crossings by eccentric anomaly, independently of local ray angle.
    u = np.arange(160) * (2*np.pi/160)
    x, z = cx + a*np.cos(u), cz + b*np.sin(u)
    row = np.array([np.arctan2(z, x), np.hypot(x, z)])
    row = np.column_stack((row, row[:, 0], [np.nan, 1]))
    def electric(points, Cart):
        vectors = np.zeros_like(points)
        vectors[0, 1] = -2
        vectors[1, 2] = np.nan
        return vectors.T

    phi = [45, 210]
    offsets = [0, 0.01, -0.005]
    n = 16
    # The straight chart advances clockwise in the poloidal section.
    coeff = np.array([[cx, cz], [a, 0], [0, -b]])
    _, vp, normals = seeds.ionInitializer(
        [0, 2, n, offsets, 2], [4, 1, 2], SimpleNamespace(R0=0.72, a=0.2),
        SimpleNamespace(interpField=electric), plot_dir=tmp_path,
        phi_deg=phi, surfaces=[row, row], fourier_settings=dict(modes=24, regularization=0),
        straight_angle_coefficients=[coeff, coeff] if straight else None)
    theta = np.arange(n) * (2*np.pi/n)
    if straight:
        rays = seeds._straight_launch_angles(theta + 2*np.pi, coeff, (cx, cz))
        theta = np.arctan2(-b*np.sin(theta), a*np.cos(theta))
        np.testing.assert_allclose(np.exp(1j*rays), np.exp(1j*theta), atol=1e-14)
    c, s = np.cos(theta), np.sin(theta)
    radius = 1/np.hypot(c/a, s/b)
    slope = radius**3 * c*s*(1/a**2 - 1/b**2)
    positions, directions = [], []
    for angle in np.deg2rad(phi):
        for offset in offsets:
            r = radius + offset*np.hypot(1, slope)
            R = 0.72 + cx + r*c
            positions.extend(np.column_stack((R*np.cos(angle), -R*np.sin(angle), cz+r*s)))
            # Gradient of the ellipse implicit equation at the unshifted shell.
            v = np.column_stack((c/a**2*np.cos(angle), -c/a**2*np.sin(angle), s/b**2))
            v /= np.linalg.norm(v, axis=1)[:, None]
            v[0] = [0, -1, 0]
            directions.extend(v)
    np.testing.assert_allclose(vp[:, 3:], np.repeat(positions, 2, axis=0), atol=2e-12)
    np.testing.assert_allclose(normals, np.repeat(directions, 2, axis=0), atol=2e-10)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
    assert np.all(np.sum(vp[:, :3]*normals, axis=1) > 0)


def test_straight_angle_fold_rejected():
    chart = np.array([[0., 0.], [.07, 0.], [.06, 0.], [0., .05], [0., 0.]])
    with pytest.raises(ValueError, match="each geometric launch ray once"):
        seeds._straight_launch_angles(np.linspace(0, 2*np.pi, 32), chart, (0., 0.))


def test_conflicting_local_radii(tmp_path):
    theta = np.tile([0., np.pi/2, np.pi, 3*np.pi/2], 2)
    radii = np.repeat([0.04, 0.08], 4)
    with pytest.raises(ValueError, match="surface 2 at 90.*Multiple radii"):
        seeds.generateSeedShells([0], 4, [90], 2, SimpleNamespace(R0=0.72, a=0.2),
                                 surfaces=[(theta, radii)], plot_dir=tmp_path)
