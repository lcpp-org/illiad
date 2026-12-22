"""Analytic flux, interpolation, shaping and field checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from illiad.flux import FluxCalculator, FluxGradientor, FluxInterpolator, shape_profile
from illiad.flux.fourier import fit_fourier_contour


def grid(ntheta=32, nr=6):
    return SimpleNamespace(R0=0.72, r_min=0, r_max=0.19, nr=nr, ntheta=ntheta,
                           theta_min=2*np.pi/ntheta, theta_max=2*np.pi)


def test_fourier_harmonics_and_periodic_seam():
    def shape(t):
        return 0.1 + 0.021*np.cos(2*t) - 0.013*np.sin(3*t)

    t = np.sort(np.random.default_rng(4).uniform(-np.pi, np.pi, 65))
    # Duplicate the seam with opposite measurement errors, and pad an unpaired NaN.
    theta = np.r_[t, 0, 2*np.pi, np.nan]
    radius = np.r_[shape(t), shape(0) + 0.004, shape(0) - 0.004, 0.2]
    fit = fit_fourier_contour(theta, radius, modes=3, regularization=0)
    np.testing.assert_allclose(fit.coefficients, [0.1, 0, 0, 0.021, 0, 0, -0.013], atol=1e-15)
    probe = np.linspace(-2*np.pi, 4*np.pi, 313)
    np.testing.assert_allclose(fit(probe), shape(probe), atol=1e-15)
    assert fit(0) == pytest.approx(fit(2*np.pi), abs=1e-15)


def test_fourier_sampling_and_curvature_penalty():
    theta = np.arange(12)*2*np.pi/12
    radius = 0.1 + 0.01*np.sin(4*theta)
    lam = 0.001
    fit = fit_fourier_contour(theta, radius, modes=32, regularization=lam)
    assert fit.modes == 5  # Only 12 distinct angles.
    # Uniform angular cells give <sin^2> = 1/2 and analytical shrinkage.
    assert fit.coefficients[8] == pytest.approx(0.01/(1 + 2*lam*4**4))
    assert fit.coefficients[0] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="angular gap"):
        fit_fourier_contour(theta[:6], radius[:6])
    with pytest.raises(ValueError, match="positive radii"):
        fit_fourier_contour(theta, np.zeros_like(theta))
    # Positive observations; the interpolating first harmonic crosses zero at the seam.
    sparse = np.pi/4 + np.arange(4)*np.pi/2
    with pytest.raises(ValueError, match="positive radius"):
        fit_fourier_contour(sparse, 0.08 - 0.1*np.cos(sparse), modes=1, regularization=0)


def linear_toroidal_field(point, Cart):
    assert Cart is False
    r, theta, phi = point
    strength = 2 + r*np.cos(theta) + 3*r*np.sin(theta)
    return -strength*np.array([np.sin(phi), np.cos(phi), 0]), 0


@pytest.mark.parametrize("a,b", [(0.07, 0.07), (0.087, 0.058)])
def test_displaced_circle_and_ellipse_flux(a, b):
    angle, offset, tilt = 0.63, 0.029, 0.37
    # Parameterize the source by eccentric anomaly, then fit in geometric theta.
    u = np.arange(99)*2*np.pi/99
    xy = (a*np.cos(u) + 1j*b*np.sin(u)) * np.exp(1j*tilt)
    fit = fit_fourier_contour(np.angle(xy), np.abs(xy), modes=18, regularization=0)
    probe = np.linspace(0, 2*np.pi, 601)
    analytic = 1/np.hypot(np.cos(probe-tilt)/a, np.sin(probe-tilt)/b)
    np.testing.assert_allclose(fit(probe), analytic, atol=4e-9, rtol=0)
    if a == b:
        np.testing.assert_allclose(fit.coefficients, np.r_[a, np.zeros(36)], atol=1e-15)
    flux = FluxCalculator.integrate_flux(fit, [angle, offset], 1.73,
                                         SimpleNamespace(interpField=linear_toroidal_field), 1e-11, 1e-11)
    # The linear field variation about the displaced centroid integrates to zero.
    expected = np.pi*a*b * (2 + offset*(np.cos(angle) + 3*np.sin(angle)))
    assert flux == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("double", [False, True], ids=["single", "double-launch-plane"])
def test_elongated_loop_winding_does_not_alias_geometric_steps(double):
    # Offset ellipse from the post_ISLA winding regression, with an axis
    # inside the loop and geometric steps exceeding pi.
    expected = 0.360123
    returns = np.arange(-475 if double else 0, 725 if double else 1200)
    phase = 2*np.pi * expected * returns
    xy = 0.06 + 0.1*np.cos(phase) + 0.015j*np.sin(phase)
    angles = np.angle(xy)
    old_iota = abs(np.unwrap(angles)[-1] - angles[0]) / (2*np.pi * (len(returns) - 1))
    assert abs(old_iota - expected) > 0.05

    crossings = np.array([angles, np.abs(xy)])
    calc = FluxCalculator.__new__(FluxCalculator)
    calc.max_subsets = 5
    calc.crossing_info = None
    if double:
        # Pack uneven directions in storage order and omit the launch hit.
        join = np.searchsorted(returns, 0)
        seed = crossings[:, join].copy()
        crossings = np.concatenate((crossings[:, join+1:], crossings[:, :join][:, ::-1]), axis=1)
        calc.crossing_info = lambda *_: (len(returns) - join - 1, seed)
    groups, _, iota, rational = calc._surface_subsets(crossings, np.zeros(2), 0, 0)
    assert iota == pytest.approx(expected, abs=1e-4)
    assert len(groups) == 1 and len(groups[0]) == crossings.shape[1]
    assert np.isnan(rational)


def test_ranked_winding_recovers_aliased_island_chain():
    # The unevenly spaced lobes occasionally jump more than pi geometrically.
    centers = 0.083*np.exp(1j*np.array([0.3, 1.7, 4.7]))
    phase = 2*np.pi * np.arange(80) / 80
    lobes = centers[:, None] + 0.014*np.exp(1j*(phase + np.array([[0], [2], [4]])))
    xy = lobes[[2, 0, 1]].T.ravel()
    xy = np.r_[xy, xy[0]]
    theta = np.angle(xy) % (2*np.pi)
    old_iota = abs(np.unwrap(theta)[-1] - theta[0]) / (2*np.pi * (len(theta) - 1))
    assert abs(old_iota - 1/3) > 0.02

    calc = FluxCalculator.__new__(FluxCalculator)
    calc.max_subsets = 3
    calc.field = None
    groups, _, iota, rational = calc.find_subsets(np.column_stack((theta, np.abs(xy))))
    assert [len(group) for group in groups] == [81, 80, 80]
    assert iota == pytest.approx(1/3)
    assert rational == pytest.approx(1/3)


@pytest.mark.parametrize("double", [False, True], ids=["single", "double-launch-plane"])
def test_island_centers_flux_and_failed_lobe(double):
    axis = 0.014 - 0.009j
    centers = axis + 0.083*np.exp(1j*(0.22 + np.arange(3)*2*np.pi/3))
    t = np.arange(40)*2*np.pi/40
    loop = np.exp(1j*t)
    radii = np.array([0.012, 0.010, 0.015])

    def chain(scale, order):
        lobes = centers[:, None] + scale*radii[:, None]*loop
        return lobes[order].T.ravel()  # Successive toroidal transits cycle through lobes.

    outer = chain(1, [2, 0, 1])
    inner = chain(0.5, [0, 1, 2])
    bad = outer.copy()
    # Keep the island winding, but confine the first lobe to an unsampled arc.
    bad[::3] = centers[2] + radii[2]*np.exp(1j*t/4)
    lcfs = axis + 0.14*np.exp(1j*np.arange(len(outer))*2*np.pi/len(outer))
    data = np.stack([lcfs, outer, inner, bad, np.full_like(outer, axis)])
    plane = np.stack([np.angle(data), np.abs(data)], axis=1)
    crossing_info = None
    if double:
        # Two forward cycles, one reverse cycle. Both start just after leaving
        # the launch point at phase zero and visit it again after a full cycle.
        seeds = plane[:, :, 0]
        forward = np.tile(np.roll(plane, -1, axis=2), (1, 1, 2))
        plane = np.concatenate((forward, plane[:, :, ::-1]), axis=2)

        def crossing_info(surface, phi):
            return forward.shape[2], seeds[surface]

    calc = FluxCalculator(SimpleNamespace(interpField=linear_toroidal_field, R0=0.72),
                          {"LCFS_INDEX": 0, "PHI_DEG": [57], "NTHETA": 30, "MAX_SUBSETS": 3,
                           "INTEGRATE_EPSABS": 1e-10, "INTEGRATE_EPSREL": 1e-10,
                           "PLOT_ALL": False, "BIG_MESH": True}, crossing_info=crossing_info)
    groups, _, iota, rational = calc._surface_subsets(plane[1], calc.find_axis(*plane[-1], calc.field), 1, 57)
    assert rational == pytest.approx(1/3)
    assert abs(iota - rational) < 0.5 / (plane.shape[2] - 1)
    assert sum(map(len, groups)) == plane.shape[2]
    calc.process_all_phi_angles([plane])
    calc.normalize_fluxes()
    assert calc.island_indices == [2]
    np.testing.assert_array_equal(calc.valid_surfs[:, 0], [True, True, True, False, False])
    center_theta, center_r = calc.centers_array[1, 0].T
    np.testing.assert_allclose(center_r*np.exp(1j*center_theta), centers[[2, 0, 1]], atol=1e-15)
    theta, r = calc.flat_point_meshes[1, 0].reshape(3, 30, 2).T
    np.testing.assert_allclose(np.abs(r*np.exp(1j*theta) - centers[[2, 0, 1]]),
                               np.broadcast_to(radii[[2, 0, 1]], r.shape), atol=1e-15)
    lobe_flux = np.sum(np.pi*radii**2 * (2 + centers.real + 3*centers.imag))
    edge_flux = np.pi*0.14**2 * (2 + axis.real + 3*axis.imag)
    expected = np.array([edge_flux, lobe_flux, lobe_flux/4, np.nan, 0])
    np.testing.assert_allclose(calc.tot_flux_array[:, 0], expected, atol=1e-13)
    np.testing.assert_allclose(calc.psi_norm[:, 0], expected/edge_flux, atol=1e-13)
    assert np.isnan(calc.flat_point_meshes[3, 0]).all()
    # The target-plane exterior filter must also recognize a selected island chain.
    calc.lcfs_index = 1
    with pytest.raises(ValueError, match="single-lobe LCFS"):
        calc.filter_profile_exterior(np.ones(1), np.zeros(1), np.zeros(1), plane, 57)


@pytest.mark.parametrize("center,harmonic", [(0j, 0.0), (0.021-0.013j, 0.018)])
def test_lcfs_exterior_profile(center, harmonic):
    mesh = grid(ntheta=16, nr=20)
    phi = [120, 240, 360]
    calc = FluxCalculator(mesh, {"LCFS_INDEX": 0, "PHI_DEG": phi, "NTHETA": 64, "MAX_SUBSETS": 4,
                                 "FOURIER_REGULARIZATION": 0, "INTEGRATE_EPSABS": 1e-6,
                                 "INTEGRATE_EPSREL": 1e-6, "PLOT_ALL": False, "BIG_MESH": False})

    def boundary(t):
        return 0.10 + harmonic*np.sin(2*t)

    angle = np.arange(64)*2*np.pi/64
    xy = np.stack([center + boundary(angle)*np.exp(1j*angle), np.full_like(angle, center, dtype=complex)])
    plane = np.stack([np.angle(xy), np.abs(xy)], axis=1)
    theta, r = np.meshgrid(np.arange(1, 17)*2*np.pi/16, np.linspace(0, 0.19, 20), indexing="ij")
    local = r*np.exp(1j*theta) - center
    edge = boundary(np.angle(local))
    inside = np.abs(local) < edge - 1e-14
    # Preserve an interior overshoot. Exercise exterior negative, in-range and >1 extrapolations.
    original = 1.1*(np.abs(local)/edge)**2
    original[~inside] = np.resize([-0.2, 0.8, 1.2], np.count_nonzero(~inside))
    raw = original.copy()
    calc.filter_profile_exterior(raw, theta, r, plane, phi[0])
    np.testing.assert_array_equal(raw[inside], original[inside])
    np.testing.assert_array_equal(raw[~inside], 1.0)
    shaped = shape_profile(raw, 0.5)
    np.testing.assert_array_equal(shaped[~inside], 0.0)
    grad = FluxGradientor(mesh, {"PHI_DEG": phi})
    electric = grad.electric_field(np.broadcast_to(shaped, (len(phi), *shaped.shape)))
    np.testing.assert_array_equal(electric[:, -2:], 0.0)
    if center == 0:
        # At the circular edge r=0.10 m the centered stencil still sees the interior.
        assert grad.flux_grad_radial[0, -1, 10] == pytest.approx(shaped[-1, 9]/0.02)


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
    fit = FluxInterpolator(mesh, {"LCFS_INDEX": 0, "PHI_DEG": targets,
        "MODE": mode, "RBF_PHI_HALF_WINDOW": 1,
        "RBF_KERNEL": "cubic", "RBF_SMOOTHING": 0.0, "RBF_EPSILON": 1.0}, source_phi=source, plane_reader=None)
    theta = np.arange(1, 9)*np.pi/4
    points = np.column_stack((np.tile(theta, 2), np.repeat([0.095, 0.19], 8)))
    def samples(i, max_points=None):
        phi = np.radians(source[i])
        return points, 0.4 + points[:, 1]*np.cos(points[:, 0]) + 0.03*np.cos(phi), phi
    monkeypatch.setattr(fit, "load_plane_samples", samples)
    fit.perform_interpolation()
    actual = fit.interpolated_surface_parm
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
    grad = FluxGradientor(mesh, {"LCFS_INDEX": 1, "PHI_DEG": np.degrees(phi)})
    xyz = grad.electric_field(volts)
    er = -6*r - 2*np.cos(t)
    et = 2*np.sin(t)
    ep = -0.2*np.cos(p)/(mesh.R0 + r*np.cos(t))
    np.testing.assert_allclose(grad.flux_grad_radial, er, atol=1e-13)
    np.testing.assert_allclose(grad.flux_grad_poloidal, et, atol=0.013)
    np.testing.assert_allclose(grad.flux_grad_toroidal, ep, atol=0.0011)
    horizontal = er*np.cos(t) - et*np.sin(t)
    expected = np.array([horizontal*np.cos(p) - ep*np.sin(p),
                         -horizontal*np.sin(p) - ep*np.cos(p), er*np.sin(t) + et*np.cos(t)])
    np.testing.assert_allclose(xyz, expected.transpose(0, 3, 2, 1), atol=0.014)
    # The periodic centered derivative of sin(phi) includes the seam at 2*pi.
    q = 0.2*np.cos(phi)*np.sinc(2/len(phi))/mesh.R0
    axis = np.array([-2*np.cos(phi) + q*np.sin(phi),
                     2*np.sin(phi) + q*np.cos(phi), np.zeros_like(phi)])
    np.testing.assert_allclose(xyz[:, 0, 0], axis, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(np.ptp(xyz[:, 0], axis=1), 0)


@pytest.mark.parametrize("ntheta", [3, 7])
def test_displaced_quadratic_axis_field(ntheta):
    mesh = grid(ntheta)
    phi = np.arange(1, 9)*np.pi/4
    theta = np.arange(1, ntheta+1)[:, None]*2*np.pi/ntheta
    r = np.linspace(0, mesh.r_max, mesh.nr)
    volts = 25*(r*np.cos(theta) - 0.06)**2 + 50*(r*np.sin(theta) + 0.04)**2
    grad = FluxGradientor(mesh, {"PHI_DEG": np.degrees(phi)})
    xyz = grad.electric_field(np.broadcast_to(volts, (len(phi), *volts.shape)))
    # E_R = 3 V/m and E_Z = -4 V/m at the geometric origin.
    axis = np.array([3*np.cos(phi), -3*np.sin(phi), np.full_like(phi, -4)])
    np.testing.assert_allclose(xyz[:, 0, 0], axis, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(np.ptp(xyz[:, 0], axis=1), 0)


def test_alpha_scan_from_saved_grid(tmp_path):
    mesh = grid(8, 8)
    radii = np.linspace(0, mesh.r_max, mesh.nr)
    target = np.arange(1, 5)*90
    raw = np.broadcast_to(radii / mesh.r_max, (len(target), mesh.ntheta, mesh.nr))
    np.save(tmp_path / "raw.npy", raw)
    raw = np.load(tmp_path / "raw.npy", mmap_mode="r")
    gradient = FluxGradientor(mesh, {"LCFS_INDEX": 0, "PHI_DEG": target})
    for alpha in (1, 2):
        # At theta=phi=2pi, Ex is the outward radial component.
        ex = gradient.electric_field(shape_profile(raw, alpha))[0, :, -1, -1]
        expected = alpha/mesh.r_max * (radii/mesh.r_max)**(alpha - 1)
        # The alpha=1 cusp has no unique derivative, but no first harmonic either.
        expected[0] = 0
        np.testing.assert_allclose(ex, expected, atol=1e-13)
