"""Periodic, star-shaped contours in local poloidal coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FourierContour:
    """Radius in metres, with coefficients ordered a0, a1, b1, ..., aM, bM."""

    coefficients: np.ndarray

    @property
    def modes(self):
        return (len(self.coefficients) - 1) // 2

    def __call__(self, theta):
        """Evaluate the radius at one or more local geometric angles in radians."""
        phase = np.asarray(theta)[..., None] * np.arange(1, self.modes + 1)
        return (self.coefficients[0] + np.cos(phase) @ self.coefficients[1::2]
                + np.sin(phase) @ self.coefficients[2::2])

    def derivative(self, theta):
        """Evaluate dr/dtheta in metres per radian."""
        m = np.arange(1, self.modes + 1)
        phase = np.asarray(theta)[..., None] * m
        return (np.cos(phase) @ (m * self.coefficients[2::2])
                - np.sin(phase) @ (m * self.coefficients[1::2]))


def fit_fourier_contour(theta, radius, *, modes=8, regularization=1e-6, max_gap=np.pi/2,
                        reject_conflicting_rays=False):
    """Fit r(theta) with angular-cell weights and an m^4 curvature penalty.

    The mode ceiling is reduced for sparse or ill-conditioned angular samples.
    Launch surfaces can reject conflicting radii on an identical ray before averaging.
    max_gap (radians) bounds the largest unsampled arc, including at the seam.
    """
    if isinstance(modes, bool) or not isinstance(modes, (int, np.integer)) or modes < 1:
        raise ValueError("Fourier modes must be a positive integer")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("Fourier regularization must be finite and nonnegative")
    if not 0 < max_gap <= 2*np.pi:
        raise ValueError("Fourier angular gap limit must be in (0, 2*pi]")

    theta, radius = np.asarray(theta, dtype=float), np.asarray(radius, dtype=float)
    if theta.ndim != 1 or radius.shape != theta.shape:
        raise ValueError("theta and radius must be matching one-dimensional arrays")
    finite = np.isfinite(theta) & np.isfinite(radius)
    theta, inverse, counts = np.unique(theta[finite] % (2*np.pi), return_inverse=True, return_counts=True)
    radius = radius[finite]
    if len(theta) < 3 or np.any(radius <= 0):
        raise ValueError("A closed contour requires at least three distinct angles and positive radii")
    mean_radius = np.bincount(inverse, weights=radius) / counts
    if reject_conflicting_rays and np.any(counts > 1):
        if not np.allclose(radius, mean_radius[inverse], rtol=1e-7, atol=1e-12):
            raise ValueError("Multiple radii on the same local ray cannot define a single launch contour")
    radius = mean_radius
    gaps = np.diff(np.r_[theta, theta[0] + 2*np.pi])
    if gaps.max() > max_gap + 8*np.finfo(float).eps:
        raise ValueError(f"Unsampled angular gap of {np.degrees(gaps.max()):g} degrees exceeds limit")

    # Each sample represents half of each adjacent arc. Weights sum to one
    # so duplicating a trace leaves the strength of regularization unchanged.
    sqrt_weight = np.sqrt((gaps + np.roll(gaps, 1)) / (4*np.pi))
    modes = min(modes, (len(theta) - 1) // 2)
    while True:
        harmonics = np.arange(1, modes + 1)
        phase = theta[:, None] * harmonics
        design = np.ones((len(theta), 2*modes + 1))
        design[:, 1::2], design[:, 2::2] = np.cos(phase), np.sin(phase)
        weighted = sqrt_weight[:, None] * design
        singular = np.linalg.svd(weighted, compute_uv=False)
        if singular[-1] > 1e-12 * singular[0]:
            break
        if modes == 1:
            raise ValueError("Angular sampling is rank deficient")
        modes //= 2

    penalty = np.sqrt(regularization) * np.r_[0, np.repeat(harmonics**2, 2)]
    coefficients = np.linalg.lstsq(np.vstack((weighted, np.diag(penalty))),
                                   np.r_[sqrt_weight * radius, np.zeros_like(penalty)], rcond=None)[0]
    contour = FourierContour(coefficients)
    amplitudes = np.hypot(coefficients[1::2], coefficients[2::2])
    if coefficients[0] <= amplitudes.sum():
        # Bound the departure from linear interpolation between samples by
        # max|r''| * step^2 / 8, including the interval across the seam.
        count = 64*modes
        step = 2*np.pi/count
        if contour(step*np.arange(count)).min() <= (amplitudes @ harmonics**2) * step**2 / 8:
            raise ValueError("Fourier contour does not resolve a strictly positive radius")
    return contour
