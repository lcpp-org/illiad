"""Predebon return-map coordinates with Fourier phase-coherence refinement.

Ported from post_ISLA (equations 4 and 6, PPCF 60, 045003).
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from .regions import winding_phase

TAU = 2*np.pi


def basis(angle, modes):
    angle = np.asarray(angle)
    phase = angle[..., None]*np.arange(1, modes+1)
    return np.concatenate((np.ones(angle.shape+(1,)), np.cos(phase), np.sin(phase)), axis=-1)


def fit_xy(angle, xy, modes, regularization):
    design = basis(angle, modes)
    penalty = np.sqrt(len(angle)*regularization)*np.r_[0., np.arange(1, modes+1)**2,
                                                     np.arange(1, modes+1)**2]
    return np.linalg.lstsq(np.vstack((design, np.diag(penalty))),
                          np.vstack((xy, np.zeros((2*modes+1, 2)))), rcond=None)[0]


def return_frequency(xy):
    """Eq. (4): average inverse intervals between near-reference minima.

    Work in return-index units (one index is q toroidal turns for a q-lobe
    chain). The reference is a sampled outboard extremum. Distance minima
    far from that reference, including concave-island inboard minima, are
    excluded rather than blindly taking every other minimum.
    """
    reference = xy[np.argmax(xy[:, 0])]
    distance2 = np.sum((xy-reference)**2, axis=1)
    interpolant = CubicSpline(np.arange(len(xy)), distance2)
    roots = interpolant.derivative().roots(extrapolate=False)
    minima = roots[(interpolant(roots, 2) > 0) & (interpolant(roots) < .15*distance2.max())]
    # Cubic interpolation of a flat distance minimum can introduce a pair of
    # extrema within one sample interval. They are not two resolved returns.
    clusters = np.split(minima, np.flatnonzero(np.diff(minima) >= 1.)+1)
    minima = np.array([group[np.argmin(interpolant(group))] for group in clusters if len(group)])
    if len(minima) < 5:
        raise ValueError('Fewer than five resolved near-reference returns')
    intervals = np.diff(minima)
    return float(np.mean(1/intervals)), minima


def reconstruct(xy, *, modes=8, regularization=1e-8, tolerance=.03,
                phase_offset=0., frequency=None, axis_xy=None, indices=None):
    """Fit a periodic XY curve against an affine return-index phase.

    Indices are successive local returns, with an optional missing launch hit.
    Frequencies above the return-map Nyquist limit are unresolved.
    The last 30% of crossings validate a fit learned on the first 70%.
    tolerance is an RMS position error divided by the cross-section diameter.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('Expected finite ordered XY crossings')
    count = len(xy)
    if count < max(80, 6*(2*modes+1)):
        raise ValueError('Too few ordered crossings for frequency estimation and validation')
    indices = np.arange(count, dtype=float) if indices is None else np.asarray(indices, dtype=float)
    if indices.shape != (count,) or not np.isfinite(indices).all() or np.any(np.diff(indices) < 1):
        raise ValueError('Expected increasing return indices')
    indices = indices - indices[0]
    diameter = float(np.linalg.norm(np.ptp(xy, axis=0)))
    if diameter < 1e-6:
        raise ValueError('Axis or degenerate contour has no resolved poloidal angle')
    coarse, minima, return_note = None, np.empty(0), 'Shared frequency; return estimate not needed'
    if frequency is None:
        # The missing launch hit breaks the uniformly spaced initializer.
        # Use the longest consecutive segment there and both sides for the fit.
        segments = np.split(np.arange(count), np.flatnonzero(np.diff(indices) > 1) + 1)
        contiguous = max(segments, key=len)
        if len(contiguous) < 4:
            raise ValueError('Too few consecutive returns for winding initialization')
        try:
            coarse, minima = return_frequency(xy[contiguous])
            minima = minima + indices[contiguous[0]]
            return_note = 'Return estimate is diagnostic only'
        except ValueError as exc:
            return_note = f'Return estimate unavailable: {exc}'
        # Eq. (3) supplies only the initial frequency basin.
        center = (xy.min(axis=0)+xy.max(axis=0))/2 if axis_xy is None else np.asarray(axis_xy)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError('Unresolved axis reference')
        centered = xy[contiguous]-center
        geometric = winding_phase(np.arctan2(centered[:, 1], centered[:, 0]))
        initial = abs(np.polyfit(indices[contiguous], geometric, 1)[0])/TAU
        if not 0 < initial < .48 or initial*count < 4:
            raise ValueError('Unresolved, aliased, or insufficient local poloidal turns')
        if coarse is not None and abs(coarse-initial) > max(.15*initial, 2/count):
            return_note = 'Return minima and winding estimates disagree; diagnostic gate bypassed'
    elif not 0 < frequency < .5:
        raise ValueError('Shared frequency must be below the return-map Nyquist limit')
    split = int(.7*count)

    def refine(n):
        t, data = indices[:n], xy[:n]
        def objective(f):
            angle = TAU*f*t
            coeff = fit_xy(angle, data, modes, regularization)
            return float(np.mean((basis(angle, modes)@coeff-data)**2))
        candidates = np.linspace(max(1e-8, initial-1/count), min(.499, initial+1/count), 17)
        values = [objective(f) for f in candidates]
        best = int(np.argmin(values))
        if best in (0, len(candidates)-1):
            raise ValueError('Frequency refinement reached search boundary')
        fit = minimize_scalar(objective, bounds=(candidates[best-1], candidates[best+1]),
                              method='bounded', options={'xatol': 1e-12})
        return float(fit.x)

    train_frequency = refine(split) if frequency is None else frequency
    train_angles = (TAU*train_frequency*indices[:split]) % TAU
    singular = np.linalg.svd(basis(train_angles, modes), compute_uv=False)
    if singular[-1] <= 1e-10*singular[0]:
        raise ValueError('Training phases do not resolve the requested Fourier modes')
    train_coeff = fit_xy(train_angles, xy[:split], modes, regularization)
    prediction = basis(TAU*train_frequency*indices[split:], modes)@train_coeff
    validation_rms = float(np.sqrt(np.mean(np.sum((prediction-xy[split:])**2, axis=1))))
    if validation_rms/diameter > tolerance:
        raise ValueError(f'Held-out curve error {100*validation_rms/diameter:.2f}% exceeds {100*tolerance:g}%')
    frequency = refine(count) if frequency is None else frequency
    phase_drift = TAU*abs(frequency-train_frequency)*(indices[-1]+1)
    if phase_drift > .15:
        raise ValueError(f'Frequency unstable: accumulated phase drift {phase_drift:.3f} rad')
    angles = (TAU*frequency*indices+phase_offset) % TAU
    gaps = np.diff(np.r_[np.sort(angles), np.min(angles)+TAU])
    if np.max(gaps) > np.pi/2:
        raise ValueError('Straight-angle coverage has a gap larger than 90 degrees')
    coeff = fit_xy(angles, xy, modes, regularization)
    residual = basis(angles, modes)@coeff-xy
    diagnostics = dict(frequency_per_return=frequency, coarse_eq4_frequency=coarse,
                       return_frequency_note=return_note,
                       return_minima=minima.tolist(), sample_count=count,
                       validation_rms_m=validation_rms, diameter_m=diameter,
                       phase_drift_rad=phase_drift, max_gap_deg=float(np.rad2deg(gaps.max())),
                       fit_rms_m=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))))
    return coeff, diagnostics
