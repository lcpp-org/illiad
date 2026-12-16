"""Small read-only study of saved v2 island charts. Run from the checkout with
python -m misc_scripts.island_surface_study --help. Distances in mm, angles in
radians unless labelled. Only --integration loads and traces the field.
No production stage writes.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as Polygon
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from illiad.flux.calculator import FluxCalculator
from illiad.flux.fourier import fit_fourier_contour
from illiad.flux.straight_angle import TAU, basis, fit_xy, reconstruct
from illiad.flux.straight_angle_output import _xy, crossing_turns
from illiad.manifest import read_manifest
from illiad.poincare import launch_grid_positions, launch_seeds
from illiad.stages import StagePaths
from illiad.utilities.coordtrans import axisShift
from illiad.workflows.flux import _plane_inputs


def grid(n):
    return np.arange(n)*(TAU/n)


def wrap(x):
    return (x+np.pi) % TAU-np.pi


def gaps(x):
    return np.diff(np.sort(x % TAU), append=np.min(x % TAU)+TAU)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def stats(prefix, distances):
    d = 1000*distances
    return {f"{prefix}_{key}_mm": value for key, value in
            zip(("rms", "p95", "max"), (rms(d), np.percentile(d, 95), np.max(d)))}


def radial(fit, theta):
    return fit(theta)[:, None]*np.column_stack((np.cos(theta), np.sin(theta)))


def project(points, loop):
    """Nearest segment of a closed polyline, returning distance and fractional index.

    A segment closer than the nearest vertex must have its midpoint within
    hypot(vertex distance, half longest edge) for an interior perpendicular.
    Include the two incident segments for vertex minima.
    """
    edges = np.roll(loop, -1, axis=0)-loop
    d, vertex = cKDTree(loop).query(points)
    tree = cKDTree(loop+.5*edges)
    radius = np.hypot(d, .5*norm(edges).max())
    candidates = tree.query_ball_point(points, radius)
    rows = np.arange(len(points))
    i = np.r_[rows, rows, np.repeat(rows, [len(x) for x in candidates])]
    j = np.r_[vertex, (vertex-1) % len(loop), np.concatenate(candidates).astype(int)]
    diff, edge = points[i]-loop[j], edges[j]
    t = np.clip(np.sum(diff*edge, axis=1)/np.maximum(np.sum(edge*edge, axis=1), 1e-30), 0, 1)
    distance = norm(diff-t[:, None]*edge)
    best = np.full(len(points), np.inf)
    np.minimum.at(best, i, distance)
    pick = best[i] == distance
    phase = np.empty_like(best)
    phase[i[pick]] = (j[pick]+t[pick])/len(loop)
    return best, TAU*phase


def arc(loop, n):
    closed = np.vstack((loop, loop[0]))
    s = np.r_[0., np.cumsum(norm(np.diff(closed, axis=0)))]
    return np.column_stack([np.interp(grid(n)/TAU*s[-1], s, x) for x in closed.T])


def discrepancy(a, b):
    # Uniform arclength weights in both directions, original fine polygon targets.
    return stats("contour", np.concatenate([project(arc(x, len(x)), y)[0]
                                           for x, y in ((a, b), (b, a))]))


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def intersections(loop):
    """Count transverse intersections of nonadjacent segments on the sampled loop."""
    e = np.roll(loop, -1, axis=0)-loop
    i, j = cKDTree(loop+e/2).query_pairs(norm(e).max(), output_type="ndarray").T
    keep = (j-i > 1) & (j-i < len(loop)-1)
    i, j = i[keep], j[keep]
    d = loop[j]-loop[i]
    return int(np.sum((cross(e[i], d)*cross(e[i], d+e[j]) < 0) &
                      (cross(e[j], -d)*cross(e[j], e[i]-d) < 0)))


@dataclass
class Chart:
    surface: int
    phi: float
    lobe: int
    q: int
    offset: int
    turns: np.ndarray
    origin: float
    freq: float
    center: np.ndarray
    xy: np.ndarray
    theta: np.ndarray
    radius: np.ndarray
    valid: bool
    iota: float
    saved: dict

    def phase(self, freq=None):
        return (TAU*(self.freq if freq is None else freq)*self.turns/self.q-self.origin) % TAU

    @property
    def key(self):
        return self.surface, self.phi, self.lobe


class Dataset:
    def __init__(self, args):
        self.paths = StagePaths(args.dataset, args.profile, output_root=args.root)
        parent, = self.paths.ancestors
        config = read_manifest(self.paths)["configuration"]
        self.settings = config["FLUX"]
        self.source, self.indices, self.read, _, info = _plane_inputs(config, parent)
        self.calc = FluxCalculator(None, self.settings, crossing_info=info)
        mag = read_manifest(parent)["configuration"]
        self.launch = launch_grid_positions(launch_seeds(mag["SAMPLING"]),
                                            mag["GEOMETRY"]["RMAJOR_M"], len(self.source))
        self.data = self.paths.data
        self.centers = np.load(self.data/"centers.npy")
        self.valid = np.load(self.data/"valid_surfaces.npy")
        if not self.settings["BIG_MESH"] or not self.settings["STRAIGHT_ANGLE"]:
            raise ValueError("Choose a completed profile with BIG_MESH and STRAIGHT_ANGLE")
        self.mesh = np.load(self.data/"surface_points.npy", mmap_mode="r")
        self.folder = self.data/"straight_angle"
        diagnostics = json.loads((self.folder/"diagnostics.json").read_text())
        self.records = {}
        self.reference = {}
        self.origins = {}
        for plane in diagnostics["planes"]:
            phi = plane["phi_deg"]
            for row in plane["surfaces"]:
                if row["subsets"] > 1:
                    s = row["surface"]
                    self.records[s, phi, row["lobe"]] = row
                    if row["status"] == "accepted":
                        self.reference.setdefault(s, row)
                        self.origins[s, row["return_offset"]] = row["phase_origin_rad"]
        self.planes = list(self.source[self.indices])

        for s in args.surfaces:
            if s not in self.reference:
                raise ValueError(f"Surface {s} needs a saved accepted island frequency")
        if not set(args.planes) <= set(self.planes):
            raise ValueError(f"Choose saved profile planes from {self.planes}")

    def boundary(self, phi):
        # Same magnetic-axis frame and LCFS containment test as the calculator.
        plane = self.read(self.indices[self.planes.index(phi)])
        axis = self.calc.find_axis(*plane[-1], None)
        s = self.settings["LCFS_INDEX"]
        groups, centers, *_ = self.calc._surface_subsets(plane[s], axis, s, phi)
        if len(groups) != 1:
            raise ValueError("Study requires a single-loop LCFS")
        return _xy(axis[None])[0], groups[0]

    def charts(self, phi, surfaces):
        i = self.planes.index(phi)
        plane = self.read(self.indices[i])
        calc = self.calc
        axis = calc.find_axis(*plane[-1], None)
        for s in surfaces:
            ref = self.reference[s]
            q = ref["subsets"]
            direction = np.sign(ref["iota_sl"])
            polar, forward, seed = calc.ordered_crossings(plane[s], s, phi)
            omitted = len(polar)-forward if seed is not None and 0 < forward < len(polar) else None
            slots = calc.crossing_slots(len(polar), omitted)
            delta = direction*(round(phi*len(self.source)/360)-self.launch[s])/len(self.source)
            turns = crossing_turns(len(polar), forward, delta)
            groups, _, iota, _ = calc._surface_subsets(plane[s], axis, s, phi)
            if len(groups) != q or np.any(~np.isfinite(plane[s, :, :len(polar)])):
                raise ValueError(f"Inconsistent island chart or missing hits on {s} at {phi}")
            for lobe, group in enumerate(groups):
                hits = slots % q == lobe
                integers = turns[hits]
                offset = int(integers[0] % q)
                saved = self.records[s, phi, lobe]
                center = _xy(self.centers[s, i, lobe:lobe+1])[0]
                xy = _xy(polar[hits])-center
                local = axisShift(*self.centers[s, i, lobe], *axis)
                theta, radius = axisShift(*group.T, *local)
                np.testing.assert_allclose(_xy(np.c_[theta, radius]), xy, atol=1e-13)
                if np.any(integers % q != offset) or saved.get("return_offset", offset) != offset:
                    raise ValueError("Inconsistent return offsets")
                if "axis_xy_m" in saved:
                    np.testing.assert_allclose(saved["axis_xy_m"], center, atol=1e-13)
                yield Chart(s, phi, lobe, q, offset, integers+delta, self.origins[s, offset],
                            ref["frequency_per_return"], center, xy, theta, radius,
                            bool(self.valid[s, i]), iota, saved)


def raw_metrics(c):
    order = np.argsort(c.phase())
    step = wrap(np.diff(c.theta[order], append=c.theta[order[0]]))
    sign = int(np.rint(step.sum()/TAU))
    g = np.degrees(gaps(c.theta))
    near = np.argsort(c.theta % TAU)
    spread = abs(np.diff(c.radius[near], append=c.radius[near[0]]))
    return dict(n=len(c.xy), distinct=len(np.unique(c.theta % TAU)), offset=c.offset,
                q=c.q, global_iota=c.iota, frequency=c.freq, origin=c.origin,
                center_m=c.center.tolist(), saved_valid=c.valid, saved_status=c.saved["status"],
                bins_30deg=np.histogram(c.theta % TAU, bins=12, range=(0, TAU))[0].tolist(),
                gap_deg=g.max(), median_gap_deg=np.median(g), phase_gap_deg=np.degrees(max(gaps(c.phase()))),
                winding=sign, reversed_steps=int(sum(sign*step < -1e-5)),
                backward_deg=np.degrees(max(0, -min(sign*step))),
                close_ray_spread_mm=1000*max(spread[g < .1], default=0.))


def attempted(theta, ceiling, limit):
    """Mirror only the pre-solve SVD to expose the production attempts."""
    x = np.unique(theta % TAU)
    g = gaps(x)
    if len(x) < 3 or max(g) > limit+8*np.finfo(float).eps:
        return []
    weights = np.sqrt((g+np.roll(g, 1))/(2*TAU))
    m = min(ceiling, (len(x)-1)//2)
    trials = []
    while m:
        cond = np.linalg.cond(weights[:, None]*basis(x, m))
        trials.append([m, float(cond) if np.isfinite(cond) else None])
        if cond < 1e12:
            break
        m //= 2
    return trials


def geometry(c, m, reg, limit, u):
    row = dict(max_modes=m, reg=reg, attempts=attempted(c.theta, m, limit), retained=None)
    start = perf_counter()
    try:
        fit = fit_fourier_contour(c.theta, c.radius, modes=m, regularization=reg, max_gap=limit)
    except ValueError as exc:
        row.update(reason=str(exc), fit_ms=1000*(perf_counter()-start))
        return row, None
    row.update(retained=fit.modes, fit_ms=1000*(perf_counter()-start))
    curve = radial(fit, u)
    r = fit(u)
    row.update(stats("radial", abs(fit(c.theta)-c.radius)))
    row.update(stats("raw", project(c.xy, curve)[0]))
    row.update(radius_max_mm=max(r)*1000, peak_ratio=max(r)/max(c.radius),
               extrema=int(sum(np.diff(np.sign(np.diff(r, append=r[0])), prepend=np.sign(r[0]-r[-1])) != 0)))
    train = np.arange(len(c.xy)) % 5 != 0
    try:
        held = fit_fourier_contour(c.theta[train], c.radius[train], modes=m, regularization=reg,
                                   max_gap=limit)
        row.update(cv_modes=held.modes, **stats("cv", project(c.xy[~train], radial(held, u))[0]))
    except ValueError as exc:
        row["cv_rejection"] = str(exc)
    return row, fit


def inverse_trial(c, modes, reg, u, winding):
    """Alternative Fourier fit of straight phase against oriented geometric angle."""
    angle = (winding*c.theta) % TAU
    x = basis(angle, modes)
    if max(gaps(angle)) > np.pi/2 or np.linalg.cond(x) >= 1e10:
        return dict(reason="gap or conditioning")
    order = np.argsort(angle)
    target = np.empty(len(angle))
    target[order] = np.unwrap(wrap(c.phase()[order]-angle[order]))
    m = np.arange(1, modes+1)
    penalty = np.sqrt(len(x)*reg)*np.r_[0, m**2, m**2]
    coeff = np.linalg.lstsq(np.vstack((x, np.diag(penalty))),
                            np.r_[target, np.zeros(x.shape[1])], rcond=None)[0]
    a, b = np.split(coeff[1:], 2)
    slope = 1+np.cos(u[:, None]*m)@(m*b)-np.sin(u[:, None]*m)@(m*a)
    lower = slope.min()-(np.hypot(a, b)@m**3)*(TAU/len(u))**2/8
    return dict(slope_lower_bound=lower, phase_rms_deg=np.degrees(rms(wrap(x@coeff-target))))


def phase_metrics(row, inferred, phase, prefix=""):
    error = wrap(inferred-phase)
    increment = wrap(np.diff(inferred)-np.diff(phase))
    row[prefix+"phase_rms_deg"] = np.degrees(rms(error))
    row[prefix+"phase_max_deg"] = np.degrees(max(abs(error)))
    row[prefix+"return_rms_deg"] = np.degrees(rms(increment))


def straight(c, modes, reg, tol, frequency, u, reference):
    """Use production refinement, expressed in the saved origin gauge for all orders."""
    split = int(.7*len(c.xy))
    cond = np.linalg.cond(basis(c.phase()[:split], modes))
    row = dict(modes=modes, reg=reg, preflight_condition=cond if np.isfinite(cond) else None, retained=None)
    if len(c.xy) < max(80, 6*(2*modes+1)) or cond >= 1e10 or max(gaps(c.phase())) > np.pi/2:
        reason = ("Insufficient ordered crossings" if len(c.xy) < max(80, 6*(2*modes+1))
                  else "Training rank" if cond >= 1e10 else "Phase gap over 90 degrees")
        return dict(row, reason=reason), None, None
    start = perf_counter()
    try:
        coeff, diag = reconstruct(c.xy+c.center, modes=modes, regularization=reg, tolerance=tol,
                                  frequency=frequency, axis_xy=c.center,
                                  indices=np.rint((c.turns-c.turns[0])/c.q))
    except ValueError as exc:
        return dict(row, reason=str(exc), fit_ms=1000*(perf_counter()-start)), None, None
    freq = diag["frequency_per_return"]
    phase = c.phase(freq)
    # reconstruct uses phase zero at the first observation.
    def evaluate(angle):
        return basis(angle-phase[0], modes)@coeff-c.center
    row.update(fit_ms=1000*(perf_counter()-start), frequency=freq, retained=modes,
               validation_mm=1000*diag["validation_rms_m"], drift_rad=diag["phase_drift_rad"])
    loop = evaluate(u)
    distance, inverse = project(c.xy, loop)
    row.update(stats("raw", distance))
    row.update(stats("fit", norm(evaluate(phase)-c.xy)))
    if reference is not None:
        row.update(discrepancy(loop, reference))
    polar = np.arctan2(loop[:, 1], loop[:, 0])
    step = wrap(np.roll(polar, -1)-polar)
    row.update(min_oriented_slope=min(np.sign(step.sum())*step)*len(u)/TAU,
               winding=round(step.sum()/TAU), intersections=intersections(loop))
    phase_metrics(row, inverse, phase)
    return row, loop, evaluate


def angular(c, modes, reg, u, fit):
    """Fit oriented geometric angle = phase + periodic correction, modulo 2pi."""
    start = perf_counter()
    phase = c.phase()
    order = np.argsort(phase)
    theta = c.theta[order]
    winding = round(sum(wrap(np.diff(theta, append=theta[0])))/TAU)
    row = dict(modes=modes, reg=reg, winding=winding, accepted=False)
    x = basis(phase, modes)
    if (abs(winding) != 1 or len(x) < 6*x.shape[1] or max(gaps(phase)) > np.pi/2
            or np.linalg.cond(x) >= 1e10):
        return dict(row, reason="Winding, sample count, gap or conditioning"), None
    m = np.arange(1, modes+1)
    penalty = np.sqrt(len(x)*reg)*np.r_[0, m**2, m**2]
    target = np.empty(len(x))
    target[order] = np.unwrap(wrap(winding*theta-phase[order]))

    def solve(mask):
        return np.linalg.lstsq(np.vstack((x[mask], np.diag(penalty))),
                               np.r_[target[mask], np.zeros(x.shape[1])], rcond=None)[0]

    coeff = solve(slice(None))
    correction = basis(u, modes)@coeff
    a, b = np.split(coeff[1:], 2)
    slope = 1+np.cos(u[:, None]*m)@(m*b)-np.sin(u[:, None]*m)@(m*a)
    # Linear interpolation error bound for the slope, including the seam.
    lower = slope.min()-(np.hypot(a, b)@m**3)*(TAU/len(u))**2/8
    row.update(fit_ms=1000*(perf_counter()-start), min_slope=slope.min(), max_slope=slope.max(),
               slope_lower_bound=lower, coefficients=coeff.tolist(),
               angular_rms_deg=np.degrees(rms(wrap(x@coeff-target))))
    split = int(.7*len(x))
    train = solve(slice(split))
    row["cv_angle_deg"] = np.degrees(rms(wrap(x[split:]@train-target[split:])))
    reasons = []
    if lower <= 0:
        reasons.append("fold" if slope.min() <= 0 else "unresolved slope")
    else:
        mapped = u+correction
        observed = (winding*c.theta-mapped[0]) % TAU+mapped[0]
        inverse = np.interp(observed, np.r_[mapped, mapped[0]+TAU], np.r_[u, TAU])
        phase_metrics(row, inverse, phase)
    if fit is None or not c.valid:
        reasons.append("missing or rejected geometry")
    if not reasons:
        loop = radial(fit, winding*(u+correction))
        row.update(discrepancy(loop, radial(fit, u)), **stats("raw", project(c.xy, loop)[0]))
        row.update(stats("fit", norm(radial(fit, winding*(phase+x@coeff))-c.xy)))
        row["accepted"] = True
    else:
        row["reason"] = ", ".join(reasons)
    return row, (correction, slope)


def phase_scan(ds, args):
    """Recover phase from measured positions across saved planes. Never bridge a hole."""
    samples = defaultdict(list)
    u = grid(2048)
    for i, phi in enumerate(ds.planes):
        with np.load(ds.folder/f"Coordinates_{i:04d}.npz") as archive:
            coeff = {tuple(ids): a for ids, a in zip(archive["surface_lobe"], archive["coefficients"])}
        for c in ds.charts(phi, args.surfaces):
            if c.saved["status"] != "accepted":
                continue
            curve = basis(u, ds.settings["SL_MODES"])@coeff[c.surface, c.q, c.lobe]-c.center
            _, observed = project(c.xy, curve)
            # Compare phase errors, restoring each offset's independent origin
            # before taking increments. Integer turns change at the phi seam.
            samples[c.surface, "xy"].append((c.turns, wrap(observed-c.phase()), c.offset))
            row, mapping = angular(c, max(args.angular), args.sl_reg, u, None)
            if mapping is not None and row["slope_lower_bound"] > 0:
                mapped = u+mapping[0]
                x = (row["winding"]*c.theta-mapped[0]) % TAU+mapped[0]
                inverse = np.interp(x, np.r_[mapped, mapped[0]+TAU], np.r_[u, TAU])
                samples[c.surface, "angle"].append((c.turns, wrap(inverse-c.phase()), c.offset))
    result = []
    for (s, method), pieces in samples.items():
        turns = np.concatenate([a for a, _, _ in pieces])
        order = np.argsort(turns)
        offsets = np.concatenate([np.full(len(a), k) for a, _, k in pieces])[order]
        errors = np.concatenate([e for _, e, _ in pieces])[order]
        steps = np.degrees(wrap(np.diff(errors)))
        adjacent = np.isclose(np.diff(turns[order]), 1/len(ds.planes))
        seam = np.diff(offsets) != 0
        entry = dict(surface=s, method=method, charts=len(pieces),
                     phase_rms_deg=np.degrees(rms(errors)))
        for name, mask in (("interior", adjacent & ~seam), ("seam", adjacent & seam)):
            entry[name] = dict(n=int(mask.sum()))
            if mask.any():
                entry[name].update(rms_deg=rms(steps[mask]), max_deg=max(abs(steps[mask])))
        result.append(entry)
    return result


def benchmark(c):
    calls = dict(radial=lambda: fit_fourier_contour(c.theta, c.radius, modes=24),
                 xy=lambda: reconstruct(c.xy+c.center, axis_xy=c.center),
                 angular=lambda: angular(c, 8, 1e-8, grid(4096), None))
    times = {}
    for name, fn in calls.items():
        samples = []
        for _ in range(5):
            start = perf_counter()
            try:
                fn()
            except ValueError as exc:
                times[name+"_rejection"] = str(exc)
                break
            samples.append(1000*(perf_counter()-start))
        if samples:
            times[name+"_ms"] = np.median(samples)
    print("Median benchmark", times, flush=True)
    return times


def cartesian_fit(theta, xy, ceiling, reg, limit, weighted):
    """Same geometric rays, order selection and penalty as the scalar solve."""
    trials = attempted(theta, ceiling, limit)
    if not trials:
        raise ValueError("Geometric coverage or distinct sample count")
    m, cond = trials[-1]
    if cond is None or cond >= 1e12:
        raise ValueError("Rank deficient geometric samples")
    if not weighted:
        return fit_xy(theta, xy, m, reg)
    angles, ids, counts = np.unique(theta % TAU, return_inverse=True, return_counts=True)
    means = np.column_stack([np.bincount(ids, weights=v)/counts for v in xy.T])
    g = gaps(angles)
    w = np.sqrt((g+np.roll(g, 1))/(2*TAU))[:, None]
    harmonics = np.arange(1, m+1)
    penalty = np.sqrt(reg)*np.r_[0., harmonics**2, harmonics**2]
    return np.linalg.lstsq(np.vstack((w*basis(angles, m), np.diag(penalty))),
                           np.vstack((w*means, np.zeros((2*m+1, 2)))), rcond=None)[0]


def cartesian(c, config, limit, boundary, u, weighted, *, train_theta=None):
    m, reg = config
    row = dict(max_modes=m, reg=reg, weighting="angular" if weighted else "uniform",
               retained=None, accepted=False)
    start = perf_counter()
    try:
        coeff = cartesian_fit(c.theta, c.xy, m, reg, limit, weighted)
    except ValueError as exc:
        return dict(row, reason=str(exc), fit_ms=1000*(perf_counter()-start)), None
    row.update(fit_ms=1000*(perf_counter()-start), retained=len(coeff)//2)
    loop = basis(u, row["retained"])@coeff
    polar = np.arctan2(loop[:, 1], loop[:, 0])
    steps = wrap(np.roll(polar, -1)-polar)
    center, edge = boundary
    x, z = (loop+c.center-center).T
    row.update(winding=round(steps.sum()/TAU), min_polar_slope=min(steps)*len(u)/TAU,
               intersections=intersections(loop), peak_ratio=max(norm(loop))/max(c.radius),
               inside_lcfs=bool(edge and np.all(np.hypot(x, z) < edge(np.arctan2(z, x)))))
    row.update(stats("fit", norm(basis(c.theta, row["retained"])@coeff-c.xy)))
    row.update(stats("raw", project(c.xy, loop)[0]))
    reasons = []
    if not row["inside_lcfs"]:
        reasons.append("LCFS containment")
    if row["winding"] != 1 or min(norm(loop)) <= 0:
        reasons.append("center or winding")
    if row["intersections"]:
        reasons.append("self-intersection")
    row["accepted"] = not reasons
    if reasons:
        row["reason"] = ", ".join(reasons)
    train = np.arange(len(c.xy)) % 5 != 0
    try:
        held = cartesian_fit(c.theta[train] if train_theta is None else train_theta,
                             c.xy[train], m, reg, limit, weighted)
        test = basis(u, len(held)//2)@held
        row.update(cv_modes=len(held)//2, cv_intersections=intersections(test),
                   **stats("cv", project(c.xy[~train], test)[0]))
    except ValueError as exc:
        row["cv_rejection"] = str(exc)
    return row, coeff


def pchip_lift(phase, theta):
    """Interpolate the oriented lift with periodic neighbors on both sides.

    Check the exact quadratic derivative on every cubic piece of one turn.
    Do not sort the target angles independently or repair reversals.
    """
    order = np.argsort(phase % TAU)
    x = phase[order] % TAU
    y = theta[order]
    step = wrap(np.diff(y, append=y[0]))
    sign = round(step.sum()/TAU)
    row = dict(winding=sign, monotone=False)
    if len(x) < 4 or abs(sign) != 1 or max(gaps(x)) > np.pi/2 or min(np.diff(x)) <= 0:
        return dict(row, reason="Winding, phase coverage or duplicate knots"), None
    lift = sign*(y[0]+np.r_[0., np.cumsum(step[:-1])])
    # Two knots each side give the seam interval two interior endpoint slopes.
    spline = PchipInterpolator(np.r_[x[-2:]-TAU, x, x[:2]+TAU],
                               np.r_[lift[-2:]-TAU, lift, lift[:2]+TAU], extrapolate=False)
    a, b, d = spline.derivative().c[:, 2:-1]
    dx = np.diff(x, append=x[0]+TAU)
    vertex = np.clip(np.divide(-b, 2*a, out=np.zeros_like(b), where=a != 0), 0, dx)
    slopes = np.r_[d, (a*dx+b)*dx+d, (a*vertex+b)*vertex+d]
    row.update(min_slope=min(slopes), max_slope=max(slopes),
               reversed_intervals=int(sum(sign*step <= 0)),
               seam_error_rad=abs(spline(TAU)-spline(0)-TAU),
               seam_slope_error=abs(spline(TAU, 1)-spline(0, 1)))
    if row["reversed_intervals"] or min(slopes) <= 0:
        row["reason"] = "Reversed or flat angular intervals"
    elif row["seam_error_rad"] > 1e-10 or row["seam_slope_error"] > 1e-8:
        row["reason"] = "Periodic seam mismatch"
    else:
        row["monotone"] = True
    return row, spline


def pchip_map(c, u):
    phase = c.phase()
    start = perf_counter()
    row, spline = pchip_lift(phase, c.theta)
    if spline is None:
        row["fit_ms"] = 1000*(perf_counter()-start)
        return row, None
    lift = spline(u)
    slopes = spline(u, 1)
    row["fit_ms"] = 1000*(perf_counter()-start)
    row["angular_rms_deg"] = np.degrees(rms(wrap(row["winding"]*c.theta-spline(phase))))
    # The straight frequency is shared with the Fourier trial. Only the map
    # is trained here. Never use interpolation at its own knots as validation.
    split = int(.7*len(phase))
    train, held = pchip_lift(phase[:split], c.theta[:split])
    row["cv_monotone"] = train["monotone"]
    if held is not None:
        err = wrap(held(phase[split:])-train["winding"]*c.theta[split:])
        row["cv_angle_deg"] = np.degrees(rms(err))
        if train["monotone"]:
            y = held(u)
            measured = (train["winding"]*c.theta[split:]-y[0]) % TAU+y[0]
            inverse = np.interp(measured, np.r_[y, y[0]+TAU], np.r_[u, TAU])
            phase_metrics(row, inverse, phase[split:], "cv_")
    return row, (lift, slopes)


def substitutions(ds, charts, rows, fits, edges, pictures, u, configs):
    """Compare geometric XY and PCHIP independently, then together."""
    base = (24, 1e-6)
    for c in charts:
        rec, pic = rows[c.key], pictures[c.key]
        rec["cartesian"], pic["cartesian"] = [], []
        # The uniform control reuses the SL least-squares routine verbatim.
        for cfg, weighted in [(v, True) for v in configs]+[(base, False)]:
            r, coeff = cartesian(c, cfg, ds.calc.fourier_max_gap, edges[c.phi, cfg], u, weighted)
            rec["cartesian"].append(r)
            pic["cartesian"].append(None if coeff is None else basis(u, len(coeff)//2)@coeff)
            if cfg == base and weighted:
                pic["coeff"] = coeff
        rec["pchip"], pic["pchip"] = pchip_map(c, u)
        pic["base_xy"] = pic["cartesian"][configs.index(base)]

    for c in charts:
        rec, pic = rows[c.key], pictures[c.key]
        for k, r in enumerate(rec["cartesian"]):
            peers = [rows[c.surface, c.phi, j]["cartesian"][k] for j in range(c.q)]
            r["usable"] = all(p["accepted"] for p in peers)
            a = pic["cartesian"][k]
            if a is None:
                continue
            for other in charts:
                if other.surface != c.surface+1 or other.phi != c.phi or norm(other.center-c.center) > 1e-10:
                    continue
                b = pictures[other.key]["cartesian"][k]
                if b is None:
                    continue
                nested = bool(Polygon(a).contains_points(b).all() or Polygon(b).contains_points(a).all())
                for chart in (c, other):
                    entry = rows[chart.key]["cartesian"][k]
                    entry["nested"] = entry.get("nested", True) and nested

        p = rec["pchip"]
        for method, key in (("radial", "geometry"), ("cartesian", "cartesian")):
            g = next(r for r in rec[key] if (r["max_modes"], r["reg"]) == base)
            status = dict(accepted=False)
            p[method] = status
            if not p["monotone"] or not g["usable"] or not c.valid:
                status["reason"] = p.get("reason", "Missing or rejected geometry")
                continue
            theta = p["winding"]*pic["pchip"][0]
            if method == "radial":
                loop = radial(fits[c.key, base], theta)
                original = pic["curves"][base]
            else:
                loop = basis(theta, g["retained"])@pic["coeff"]
                original = pic["base_xy"]
            status.update(accepted=True, **discrepancy(loop, original),
                          **stats("raw", project(c.xy, loop)[0]))
            if "nested" in g:
                status["nested"] = g["nested"]
            pic[method+"_composed"] = loop


def study(args, ds, u):
    charts = [c for phi in sorted(args.planes) for c in ds.charts(phi, args.surfaces)]
    result = dict(options=vars(args), charts=[])
    if not args.substitutions:
        result["benchmark"] = benchmark(charts[0])
    freq = {}
    saved = ds.settings
    baseline = (24, 1e-6)
    original = saved["FOURIER_MODES"], saved["FOURIER_REGULARIZATION"]
    configs = {(m, r) for m in args.modes for r in args.reg} | {original, baseline}
    if not args.substitutions:
        configs.update((m, 1e-6) for m in (8, 12, 16, 32))
    configs = sorted(configs)
    edges = {}
    for phi in args.planes:
        center, lcfs = ds.boundary(phi)
        for m, reg in configs:
            try:
                edge = fit_fourier_contour(*lcfs.T, modes=m, regularization=reg,
                                           max_gap=ds.calc.fourier_max_gap)
            except ValueError:
                edge = None
            edges[phi, (m, reg)] = center, edge
    rows = {}
    fits = {}
    pictures = {}
    for c in charts:
        record = dict(surface=c.surface, phi=c.phi, lobe=c.lobe, **raw_metrics(c),
                      geometry=[], straight=[], angular=[])
        result["charts"].append(record)
        rows[c.key] = record
        for config in configs:
            row, fit = geometry(c, *config, ds.calc.fourier_max_gap, u)
            if fit is not None:
                axis, edge = edges[c.phi, config]
                local = c.center-axis
                angle = grid(saved["NTHETA"])+np.arctan2(local[1], local[0])
                x, z = (radial(fit, angle)+local).T
                row["inside_lcfs"] = bool(edge and np.all(np.hypot(x, z) < edge(np.arctan2(z, x))))
            fits[c.key, config] = fit
            record["geometry"].append(row)
        if c.valid:
            n = saved["NTHETA"]
            points = ds.mesh[c.surface, ds.planes.index(c.phi), c.lobe*n:(c.lobe+1)*n]
            xy = _xy(points)-c.center
            fit = fits[c.key, original]
            error = abs(norm(xy)-fit(np.arctan2(xy[:, 1], xy[:, 0])))
            record["mesh_check_mm"] = 1000*max(error)
            if max(error) > 1e-8:
                raise ValueError("Saved conventional curve disagrees with replay")
        pictures[c.key] = dict(chart=c, curves={cfg: radial(fits[c.key, cfg], u)
                                for cfg in configs if fits[c.key, cfg] is not None}, xy={}, maps={})

    for phi in (() if args.substitutions else args.planes):
        path = ds.folder/f"Coordinates_{ds.planes.index(phi):04d}.npz"
        with np.load(path) as archive:
            for ids, coeff in zip(archive["surface_lobe"], archive["coefficients"]):
                s, q, lobe = ids
                if (s, phi, lobe) in pictures:
                    pictures[s, phi, lobe]["saved_xy"] = coeff
    for c in charts:
        record = rows[c.key]
        pic = pictures[c.key]
        for k, (config, row) in enumerate(zip(configs, record["geometry"])):
            peers = [rows[c.surface, c.phi, j]["geometry"][k] for j in range(c.q)]
            row["complete"] = all(r["retained"] for r in peers)
            row["usable"] = all(r.get("inside_lcfs") for r in peers)
            if not row["usable"]:
                row["surface_reason"] = "Incomplete lobe fits" if not row["complete"] else "LCFS containment"
            # Adjacent selected launch indices only. Match spatial centers, not slot numbers.
            if row["retained"] is None:
                continue
            for other in charts:
                if (abs(other.surface-c.surface) != 1 or other.phi != c.phi
                        or norm(c.center-other.center) > 1e-10):
                    continue
                adjacent = fits[other.key, config]
                if adjacent is not None:
                    delta = fits[c.key, config](u)-adjacent(u)
                    clearance = 1000*max(min(delta), -max(delta))
                    row.setdefault("neighbor_clearance_mm", {})[int(other.surface)] = clearance
                    row["nested"] = min(row["neighbor_clearance_mm"].values()) > 0
        candidates = [r for r in record["geometry"] if r["usable"] and r["reg"] == 1e-6
                      and r.get("cv_rms_mm", np.inf) < .25 and r["cv_max_mm"] < 1
                      and r["cv_modes"] == r["retained"] and r["peak_ratio"] < 1.05
                      and r["attempts"][-1][1] < 1e8 and r["extrema"] <= 8
                      and r.get("nested", True) and record["backward_deg"] < 1]
        record["trial_order"] = min((r["retained"] for r in candidates), default=None)
        reference = pic["curves"].get(baseline)
        fit = fits[c.key, baseline]
        complete = next(r["usable"] for cfg, r in zip(configs, record["geometry"]) if cfg == baseline)
        for m in ([] if args.substitutions else sorted(set(args.sl))):
            key = c.surface, m
            # Establish a common frequency on the first valid reference chart, even
            # when a user requests only later planes.
            if key not in freq and c.phi != ds.reference[c.surface]["reference_phi_deg"]:
                ref = ds.reference[c.surface]
                first = next(h for h in ds.charts(ref["reference_phi_deg"], [c.surface])
                             if h.lobe == ref["lobe"])
                initial, _, _ = straight(first, m, args.sl_reg, args.tol, None, u, None)
                if initial["retained"]:
                    freq[key] = initial["frequency"]
            row, loop, evaluate = straight(c, m, args.sl_reg, args.tol, freq.get(key), u, reference)
            row["production_eligible"] = c.valid
            row["accepted"] = c.valid and loop is not None
            if not c.valid:
                row["blocked"] = "Saved geometric surface rejected, diagnostic only"
            if loop is not None:
                if c.valid:
                    freq.setdefault(key, row["frequency"])
                pic["xy"][m] = loop
                if c.valid:
                    row.update({"saved_"+k: v for k, v in discrepancy(loop, pic["curves"][original]).items()})
                if m == saved["SL_MODES"] and c.saved["status"] == "accepted" and args.sl_reg == saved["SL_REGULARIZATION"]:
                    saved_xy = basis(u, m)@pic["saved_xy"]-c.center
                    row["saved_xy_check_mm"] = max(norm(loop-saved_xy))*1000
                    row["frequency_delta"] = row["frequency"]-c.freq
                    row["fit_delta_mm"] = row["fit_rms_mm"]-1000*c.saved["fit_rms_m"]
            for n in (args.ntheta if m == min(args.sl) else [max(args.ntheta)]):
                sample = dict(row, ntheta=n)
                if evaluate is not None:
                    start = perf_counter()
                    vertices = evaluate(grid(n))
                    sample["sample_ms"] = 1000*(perf_counter()-start)
                    sample["polygon_max_mm"] = 1000*max(project(loop, vertices)[0])
                record["straight"].append(sample)
        # A one-factor sensitivity probe at the same shared return frequency.
        if 16 in args.sl and (c.surface, 16) in freq:
            test, _, _ = straight(c, 16, 0., args.tol, freq[c.surface, 16], u, reference)
            record["unpenalized_xy16"] = test
        for m in args.angular:
            row, mapping = angular(c, m, args.sl_reg, u, fit if complete else None)
            if mapping is not None:
                row["inverse_trial"] = inverse_trial(c, m, args.sl_reg, u, row["winding"])
                pic["maps"][m] = (row, mapping)
            record["angular"].append(row)
        record["trial_angle_order"] = min((r["modes"] for r in record["angular"] if r["accepted"]
                                           and r["cv_angle_deg"] <= 1 and r["phase_rms_deg"] <= 1),
                                          default=None)
    if args.substitutions:
        substitutions(ds, charts, rows, fits, edges, pictures, u, configs)
        # Count admissible maps on the same saved charts as the original phase scan.
        # No new contour fits or frequency refinement are needed here.
        coverage = defaultdict(lambda: dict(charts=0, monotone=0))
        for phi in ds.planes:
            for c in ds.charts(phi, args.surfaces):
                if c.saved["status"] == "accepted":
                    scan = coverage[c.surface]
                    scan["charts"] += 1
                    scan["monotone"] += int(pchip_lift(c.phase(), c.theta)[0]["monotone"])
        result["pchip_coverage"] = dict(coverage)
        return result, pictures
    # Non-radial loops require a direct containment check. Probe both directions.
    for c in charts:
        for other in charts:
            if other.surface != c.surface+1 or other.phi != c.phi or norm(c.center-other.center) > 1e-10:
                continue
            for m, a in pictures[c.key]["xy"].items():
                b = pictures[other.key]["xy"].get(m)
                if b is None:
                    continue
                nested = bool(Polygon(a).contains_points(b).all() or Polygon(b).contains_points(a).all())
                for loop in (c, other):
                    for r in rows[loop.key]["straight"]:
                        if r["modes"] == m:
                            r["nested"] = r.get("nested", True) and nested
    for record in result["charts"]:
        record["trial_xy_order"] = min((r["modes"] for r in record["straight"] if r["accepted"]
                                        and r.get("nested", True) and not r["intersections"]
                                        and r["raw_rms_mm"] <= .1), default=None)
    result["phase_scan"] = phase_scan(ds, args)
    return result, pictures


BLUE, RED, TEAL, GOLD, INK = "#2156a2", "#bf3e36", "#008771", "#cc7b0b", "#172738"


def figures(args, out, u, result, pictures):
    """Show local Cartesian displacements, with consistent colors across panels."""
    rows = {(r["surface"], r["phi"], r["lobe"]): r for r in result["charts"]}
    first, last = min(args.planes), max(args.planes)
    inner, outer = args.surfaces[0], args.surfaces[-1]
    base = (24, 1e-6)
    hi = 16 if 16 in args.sl else max(args.sl)
    lo = min(args.sl)
    order = 16 if 16 in args.angular else max(args.angular)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.labelcolor": INK, "text.color": INK, "axes.titleweight": "bold",
                         "axes.titlesize": 11, "axes.edgecolor": "#8797a5"})

    def save(fig, name, title, ncol=4):
        fig.suptitle(title, fontsize=15, weight="bold")
        handles = {}
        for ax in fig.axes:
            h, labels = ax.get_legend_handles_labels()
            handles.update(dict(zip(labels, h)))
            ax.grid(alpha=.14)
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=ncol, frameon=False)
        fig.savefig(out/name, dpi=175, bbox_inches="tight", pad_inches=.12)
        plt.close(fig)

    def draw(ax, xy, color, label, style="-", width=1.6):
        ax.plot(*np.vstack((xy, xy[0])).T*1000, style, color=color, lw=width, label=label)

    def points(ax, c, zoom=False):
        ax.scatter(*c.xy.T*1000, color=INK, s=9 if zoom else 4, lw=0, zorder=5, label="Crossings")
        ax.set(aspect="equal", xlabel="ΔR (mm)", ylabel="ΔZ (mm)")
        if zoom:
            # Use the farthest observed tip without presuming which side is sharp.
            x, z = 1000*c.xy[c.radius.argmax()]
            h = 220*max(c.radius)
            ax.set(xlim=(x-h, x+h), ylim=(z-h, z+h))

    fig, axes = plt.subplots(3, 3, figsize=(12, 10), layout="constrained")
    for col, s in enumerate((inner, args.surfaces[max(0, len(args.surfaces)-2)], outer)):
        for i, ax in enumerate(axes[:, col]):
            key = s, first if i < 2 else last, 0
            pic = pictures[key]
            c = pic["chart"]
            points(ax, c, i == 1)
            label = f"S{s} · {c.phi:g}°" if i != 1 else f"S{s} · tip detail"
            failed = []
            for cfg, color, style in [((24, 1e-5), GOLD, "-"), (base, BLUE, "--"),
                                      ((48, 1e-6), TEAL, ":"), ((48, 1e-8), RED, "-.")]:
                r = next((r for r in rows[key]["geometry"] if (r["max_modes"], r["reg"]) == cfg), None)
                if r is None:
                    continue
                if not r["retained"] or not r["inside_lcfs"]:
                    failed.append(f"{cfg[0]}/{cfg[1]:.0e}".replace("e-0", "e-"))
                    continue
                draw(ax, pic["curves"][cfg], color, f"{cfg[0]} cap · λ={cfg[1]:.0e}", style)
            if i != 1 and failed:
                label += "\nRejected " + ("all shown" if len(failed) == 4 else ", ".join(failed))
            if i == 2:
                xlim = ax.get_xlim()
                height = np.ptp(ax.get_ylim())
                if np.ptp(xlim) < height*.6:
                    ax.set_xlim(np.mean(xlim)+height*np.array([-.32, .32]))
            ax.set_title(label)
    save(fig, "1_geometry.png", "Radial Fourier fits  /  lobe 0 in the local island frame", 5)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8), layout="constrained")
    for col, key in enumerate([(inner, first, 0), (outer, first, 0),
                               (outer, first, pictures[outer, first, 0]["chart"].q-1)]):
        pic = pictures[key]
        c = pic["chart"]
        transform = pic["maps"].get(order)
        for i, ax in enumerate(axes[:, col]):
            points(ax, c, i == 1)
            if base in pic["curves"]:
                draw(ax, pic["curves"][base], BLUE, "Radial 24", width=2.5)
            for m, color, style in [(lo, RED, "-"), (hi, GOLD, "--")]:
                if m in pic["xy"]:
                    draw(ax, pic["xy"][m], color, f"XY {m}", style)
            status = "composition rejected" if c.valid else "XY diagnostic only"
            if transform and transform[0]["accepted"]:
                row, (correction, _) = transform
                # Re-evaluate the radial contour at the fitted angles.
                theta = row["winding"]*(u+correction)
                fit = fit_fourier_contour(c.theta, c.radius, modes=24, regularization=1e-6)
                curve = radial(fit, theta)
                draw(ax, curve, TEAL, f"Composition {order}", ":", 1.8)
                ax.scatter(*curve[::max(1, len(u)//64)].T*1000, s=12, facecolors="none", edgecolors=TEAL,
                           zorder=6, label="Equal phase")
                status = "composition accepted"
            ax.set_title(f"S{c.surface} · lobe {c.lobe} · {status}" if i == 0 else "Tip detail")
    save(fig, "2_straight.png", f"Straight-angle reconstructions  /  φ = {first:g}°", 6)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    labels = ["Raw → radial RMS (mm)", "Retained radial order", "XY residual RMS (mm)",
              "Symmetric distance to radial 24 RMS (mm)"]
    ids = sorted(set(args.surfaces))
    for axis, label in zip(axes.flat, labels):
        axis.set(xticks=range(len(ids)), xticklabels=ids, xlabel="Launch index", ylabel=label)
    populated = set()
    for i, s in enumerate(ids):
        for j, phi in enumerate(sorted(args.planes)):
            row = rows[s, phi, 0]
            x = i+.64*((j+.5)/len(args.planes)-.5)
            for cfg, color, offset in [(base, BLUE, -.034), ((48, 1e-6), TEAL, .034)]:
                r = next((r for r in row["geometry"] if (r["max_modes"], r["reg"]) == cfg), None)
                if r is None:
                    continue
                for axis, field in zip(axes[0], ["raw_rms_mm", "retained"]):
                    if r["usable"]:
                        populated.add(axis)
                        axis.scatter(x+offset, r[field], color=color, label=f"Radial {cfg[0]} cap", s=23)
                    else:
                        axis.scatter(x+offset, .025, transform=axis.get_xaxis_transform(),
                                     color=RED, marker="x", label="Rejected / blocked")
            for m, color, offset in [(lo, GOLD, -.034), (hi, INK, .034)]:
                r = next(r for r in row["straight"] if r["modes"] == m)
                for axis, field in zip(axes[1], ["fit_rms_mm", "contour_rms_mm"]):
                    if r["production_eligible"] and field in r:
                        populated.add(axis)
                        axis.scatter(x+offset, r[field], color=color, label=f"XY {m}", s=23)
                    else:
                        axis.scatter(x+offset, .025, transform=axis.get_xaxis_transform(),
                                     color=RED, marker="x", label="Rejected / blocked")
    for axis in axes.flat:
        axis.set_xlim(-.5, len(ids)-.5)
        if axis not in populated:
            axis.set_yticks([])
            axis.text(.5, .5, "No accepted fits", transform=axis.transAxes, ha="center")
    for axis in [axes[0, 0], *axes[1]]:
        if axis in populated and axis.dataLim.ymax > 0:
            axis.set_yscale("log")
            axis.margins(y=.17)
    angles = " · ".join(f"{a:g}°" for a in sorted(args.planes))
    save(fig, "3_diagnostics.png", f"Lobe 0  /  planes from left to right within each group  /  {angles}", 5)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for j, s in enumerate((inner, outer)):
        pic = pictures[s, first, 0]
        c = pic["chart"]
        for m, color in zip(sorted(pic["maps"]), [GOLD, RED, BLUE, TEAL, INK]*4):
            r, (corr, slope) = pic["maps"][m]
            axes[0, j].plot(np.degrees(u), np.degrees(corr), color=color, label=f"M = {m}")
            axes[1, j].plot(np.degrees(u), slope, color=color)
        if pic["maps"]:
            r, (corr, _) = next(iter(pic["maps"].values()))
            delta = wrap(r["winding"]*c.theta-c.phase())
            delta += TAU*np.rint((np.interp(c.phase(), u, corr)-delta)/TAU)
            axes[0, j].scatter(np.degrees(c.phase()), np.degrees(delta), s=4, c=INK, label="Crossings")
        axes[0, j].set_title(f"S{s} · oriented correction")
        axes[0, j].set_ylabel("Δθ (deg)")
        ax = axes[1, j]
        ax.set_ylabel("Oriented derivative")
        ax.axhline(0, color=INK, lw=.9)
        if ax.get_ylim()[0] < 0:
            ax.axhspan(ax.get_ylim()[0], 0, color=RED, alpha=.12, label="Fold")
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title("Minimum slope   " + "   ".join(
            f"{m} → {r['min_slope']:.2f}" for m, (r, _) in list(pic["maps"].items())[:4]))
        for ax in axes[:, j]:
            ax.set(xlim=(0, 360), xticks=np.arange(0, 361, 60), xlabel="Straight phase (deg)")
    save(fig, "4_angles.png", f"Angular reparameterization  /  φ = {first:g}° · lobe 0", 6)


def substitution_figure(args, out, u, result, pictures):
    """Compare representative lobes at a common angle, including failed trials."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    phi = min(args.planes)
    for col, surface in enumerate((args.surfaces[0], args.surfaces[min(1, len(args.surfaces)-1)],
                                   args.surfaces[-1])):
        pic = pictures[surface, phi, 0]
        c = pic["chart"]
        row = next(r for r in result["charts"] if (r["surface"], r["phi"], r["lobe"]) == c.key)
        ax = axes[0, col]
        for loop, color, label, style in [
                (pic["curves"].get((24, 1e-6)), BLUE, "Radial", "-"),
                (pic["base_xy"], RED, "Cartesian", "--")]:
            if loop is not None:
                ax.plot(*np.vstack((loop, loop[0])).T*1000, style, color=color, lw=2, label=label)
        ax.scatter(*c.xy.T*1000, color=INK, s=6, lw=0, label="Crossings", zorder=3)
        if "radial_composed" in pic:
            ax.scatter(*pic["radial_composed"][::max(1, len(u)//48)].T*1000,
                       facecolors="none", edgecolors=TEAL, s=26, label="PCHIP on radial", zorder=4)
        x, z = 1000*c.xy[c.radius.argmax()]
        h = 210*max(c.radius)
        ax.set(xlim=(x-h, x+h), ylim=(z-h, z+h), xlabel="ΔR (mm)", ylabel="ΔZ (mm)", aspect="equal")
        ax.set_title(f"Surface {surface} · tip detail")
        ax = axes[1, col]
        p = row["pchip"]
        if pic["pchip"] is not None:
            lift = pic["pchip"][0]
            ax.plot(np.degrees(u), np.degrees(lift-u), color=TEAL, label="PCHIP", lw=1.3)
            delta = wrap(p["winding"]*c.theta-c.phase())
            delta += TAU*np.rint((np.interp(c.phase(), u, lift-u)-delta)/TAU)
            ax.scatter(np.degrees(c.phase()), np.degrees(delta), color=INK, s=3)
            if pic["maps"]:
                m = max(pic["maps"])
                correction = pic["maps"][m][1][0]
                correction = correction+TAU*round(np.mean(lift-u-correction)/TAU)
                ax.plot(np.degrees(u), np.degrees(correction), color=GOLD, ls="--", label=f"Fourier {m}")
        label = f"Min slope {p['min_slope']:.3g}" if p["monotone"] else "Rejected · "+p["reason"]
        ax.set_title(label, color=TEAL if p["monotone"] else RED, fontsize=10)
        ax.set(xlim=(0, 360), xticks=np.arange(0, 361, 60), xlabel="Straight phase (deg)",
               ylabel="Oriented correction (deg)")
    handles = {}
    for ax in axes.flat:
        ax.grid(alpha=.15)
        h, labels = ax.get_legend_handles_labels()
        handles.update(dict(zip(labels, h)))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=6, frameon=False)
    fig.suptitle(f"Geometric-angle fits and phase maps  /  φ = {phi:g}° · lobe 0 · 24 geometric modes (cap)")
    fig.savefig(out/"substitutions.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def polar_steps(points):
    """Signed angle changes of Cartesian vectors, without an angular branch cut."""
    nxt = np.roll(points, -1, axis=0)
    return np.arctan2(cross(points, nxt), np.sum(points*nxt, axis=1))


def chord_parameter(xy, phase):
    """One prescribed order only. Include the closing edge and retain chronological IDs."""
    order = np.argsort(phase)
    points = xy[order]
    lengths = norm(np.roll(points, -1, axis=0)-points)
    if min(lengths) <= 0 or min(gaps(phase)) <= 0:
        raise ValueError("Coincident points or tied ordering phases")
    # Clockwise along increasing phase. Use negative s to retain the fitter's
    # positive geometric winding, just as for theta_g on these three lobes.
    s = np.empty_like(phase)
    s[order] = -TAU*np.r_[0., np.cumsum(lengths[:-1])]/lengths.sum()
    return s % TAU


def order_checks(xy, phase):
    points = xy[phase.argsort()]
    edges = np.roll(points, -1, axis=0)-points
    length = norm(edges)
    turns = np.sum(edges*np.roll(edges, 1, axis=0), axis=1) < 0
    step = polar_steps(points)
    angle = np.arctan2(points[:, 1], points[:, 0])
    lifted = np.diff(np.unwrap(np.r_[angle, angle[0]]))
    return dict(intersections=intersections(points), winding=round(step.sum()/TAU),
                length_mm=1000*length.sum(), longest_mm=1000*max(length),
                turns_over_90=int(turns.sum()),
                max_short_side_mm=1000*max(np.minimum(length, np.roll(length, 1))[turns], default=0.),
                backward_steps=int(sum(step > 0)), backward_deg=np.degrees(step[step > 0].sum()),
                unwrap_error_rad=max(abs(step-lifted)), max_step_deg=np.degrees(max(abs(step))))


def center_trials(c, n, limit, u):
    """Inspect the same rays and the first chronological circuit at each trial origin."""
    lap = c.xy[:n]
    nxt = np.roll(lap, -1, axis=0)
    area = cross(lap, nxt)
    centroid = ((lap+nxt)*area[:, None]).sum(axis=0)/(3*area.sum())
    centers = {"reference": np.zeros(2), "mean": c.xy.mean(axis=0),
               "box": (c.xy.min(axis=0)+c.xy.max(axis=0))/2, "area": centroid,
               "opposite": -.75*min(c.radius)*centroid/norm(centroid)}
    rows = []
    for name, offset in centers.items():
        xy = c.xy-offset
        theta = np.arctan2(xy[:, 1], xy[:, 0]) % TAU
        trial = replace(c, center=c.center+offset, xy=xy, theta=theta, radius=norm(xy))
        raw = raw_metrics(trial)
        fit, _ = geometry(trial, 24, 1e-6, limit, u)
        # A segment spans the shorter polar arc between its ends. Count how
        # many segments intersect each ray using half-open angular intervals.
        step = polar_steps(xy[:n])
        start = theta[:n]+np.minimum(step, 0)
        hits = np.sum((grid(3600)[:, None]-start) % TAU < abs(step), axis=1)
        row, _ = pchip_lift(c.phase(), theta)
        rows.append(dict(center=name, offset_mm=(1000*offset).tolist(), gap_deg=raw["gap_deg"],
                         close_ray_spread_mm=raw["close_ray_spread_mm"],
                         lap_winding=round(step.sum()/TAU), lap_backward_steps=int(sum(step > 0)),
                         multi_hit_rays=int(sum(hits > 1)), missed_rays=int(sum(hits == 0)),
                         monotone=row["monotone"], radial=fit))
    return rows


def ordering_study(ds, u):
    """One fixed section. S105 is the control and S139 only supplies a neighbor."""
    phi = 9.
    limit = ds.calc.fourier_max_gap
    center, points = ds.boundary(phi)
    boundary = center, fit_fourier_contour(*points.T, modes=24, regularization=1e-6, max_gap=limit)
    index = ds.planes.index(phi)
    with np.load(ds.folder/f"Coordinates_{index:04d}.npz") as archive:
        saved = {tuple(k): v for k, v in zip(archive["surface_lobe"], archive["coefficients"])}
    result = dict(phi=phi, lobe=0, resolution=len(u), profile=str(ds.paths.directory),
                  guide_modes=ds.settings["SL_MODES"], regularization=1e-6, charts=[])
    pictures, neighbors = {}, {}
    for c in ds.charts(phi, [105, 139, 140]):
        if c.lobe:
            continue
        phase = c.phase()
        n = round(1/c.freq)
        chronological = polar_steps(c.xy)[:-1]
        row = dict(surface=c.surface, n=len(phase), samples_per_lap=n,
                   phase_advance_deg=np.degrees(TAU*c.freq),
                   phase_increment_error_rad=max(abs(wrap(np.diff(phase)-TAU*c.freq))),
                   chronological_backward_steps=int(sum(chronological > 0)),
                   circuits=[order_checks(c.xy[k:k+n], np.arange(n))
                             for k in range(0, len(phase)-n+1, n)],
                   phase_sorted=order_checks(c.xy, phase))
        result["charts"].append(row)
        if c.surface != 139:
            row["centers"] = center_trials(c, n, limit, u)
        start = perf_counter()
        guide = basis(u, result["guide_modes"])@saved[c.surface, c.q, c.lobe]-c.center
        distance, projected = project(c.xy, guide)
        s = chord_parameter(c.xy, projected)
        row.update(order_ms=1000*(perf_counter()-start), guide_intersections=intersections(guide),
                   projected=order_checks(c.xy, projected), guide_rms_mm=1000*rms(distance),
                   phase_shift_rms_deg=np.degrees(rms(wrap(projected-phase))),
                   min_chronological_chord_step_deg=np.degrees(min(wrap(-np.diff(s)))))
        pic = pictures[c.surface] = dict(chart=c, phase=phase, projected=projected, s=s)
        if c.surface == 105:
            continue
        if row["guide_intersections"] or row["projected"]["intersections"] or row["projected"]["winding"] != -1:
            row["blocked"] = "Projected order failed the simple clockwise loop check"
            continue
        # A sensitivity check with the same frequency and twice the XY order.
        guide16 = basis(u, 16)@fit_xy(phase, c.xy, 16, 1e-8)
        _, projected16 = project(c.xy, guide16)
        row["projected16"] = order_checks(c.xy, projected16)
        # Rebuild the guide and parameter without the held-out points.
        train = np.arange(len(phase)) % 5 != 0
        modes = result["guide_modes"]
        train_guide = basis(u, modes)@fit_xy(phase[train], c.xy[train], modes, ds.settings["SL_REGULARIZATION"])
        _, train_projection = project(c.xy[train], train_guide)
        row["train_order"] = order_checks(c.xy[train], train_projection)
        train_s = chord_parameter(c.xy[train], train_projection)
        alt = chord_parameter(c.xy, projected16)
        row["chord"] = []
        for m in (24, 48):
            r, coeff = cartesian(replace(c, theta=s), (m, 1e-6), limit, boundary, u, True,
                                 train_theta=train_s)
            row["chord"].append(r)
            if coeff is None:
                continue
            loop = basis(u, r["retained"])@coeff
            pic[m] = loop
            if c.surface == 139:
                neighbors[m] = loop+c.center
                continue
            if m in neighbors:
                inner = neighbors[m]-c.center
                r["contains_139"] = bool(Polygon(loop).contains_points(inner).all())
                r["min_separation_mm"] = 1000*min(project(inner, loop)[0])
            alt_coeff = cartesian_fit(alt, c.xy, m, 1e-6, limit, True)
            alt_loop = basis(u, len(alt_coeff)//2)@alt_coeff
            r["guide16_raw_rms_mm"] = 1000*rms(project(c.xy, alt_loop)[0])
            if m == 48:
                pic["coeff"] = coeff
        if c.surface != 140:
            continue
        row["radial"], fit = geometry(c, 24, 1e-6, limit, u)
        if fit is not None:
            pic["radial"] = radial(fit, u)
        row["geometric_xy"], _ = cartesian(c, (24, 1e-6), limit, boundary, u, True)
        row["geometric_pchip"], _ = pchip_map(c, u)
        row["chord_pchip"], _ = pchip_map(replace(c, theta=s), u)
        # Sorting by phase forces monotonicity even for a crossed polygon.
        # Keep that negative control separate from the spatially ordered fit.
        for label, x, y in (("phase_sorted_chord", phase, chord_parameter(c.xy, phase)),
                            ("projected_chord", projected, s), ("first_circuit", phase[:n], s[:n])):
            start = perf_counter()
            control, mapping = pchip_lift(x, y)
            control["fit_ms"] = 1000*(perf_counter()-start)
            row[label] = control
            if label != "phase_sorted_chord" and control["monotone"] and "coeff" in pic:
                coeff = pic["coeff"]
                def evaluate(t):
                    return basis(-mapping(t), len(coeff)//2)@coeff
                composed = evaluate(u)
                control.update(discrepancy(composed, pic[48]), intersections=intersections(composed),
                               **stats("raw", project(c.xy, composed)[0]))
                if label == "first_circuit":
                    control.update(stats("remaining", norm(evaluate(phase[n:])-c.xy[n:])))
    return result, pictures


def ordering_figure(out, pictures):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.7), layout="constrained")
    for ax, surface in zip(axes[0], (105, 140)):
        pic = pictures[surface]
        c = pic["chart"]
        order = pic["phase"].argsort()
        x = np.degrees(pic["phase"][order])
        y = -np.degrees(np.unwrap(c.theta[order]))
        y -= y[0]
        backwards = np.r_[False, np.diff(y) < 0]
        ax.plot(x, y, ".", color=BLUE, ms=3.3)
        ax.scatter(x[backwards], y[backwards], color=RED, s=7)
        ax.set(xlabel="Saved straight phase (°)", ylabel="Clockwise geometric angle change (°)",
               xlim=(0, 360), xticks=np.arange(0, 361, 60), yticks=np.arange(0, 361, 90))
        ax.set_title(f"S{surface}  ·  {sum(backwards)} backward steps", loc="left", color=INK)
        if surface == 140:
            inset = ax.inset_axes([.12, .62, .42, .31])
            inset.scatter(x, y, c=np.where(backwards, RED, BLUE), s=6)
            inset.set(xlim=(10, 100), ylim=(-1.2, 1.4), xticks=[20, 50, 80], yticks=[-1, 0, 1])
            inset.tick_params(labelsize=8)
            inset.grid(alpha=.18)

    pic = pictures[140]
    c = pic["chart"]
    ax = axes[1, 0]
    phase = np.degrees(pic["phase"])
    along = np.degrees(-pic["s"] % TAU)
    for abscissa, color, name in [(phase, RED, "Saved phase"),
                                   (np.degrees(pic["projected"]), TEAL, "Projected position")]:
        i = np.argsort(abscissa)
        ax.plot(abscissa[i], along[i], ".-", color=color, ms=5, lw=1.2, label=name)
    ax.set(xlim=(64, 104), ylim=(14, 80), xlabel="Phase or projected position (°)",
           ylabel="Cumulative chord length (°)")
    ax.set_title("S140  ·  Local ordering disagreements", loc="left", color=INK)
    ax.legend(loc="upper left", frameon=False)
    ax = axes[1, 1]
    for loop, label, color, style in [(pic.get("radial"), "Radial 24", GOLD, "--"),
                                      (pic.get(24), "Chord 24", BLUE, "-"),
                                      (pic.get(48), "Chord 48", TEAL, "--"),
                                      (pictures[139].get(48), "S139 chord 48", "#78628c", ":")]:
        if loop is not None:
            ax.plot(*np.vstack((loop, loop[0])).T*1000, style, color=color, lw=1.7, label=label)
    ax.scatter(*c.xy.T*1000, color=INK, s=9, label="S140 hits", zorder=5)
    ax.set(xlim=(42, 72), ylim=(-60, -37), xlabel="Local ΔR (mm)", ylabel="Local ΔZ (mm)", aspect="equal")
    ax.set_title("S140  ·  Outer tip and neighbor", loc="left", color=INK)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=.15)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("IOTA3  /  Angular order and contour geometry at 9° · lobe 0", weight="bold", fontsize=15)
    fig.savefig(out/"ordering.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def section_rate(xy, k):
    """Independent clock from two directional passages of a fixed line.

    Fit return time = intercept[direction] + period * passage number.
    No contour, phase, saved frequency or angular ordering enters the estimate.
    """
    data = xy-xy.mean(axis=0)
    axis = np.linalg.svd(data, full_matrices=False)[2][0]
    a = data@axis
    times = []
    for sign in (1, -1):
        i = np.flatnonzero((sign*a[:-1] < 0) & (sign*a[1:] >= 0))
        times.append(k[i]+np.diff(k)[i]*a[i]/(a[i]-a[i+1]))
    if min(map(len, times)) < 2:
        raise ValueError("Insufficient directional passages")
    def rate(series):
        cycles = [np.arange(len(t))-(len(t)-1)/2 for t in series]
        return sum(v@v for v in cycles)/sum(v@t for v, t in zip(cycles, series))
    return rate(times), times, a


def rotation_bounds(s):
    """Necessary bounds for a strictly increasing degree-one conjugacy.

    On the resolved lift, any pair enclosing N whole contour turns must
    enclose the same number of whole straight turns. Test distinct positions.
    """
    i, j = np.triu_indices(len(s), 1)
    advance = s[j]-s[i]
    distinct = abs(advance-np.rint(advance)) > 1e-12
    lo = np.floor(advance[distinct])/(j-i)[distinct]
    hi = np.ceil(advance[distinct])/(j-i)[distinct]
    lower, upper = lo.max(), hi.min()
    return dict(lower=lower, upper=upper, compatible=bool(lower < upper))


def audit_turns(ds):
    """Compare archived phases and slots with signed grid hits counted from launch."""
    report = []
    for surface in (105, 140):
        seed = ds.launch[surface]
        if not seed.is_integer() or len(ds.source) != 360:
            raise ValueError("The phase audit expects the original integer-degree IOTA3 grid")
        ref = ds.reference[surface]
        direction = int(np.sign(ref["iota_sl"]))
        q = ref["subsets"]
        planes = []
        max_error = 0.
        audited = 0
        previous = None
        for i, phi in enumerate(ds.planes):
            charts = list(ds.charts(phi, [surface]))
            # Count grid steps in each direction, omitting the seed at step zero.
            spacing = len(ds.source)
            delta = direction*(ds.indices[i]+1-seed)
            hits = []
            for sign in (-1, 1):
                first = (sign*delta) % spacing or spacing
                hits.extend(sign*np.arange(first, 500*spacing+1, spacing)/spacing)
            times = np.sort(hits)
            raw = ds.read(ds.indices[i])[surface].T
            forward, _ = ds.calc.crossing_info(surface, phi)
            np.testing.assert_equal(forward, sum(times > 0))
            raw = raw[np.isfinite(raw).all(axis=1)]
            xy = _xy(np.vstack((raw[forward:][::-1], raw[:forward])))
            centers = np.array([c.center for c in charts])
            offsets = np.array([c.offset for c in charts])
            np.testing.assert_array_equal(np.sort(offsets), np.arange(q))
            if previous is not None:
                prior_xy, prior_offsets = previous
                near = norm(centers[:, None]-prior_xy).argmin(axis=1)
                np.testing.assert_array_equal(prior_offsets[near], offsets)
            else:
                first_xy, first_offsets = centers, offsets
            previous = centers, offsets
            planes.append(dict(phi=phi, offsets=offsets.tolist(), count=len(times)))
            with np.load(ds.folder/f"Coordinates_{i:04d}.npz") as archive:
                rows = {tuple(ids): j for j, ids in enumerate(archive["surface_lobe"])}
                samples = archive["crossing_theta_sl"]
                turns = archive["toroidal_turns"]
                for c in charts:
                    mask = np.rint(times-delta/spacing).astype(int) % q == c.offset
                    np.testing.assert_allclose(times[mask], c.turns, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(xy[mask], c.xy+c.center, atol=1e-13, rtol=0)
                    if c.saved["status"] != "accepted":
                        continue
                    j = rows[surface, q, c.lobe]
                    start, end = archive["sample_offsets"][j:j+2]
                    np.testing.assert_allclose(turns[start:end], direction*c.turns, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(archive["phase_origin_rad"][j], c.origin, atol=1e-13, rtol=0)
                    np.testing.assert_allclose(archive["iota_sl"][j], direction*c.freq/q, atol=1e-13, rtol=0)
                    error = wrap(samples[start:end]-c.phase())
                    max_error = max(max_error, max(abs(error)))
                    audited += len(error)
        near = norm(first_xy[:, None]-centers).argmin(axis=1)
        np.testing.assert_array_equal((offsets[near]+direction) % q, first_offsets)
        # Independently extrapolate the first four raw hits on either side of the
        # missing launch to step zero (equally spaced cubic extrapolation).
        sampling = read_manifest(ds.paths.ancestors[0])["configuration"]["SAMPLING"]
        radius, theta, _ = launch_seeds(sampling)[surface]
        seed_xy = radius*np.array([np.cos(theta), np.sin(theta)])
        errors = {}
        for sign in (-1, 1):
            samples = []
            for step in range(1, 5):
                index = (int(seed)+sign*direction*step-1) % spacing
                nforward, _ = ds.calc.crossing_info(surface, ds.source[index])
                samples.append(ds.read(index)[surface, :, 0 if sign > 0 else nforward])
            estimate = np.array([4, -6, 4, -1])@_xy(np.array(samples))
            errors["forward" if sign > 0 else "reverse"] = 1000*norm(estimate-seed_xy)
        report.append(dict(surface=surface, direction=direction, launch_error_mm=errors, origins=[ds.origins[surface, j] for j in range(q)],
                           planes=planes, archived_hits=audited, max_phase_error_rad=max_error))
    return report


def phase_geometry(c, u, k, guide_modes, mode, mask, *, training=False):
    """Same XY guide → segment projection → signed chord → Cartesian fit as --ordering."""
    xy = c.xy[mask]
    if training:
        # Estimate the clock solely on the retained hits at their original indices.
        freq = section_rate(xy, k[mask])[0]
        phase = TAU*freq*k[mask]
    else:
        freq, phase = c.freq, c.phase()[mask]
    guide = basis(u, guide_modes)@fit_xy(phase, xy, guide_modes, 1e-8)
    _, projected = project(xy, guide)
    checks = order_checks(xy, projected)
    row = dict(frequency=freq, guide_crossings=intersections(guide),
               polygon_crossings=checks["intersections"], winding=checks["winding"])
    if row["guide_crossings"] or row["polygon_crossings"] or row["winding"] != -1:
        return dict(row, reason="Invalid guide or projected order"), None, None
    parameter = chord_parameter(xy, projected)
    coeff = cartesian_fit(parameter, xy, mode, 1e-6, np.pi/2, True)
    curve = basis(u, len(coeff)//2)@coeff
    row.update(retained=len(coeff)//2, intersections=intersections(curve),
               fit_winding=round(sum(polar_steps(curve))/TAU))
    if row["intersections"] or row["fit_winding"] != 1:
        return dict(row, reason="Invalid fitted loop"), None, None
    return row, curve, coeff


def passage_check(s, pc, turns, lag, cycles):
    """Compare chord advances with raw displacement on the central fast branches."""
    near = abs(pc) < .15*np.ptp(pc)
    sign = np.sign(np.gradient(pc))
    i = np.flatnonzero(near[:-lag] & near[lag:] & (sign[:-lag] == sign[lag:]))
    displacement = sign[i]*(pc[i+lag]-pc[i])*1000
    span = s[lag:]-s[:-lag]
    above = span > cycles
    bridge = (turns[:-lag] < 0) & (turns[lag:] > 0)
    return dict(lag=lag, count=len(i), above=int(above.sum()),
                above_across_join=int(sum(above & bridge)), raw_min_mm=min(displacement),
                raw_max_mm=max(displacement), min_turns=min(span), max_turns=max(span))


def phase_detail(c, k, s, coeff, u):
    """Clock and chord are different coordinates. Measure timing at repeated sections."""
    f, times, pc = section_rate(c.xy, k)
    row = dict(surface=c.surface, iota=c.iota, rational=c.saved["rational_iota"], q=c.q,
               iota_sl=c.saved["iota_sl"], offset=c.offset, origin=c.origin,
               saved=c.freq, independent=f, diagnostic=c.saved["coarse_eq4_frequency"],
               drift_deg=360*(f-c.freq)*np.ptp(k), min_step=min(np.diff(s)), max_step=max(np.diff(s)),
               bounds=rotation_bounds(s), toroidal_turns=c.turns.tolist(), return_index=k.tolist(),
               chord_turns=s.tolist(), circuit_index=np.floor(s).astype(int).tolist())
    if min(np.diff(s)) <= 0 or max(np.diff(s)) >= .5:
        raise ValueError("Unresolved chronological chord advance")
    row["portions"] = {}
    row["half_checks"] = {}
    for name, keep in (("reverse", c.turns < 0), ("forward", c.turns > 0)):
        rate = section_rate(c.xy[keep], k[keep])[0]
        row["portions"][name] = rate
        row["half_checks"][name] = dict(bounds=rotation_bounds(s[keep]),
            saved_reversals=pchip_lift(c.phase()[keep], -TAU*s[keep])[0]["reversed_intervals"],
            trial_reversals=pchip_lift(c.phase(rate)[keep], -TAU*s[keep])[0]["reversed_intervals"])
    # Raw PCA section estimates retain separate origins for opposite directions.
    row["passages"] = [dict(k=t.tolist(), rate=(1/np.diff(t)).tolist(),
                            residual_deg=(360*(np.arange(len(t))-c.freq*t
                                         -np.mean(np.arange(len(t))-c.freq*t))).tolist()) for t in times]
    row["lag_check"] = passage_check(s, pc, c.turns, round(1/f), 1)
    # For each fixed contour marker, successive visits are one cycle apart.
    # Subtract its own mean residual to remove nonuniform speed around the loop.
    events = []
    for marker in np.arange(32)/32:
        cycles = np.arange(np.ceil(s[0]-marker), np.ceil(s[-1]-marker))
        t = np.interp(cycles+marker, s, k)
        residual = cycles-c.freq*t
        events.extend(zip(t, cycles, marker+np.zeros_like(t), 360*(residual-residual.mean())))
    events = np.array(sorted(events))
    row.update(marker_columns=["return", "circuit", "marker", "residual_deg"],
               events=events.tolist(), marker_rms_deg=rms(events[:, 3]),
               marker_max_deg=max(abs(events[:, 3])),
               marker_trend_deg=np.polyfit(events[:, 0], events[:, 3], 1)[0]*np.ptp(k))
    for label, rate in [("existing", c.freq), ("trial", f)]:
        phase = c.phase(rate)
        check, mapping = pchip_lift(phase, -TAU*s)
        if check["monotone"]:
            loop = basis(-mapping(u), len(coeff)//2)@coeff
            check.update(discrepancy(loop, basis(u, len(coeff)//2)@coeff))
        check["phase_turns"] = (rate*c.turns/c.q-c.origin/TAU).tolist()
        row[label] = check
    return row


def phase_study(ds, u):
    result = dict(profile=str(ds.paths.directory), resolution=len(u), audit=audit_turns(ds),
                  detail=[], geometry=[], nesting=[])
    for phi in [9., 90., 180.]:
        center, points = ds.boundary(phi)
        edge = fit_fourier_contour(*points.T, modes=24, regularization=1e-6)
        neighbors = {}
        for c in ds.charts(phi, [105, 96, 87, 139, 140]):
            k = np.rint((c.turns-c.turns[0])/c.q).astype(int)
            np.testing.assert_array_equal(k, np.arange(len(k)))
            train = k % 5 != 0
            main = phi == 9 and c.lobe == 0 and c.surface in (105, 140)
            for guide, mode in [(8, 48), (16, 48), (8, 24)]:
                r, curve, coeff = phase_geometry(c, u, k, guide, mode, k >= 0)
                r.update(surface=c.surface, phi=phi, lobe=c.lobe, offset=c.offset, guide=guide,
                         mode=mode, saved_valid=c.valid)
                result["geometry"].append(r)
                # No full-data rate, origin, guide points, coefficients or chords in this split.
                cv, test, _ = phase_geometry(c, u, k, guide, mode, train, training=True)
                r["training"] = cv
                if test is not None:
                    r.update(stats("held", project(c.xy[~train], test)[0]))
                if curve is None:
                    continue
                dist, angle = project(c.xy, curve)
                r.update(stats("raw", dist))
                # Check the wrapped phase assignment on all three lobes and sections.
                chronological = np.unwrap(-angle)/TAU
                r["min_step"], r["max_step"] = min(np.diff(chronological)), max(np.diff(chronological))
                r["saved_reversals"] = pchip_lift(c.phase(), angle)[0].get("reversed_intervals")
                x, z = (curve+c.center-center).T
                r["inside_lcfs"] = bool(np.all(np.hypot(x, z) < edge(np.arctan2(z, x))))
                if main:
                    s = chronological
                    r["bounds"] = rotation_bounds(s)
                    if (guide, mode) == (8, 48):
                        result["detail"].append(phase_detail(c, k, s, coeff, u))
                if c.surface == 139:
                    neighbors[c.offset, guide, mode] = curve+c.center
                if c.surface == 140 and (c.offset, guide, mode) in neighbors:
                    inner = neighbors[c.offset, guide, mode]-c.center
                    result["nesting"].append(dict(phi=phi, lobe=c.lobe, mode=mode, guide=guide,
                        contains_139=bool(Polygon(curve).contains_points(inner).all()),
                        gap_mm=1000*min(project(inner, curve)[0])))
    return result


def phase_figures(out, result):
    """Show the assigned clock separately from nonuniform motion on the contour."""
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), layout="constrained")
    relation, panels = plt.subplots(2, 2, figsize=(11.5, 6.8), layout="constrained",
                                   gridspec_kw={"height_ratios": [1.35, 1]})
    for col, row in enumerate(result["detail"]):
        k = np.array(row["return_index"])
        t = np.array(row["toroidal_turns"])
        s = np.array(row["chord_turns"])
        phase = np.array(row["existing"]["phase_turns"])
        trial = np.array(row["trial"]["phase_turns"])
        name = f"S{row['surface']}"
        axes[0, col].set_title(name+"   ·   "+("inner control" if col == 0 else "outer island"),
                               weight="bold", color=INK)
        for ax, values, color in zip(axes[:2, col], [s, phase], [TEAL, BLUE]):
            ax.plot(k, values-values[0], color=color, lw=1.3)
            ax.scatter(k, values-values[0], color=color, s=3)
        events = np.array(row["events"])
        ax = axes[2, col]
        ax.scatter(events[:, 0], events[:, 3], s=9, color=BLUE, alpha=.4, label="32 contour markers")
        ax.axhline(0, color=INK, lw=.7)
        for i, passage in enumerate(row["passages"]):
            idx = np.array(passage["k"])
            color = (RED, GOLD)[i]
            label = f"Raw section {i+1}"
            ax.plot(idx, passage["residual_deg"], "o-", color=color, ms=3, lw=1, label=label)
            axes[3, col].plot((idx[1:]+idx[:-1])/2, np.array(passage["rate"])*1000,
                              "o-", color=color, ms=4, lw=1, label=label)
        ax = axes[3, col]
        ax.axhline(row["saved"]*1000, color=BLUE, ls="--", label="Saved rate")
        for side, select in [("reverse", t < 0), ("forward", t > 0)]:
            ax.plot(k[select], np.full(select.sum(), row["portions"][side]*1000), color=TEAL,
                    lw=2, label="Half-trace rate" if side == "reverse" else None)
        for j, ax in enumerate(axes[:, col]):
            ax.axvline(np.interp(0, t, k), color=INK, lw=.9, ls=":")
            ax.set_xlim(-3, k[-1]+3)
            ax.grid(alpha=.13)
            ax.ticklabel_format(axis="y", useOffset=False)
            if j < 3:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Chronological same-lobe return index")
        for ax in panels[:, col]:
            ax.scatter(360*(s % 1), 360*(phase % 1), s=16, facecolors="none", edgecolors=BLUE,
                       label="Saved")
            ax.scatter(360*(s % 1), 360*(trial % 1), s=9, marker="+", lw=.9, color=RED,
                       label="Independent rate trial")
            ax.grid(alpha=.18)
            ax.set(xlabel="Oriented contour parameter (°)", ylabel="Straight phase (°)")
        panels[0, col].set(xlim=(0, 360), ylim=(0, 360), xticks=np.arange(0, 361, 60),
                           yticks=np.arange(0, 361, 60), title=f"{name}   ·   saved and trial phase")
        # Plot the original pairs. The line connects adjacent spatial positions only.
        z = panels[1, col]
        x, y = 360*(s % 1), 360*(phase % 1)
        region = (20, 40) if col else (170, 190)
        select = (x >= region[0]) & (x <= region[1])
        ordered = np.flatnonzero(select)[np.argsort(x[select])]
        z.plot(x[ordered], y[ordered], color=BLUE, lw=.7, alpha=.7)
        z.set(xlim=region, ylim=(min(y[select])-1, max(y[select])+1),
              title=f"Reversed intervals   ·   {row['existing']['reversed_intervals']} saved, "
                    f"{row['trial']['reversed_intervals']} trial")
    for ax, ylabel in zip(axes[:, 0], ["Chord advance (cycles)", "Saved phase advance (cycles)",
                                     "Timing residual (°)", "Local rate (10⁻³ cycles/return)"]):
        ax.set_ylabel(ylabel)
    handles = {}
    for ax in axes[2:, 0]:
        h, labels = ax.get_legend_handles_labels()
        handles.update(dict(zip(labels, h)))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Local return timing at 9°  ·  lobe 0  ·  dotted line marks launch", weight="bold")
    relation.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    relation.suptitle("Phase against projected contour position  ·  9°  ·  lobe 0", weight="bold")
    for plot, file in ((fig, "return_timing.png"), (relation, "phase_relation.png")):
        plot.savefig(out/file, dpi=165, bbox_inches="tight")
        plt.close(plot)


def _init_traces(tracer):
    global _tracer
    _tracer = tracer


def _integrate(job):
    """One direction per process. Observe accepted steps without changing t_eval."""
    from copy import copy
    from scipy.integrate import DOP853, LSODA
    from illiad.particle import FieldLine

    path, spec = job
    steps, maximum = 0, 0.

    class Measured({"LSODA": LSODA, "DOP853": DOP853}[spec["method"]]):
        def step(self):
            nonlocal steps, maximum
            message = super().step()
            if self.status != "failed":
                steps += 1
                maximum = max(maximum, self.step_size)
            return message

    tracer = copy(_tracer)
    tracer.solver = Measured
    tracer.rtol, tracer.atol = spec["rtol"], spec["atol"]
    line = FieldLine(np.array(spec["xyz_m"]), 500, spec["direction"])
    start = perf_counter()
    trace = tracer.trace_line(line, nplanes=360)
    seconds = perf_counter()-start
    xyz = np.stack(trace.crossings)
    if (not trace.reached_endpoint or trace.solver_calls != 1 or xyz.shape != (360, 500, 3)
            or not np.isfinite(xyz).all()):
        raise ValueError(f"Incomplete trace {path}")
    info = dict(spec=spec, seconds=seconds, nfev=trace.nfev, steps=steps,
                max_step_deg=np.degrees(maximum), mean_step_deg=180000/steps)
    with path.open("xb") as f:
        np.savez(f, xyz=xyz, info=json.dumps(info))
    print(path.name, seconds, "seconds,", steps, "steps", flush=True)


def integration_traces(ds, out):
    from concurrent.futures import ProcessPoolExecutor
    from hashlib import sha256
    from multiprocessing import get_context
    import scipy
    from illiad.mesh import load_field
    from illiad.poincare import Poincare, pack_plane
    from illiad.poincare_io import load_plane
    from illiad.utilities.coordtrans import RTP_to_XYZ_many

    config = read_manifest(ds.paths.ancestors[0])["configuration"]
    settings = config["INTEGRATION"]
    if (settings["TRACE_METHOD"] != "toroidal_angle" or settings["SOLVER"] != "LSODA"
            or settings["SPINS"] != 500 or not settings["DOUBLE_LINE"]
            or settings["TRACE_BLOCK_SPINS"] or settings.get("MAX_STEP_RAD") is not None
            or not np.array_equal(config["SAMPLING"]["PHI_DEG"], np.arange(1, 361))):
        raise ValueError("Expected continuous, bidirectional 500-turn IOTA3 LSODA traces")
    field = load_field(config)
    tracer = Poincare(field, trace_method="toroidal_angle", trace_block_spins=0)
    seeds = RTP_to_XYZ_many(launch_seeds(config["SAMPLING"]), field.R0)
    angle = tracer.field
    if angle.sign != 1 or field.Bx.dtype != np.float64 or angle.fr.dtype != np.float64:
        raise ValueError("Expected clockwise forward tracing in float64")
    digest = sha256(np.ascontiguousarray(angle.fr))
    digest.update(np.ascontiguousarray(angle.fz))
    cases = [(140, "LSODA", 1), (140, "LSODA", 10), (140, "LSODA", 100),
             (140, "DOP853", 100), (105, "LSODA", 1), (105, "LSODA", 100), (105, "DOP853", 100)]
    files = {}
    for batch in (cases[:1], cases[1:]):
        jobs = []
        for surface, method, factor in batch:
            key = f"S{surface}_{method}_{factor}"
            files[key] = []
            for direction in (1, -1):
                path = out/f"{key}_{direction:+d}.npz"
                spec = dict(surface=surface, method=method, factor=factor, direction=direction,
                            xyz_m=seeds[surface].tolist(), rtol=settings["RTOL"]/factor,
                            atol=settings["ATOL"]/factor, field_sha256=digest.hexdigest(),
                            scipy=scipy.__version__, numpy=np.__version__)
                files[key].append(path)
                if path.exists():
                    with np.load(path) as archive:
                        if json.loads(str(archive["info"]))["spec"] != spec:
                            raise ValueError(f"Incompatible trace {path}. Choose another --out")
                else:
                    jobs.append((path, spec))
        if jobs:
            start = perf_counter()
            with ProcessPoolExecutor(len(jobs), mp_context=get_context("fork"),
                                     initializer=_init_traces, initargs=(tracer,)) as pool:
                list(pool.map(_integrate, jobs))
            print("Batch seconds", perf_counter()-start, flush=True)
        # Check the benchmark against the parent before spending time on refinements.
        for surface, method, factor in batch:
            if factor == 1:
                traces = []
                for path in files[f"S{surface}_{method}_{factor}"]:
                    with np.load(path) as archive:
                        traces.append(archive["xyz"])
                for i, pair in enumerate(zip(*traces)):
                    saved = load_plane(ds.paths.ancestors[0].data, i)[surface]
                    np.testing.assert_allclose(pack_plane([np.vstack(pair)], field.R0)[0],
                                               saved, rtol=0, atol=1e-12)
    return files


def integration_metrics(c, xy, reference, u):
    """Repeat the phase test against a common reference, then check contour sensitivity."""
    k = np.arange(len(c.turns))
    sample = replace(c, xy=xy, radius=norm(xy), theta=np.arctan2(xy[:, 1], xy[:, 0]) % TAU)
    curve, coeff = reference
    distance, angle = project(xy, curve)
    s = np.unwrap(-angle)/TAU
    original = phase_detail(sample, k, s, coeff, u)
    f = original["independent"]
    local = phase_detail(replace(sample, freq=f), k, s, coeff, u)
    lag = s[56:]-s[:-56]
    result = dict(rate=f, halves=original["portions"], bounds=original["bounds"],
                  step_cycles=[original["min_step"], original["max_step"]],
                  saved_rate=c.freq, saved_rms_deg=original["marker_rms_deg"],
                  saved_reversals=original["existing"]["reversed_intervals"],
                  rms_deg=local["marker_rms_deg"], reversals=local["existing"]["reversed_intervals"],
                  events=local["events"], lag56_cycles=lag.tolist(), turns=c.turns.tolist(),
                  lag_check=original["lag_check"], **stats("reference", distance))
    if c.surface == 140:
        # The tight runs have periods near 55.7 returns. Check the common
        # two-circuit discrepancy independently of the single-circuit test.
        pc = section_rate(xy, k)[2]
        result["lag111"] = passage_check(s, pc, c.turns, 111, 2)
        result["lag111"]["above_indices"] = np.flatnonzero(s[111:]-s[:-111] > 2).tolist()
    # Pool early and late windows measured outward from each launch.
    events = np.array(local["events"])
    elapsed = abs(np.interp(events[:, 0], k, c.turns))
    for name, mask in [("early", abs(c.turns) < 150), ("late", abs(c.turns) >= 350)]:
        event_mask = elapsed < 150 if name == "early" else elapsed >= 350
        result[name] = dict(rms_deg=rms(events[event_mask, 3]), **stats("reference", distance[mask]),
                            **stats("vs_baseline", norm(xy[mask]-c.xy[mask])))
    checks, fitted, _ = phase_geometry(sample, u, k, 8, 48, k >= 0)
    result["refit"] = checks
    if fitted is not None:
        residual, parameter = project(xy, fitted)
        checks.update(stats("normal", residual))
        checks["reversals"] = pchip_lift(sample.phase(f), parameter)[0]["reversed_intervals"]
    return result


def integration_study(ds, out, u):
    from illiad.poincare import pack_plane

    files = integration_traces(ds, out)
    runs = {}
    major = read_manifest(ds.paths.ancestors[0])["configuration"]["GEOMETRY"]["RMAJOR_M"]
    for c in ds.charts(9., [140, 105]):
        if c.lobe != 0:
            continue
        k = np.arange(len(c.turns))
        np.testing.assert_allclose(c.turns, -499.825+3*k, atol=1e-12, rtol=0)
        _, curve, coeff = phase_geometry(c, u, k, 8, 48, k >= 0)
        dop = []
        for path in files[f"S{c.surface}_DOP853_100"]:
            with np.load(path) as data:
                dop.append(data["xyz"])
        for key, paths in files.items():
            if not key.startswith(f"S{c.surface}_"):
                continue
            traces, info = [], []
            for path in paths:
                with np.load(path) as data:
                    traces.append(data["xyz"])
                    info.append(json.loads(str(data["info"])))
            forward, reverse = traces
            polar = pack_plane([np.vstack((reverse[8, ::-1], forward[8]))], major)[0].T
            xy = _xy(polar)[::3]-c.center
            if info[0]["spec"]["factor"] == 1:
                np.testing.assert_allclose(xy, c.xy, atol=1e-13, rtol=0)
            row = integration_metrics(c, xy, (curve, coeff), u)
            # Matched XYZ comparisons over all planes, independent of the contour and clock.
            if info[0]["spec"]["method"] == "LSODA":
                delta = 1000*norm(np.array(traces)-dop)
                row["vs_dop_mm"] = dict(early=rms(delta[:, :, :150]), late=rms(delta[:, :, -150:]),
                                        per_spin=np.sqrt(np.mean(delta**2, axis=1)).tolist())
            runs[key] = dict(row, directions=info, seconds=sum(d["seconds"] for d in info))
    return dict(profile=str(ds.paths.directory), resolution=len(u), runs=runs)


def integration_figures(out, result):
    styles = {("LSODA", 1): ("#40516c", "-"), ("LSODA", 10): ("#c76416", "-"),
              ("LSODA", 100): ("#007967", "-"), ("DOP853", 100): ("#942770", "--")}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.9))
    drift, panels = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for col, surface in enumerate((140, 105)):
        top, bottom = axes[:, col]
        panel = panels[col]
        top.axhline(0, color=".65", lw=.8)
        if surface == 140:
            bottom.axhline(1, color=".35", ls=":", lw=1.4)
        for run in result["runs"].values():
            spec = run["directions"][0]["spec"]
            if spec["surface"] != surface:
                continue
            method, factor = spec["method"], spec["factor"]
            color, style = styles[method, factor]
            label = f"{method} {factor}×"
            turns = np.array(run["turns"])
            k, _, _, residual = np.array(run["events"]).T
            top.scatter(np.interp(k, np.arange(len(turns)), turns), residual,
                        s=8, color=color, alpha=.7, lw=0)
            bottom.plot((turns[:-56]+turns[56:])/2, run["lag56_cycles"],
                        style, color=color, lw=1.3, label=label)
            if "vs_dop_mm" in run:
                forward, reverse = run["vs_dop_mm"]["per_spin"]
                for sign, values in [(1, forward), (-1, reverse)]:
                    panel.semilogy(sign*(np.arange(500)+.5), values, color=color, lw=1.1,
                                   label=label if sign == 1 else None)
        for ax in (top, bottom, panel):
            ax.axvline(0, color=".65", lw=.8, ls=":")
            ax.set_xlim(-500, 500)
            ax.grid(alpha=.16)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in (top, panel):
            ax.set_title("S140   ·   outer" if col == 0 else "S105   ·   control", loc="left")
        top.set_xlabel("Toroidal turns at marker passage")
        bottom.set_xlabel("Toroidal turns at interval midpoint")
        panel.set_xlabel("Signed toroidal turns from launch")
    axes[0, 0].set_ylabel("Marker residual (°)")
    axes[1, 0].set_ylabel("Chord cycles in 56 returns")
    panels[0].set_ylabel("RMS separation from DOP853 (mm)")
    for picture, legend_ax, title, name in [
            (fig, axes[1, 0], "Timing and winding at 9°  ·  lobe 0", "phase"),
            (drift, panels[0], "Matched crossings across 360 planes  ·  DOP853 at 100×", "separation")]:
        picture.suptitle(title, x=.04, ha="left", fontsize=14, weight="bold")
        picture.legend(*legend_ax.get_legend_handles_labels(), loc="upper center",
                       bbox_to_anchor=(.5, .92 if picture is fig else .89), ncol=4, frameon=False)
        picture.tight_layout(rect=(0, 0, 1, .88 if picture is fig else .83))
        picture.savefig(out/f"{name}.png", dpi=175)
        plt.close(picture)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     epilog="Use a completed v2 BIG_MESH + STRAIGHT_ANGLE profile. "
                                     "Substitutions write to OUT/substitutions and skip frequency refinement.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--integration", action="store_true",
                       help="Retrace 500 spins each way on S140 and S105, reusing OUT/integration traces")
    modes.add_argument("--phase", action="store_true",
                       help="Audit saved IOTA3 return clocks and chord fits. Writes OUT/phase")
    modes.add_argument("--ordering", action="store_true",
                       help="Fixed 9° IOTA3 lobe-0 check (105, 139, 140). Writes OUT/ordering")
    modes.add_argument("--substitutions", action="store_true",
                        help="Compare geometric Cartesian fits and PCHIP using fixed saved phases")
    parser.add_argument("--root", default="output")
    parser.add_argument("--dataset", default="I3_veryFine_500spins_209lines_30workers")
    parser.add_argument("--profile", default="TEST_PROFILE5_1reg5_idk3_64NTHETA")
    parser.add_argument("--out", default="output/island_surface_study")
    parser.add_argument("--planes", type=float, nargs="+", default=[9, 90, 180])
    parser.add_argument("--surfaces", type=int, nargs="+", default=[105, 96, 87, 139, 140],
                        help="Island launch indices, inner first and outer last for figure panels")
    parser.add_argument("--modes", type=int, nargs="+", default=[24, 48])
    parser.add_argument("--reg", type=float, nargs="+", default=[1e-6, 1e-8])
    parser.add_argument("--sl", type=int, nargs="+", default=[8, 12, 16, 24])
    parser.add_argument("--ntheta", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--angular", type=int, nargs="+", default=[4, 8, 16, 24])
    parser.add_argument("--sl-reg", type=float, default=1e-8)
    parser.add_argument("--tol", type=float, default=.03)
    parser.add_argument("--resolution", type=int, default=4096)
    args = parser.parse_args()
    if min(args.modes+args.sl+args.angular+args.ntheta) < 1 or args.resolution < 2048:
        parser.error("Use positive orders/counts and resolution >= 2048")
    if not np.isfinite([*args.reg, args.sl_reg, args.tol]).all() or min(*args.reg, args.sl_reg) < 0 or args.tol <= 0:
        parser.error("Use finite nonnegative penalties and a positive tolerance")
    if args.integration:
        args.planes, args.surfaces = [9.], [140, 105]
    elif args.phase:
        args.planes, args.surfaces = [9., 90., 180.], [105, 96, 87, 139, 140]
    elif args.ordering:
        args.planes, args.surfaces = [9.], [105, 139, 140]
    start = perf_counter()
    ds = Dataset(args)
    out = Path(args.out)
    if args.integration:
        out /= "integration"
    elif args.phase:
        out /= "phase"
    elif args.ordering:
        out /= "ordering"
    elif args.substitutions:
        out /= "substitutions"
    if (out.resolve().is_relative_to(ds.paths.ancestors[0].directory.resolve()) or
            any((parent/"manifest.json").is_file() for parent in [out, *out.resolve().parents])):
        parser.error("Choose an output location outside the magnetic stage")
    out.mkdir(parents=True, exist_ok=True)
    u = grid(args.resolution)
    if args.integration:
        result = integration_study(ds, out, u)
    elif args.phase:
        result = phase_study(ds, u)
    else:
        result, pictures = ordering_study(ds, u) if args.ordering else study(args, ds, u)
    result["numerical_s"] = perf_counter()-start
    print("Numerical seconds", result["numerical_s"], flush=True)
    if args.integration:
        integration_figures(out, result)
    elif args.phase:
        phase_figures(out, result)
    elif args.ordering:
        ordering_figure(out, pictures)
    elif args.substitutions:
        substitution_figure(args, out, u, result, pictures)
    else:
        figures(args, out, u, result, pictures)
    result["including_plots_s"] = perf_counter()-start
    (out/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False, default=lambda v: v.item())+"\n")
    print("Seconds including plotting", result["including_plots_s"])


if __name__ == "__main__":
    main()
