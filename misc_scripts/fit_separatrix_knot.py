"""Fit a single-plane candidate separatrix without tracing or loading a B field.

Run from the repository root: python -m misc_scripts.fit_separatrix_knot --help
The model and its limitations are described in docs/separatrix_knot_fit.md.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as PlotPath
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares, linear_sum_assignment

TAU = 2 * np.pi


def fourier(u, modes, derivative=0):
    u = np.asarray(u)
    k = np.arange(1, modes + 1)
    out = np.empty(u.shape + (2 * modes + 1,))
    out[..., 0] = 1 if derivative == 0 else 0
    out[..., 1::2] = np.cos(u[..., None] * k + derivative*np.pi/2) * k**derivative
    out[..., 2::2] = np.sin(u[..., None] * k + derivative*np.pi/2) * k**derivative
    return out


def polar(xy):
    return np.arctan2(xy[..., 1], xy[..., 0]), np.linalg.norm(xy, axis=-1)


def xy_from_polar(theta, radius):
    return radius[..., None] * np.stack((np.cos(theta), np.sin(theta)), axis=-1)


def angular_weights(xy, origin):
    """Periodic angular-cell weights; total weight is one per contour."""
    theta = polar(xy - origin)[0] % TAU
    unique, inverse, counts = np.unique(theta, return_inverse=True, return_counts=True)
    gaps = np.diff(np.r_[unique, unique[0] + TAU])
    return ((gaps + np.roll(gaps, 1)) / (2*TAU) / counts)[inverse]


def angular_gap(xy, origin):
    theta = np.sort(polar(xy-origin)[0] % TAU)
    return np.diff(np.r_[theta, theta[0]+TAU]).max()


def read_plane(path):
    saved = np.load(path, allow_pickle=False)
    if saved.ndim != 3 or saved.shape[1] != 2:
        raise ValueError('Expected saved Poincare shape (surface, 2, crossing), with theta then radius')
    surfaces = []
    for theta, radius in saved:
        finite = np.isfinite(theta) & np.isfinite(radius)
        indices = np.flatnonzero(finite)
        if len(indices) and np.any(np.diff(indices) != 1):
            raise ValueError('Interior missing crossings prevent reliable island striding')
        surfaces.append(xy_from_polar(theta[finite], radius[finite]))
    return surfaces


def island_groups(xy, axis, m):
    """Require m separated angular lobes in the saved transit ordering.

    The stride does not infer dynamics or change the saved crossing order.
    Reject overlapping lobes, including a mistaken multiple of the true m.
    """
    if len(xy) < 12*m:
        return None
    groups = [xy[k::m] for k in range(m)]
    centres = np.array([p.mean(axis=0) for p in groups])
    angles = polar(centres-axis)[0] % TAU
    order = np.argsort(angles)
    centres, angles = centres[order], angles[order]
    groups = [groups[k] for k in order]
    intervals = []
    for angle, group in zip(angles, groups):
        delta = np.angle(np.exp(1j*(polar(group-axis)[0]-angle)))
        if np.ptp(delta) >= np.pi:
            return None
        intervals.append([angle + delta.min(), angle + delta.max()])
    intervals = np.array(intervals)
    if np.any(intervals[:, 1] >= np.r_[intervals[1:, 0], intervals[0, 0]+TAU]):
        return None
    return groups, centres


def select_surfaces(surfaces, axis, m, inner=None, outer=None, islands=None, axis_surface=None):
    chains = {i: group for i, p in enumerate(surfaces)
              if (group := island_groups(p, axis, m)) is not None}
    if not chains:
        raise ValueError(f'No resolved {m}-island chain found; check m and saved transit order')
    blocks = np.split(np.array(sorted(chains)), np.flatnonzero(np.diff(sorted(chains)) != 1)+1)
    if len(blocks) > 1:
        if not islands:
            raise ValueError('Multiple island bands found; specify --island-surfaces to select one')
        blocks = [b for b in blocks if islands[0] in b]
    block = blocks[0]
    chains = {int(i): chains[i] for i in block}
    size = {i: np.mean([np.linalg.norm(p-c, axis=1).mean()
                       for p, c in zip(groups, centres)])
            for i, (groups, centres) in chains.items()}
    axis_surface = min(size, key=size.get) if axis_surface is None else axis_surface
    islands = [max(size, key=size.get)] if islands is None else islands
    if axis_surface not in chains or any(i not in chains for i in islands):
        raise ValueError('Island and island-axis surfaces must belong to the selected island band')
    # Repository launch order is normally outer to inner; use measured radii
    # instead of assuming that index ordering for the two regular bounds.
    reference_radius = np.linalg.norm(chains[axis_surface][1]-axis, axis=1).mean()
    regular = {i: np.linalg.norm(p-axis, axis=1).mean() for i, p in enumerate(surfaces)
               if i not in chains and len(p) >= 36 and angular_gap(p, axis) < np.pi/2}
    smaller = [i for i, radius in regular.items() if radius < reference_radius]
    larger = [i for i, radius in regular.items() if radius > reference_radius]
    if inner is None:
        if not smaller:
            raise ValueError('No adequately sampled inner regular bound found')
        inner = max(smaller, key=regular.get)
    if outer is None:
        if not larger:
            raise ValueError('No adequately sampled outer regular bound found')
        outer = min(larger, key=regular.get)
    if inner not in regular or outer not in regular or not regular[inner] < reference_radius < regular[outer]:
        raise ValueError('Inner/outer selections must be resolved regular surfaces bracketing the islands')
    return inner, outer, list(dict.fromkeys(islands)), axis_surface, chains


def make_phase(o_xy, axis, modes):
    """Initial Fourier map u(theta), exactly anchored at the O-point angles."""
    angles, radii = polar(o_xy-axis)
    order = np.argsort(angles % TAU)
    angles, radii = angles[order] % TAU, radii[order]
    m = len(angles)
    u_o = TAU*np.arange(m)/m
    coefficients = np.zeros(2*modes+1)
    initial_modes = (m-1)//2 if m % 2 else m//2
    if modes < initial_modes:
        raise ValueError('Too few modes to anchor the O-point angles')
    coefficients[:2*initial_modes+1] = np.linalg.lstsq(
        fourier(angles, initial_modes), u_o-angles, rcond=None)[0]
    theta = np.linspace(0, TAU, 4096, endpoint=False)
    if np.min(1 + fourier(theta, modes, 1) @ coefficients) <= 0.05:
        raise ValueError('O-point angle map folds or nearly folds; this simple polar model is unsuitable')
    return coefficients, null_space(fourier(angles, modes)), u_o, radii, o_xy[order]


def fit_model(surfaces, axis, o_xy, inner, outer, islands, axis_surface, chains,
              modes=4, regularization=1e-4, bound_weight=10., o_sigma=None):
    """Fit H=((r-C(u))/A(u))**2-cos(m*u/2)**2, with H(O)=-1.

    C and log(A/scale) are Fourier series. Exact linear constraints on C
    enforce the O-point radii; a fitted monotone Fourier phase map enforces
    their angles. With o_sigma, the anchors can move under a Cartesian prior,
    bounded to three uncertainty scales per coordinate. Each saved surface
    has its own fitted invariant level.
    """
    m = len(o_xy)
    order = np.argsort(polar(o_xy-axis)[0] % TAU)
    if o_sigma is not None:
        o_sigma = np.asarray(o_sigma, dtype=float)
        if o_sigma.shape != (m,) or not np.isfinite(o_sigma).all() or np.any(o_sigma <= 0):
            raise ValueError('O-point uncertainties must be m positive finite distances')
        o_sigma = o_sigma[order]
    phase_base, phase_free, u_o, r_o, o_xy = make_phase(o_xy, axis, modes)
    ncoef = 2*modes+1
    if ncoef < m:
        raise ValueError('Need 2*modes+1 >= m to enforce all O-point radii')
    scale = float(r_o.mean())
    anchors = fourier(u_o, modes)
    particular = np.linalg.lstsq(anchors, r_o/scale, rcond=None)[0]
    free = null_space(anchors)
    nf = free.shape[1]
    npf = phase_free.shape[1]
    indices = list(dict.fromkeys([inner, outer, *islands, axis_surface]))
    data = []
    for index in indices:
        if index in (inner, outer):
            groups, centres = [surfaces[index]], [axis]
        else:
            groups, centres = chains[index]
        xy = np.concatenate(groups)
        weights = np.concatenate([angular_weights(p, c)/len(groups) for p, c in zip(groups, centres)])
        theta, r = polar(xy-axis)
        theta %= TAU
        data.append((theta, fourier(theta, modes), r/scale, np.sqrt(weights)))
    check_u = np.linspace(0, TAU, 1024, endpoint=False)
    check = fourier(check_u, modes)
    check_derivative = fourier(check_u, modes, 1)
    penalty = np.r_[0, np.repeat(np.arange(1, modes+1)**2, 2)]
    # Dimensionless width estimate from the selected regular bounds.
    width = max((np.linalg.norm(surfaces[outer]-axis, axis=1).mean()
                 - np.linalg.norm(surfaces[inner]-axis, axis=1).mean())/(2*scale), .05)
    x0 = np.r_[np.zeros(nf), np.log(width), np.zeros(ncoef-1), np.zeros(npf),
               [.1 if i in (inner, outer) else -.3 for i in indices]]
    low = np.r_[np.full(nf, -np.inf), -8., np.full(ncoef-1, -3.), np.full(npf, -np.inf),
                [1e-6 if i in (inner, outer) else -.999999 for i in indices]]
    high = np.r_[np.full(nf, np.inf), 2., np.full(ncoef-1, 3.), np.full(npf, np.inf),
                 [100. if i in (inner, outer) else -1e-6 for i in indices]]
    level_start = nf+ncoef+npf
    o_start = level_start+len(indices)
    original_angles = polar(o_xy-axis)[0] % TAU
    if o_sigma is not None:
        x0 = np.r_[x0, np.zeros(2*m)]
        low = np.r_[low, np.full(2*m, -3.)]
        high = np.r_[high, np.full(2*m, 3.)]
    anchor_inverse = np.linalg.pinv(anchors)

    def fitted_o_points(x):
        return o_xy if o_sigma is None else o_xy+o_sigma[:, None]*x[o_start:].reshape(m, 2)

    def unpack(x):
        centre = particular+free@x[:nf]
        phase = phase_base+phase_free@x[nf+ncoef:level_start]
        if o_sigma is not None:
            angles, radii = polar(fitted_o_points(x)-axis)
            angles = original_angles+np.angle(np.exp(1j*(angles-original_angles)))
            centre = anchor_inverse@(radii/scale)+free@x[:nf]
            design = fourier(angles, modes)
            # Smooth projection onto moving anchors avoids a changing null-space
            # basis while retaining the original number of free phase parameters.
            phase = phase+np.linalg.lstsq(design, u_o-angles-design@phase, rcond=None)[0]
        return centre, x[nf:nf+ncoef], phase, x[level_start:o_start]

    def residual(x):
        c, a, phase, levels = unpack(x)
        result = []
        for index, (theta, phase_design, r, weight), level in zip(indices, data, levels):
            u = theta+phase_design@phase
            design, cosine2 = fourier(u, modes), np.cos(m*u/2)**2
            centre, width = design@c, np.exp(design@a)
            h = ((r-centre)/width)**2 - cosine2
            result.append(weight*(h-level))
            half_width = width*np.sqrt(cosine2)
            violation = (r-centre+half_width if index == inner else
                         centre+half_width-r if index == outer else
                         np.abs(r-centre)-half_width)
            result.append(bound_weight*weight*np.maximum(violation, 0)/width)
            # Keep regular bounds on their assigned radial side.
            if index == inner:
                result.append(10*weight*np.maximum(r-centre, 0))
            elif index == outer:
                result.append(10*weight*np.maximum(centre-r, 0))
        # Penalize Fourier curvature and invalid negative separatrix radii.
        result.extend([np.sqrt(regularization)*penalty*c,
                       np.sqrt(regularization)*penalty*a,
                       np.sqrt(regularization)*penalty*phase,
                       100/np.sqrt(len(check))*np.minimum(1+check_derivative@phase-.05, 0),
                       10/np.sqrt(len(check))*np.minimum(
                           check@c - np.exp(check@a)*np.abs(np.cos(m*check_u/2)) - .001, 0)])
        if o_sigma is not None:
            result.append(x[o_start:])
        return np.concatenate(result)

    fit = least_squares(residual, x0, bounds=(low, high), max_nfev=600,
                        ftol=1e-9, xtol=1e-9, gtol=1e-9)
    if not fit.success:
        raise ValueError(f'Fit did not converge: {fit.message}')
    c, a, phase, levels = unpack(fit.x)
    dense = np.linspace(0, TAU, 16385)
    if np.min(1+fourier(dense, modes, 1)@phase) <= 0:
        raise ValueError('Fitted angular map folds; reduce modes or increase regularization')
    if np.min(check@c - np.exp(check@a)*np.abs(np.cos(m*check_u/2))) <= 0:
        raise ValueError('Candidate crosses the magnetic axis; annular model is invalid')
    diagnostics = []
    for index, (theta, phase_design, r, weight), level in zip(indices, data, levels):
        u = theta+phase_design@phase
        design, cosine2 = fourier(u, modes), np.cos(m*u/2)**2
        centre, width = design@c, np.exp(design@a)
        h = ((r-centre)/width)**2-cosine2
        allowed = cosine2+level
        dr = np.abs(r-centre)-width*np.sqrt(np.maximum(allowed, 0))
        violations = ((h <= 0) | (r >= centre) if index == inner else
                      (h <= 0) | (r <= centre) if index == outer else h >= 0)
        half_width = width*np.sqrt(cosine2)
        side_error = np.maximum(r-centre+half_width if index == inner else
                                centre+half_width-r if index == outer else
                                np.abs(r-centre)-half_width, 0)*scale*1000
        diagnostics.append(dict(surface=index, level=float(level),
                                invariant_rms=float(np.sqrt(np.sum(weight**2*(h-level)**2))),
                                radial_rms_mm=float(scale*1000*np.sqrt(np.sum(weight**2*dr**2))),
                                forbidden_angle_fraction=float(np.mean(allowed < 0)),
                                separatrix_side_violation_fraction=float(np.mean(violations)),
                                max_separatrix_side_error_mm=float(side_error.max())))
    return dict(m=m, scale=scale, centre_coefficients=c*scale,
                log_width_coefficients=a, phase_coefficients=phase, axis=axis,
                o_points=fitted_o_points(fit.x), o_point_estimates=o_xy,
                o_point_uncertainty_m=np.zeros(m) if o_sigma is None else o_sigma,
                levels=levels, surface_indices=np.array(indices),
                diagnostics=diagnostics, evaluations=int(fit.nfev), cost=float(fit.cost))


def evaluate(model, u):
    modes = (len(model['centre_coefficients'])-1)//2
    design = fourier(u, modes)
    phase = model['phase_coefficients']
    theta_grid = np.linspace(0, TAU, 32769)
    u_grid = theta_grid+fourier(theta_grid, (len(phase)-1)//2)@phase
    turns = np.floor((u-u_grid[0])/TAU)
    theta = np.interp(u-turns*TAU, u_grid, theta_grid)+turns*TAU
    return (theta, design@model['centre_coefficients'],
            model['scale']*np.exp(design@model['log_width_coefficients']))


def knot_curves(model, samples=4097):
    """One twice-winding curve for odd m; two once-winding curves for even m."""
    m = model['m']
    u = np.linspace(0, 2*TAU if m % 2 else TAU, samples)
    theta, centre, width = evaluate(model, u)
    signs = [1] if m % 2 else [1, -1]
    return np.array([model['axis'] + xy_from_polar(theta, centre+s*width*np.cos(m*u/2))
                     for s in signs])


def ordered_boundary(points, origin):
    """Closed straight-segment boundary through saved points, with no curve fit.

    Assumes a resolved contour star-shaped about its own reference centre.
    Transit order is not contour order; callers must first split island lobes.
    """
    points = np.unique(points, axis=0)
    if len(points) < 3:
        raise ValueError('A raw boundary needs at least three distinct points')
    points = points[np.argsort(polar(points-origin)[0])]
    return np.vstack((points, points[0]))


def polyline_metrics(curve, boundary, keep_inside):
    """Euclidean segment distances and contacts, independent of H_eff.

    Both inputs are closed polylines. Incursion depth is sampled at candidate
    vertices; intersections and minimum distance consider whole segments.
    Contact counts are segment pairs, not unique transverse crossings.
    """
    a, b = boundary[:-1], boundary[1:]
    w = b-a
    ww = np.sum(w*w, axis=1)
    if np.any(ww == 0):
        raise ValueError('Boundary contains a zero-length segment')
    nearest, minimum2, contacts = [], np.inf, 0

    def cross(x, y):
        return x[..., 0]*y[..., 1]-x[..., 1]*y[..., 0]

    for start in range(0, len(curve)-1, 128):
        p = curve[start:min(start+128, len(curve)-1), None, :]
        q = curve[start+1:min(start+129, len(curve)), None, :]
        v = q-p
        vv = np.sum(v*v, axis=-1)
        # Endpoint-to-segment distances in both directions give the exact
        # distance between disjoint line segments in two dimensions.
        dp = p-a - np.clip(np.sum((p-a)*w, axis=-1)/ww, 0, 1)[..., None]*w
        dq = q-a - np.clip(np.sum((q-a)*w, axis=-1)/ww, 0, 1)[..., None]*w
        da = a-p - np.clip(np.sum((a-p)*v, axis=-1)/np.maximum(vv, 1e-300), 0, 1)[..., None]*v
        db = b-p - np.clip(np.sum((b-p)*v, axis=-1)/np.maximum(vv, 1e-300), 0, 1)[..., None]*v
        dp2 = np.sum(dp*dp, axis=-1)
        nearest.extend(np.sqrt(dp2.min(axis=1)))
        minimum2 = min(minimum2, dp2.min(), *(np.sum(d*d, axis=-1).min() for d in (dq, da, db)))
        o1, o2 = cross(v, a-p), cross(v, b-p)
        o3, o4 = cross(w, p-a), cross(w, q-a)
        # Includes endpoint contacts and collinear overlap, with a roundoff
        # tolerance in area units. Bounding boxes reject collinear gaps.
        tol = 1e-14
        hit = (((o1 <= tol) & (o2 >= -tol)) | ((o2 <= tol) & (o1 >= -tol)))
        hit &= (((o3 <= tol) & (o4 >= -tol)) | ((o4 <= tol) & (o3 >= -tol)))
        hit &= np.all(np.maximum(np.minimum(p, q), np.minimum(a, b))
                      <= np.minimum(np.maximum(p, q), np.maximum(a, b))+1e-12, axis=-1)
        contacts += int(hit.sum())
    distance = np.asarray(nearest)
    inside = PlotPath(boundary, closed=True).contains_points(curve[:-1])
    wrong = ((~inside) if keep_inside else inside) & (distance > 1e-12)
    return dict(intersecting_segment_pairs=contacts,
                minimum_distance_mm=0. if contacts else float(np.sqrt(minimum2)*1000),
                candidate_vertex_violation_fraction=float(np.mean(wrong)),
                max_candidate_vertex_violation_mm=float(np.max(np.where(wrong, distance, 0))*1000))


def raw_boundary_diagnostics(curves, surfaces, axis, inner, outer, islands, chains, o_points):
    records, arrays = [], {}
    for index in dict.fromkeys([inner, outer, *islands]):
        groups, centres = ([surfaces[index]], [axis]) if index in (inner, outer) else chains[index]
        if index not in (inner, outer):
            rows, columns = linear_sum_assignment(np.linalg.norm(
                np.asarray(centres)[:, None, :]-np.asarray(o_points)[None, :, :], axis=-1))
            centres = np.asarray(o_points)[columns[np.argsort(rows)]]
        for lobe, (points, centre) in enumerate(zip(groups, centres)):
            boundary = ordered_boundary(points, centre)
            arrays[f'raw_boundary_{index}_lobe_{lobe}_xy'] = boundary
            gap = float(np.rad2deg(angular_gap(points, centre)))
            chord = float(np.linalg.norm(np.diff(boundary, axis=0), axis=1).max())
            extent = float(np.linalg.norm(np.ptp(points, axis=0)))
            # A long jump may be missing data or failure of angular ordering
            # on a non-star-shaped loop. Do not report it as a real boundary.
            resolved = gap < 90 and chord < .25*extent
            for branch, curve in enumerate(curves):
                records.append(dict(surface=int(index), lobe=lobe, branch=branch,
                                    role='inner' if index == inner else 'outer' if index == outer else 'island',
                                    geometry_status='checked' if resolved else 'unresolved',
                                    reason=None if resolved else 'Angular gap >=90 degrees or chord >=25% of bounding-box diagonal; raw contour ordering or sampling is inadequate.',
                                    ordering_origin_xy=np.asarray(centre).tolist(),
                                    saved_point_count=len(points),
                                    max_angular_gap_deg=gap, max_chord_mm=chord*1000,
                                    **(polyline_metrics(curve, boundary, keep_inside=index == outer)
                                       if resolved else {})))
    return records, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', default='IOTA3_1000sp_atol1e-9')
    parser.add_argument('--phi', type=int, default=180, help='Saved computational phi in degrees, 1..360')
    parser.add_argument('--subanalysis', default='separatrix_knot_test')
    parser.add_argument('--m', type=int, default=3, help='Number of islands on this plane')
    parser.add_argument('--modes', type=int, default=4, help='Fourier modes for centre, log width and angular map')
    parser.add_argument('--regularization', type=float, default=1e-4)
    parser.add_argument('--bound-weight', type=float, default=10.,
                        help='Penalty weight for crossing the selected bounding surfaces')
    parser.add_argument('--inner-surface', type=int)
    parser.add_argument('--outer-surface', type=int)
    parser.add_argument('--island-surfaces', type=int, nargs='+')
    parser.add_argument('--island-axis-surface', type=int)
    parser.add_argument('--magnetic-axis', type=float, nargs=2, metavar=('X', 'Z'),
                        help='Override axis in metres: X=R-R0, Z')
    o_source = parser.add_mutually_exclusive_group()
    o_source.add_argument('--o-points', type=Path,
                        help='JSON list of m [R-R0, Z] O-point coordinates in metres')
    o_source.add_argument('--straight-angle-subanalysis',
                        help='Use data/<subanalysis>/straight_angle fits to correct the O-points')
    parser.add_argument('--o-point-loops', type=int, default=5,
                        help='Maximum smallest nested loops per O-point extrapolation (>=3)')
    parser.add_argument('--o-point-uncertainty-floor-mm', type=float, default=.05,
                        help='Minimum O-point prior scale in mm; not a confidence interval')
    args = parser.parse_args()
    if args.m < 2 or args.modes < 1 or not 1 <= args.phi <= 360:
        parser.error('Require m>=2, modes>=1, and phi in 1..360')
    if not np.isfinite(args.regularization) or args.regularization < 0:
        parser.error('regularization must be finite and nonnegative')
    if not np.isfinite(args.bound_weight) or args.bound_weight < 0:
        parser.error('bound-weight must be finite and nonnegative')
    if (args.o_point_loops < 3 or not np.isfinite(args.o_point_uncertainty_floor_mm)
            or args.o_point_uncertainty_floor_mm <= 0):
        parser.error('Require o-point-loops>=3 and a positive finite uncertainty floor')
    for value in (args.analysis, args.subanalysis, *([args.straight_angle_subanalysis]
                                                   if args.straight_angle_subanalysis is not None else [])):
        if not value or Path(value).is_absolute() or '..' in Path(value).parts or value == '.':
            parser.error('analysis and subanalysis must be nonempty relative paths without ..')
    root = Path('output')/args.analysis
    data_dir, plot_dir = root/'data'/args.subanalysis, root/'plots'/args.subanalysis
    stem = f'separatrix_phi{args.phi:03d}'
    #targets = [data_dir/f'{stem}.npz', data_dir/f'{stem}.json', plot_dir/f'{stem}.png', plot_dir/f'{stem}.pdf']
    targets = [data_dir/f'{stem}.npz', data_dir/f'{stem}.json', plot_dir/f'{stem}.png']
    if any(p.exists() for p in targets):
        raise FileExistsError('Output already exists; choose a fresh --subanalysis')
    source = root/'data/Poincare'/f'Poincare_{args.phi:03d}.npy'
    surfaces = read_plane(source)
    if not len(surfaces[-1]) and args.magnetic_axis is None:
        raise ValueError('Last saved surface has no magnetic-axis samples; supply --magnetic-axis')
    axis = np.asarray(args.magnetic_axis) if args.magnetic_axis is not None else surfaces[-1].mean(axis=0)
    if not np.isfinite(axis).all():
        raise ValueError('Magnetic axis must be finite')
    inner, outer, islands, axis_surface, chains = select_surfaces(
        surfaces, axis, args.m, args.inner_surface, args.outer_surface,
        args.island_surfaces, args.island_axis_surface)
    o_xy = (np.asarray(json.loads(args.o_points.read_text()), dtype=float) if args.o_points
            else chains[axis_surface][1])
    centroid_o_xy = chains[axis_surface][1]
    o_sigma = None
    o_report = dict(method='supplied' if args.o_points else 'smallest_loop_centroid')
    if args.straight_angle_subanalysis:
        from misc_scripts.island_o_points import straight_angle_o_points
        coordinate_path = (root/'data'/args.straight_angle_subanalysis/'straight_angle'
                           /f'Coordinates_{args.phi:03d}.npz')
        o_xy, o_sigma, o_report = straight_angle_o_points(
            coordinate_path, args.phi, chains, centroid_o_xy, args.o_point_loops,
            args.o_point_uncertainty_floor_mm/1000)
        print('O-point corrections from centroid [mm]:',
              (1000*np.linalg.norm(o_xy-centroid_o_xy, axis=1)).tolist(), flush=True)
    if o_xy.shape != (args.m, 2) or not np.isfinite(o_xy).all() or np.any(np.linalg.norm(o_xy-axis, axis=1) == 0):
        raise ValueError('O-points must be m finite [R-R0, Z] pairs distinct from the magnetic axis')
    print(f'phi={args.phi}: inner={inner}, outer={outer}, islands={islands}, island-axis={axis_surface}', flush=True)
    model = fit_model(surfaces, axis, o_xy, inner, outer, islands, axis_surface,
                      chains, args.modes, args.regularization, args.bound_weight, o_sigma=o_sigma)
    curves = knot_curves(model)
    raw_diagnostics, raw_boundaries = raw_boundary_diagnostics(
        curves, surfaces, axis, inner, outer, islands, chains, model['o_points'])
    u_x = (2*np.arange(args.m)+1)*np.pi/args.m
    theta_x, radius_x, _ = evaluate(model, u_x)
    x_xy = axis + xy_from_polar(theta_x, radius_x)
    warnings = []
    if args.straight_angle_subanalysis:
        warnings.append('O-points are zero-area extrapolations with sensitivity-based priors, not solved periodic orbits.')
    elif not args.o_points:
        warnings.append('O-points are means of smallest saved island loops, not solved periodic orbits.')
    if args.magnetic_axis is None:
        warnings.append('Magnetic axis is the mean of the last saved surface, not a solved periodic orbit.')
    if any(d['separatrix_side_violation_fraction'] > 0 for d in model['diagnostics']):
        warnings.append('Some saved points fall on the wrong side of the candidate separatrix; inspect diagnostics.')
    if any(d['forbidden_angle_fraction'] > 0 for d in model['diagnostics']):
        warnings.append('Some island points lie outside the angular extent of their fitted model level.')
    if any(d.get('intersecting_segment_pairs') for d in raw_diagnostics):
        warnings.append('Candidate intersects straight-segment boundaries built from saved Poincare points.')
    if any(d['geometry_status'] == 'unresolved' for d in raw_diagnostics):
        warnings.append('Some raw contours have unresolved sampling or angular ordering; their polygon distance/intersection checks are omitted.')
    report = dict(options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  source=str(source.resolve()), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  selection=dict(inner=inner, outer=outer, islands=islands, island_axis=axis_surface),
                  magnetic_axis_xy=axis.tolist(), o_points_xy=model['o_points'].tolist(),
                  o_point_correction=o_report, centroid_o_points_xy=centroid_o_xy.tolist(),
                  o_point_estimates_xy=model['o_point_estimates'].tolist(),
                  o_point_uncertainty_m=model['o_point_uncertainty_m'].tolist(),
                  o_point_fit_displacement_mm=(1000*np.linalg.norm(
                      model['o_points']-model['o_point_estimates'], axis=1)).tolist(),
                  candidate_x_points_xy=x_xy.tolist(), diagnostics=model['diagnostics'],
                  raw_boundary_diagnostics=raw_diagnostics,
                  boundary_reference='Saved Poincare points; no Fourier fits to reference surfaces. Geometric diagnostics use closed straight-segment contours, with island lobes ordered separately.',
                  evaluations=model['evaluations'], cost=model['cost'], warnings=warnings,
                  scope='Geometric effective invariant near one island chain; no field-line tracing, B-field constraint, or dynamical separatrix validation.')
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in model.items() if key not in ('diagnostics', 'evaluations', 'cost')}
    arrays.update(curves_xy=curves, x_points_xy=x_xy, centroid_o_points=centroid_o_xy)
    arrays.update(raw_boundaries)
    arrays.update({f'surface_{i}_xy': surfaces[i] for i in model['surface_indices']})
    np.savez(targets[0], **arrays)
    targets[1].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    fig, ax = plt.subplots(figsize=(8, 8), layout='constrained')
    for points in surfaces:
        if len(points):
            ax.scatter(*points.T, s=.4, color='0.8', alpha=.35, rasterized=True)
    #for i, color, label in [(inner, '#2878b5', 'Inner bound'), (outer, '#e58b22', 'Outer bound'),
    #                        *[(i, '#298c55', 'Island bound') for i in islands],
    #                        (axis_surface, '#8866aa', 'O-point reference')]:
    #    ax.scatter(*surfaces[i].T, s=3, color=color, label=f'{label}: {i}', rasterized=True)
    for k, curve in enumerate(curves):
        ax.plot(*curve.T, color='#c52b37', lw=1.6,
                label='Candidate separatrix' if k == 0 else None)
    ax.scatter(*axis, marker='+', color='black', s=100, lw=2, label='Magnetic axis', zorder=5)
    ax.scatter(*model['o_points'].T, marker='o', facecolor='white', edgecolor='#51287b', s=50,
               label='O-points' if args.o_points else 'Estimated O-points', zorder=5)
    if args.straight_angle_subanalysis:
        ax.scatter(*centroid_o_xy.T, marker='+', color='#8866aa', s=50,
                   label='Original centroid estimates', zorder=5)
    ax.scatter(*x_xy.T, marker='x', color='#c52b37', s=55, label='Candidate X-points', zorder=5)
    ax.set(aspect='equal', xlabel=r'$R-R_0$ [m]', ylabel='Z [m]',
           title=f'{args.analysis}\n'+rf'$\phi={args.phi}^\circ$, $m={args.m}$; Fourier torus-knot projection')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=.15)
    fig.savefig(targets[2], dpi=180)
    plt.close(fig)
    for diagnostic in model['diagnostics']:
        print(json.dumps(diagnostic))
    for diagnostic in raw_diagnostics:
        print('RAW BOUNDARY:', json.dumps(diagnostic))
    for warning in warnings:
        print('NOTE:', warning)
    print(f'Plot: {targets[2]}\nFit data: {targets[0]}\nReport: {targets[1]}')


if __name__ == '__main__':
    main()
