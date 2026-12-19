"""View saved v2 straight-angle magnetic coordinates in a fastplotlib scene."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgba

from illiad.stages import StagePaths
from illiad.visualization import _BACKGROUND, _graphics_figure, _vessel_lines, _write_png

if __package__:
    from .plot_straight_angle_wireframe import SavedWireframe, nested_chart_pairs, sample_flux_levels
else:
    from plot_straight_angle_wireframe import SavedWireframe, nested_chart_pairs, sample_flux_levels


FAMILIES = {
    "poloidal": ("#f6cc84", 0.90, 1.6),
    "toroidal": ("#71c5e0", 0.58, 1.25),
    "radial": ("#dd91ac", 0.72, 1.2),
    "field_aligned": ("#a0dfb4", 0.9, 1.8),
}
REGION_COLORS = {"nested": "#83cbe3", "islands": "#f4b37a"}
TOL = 1e-9


@dataclass
class Plane:
    phi: float
    angle: float
    psi: np.ndarray
    charts: dict
    rows: dict
    bands: dict


def select_planes(phis, phi_range, stride, nominal_gap):
    """Return saved indices in viewing order and a possible full-torus closure."""
    start, stop = phi_range if phi_range is not None else (min(phis), min(phis) + 360)
    span = stop - start
    if not np.isfinite([start, stop, span]).all() or abs(span) > 360:
        raise ValueError("--phi-range endpoints must be finite and at most 360° apart")
    if span < 0:
        span += 360
        if span == 0:
            span = 360
    delta = (phis - start) % 360
    delta[np.isclose(delta, 360, atol=TOL, rtol=0)] = 0
    order = [i for i in np.argsort(delta) if delta[i] <= span + TOL]
    if not order:
        raise ValueError("No saved planes in the requested range")
    angles = start + delta[order]
    gaps = np.diff(np.r_[angles, angles[0] + 360])
    if np.any(gaps <= TOL):
        raise ValueError("Saved toroidal planes contain duplicate angles")
    closed = span == 360 and len(angles) >= 3 and np.all(gaps <= nominal_gap + TOL)
    return list(zip(order, angles, strict=True)), list(range(0, len(order), stride)), closed


def region(q):
    return "nested" if q == 1 else "islands"


def xyz(rz, phi, major):
    angle = np.deg2rad(phi)
    radius = major + rz[..., 0]
    return np.stack((radius * np.cos(angle), -radius * np.sin(angle), rz[..., 1]), axis=-1)


def band_weight(plane, key, levels):
    surface = key[0]
    first, second = plane.psi[surface:surface + 2]
    if abs(second - first) <= 1e-12:
        return np.full_like(levels, np.nan)
    return (levels - first) / (second - first)


def blend(first, second, weight):
    return (1 - weight) * first + weight * second


def sample_curve(curve, theta):
    """Evaluate a sampled, periodic chart at straight angles in turns."""
    position = (theta % 1) * (len(curve) - 1)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, len(curve) - 1)
    return blend(curve[lower], curve[upper], (position - lower)[..., None])


def same_chart(a, b, *, match_reference=True):
    phase_delta = (a["phase_origin_rad"] - b["phase_origin_rad"] + np.pi) % (2*np.pi) - np.pi
    return (abs(phase_delta) <= TOL
            and np.isclose(a["iota_sl"], b["iota_sl"], atol=TOL, rtol=0)
            and (not match_reference or abs(a["reference_phi_deg"] - b["reference_phi_deg"]) <= TOL))


def compatible_band(first, second, key, angle_gap):
    """Follow return offsets and require the same saved phase gauge at both ends."""
    surface, q, offset = key
    first_pair = first.bands[key]
    turns = round((angle_gap - (second.phi - first.phi)) / 360)
    if turns and q > 1:
        # Lifting the destination by one geometric turn subtracts one forward
        # return index (with the trace sign) from its stored crossing index.
        directions = {np.sign(first.rows[k]["iota_sl"] * first.rows[k]["frequency_per_return"])
                      for k in first_pair}
        if len(directions) != 1 or 0 in directions:
            return None
        offset = int((offset + turns * directions.pop()) % q)
    destination = (surface, q, offset)
    if destination not in second.bands:
        return None
    for source_key, target_key in zip(first_pair, second.bands[destination], strict=True):
        a, b = first.rows[source_key], second.rows[target_key]
        if not same_chart(a, b, match_reference=source_key[-1] == target_key[-1]):
            return None
    return destination


def add_cross_section(layers, plane, levels, major, seeds, *, rings, radial):
    if rings:
        for key, curve in plane.charts.items():
            kind = region(key[1])
            psi = plane.psi[key[0]]
            if np.any(np.isclose(levels[kind], psi, atol=1e-12, rtol=0)):
                layers["poloidal", kind].append((xyz(curve, plane.angle, major), psi, np.linspace(0, 1, len(curve))))
    for key, (first_key, second_key) in plane.bands.items():
        kind = region(key[1])
        first, second = (plane.charts[k] for k in (first_key, second_key))
        if radial:
            spokes = np.stack((sample_curve(first, seeds[kind]), sample_curve(second, seeds[kind])), axis=1)
            radial_psi = plane.psi[key[0]:key[0] + 2]
            layers["radial", kind].extend((xyz(spoke, plane.angle, major), radial_psi, theta)
                                          for spoke, theta in zip(spokes, seeds[kind], strict=True))
        if rings:
            for level, weight in zip(levels[kind], band_weight(plane, key, levels[kind]), strict=True):
                if TOL < weight < 1 - TOL:
                    curve = xyz(blend(first, second, weight), plane.angle, major)
                    layers["poloidal", kind].append((curve, level, np.linspace(0, 1, len(curve))))


def display_angles(start, stop):
    return np.linspace(start, stop, int(np.ceil((stop - start) / 4)) + 1)


def add_toroidal(layers, chain, angles, levels, major, seeds, nominal_gap):
    gaps = np.diff(angles)
    if np.any(gaps > nominal_gap + TOL):
        return
    start, stop = chain[0], chain[-1]
    # Sweep a display interpolation in (R-R0, Z) at the real toroidal angles.
    phi = display_angles(angles[0], angles[-1])
    fraction = (phi - angles[0]) / (angles[-1] - angles[0])
    for key, first_pair in start.bands.items():
        kind = region(key[1])
        values = levels[kind]
        first_weights = band_weight(start, key, values)
        keep = (first_weights >= -TOL) & (first_weights <= 1 + TOL)
        if not keep.any():
            continue
        current = key
        for a, b, gap in zip(chain[:-1], chain[1:], gaps, strict=True):
            current = compatible_band(a, b, current, gap)
            if current is None:
                break
            last_weights = band_weight(b, current, values)
            keep &= (last_weights >= -TOL) & (last_weights <= 1 + TOL)
            if not keep.any():
                break
        if current is None or not keep.any():
            continue
        last_pair = stop.bands[current]
        theta = seeds[kind]
        a, b = (sample_curve(start.charts[k], theta) for k in first_pair)
        c, d = (sample_curve(stop.charts[k], theta) for k in last_pair)
        for i in np.flatnonzero(keep):
            u = blend(a, b, np.clip(first_weights[i], 0, 1))
            v = blend(c, d, np.clip(last_weights[i], 0, 1))
            curves = xyz(blend(u[:, None], v[:, None], fraction[None, :, None]), phi, major)
            layers["toroidal", kind].extend((curve, values[i], t) for curve, t in zip(curves, theta, strict=True))


def nested_field_samples(plane, levels):
    """Identify accepted native charts or adjacent brackets at fixed flux."""
    for key, curve in plane.charts.items():
        if key[1] == 1:
            for level in levels[np.isclose(levels, plane.psi[key[0]], atol=1e-12, rtol=0)]:
                yield (key,), level, curve, plane.rows[key]["iota_sl"]
    for band, keys in plane.bands.items():
        if band[1] == 1:
            weights = band_weight(plane, band, levels)
            curves = [plane.charts[k] for k in keys]
            iotas = [plane.rows[k]["iota_sl"] for k in keys]
            for i in np.flatnonzero((weights > TOL) & (weights < 1 - TOL)):
                yield keys, levels[i], blend(*curves, weights[i]), blend(*iotas, weights[i])


def add_field_run(lines, run, level, seeds, major, stride):
    if len(run) < 2:
        return
    angles, curves, iota = zip(*run, strict=True)
    iota = np.asarray(iota)
    # Integrate signed iota in toroidal turns. A fixed iota gives exactly
    # theta(phi) = theta0 + iota * (phi - phi0), in consistent angle units.
    phase = np.r_[0, np.cumsum((iota[:-1] + iota[1:]) * np.diff(angles) / 720)]
    shown = [*range(0, len(run) - 1, stride), len(run) - 1]
    positions, phases = [], []
    for i, j in zip(shown[:-1], shown[1:], strict=True):
        phi = display_angles(angles[i], angles[j])
        fraction = (phi - angles[i]) / (angles[j] - angles[i])
        theta = seeds[:, None] + np.interp(phi, angles, phase)
        rz = blend(sample_curve(curves[i], theta), sample_curve(curves[j], theta), fraction[:, None])
        # Retain shared endpoints once, including the final advanced phase at 360°.
        count = len(phi) if j == shown[-1] else len(phi) - 1
        positions.append(xyz(rz[:, :count], phi[:count], major))
        phases.append(theta[:, :count] % 1)
    lines.extend((curve, level, theta) for curve, theta in
                 zip(np.concatenate(positions, axis=1), np.concatenate(phases, axis=1), strict=True))


def add_field_aligned(layers, planes, angles, levels, seeds, major, stride, nominal_gap):
    tracks = defaultdict(list)
    for index, plane in enumerate(planes):
        for keys, level, curve, iota in nested_field_samples(plane, levels):
            tracks[keys, level].append((index, curve, iota))

    lines = []
    for (keys, level), samples in tracks.items():
        run = []
        previous = None
        for index, curve, iota in samples:
            if previous is not None and (
                index != previous + 1 or angles[index] - angles[previous] > nominal_gap + TOL
                or any(not same_chart(planes[previous].rows[k], planes[index].rows[k]) for k in keys)
            ):
                add_field_run(lines, run, level, seeds, major, stride)
                run = []
            run.append((angles[index], curve, iota))
            previous = index
        add_field_run(lines, run, level, seeds, major, stride)
    if lines:
        layers["field_aligned", "nested"] = lines


def build_layers(saved, args):
    nominal_gap = 360 / saved.config["FLUX"]["NPHI"]
    order, shown, closed = select_planes(saved.phis, args.phi_range, args.phi_stride, nominal_gap)
    geometry = saved.config["GEOMETRY"]
    major, minor = geometry["RMAJOR_M"], geometry["RMINOR_M"]
    layers = defaultdict(list)
    for i in shown:
        index, angle = order[i]
        layers["lcfs", None].extend((xyz(curve, angle, major), None, None) for curve in saved.boundary(index))
    if args.lcfs_only:
        return layers, major + minor, [order[i][1] for i in shown], closed

    counts = {"nested": args.n_psi, "islands": args.island_n_psi}
    seeds = {"nested": np.arange(args.n_theta) / args.n_theta,
             "islands": np.arange(args.island_n_theta) / args.island_n_theta}
    planes = []
    for index, angle in order:
        try:
            charts, rows = saved.charts(index, max(args.n_theta, args.island_n_theta)) if index in saved.rows else ({}, {})
        except FileNotFoundError:
            charts, rows = {}, {}
        bands = {(a[0], a[1], a[3]): (a, b) for a, b in nested_chart_pairs(charts)}
        planes.append(Plane(saved.phis[index], angle, saved.psi[:, index], charts, rows, bands))
    levels = {}
    for kind in REGION_COLORS:
        if args.psi_levels is not None:
            levels[kind] = np.unique(args.psi_levels)
            continue
        bounds = [plane.psi[s:s + 2] for plane in planes for s, q, _ in plane.bands if region(q) == kind]
        levels[kind] = sample_flux_levels(bounds, counts[kind])
        if not len(levels[kind]):
            native = np.unique([plane.psi[s] for plane in planes for s, q, *_ in plane.charts if region(q) == kind])
            indices = np.linspace(0, len(native) - 1, min(len(native), counts[kind]), dtype=int)
            levels[kind] = native[indices]

    for i in shown:
        add_cross_section(layers, planes[i], levels, major, seeds,
                          rings=args.interactive or args.poloidal, radial=args.interactive or args.radial)
    angles = [p.angle for p in planes]
    if closed:
        angles.append(angles[0] + 360)
        planes.append(planes[0])
    if args.interactive or args.toroidal:
        along = [*range(0, len(planes) - 1, args.toroidal_stride), len(planes) - 1]
        for i, j in zip(along[:-1], along[1:], strict=True):
            add_toroidal(layers, planes[i:j + 1], angles[i:j + 1], levels, major, seeds, nominal_gap)
    if args.interactive or args.field_aligned:
        add_field_aligned(layers, planes, angles, levels["nested"], seeds["nested"], major,
                          args.toroidal_stride, nominal_gap)
    layers["vessel", None].extend((curve, None, None) for curve in _vessel_lines(major, minor))
    return layers, major + minor, [planes[i].angle for i in shown], closed


def make_scene(canvas, size, radius, layers, args):
    figure = _graphics_figure(canvas, size, radius)
    subplot = figure[0, 0]
    subplot.background_color = (_BACKGROUND,)
    subplot.toolbar = False
    scale = {"psi": " | Normalized flux (0–1)", "theta": " | Straight angle (0–360°)",
             "region": " | Nested (blue), islands (orange)"}
    title = "LCFS" if args.lcfs_only else "Straight-angle wireframe"
    if args.field_aligned and not args.poloidal and not args.toroidal and not args.lcfs_only:
        title = "Field-aligned curves"
        if args.psi_levels and len(args.psi_levels) == 1:
            title += f" | ψ = {args.psi_levels[0]:g}"
    suffix = "" if args.lcfs_only else scale.get(args.color_by, "")
    subplot.title = f"{args.profile} | {title}{suffix}"
    graphics = {}
    bounds = []
    for (family, kind), lines in layers.items():
        if family in FAMILIES:
            color = getattr(args, f"{family}_color")
            opacity = getattr(args, f"{family}_opacity")
            thickness = getattr(args, f"{family}_thickness")
        else:
            color, opacity, thickness = ("#f2f6fa", 0.82, 2) if family == "lcfs" else ("#718da8", 0.26, 0.9)
        if kind is not None and args.color_by == "region":
            color = REGION_COLORS[kind]
        rgba = to_rgba(color, opacity)
        cmap = {"psi": colormaps["viridis"], "theta": colormaps["twilight_shifted"]}.get(args.color_by)
        points, colors = [], []
        for curve, psi, theta in lines:
            points.append(np.vstack((curve, [np.nan]*3)))
            if kind is not None and cmap is not None:
                value = psi if args.color_by == "psi" else theta
                vertex_colors = cmap(np.broadcast_to(np.clip(value, 0, 1), (len(curve),)))
                vertex_colors[:, 3] = opacity
                colors.append(np.vstack((vertex_colors, vertex_colors[-1])))
        name = family if kind is None else f"{family} ({kind})"
        # A NaN vertex breaks the line without a separate drawable for each curve.
        points = np.concatenate(points).astype(np.float32)
        graphic = subplot.add_line(points,
                                   colors=np.concatenate(colors).astype(np.float32) if colors else rgba,
                                   thickness=thickness, name=name)
        graphic.visible = getattr(args, family) and (kind is None or getattr(args, kind))
        if args.fit_view and graphic.visible:
            bounds.append((np.nanmin(points, axis=0), np.nanmax(points, axis=0)))
        graphics[family, kind] = graphic
    if bounds:
        lo = np.min([pair[0] for pair in bounds], axis=0)
        hi = np.max([pair[1] for pair in bounds], axis=0)
        center = (lo + hi) / 2
        subplot.camera.show_object((*center, np.linalg.norm(hi - lo) / 2), scale=1.08)
    return figure, graphics


def export_png(output, size, radius, layers, args):
    from rendercanvas.offscreen import RenderCanvas

    with closing(RenderCanvas(size=size, pixel_ratio=1)) as canvas:
        figure, _ = make_scene(canvas, size, radius, layers, args)
        rendered = False

        def mark_rendered():
            nonlocal rendered
            rendered = True

        figure.add_animations(mark_rendered, pre_render=False, post_render=True)
        figure.show(autoscale=False, axes_visible=False)
        rendered = False
        image = canvas.draw()
        if not rendered or image is None:
            raise RuntimeError("Fastplotlib could not render the wireframe")
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".png", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            _write_png(image, temporary, size)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def view(size, radius, layers, args):
    from PySide6 import QtWidgets
    from rendercanvas.qt import QRenderWidget

    app = QtWidgets.QApplication([])
    with closing(QtWidgets.QWidget()) as window, closing(QRenderWidget(parent=window, size=size)) as canvas:
        window.setWindowTitle(f"ILLIAD straight-angle wireframe | {args.magnetic} / {args.profile}")
        figure, graphics = make_scene(canvas, size, radius, layers, args)
        layout = QtWidgets.QVBoxLayout(window)
        layout.addWidget(canvas, stretch=1)
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        checkboxes = {}

        def update_visibility():
            for (family, kind), graphic in graphics.items():
                graphic.visible = checkboxes[family].isChecked() and (kind is None or checkboxes[kind].isChecked())
            canvas.request_draw()

        names = ("lcfs",) if args.lcfs_only else (*FAMILIES, *REGION_COLORS, "lcfs", "vessel")
        for name in names:
            label = name.upper() if name == "lcfs" else name.replace("_", "-").capitalize()
            checkbox = QtWidgets.QCheckBox(label)
            checkbox.setChecked(getattr(args, name))
            controls.addWidget(checkbox)
            checkboxes[name] = checkbox
            checkbox.toggled.connect(update_visibility)
        figure.show(autoscale=False, axes_visible=False)
        window.resize(size[0], size[1] + 40)
        window.show()
        app.exec()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", default="HIDRA")
    parser.add_argument("--basis", default="standard")
    parser.add_argument("--magnetic", required=True, help="Magnetic stage ID")
    parser.add_argument("--profile", required=True, help="Flux profile stage ID")
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--n-psi", "--nested-n-psi", type=int, help="Nested flux levels (default: 10)")
    parser.add_argument("--n-theta", "--nested-n-theta", type=int, default=16,
                        help="Nested straight-angle lines (default: 16)")
    parser.add_argument("--island-n-psi", type=int, help="Island flux levels (default: half the nested count)")
    parser.add_argument("--island-n-theta", type=int, help="Island straight-angle lines (default: half the nested count)")
    parser.add_argument("--psi-levels", type=float, nargs="+", metavar="PSI",
                        help="Explicit normalized flux levels for both regions instead of counts")
    parser.add_argument("--lcfs-only", action="store_true", help="Show only the saved geometric LCFS rings")
    parser.add_argument("--phi-stride", type=int, default=3,
                        help="Display rings and radial lines on every Nth saved plane (default: 3)")
    parser.add_argument("--toroidal-stride", type=int, default=1,
                        help="Sample longitudinal curves every Nth saved plane (default: 1)")
    parser.add_argument("--phi-range", type=float, nargs=2, metavar=("START", "END"),
                        help="Inclusive clockwise range in degrees, wrapping at 360°")
    for name in (*FAMILIES, *REGION_COLORS, "lcfs", "vessel"):
        parser.add_argument(f"--{name.replace('_', '-')}", action=argparse.BooleanOptionalAction,
                            default=name not in ("radial", "field_aligned"))
    for family, (color, opacity, thickness) in FAMILIES.items():
        option = family.replace("_", "-")
        parser.add_argument(f"--{option}-color", default=color)
        parser.add_argument(f"--{option}-opacity", type=float, default=opacity)
        parser.add_argument(f"--{option}-thickness", type=float, default=thickness, help="Width in pixels")
    parser.add_argument("--color-by", choices=("family", "psi", "theta", "region"), default="family",
                        help="Color by line family, normalized flux, straight angle or region")
    parser.add_argument("--fit-view", action="store_true", help="Frame the initially visible layers")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 900), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--png", type=Path, nargs="?", const=True, help="Export a PNG (default path under profile plots)")
    parser.add_argument("--interactive", action=argparse.BooleanOptionalAction,
                        help="Open the interactive window (default when no PNG is requested)")
    args = parser.parse_args()
    if args.interactive is None:
        args.interactive = args.png is None
    if not args.interactive and args.png is None:
        parser.error("Request --interactive, --png, or both")
    if args.psi_levels is not None:
        if args.n_psi is not None or args.island_n_psi is not None:
            parser.error("--psi-levels replaces the nested and island psi counts")
        if not all(0 <= level <= 1 for level in args.psi_levels):
            parser.error("--psi-levels must be finite values in [0, 1]")
    args.n_psi = 10 if args.n_psi is None else args.n_psi
    if args.island_n_psi is None:
        args.island_n_psi = max(1, (args.n_psi + 1) // 2)
    if args.island_n_theta is None:
        args.island_n_theta = max(1, (args.n_theta + 1) // 2)
    if args.lcfs_only:
        args.lcfs = True
    if min(args.n_psi, args.n_theta, args.island_n_psi, args.island_n_theta,
           args.phi_stride, args.toroidal_stride, *args.size) < 1:
        parser.error("Counts, stride and image dimensions must be positive")
    try:
        for family in FAMILIES:
            opacity = getattr(args, f"{family}_opacity")
            thickness = getattr(args, f"{family}_thickness")
            to_rgba(getattr(args, f"{family}_color"))
            if not 0 <= opacity <= 1 or not np.isfinite(thickness) or thickness <= 0:
                raise ValueError(f"{family} opacity must be in [0, 1] and thickness must be positive and finite")
        paths = StagePaths(args.machine, args.basis, args.magnetic, args.profile, output_root=args.output_root)
        layers, radius, angles, closed = build_layers(SavedWireframe(paths), args)
        counts = {family: sum(len(layers.get((family, kind), ())) for kind in REGION_COLORS) for family in FAMILIES}
        print(f"Cross-section planes (degrees): {', '.join(f'{a % 360:g}' for a in angles)} "
              f"({'full-torus coverage' if closed else 'open range'}); "
              + ", ".join(f"{family.replace('_', '-')}: {count}" for family, count in counts.items()), flush=True)
        size = tuple(args.size)
        if args.png is not None:
            output = paths.plots / "straight_angle_wireframe_3d.png" if args.png is True else args.png
            if output.suffix.lower() != ".png":
                raise ValueError("--png output must have a .png suffix")
            export_png(output, size, radius, layers, args)
            print(output, flush=True)
        if args.interactive:
            view(size, radius, layers, args)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
