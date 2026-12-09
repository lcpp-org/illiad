"""Plot one saved v2 straight-angle plane as a normalized-flux wireframe."""

import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.path import Path as PolygonPath
import numpy as np

from illiad._plot_style import SCIENTIFIC_STYLE, save_figure
from illiad.flux.straight_angle import basis
from illiad.manifest import read_manifest
from illiad.stages import StagePaths


def plane_index(phis, phi, index):
    if phi is None:
        if not 0 <= index < len(phis):
            raise ValueError(f"Plane index must be between 0 and {len(phis)-1}")
        return index
    matches = np.flatnonzero(np.abs((phis - phi + 180) % 360 - 180) < 1e-9)
    if len(matches) != 1:
        raise ValueError(f"Expected one reconstruction plane at {phi:g}°. Available degrees: {phis.tolist()}")
    return int(matches[0])


def geometric_loops(mesh, ntheta):
    for loop in mesh.reshape(-1, ntheta, 2):
        if np.isfinite(loop).all():
            theta, radius = loop.T
            xy = radius[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
            yield np.vstack((xy, xy[0]))


def nested_bands(charts):
    for (surface, q, lobe, offset), curve in charts.items():
        neighbor = charts.get((surface + 1, q, lobe, offset))
        if neighbor is not None and (PolygonPath(curve).contains_points(neighbor[:-1]).all()
                                     or PolygonPath(neighbor).contains_points(curve[:-1]).all()):
            yield (surface, q), curve, neighbor


def flux_levels(bands, psi, count):
    """Space the requested levels over the union of supported flux intervals."""
    intervals = []
    for lower, upper in sorted(sorted(psi[surface:surface + 2]) for (surface, _), *_ in bands):
        if upper - lower <= 1e-12:
            continue
        if intervals and lower <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], upper)
        else:
            intervals.append([lower, upper])
    if not intervals:
        return np.empty(0)
    lower, upper = np.array(intervals).T
    edges = np.r_[0, np.cumsum(upper - lower)]
    distance = np.linspace(0, edges[-1], count + 1)[1:-1]
    index = np.searchsorted(edges[1:], distance, side="right")
    return lower[index] + distance - edges[index]


def wire_segments(charts, psi, npsi, ntheta):
    """Interpolate for display only between adjacent, nested curves of one chart."""
    bands = list(nested_bands(charts))
    levels = flux_levels(bands, psi, npsi)
    flux_lines = [curve for key, curve in charts.items()
                  if np.any(np.isclose(levels, psi[key[0]], atol=1e-12, rtol=0))]
    angle_lines = []
    for (surface, _), curve, neighbor in bands:
        first, second = psi[surface:surface + 2]
        for level in levels[(levels > min(first, second) + 1e-12) & (levels < max(first, second) - 1e-12)]:
            weight = (level - first) / (second - first)
            flux_lines.append((1 - weight) * curve + weight * neighbor)
        step = (len(curve) - 1) // ntheta
        angle_lines.extend(np.stack((curve[:-1:step], neighbor[:-1:step]), axis=1))
    return flux_lines, angle_lines, bands


@plt.rc_context(SCIENTIFIC_STYLE)
def plot_plane(paths, args):
    document = read_manifest(paths)
    products = document["results"]
    if "STRAIGHT_ANGLE_DIRECTORY" not in products:
        raise ValueError(f"No saved straight-angle products in {paths.manifest}")
    phis = np.load(paths.data / products["RECONSTRUCTION_PHI_FILE"], allow_pickle=False)
    index = plane_index(phis, args.phi, args.phi_index)
    phi = phis[index]
    psi = np.load(paths.data / products["NORMALIZED_FLUX_FILE"], allow_pickle=False)[:, index]
    valid = np.load(paths.data / products["VALID_SURFACES_FILE"], allow_pickle=False)[:, index]
    report = json.loads((paths.data / products["STRAIGHT_ANGLE_DIAGNOSTICS_FILE"]).read_text())
    rows, = [plane["surfaces"] for plane in report["planes"] if np.isclose(plane["phi_deg"], phi, rtol=0, atol=1e-9)]
    accepted = {(r["surface"], r["subsets"], r["lobe"], r["return_offset"])
                for r in rows if r["status"] == "accepted"}
    ntheta = document["configuration"]["FLUX"]["NTHETA"]
    geometry = np.load(paths.data / products["POINT_MESH_FILE"], mmap_mode="r", allow_pickle=False)
    lcfs = products["SELECTED_LCFS_INDEX"]
    full_mesh = geometry.ndim == 4
    if args.show_rejected and not full_mesh:
        raise ValueError("--show-rejected requires saved surface_points.npy (FLUX.BIG_MESH)")
    boundary = list(geometric_loops(geometry[lcfs, index] if full_mesh else geometry[index], ntheta))

    charts = {}
    chart_path = paths.data / products["STRAIGHT_ANGLE_DIRECTORY"] / f"Coordinates_{index:04d}.npz"
    with np.load(chart_path, allow_pickle=False) as chart:
        if not np.isclose(chart["phi_deg"], phi, rtol=0, atol=1e-9):
            raise ValueError(f"Saved chart plane does not match {phi:g}°: {chart_path}")
        coefficients = chart["coefficients"]
        modes = (coefficients.shape[1] - 1) // 2
        samples = args.n_theta * ((512 + args.n_theta - 1) // args.n_theta)
        design = basis(np.linspace(0, 2*np.pi, samples + 1), modes)
        for ids, offset, coeff in zip(chart["surface_lobe"], chart["return_offset"], coefficients, strict=True):
            key = (*map(int, ids), int(offset))
            if key in accepted and valid[key[0]] and np.isfinite(psi[key[0]]):
                charts[key] = design @ coeff

    # The saved geometric LCFS supplies the psi=1 contour independently of chart acceptance.
    flux, angle, bands = wire_segments(charts, psi, args.n_psi, args.n_theta)
    rejected = []
    if args.show_rejected:
        for row in rows:
            if row["status"] == "rejected":
                surface, lobe = row["surface"], row["lobe"]
                rejected.extend(geometric_loops(geometry[surface, index, lobe*ntheta:(lobe+1)*ntheta], ntheta))

    fig, ax = plt.subplots(figsize=(6.6, 5.5), layout="constrained")
    styles = [(rejected, "0.80", .55, "dotted", "Rejected chart"),
              (angle, "#3e8790", .65, "solid", r"Constant $\theta_{sl}$"),
              (flux, "#344556", .8, "solid", r"Constant $\psi_{norm}$"),
              (boundary, "#18232b", 1.65, "solid", r"LCFS ($\psi_{norm}=1$)")]
    handles = []
    for segments, color, width, style, label in styles:
        if segments:
            ax.add_collection(LineCollection(segments, colors=color, linewidths=width, linestyles=style))
            handles.append(Line2D([], [], color=color, lw=width, ls=style, label=label))
    ax.autoscale()
    ax.set(aspect="equal", xlabel=r"$R-R_0$ (m)", ylabel=r"$Z$ (m)",
           title=fr"{paths.name} magnetic wireframe · $\phi={phi:g}^\circ$")
    if handles:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=2)
    if not charts:
        ax.text(.5, .5, "No accepted straight-angle charts", transform=ax.transAxes, ha="center")
    output = args.output or paths.plots / f"straight_angle_wireframe_{index:04d}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output)
    print(f"{output} — accepted curves: {sum(k[1] == 1 for k in charts)} nested, "
          f"{sum(k[1] > 1 for k in charts)} island; connected bands: "
          f"{sum(q == 1 for (_, q), *_ in bands)} nested, {sum(q > 1 for (_, q), *_ in bands)} island")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--magnetic", required=True, help="Magnetic stage ID")
    parser.add_argument("--profile", required=True, help="Flux profile stage ID")
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    plane = parser.add_mutually_exclusive_group(required=True)
    plane.add_argument("--phi", type=float, help="Saved toroidal angle in degrees")
    plane.add_argument("--phi-index", type=int, help="Zero-based reconstruction plane index")
    parser.add_argument("--n-psi", type=int, default=10, help="Number of flux levels including the LCFS")
    parser.add_argument("--n-theta", type=int, default=16, help="Number of straight-angle levels")
    parser.add_argument("--output", type=Path, help="Output filename (default: indexed PNG under profile plots)")
    parser.add_argument("--show-rejected", action="store_true", help="Outline rejected charts where geometry was saved")
    args = parser.parse_args()
    if args.n_psi < 1 or args.n_theta < 1:
        parser.error("Contour counts must be positive")
    try:
        plot_plane(StagePaths(args.magnetic, args.profile, output_root=args.output_root), args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
