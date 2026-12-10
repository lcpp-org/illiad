"""Plot saved Boris plane histograms and optional indexed Poincaré surfaces."""

import argparse
import json
from pathlib import Path

import numpy as np

from illiad.plane_crossing_plots import DIRECTIONS, MODES, load_histogram, plot_histogram
from illiad.poincare_io import load_plane, plane_index_at_angle


def _overlays(data, plane, run, magnetic_data, lcfs, surfaces):
    if not lcfs and not surfaces:
        return []
    if magnetic_data is None:
        if run.parent.name != "transport" or run.parent.parent.parent.name != "profiles":
            raise ValueError("Provide --magnetic-data for an archive outside a transport stage")
        magnetic_data = run.parent.parent.parent.parent / "data"
    indices = [(i, f"Surface {i}", "black") for i in surfaces]
    if lcfs:
        with (run / "manifest.json").open() as stream:
            index = json.load(stream)["results"]["SELECTED_LCFS_INDEX"]
        indices = [(i, label, color) for i, label, color in indices if i != index]
        indices.append((index, f"LCFS {index}", "tab:red"))
    angle = data["phi_deg"][plane]
    points = load_plane(magnetic_data, plane_index_at_angle(magnetic_data, angle), mmap_mode="r")
    overlays = []
    for index, label, color in indices:
        if not 0 <= index < len(points):
            raise ValueError(f"Unknown surface {index}")
        theta, rho = points[index]
        valid = np.isfinite(theta) & np.isfinite(rho)
        if not valid.any():
            raise ValueError(f"No crossings for surface {index} at {angle:g} degrees")
        theta, rho = theta[valid], rho[valid]
        overlays.append((data["R0_m"] + rho * np.cos(theta), rho * np.sin(theta), label, color))
    return overlays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to Plane_crossings.npz")
    parser.add_argument("--plane", type=float, help="Computational phi in degrees, default first saved plane")
    parser.add_argument("--time-bin", type=int, help="Zero-based time bin, default full observation")
    parser.add_argument("--histogram", choices=MODES, default="count")
    parser.add_argument("--direction", choices=DIRECTIONS, default="both",
                        help="Positive/negative means increasing/decreasing computational phi")
    parser.add_argument("--cmap")
    parser.add_argument("--scale", choices=("linear", "log"), default="linear")
    parser.add_argument("--log-hist", action="store_true", help="Use logarithmic color scaling")
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--r-range", type=float, nargs=2)
    parser.add_argument("--z-range", type=float, nargs=2)
    parser.add_argument("--figsize", type=float, nargs=2, default=(6, 6))
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png"])
    parser.add_argument("--lcfs", action="store_true", help="Overlay the transport run's selected LCFS")
    parser.add_argument("--surfaces", nargs="+", type=int, default=(), help="Overlay selected Poincaré surface indices")
    parser.add_argument("--magnetic-data", type=Path, help="Directory with indexed Poincaré magnetic-stage files")
    parser.add_argument("--output", type=Path, help="Output directory, default the transport stage's plots directory")
    args = parser.parse_args(argv)
    run = args.source.resolve().parent.parent
    try:
        if args.dpi <= 0 or min(args.figsize) <= 0 or not np.isfinite(args.figsize).all():
            raise ValueError("DPI and figure dimensions must be positive")
        data = load_histogram(args.source)
        plane = 0
        if args.plane is not None:
            delta = (data["phi_deg"] - args.plane + 180) % 360 - 180
            matches = np.flatnonzero(np.abs(delta) <= 1e-10)
            if len(matches) != 1:
                raise ValueError(f"Expected one saved plane at {args.plane:g} degrees")
            plane = int(matches[0])
        overlays = _overlays(data, plane, run, args.magnetic_data, args.lcfs, args.surfaces)
        fig = plot_histogram(
            data, args.histogram, args.direction, plane_index=plane, time_bin=args.time_bin,
            cmap=args.cmap, log=args.log_hist or args.scale == "log", vmin=args.vmin, vmax=args.vmax,
            figsize=args.figsize, r_range=args.r_range, z_range=args.z_range, overlays=overlays,
        )
        output = args.output
        if output is None:
            output = run / "plots" if run.parent.name == "transport" else args.source.parent / "plots"
        output.mkdir(parents=True, exist_ok=True)
        time = "all" if args.time_bin is None else f"t{args.time_bin}"
        stem = f"Plane_crossings_p{plane}_{time}_{args.histogram}_{args.direction}"
        for fmt in args.formats:
            path = output / f"{stem}.{fmt}"
            fig.savefig(path, dpi=args.dpi)
            print(path)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
