"""Play or export a completed ILLIAD trajectory run with HIDRA research defaults."""

import argparse
import logging
from pathlib import Path

from illiad.stages import StagePaths
from illiad.visualization import animate_ions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", default="HIDRA")
    parser.add_argument("--basis", default="standard")
    parser.add_argument("magnetic_id", metavar="MAGNETIC_ID")
    parser.add_argument("profile_id", metavar="PROFILE_ID")
    parser.add_argument("transport_id", metavar="TRANSPORT_ID")
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--output", type=Path, help="Export to a PNG or MP4 file")
    parser.add_argument("--frame", type=int, help="Zero-based saved frame for PNG output")
    parser.add_argument("--color", choices=("energy", "speed", "solid", "particle"), default="energy")
    parser.add_argument("--cmap", default="UIUC", help="UIUC or a registered Matplotlib colormap")
    parser.add_argument("--vmin", type=float, help="Lower scalar limit in eV or km/s")
    parser.add_argument("--vmax", type=float, help="Upper scalar limit in eV or km/s")
    parser.add_argument("--max-particles", type=int, default=30000)
    parser.add_argument("--marker-size", type=float, default=4)
    parser.add_argument("--history", choices=("none", "trail", "path"), default="none")
    parser.add_argument("--history-length", type=int, default=24, help="Length in saved levels")
    parser.add_argument("--stride", type=int, default=2, help="Saved-level stride for playback or MP4")
    parser.add_argument("--fps", type=float, help="Presentation FPS (playback: 60, MP4: 120)")
    parser.add_argument("--resolution", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="Canvas in pixels (MP4 default: 3840 x 2160)")
    parser.add_argument("--ids", nargs="+", type=int, metavar="ID", help="Original tracked particle IDs")
    parser.add_argument("--wire-alpha", type=float, default=0.3)
    parser.add_argument("--compass", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--label-ports", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deposition", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep deposited markers at saved terminal positions with 0 eV coloring "
                             "in energy mode or Storm gray otherwise (default: enabled)")
    ports = parser.add_mutually_exclusive_group()
    ports.add_argument("--port-file", type=Path, default=Path("input_files/HIDRA_ports.csv"))
    ports.add_argument("--no-ports", action="store_true", help="Omit port outlines and labels")
    args = parser.parse_args(argv)

    suffix = args.output.suffix.lower() if args.output is not None else None
    if suffix not in (None, ".png", ".mp4"):
        parser.error("--output must end with .png or .mp4")
    if (suffix == ".png") != (args.frame is not None):
        parser.error("--frame is required for PNG output and can only be used with PNG output")
    limits = None
    if args.color == "energy":
        limits = (0 if args.vmin is None else args.vmin, 20 if args.vmax is None else args.vmax)
    elif args.vmin is not None or args.vmax is not None:
        if args.color != "speed" or args.vmin is None or args.vmax is None:
            parser.error("Use --vmin and --vmax with energy or supply both limits for speed")
        limits = (args.vmin, args.vmax)
    fps = args.fps if args.fps is not None else (120 if suffix == ".mp4" else 60)
    resolution = args.resolution
    if resolution is None and suffix == ".mp4":
        resolution = (3840, 2160)

    run = StagePaths(args.machine, args.basis, args.magnetic_id, args.profile_id, args.transport_id, output_root=args.output_root)
    logging.basicConfig(level=logging.INFO)
    try:
        animate_ions(
            run, particle_ids=args.ids, color=args.color, cmap=args.cmap, color_range=limits,
            max_particles=args.max_particles, marker_size=args.marker_size, history=args.history,
            history_length=args.history_length, frame_stride=args.stride, fps=fps,
            resolution=resolution, output=args.output, frame=args.frame, wire_alpha=args.wire_alpha,
            show_compass=args.compass, label_ports=args.label_ports and not args.no_ports,
            port_file=None if args.no_ports else args.port_file, show_deposition=args.deposition,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
