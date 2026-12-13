"""Play or export time-resolved Boris plane-crossing histograms."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import to_hex

from illiad.plane_crossing_plots import (
    DIRECTIONS, MODES, histogram_norm, histogram_series, load_histogram, plane_index_at_phi,
)
from illiad.visualization import _BACKGROUND, _export_scene, _play_scene, _resolve_cmap

if __package__:
    from .plot_plane_crossings import _overlays
else:
    from plot_plane_crossings import _overlays


def _cartesian_bins(rho_edges, theta_edges, radius, samples):
    """Map pixel centers in the poloidal section to flattened polar bins."""
    axis = ((np.arange(samples) + .5) / samples * 2 - 1) * radius
    u, z = np.meshgrid(axis, axis)
    rho = np.hypot(u, z)
    theta = np.mod(np.arctan2(z, u), 2 * np.pi)
    ir = np.searchsorted(rho_edges, rho, side="right") - 1
    it = np.searchsorted(theta_edges, theta, side="right") - 1
    nr, nt = len(rho_edges) - 1, len(theta_edges) - 1
    inside = (rho < radius) & (ir >= 0) & (ir < nr) & (it >= 0) & (it < nt)
    return np.where(inside, ir * nt + it, nr * nt)


class _PlaneScene:
    def __init__(self, canvas, size, data, args, plane, bins, values, label, overlays, norm, cmap):
        from fastplotlib.layouts import Figure
        from pygfx import Geometry, Image, ImageBasicMaterial, PerspectiveCamera, Texture

        major, radius = float(data["R0_m"]), float(data["vessel_radius_m"])
        camera = PerspectiveCamera(fov=0, maintain_aspect=True)
        camera.show_rect(major - 1.38 * radius, major + 1.95 * radius, -1.34 * radius, 1.34 * radius)
        self.figure = Figure(canvas=canvas, size=size, cameras=camera, controller_types="panzoom")
        self.subplot = plot = self.figure[0, 0]
        plot.background_color = (_BACKGROUND,)
        plot.toolbar = False

        def add_image(pixels, x, z, width, height):
            texture = Texture(pixels, dim=2, format="rgba8unorm")
            graphic = Image(Geometry(grid=texture), ImageBasicMaterial(clim=(0, 255), interpolation="nearest"))
            dx, dz = width / pixels.shape[1], height / pixels.shape[0]
            graphic.local.scale = (dx, dz, 1)
            graphic.local.position = (x + dx / 2, z + dz / 2, 0)
            plot.scene.add(graphic)
            return texture

        samples = min(1024, max(128, min(size)))
        self.mapping = _cartesian_bins(data["rho_edges_m"], data["theta_edges_rad"], radius, samples)
        self.pixels = np.zeros((samples, samples, 4), dtype=np.uint8)
        self.texture = add_image(self.pixels, major - radius, -radius, 2 * radius, 2 * radius)
        self.colors = np.zeros((values.shape[-2] * values.shape[-1] + 1, 4), dtype=np.uint8)
        self.values, self.norm, self.cmap = values, norm, cmap
        self.bins = bins
        self.intervals = data["observation_intervals_s"]
        self.cumulative = args.cumulative
        self.phi = float(data["phi_deg"][plane])

        def text(value, x, z, anchor="middle-center", color="#f5f7fa"):
            plot.add_text(value, offset=(x, z, .01), anchor=anchor, face_color=color, font_size=12)

        if args.wall:
            angle = np.linspace(0, 2 * np.pi, 361)
            wall = np.column_stack((major + radius * np.cos(angle), radius * np.sin(angle),
                                    np.full(len(angle), .01))).astype(np.float32)
            plot.add_line(wall, colors="#d0d7df", thickness=1)
        text(f"R (m)   {major - radius:.3g}   –   {major + radius:.3g}", major, -1.16 * radius)
        text(f"Z (m)\n±{radius:.3g}", major - 1.17 * radius, 0)
        x = major + 1.16 * radius
        levels = np.linspace(0, 1, 256)
        gradient = np.repeat(cmap(levels, bytes=True)[:, None, :], 2, axis=1)
        add_image(gradient, x, -.65 * radius, .10 * radius, 1.3 * radius)
        for level, z in zip(norm.inverse([0, .5, 1]), [-.65, 0, .65]):
            text(f"{level:.3g}", x + .16 * radius, z * radius, "middle-left")
        for index, (r, z, surface, color) in enumerate(overlays):
            color = to_hex(color) if color != "black" else "#f5f7fa"
            points = np.column_stack((r, z, np.full(len(r), .02))).astype(np.float32)
            plot.add_scatter(points, sizes=2.5, colors=color, mode="simple", edge_width=0)
            text(surface, x, (-.82 - .13 * index) * radius, "middle-left", color)
        text(f"{label}  ·  {args.direction}  ·  {args.scale}", major + .25 * radius, 1.12 * radius)
        plot.title.font_size = 13

    def update(self, frame):
        # Color each bin once, then gather by the persistent Cartesian map.
        clipped = np.clip(self.values[frame].ravel(), self.norm.vmin, self.norm.vmax)
        self.colors[:-1] = self.cmap(self.norm(clipped), bytes=True)
        self.pixels[:] = self.colors[self.mapping]
        self.texture.update_full()
        bin_index = self.bins[frame]
        start, stop = self.intervals[bin_index]
        if self.cumulative:
            start = self.intervals[0, 0]
        style = "Cumulative" if self.cumulative else "Bin"
        self.subplot.title = f"ϕ {self.phi:g}°  |  {style} {bin_index}  |  {start:.6g}–{stop:.6g} s"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to Plane_crossings.npz")
    parser.add_argument("--plane", type=float, help="Computational phi in degrees (default: first saved plane)")
    parser.add_argument("--histogram", choices=MODES, default="count")
    parser.add_argument("--direction", choices=DIRECTIONS, default="both")
    parser.add_argument("--cmap")
    parser.add_argument("--scale", choices=("linear", "log"), default="linear")
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--first-bin", type=int, default=0)
    parser.add_argument("--last-bin", type=int, help="Inclusive last saved bin")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride in saved bins")
    parser.add_argument("--cumulative", action="store_true", help="Accumulate from bin zero through each displayed bin")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--resolution", nargs=2, type=int, default=(960, 720), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--output", type=Path, help="Export an MP4 file instead of opening the viewer")
    parser.add_argument("--wall", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lcfs", action="store_true")
    parser.add_argument("--surfaces", nargs="+", type=int, default=(), help="Selected Poincaré surface indices")
    parser.add_argument("--magnetic-data", type=Path, help="Directory with indexed Poincaré magnetic-stage files")
    args = parser.parse_args(argv)
    size = tuple(args.resolution)

    try:
        if args.stride < 1 or min(size) < 1 or not np.isfinite(args.fps) or args.fps <= 0:
            raise ValueError("Stride, resolution and FPS must be positive")
        if args.output is not None and (args.output.suffix.lower() != ".mp4" or any(n % 2 for n in size)):
            raise ValueError("Export requires an .mp4 filename and even resolution dimensions")
        data = load_histogram(args.source, include_energy=args.histogram == "energy")
        plane = plane_index_at_phi(data, args.plane)
        count = len(data["observation_intervals_s"])
        last = count - 1 if args.last_bin is None else args.last_bin
        if not 0 <= args.first_bin <= last < count:
            raise ValueError(f"Expected 0 <= first bin <= last bin < {count}")
        bins = np.arange(args.first_bin, last + 1, args.stride)
        overlays = _overlays(data, plane, args.source.resolve().parent.parent,
                             args.magnetic_data, args.lcfs, args.surfaces)
        values, label = histogram_series(data, args.histogram, args.direction, plane_index=plane,
                                         bins=bins, cumulative=args.cumulative)
        norm = histogram_norm(values, args.histogram, args.scale == "log", args.vmin, args.vmax, symmetric_net=True)
        cmap = _resolve_cmap(args.cmap or ("RdBu_r" if args.histogram == "net-flux" else "viridis"))
        cmap = cmap.with_extremes(bad="#808080")
        # Only the selected display values and geometry are needed during playback.
        del data["counts"]
        data.pop("energy_sum_eV", None)

        def make_scene(canvas):
            scene = _PlaneScene(canvas, size, data, args, plane, bins, values, label, overlays, norm, cmap)
            return scene.figure, scene

        frames = range(len(bins))
        if args.output is None:
            return _play_scene(frames, args.fps, size, make_scene, "ILLIAD plane crossings",
                               "Drag the slider to seek through the selected time bins.")
        print(_export_scene(frames, args.fps, size, args.output, make_scene))
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
