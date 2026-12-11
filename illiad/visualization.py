"""Interactive playback and PNG/MP4 exports for completed ion transport runs."""

from contextlib import closing, suppress
from dataclasses import dataclass
import logging
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryFile

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Colormap, to_rgba

from ._visualization_data import (
    SCALAR_UNITS, _compass_rose_lines, _frame_indices, _load_trace_data,
    _port_label_positions, _port_outline, _vessel_lines,
)
from ._wall_display import load_hidra_port_records
from .colors import UIUC, UIUC_CMAP

__all__ = ["animate_ions"]

_LOG = logging.getLogger(__name__)
_WIRE_ALPHA = 128 / 255
_BACKGROUND = "#131d2a"


def _integer(value, label, minimum):
    if (not isinstance(value, Integral) or isinstance(value, (bool, np.bool_))
            or value < minimum):
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


def _finite_real(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _resolve_cmap(cmap):
    if isinstance(cmap, Colormap):
        return cmap
    if isinstance(cmap, str):
        if cmap == "UIUC":
            return UIUC_CMAP
        if cmap in colormaps:
            return colormaps[cmap]
    raise ValueError(f"Invalid cmap {cmap!r}. Use 'UIUC', a registered Matplotlib name, or a Colormap object.")


@dataclass(frozen=True)
class _SceneOptions:
    history: str
    length: int
    port_file: str | Path | None
    color_range: tuple[float, float] | None
    cmap: Colormap | None
    cmap_min: float
    marker_size: float
    wire_alpha: float
    show_compass: bool
    label_ports: bool
    show_deposition: bool


def _add_scene_label(subplot, text, position, font_size):
    subplot.add_text(text, font_size=font_size, face_color="#F5F7FA",
                     outline_color=_BACKGROUND, outline_thickness=0.15,
                     screen_space=True, offset=tuple(position), name=text)


def _graphics_figure(canvas, size, radius):
    try:
        from fastplotlib.layouts import Figure
        from pygfx import PerspectiveCamera
        from pygfx.renderers.wgpu import get_shared
        from wgpu import GPUError
    except ImportError as exc:
        raise ImportError('Ion visualization requires the graphics extra. Install with pip install ".[viewer]".') from exc
    try:
        get_shared()
    except (RuntimeError, GPUError) as exc:
        raise RuntimeError(f"Ion visualization requires a usable WGPU adapter: {exc}") from exc

    # Use one orthographic camera with equal spatial scaling on both canvases.
    camera = PerspectiveCamera(fov=0, maintain_aspect=True)
    camera.show_object((0, 0, 0, radius), view_dir=(0.42, 0.85, -1),
                       up=(0, 0, 1), scale=1.08)
    return Figure(canvas=canvas, size=size, cameras=camera, controller_types="orbit")


class _IonScene:
    """Keep the slider prototype's scatter and benchmark paths in one scene."""

    def __init__(self, figure, trace, options, size):
        self.trace = trace
        self.options = options
        history, length = options.history, options.length
        self.subplot = figure[0, 0]
        subplot = self.subplot
        subplot.background_color = (_BACKGROUND,)
        subplot.toolbar = False

        major, minor = trace.major_radius, trace.minor_radius
        # Keep annotations readable when a high-resolution export is scaled to fit a display.
        label_scale = max(1.0, min(size[0] / 1280, size[1] / 720))
        wire = [curve.astype(np.float32) for curve in _vessel_lines(major, minor)]
        subplot.add_line_collection(wire, colors=to_rgba("#718da8", options.wire_alpha), thickness=0.9)
        if options.port_file is not None:
            try:
                ports = load_hidra_port_records(options.port_file)
            except FileNotFoundError:
                _LOG.warning("HIDRA port CSV unavailable at %s. Port outlines and labels are omitted.",
                             options.port_file)
            else:
                if ports:
                    outlines = [_port_outline(port, major, minor).astype(np.float32) for port in ports]
                    subplot.add_line_collection(outlines, colors="#8ccdb9", thickness=1.3)
                    if options.label_ports:
                        for text, position in _port_label_positions(ports, major, minor):
                            _add_scene_label(subplot, text, position, 16 * label_scale)
        if options.show_compass:
            lines, position = _compass_rose_lines(minor)
            subplot.add_line_collection(lines, colors="#f5f7facc", thickness=2 * label_scale)
            _add_scene_label(subplot, "N", position, 18 * label_scale)

        count = len(trace.columns)
        self.points = np.zeros((count, 3), dtype=np.float32)
        self.colors = np.empty((count, 4), dtype=np.float32)
        self.base_colors = np.empty_like(self.colors)
        self.base_colors[:] = (1, 0.78, 0.28, 1)
        if trace.color == "particle":
            hue = np.remainder(trace.particle_ids * 0.61803398875, 1)
            self.base_colors[:] = colormaps["hsv"](hue)
        if options.show_deposition:
            self.deposition_rgb = (self._scalar_colors(0.0)[:3] if trace.color == "energy"
                                   else to_rgba(UIUC["il_storm"])[:3])
        self.markers = subplot.add_scatter(self.points, sizes=options.marker_size, colors=self.base_colors,
                                           edge_width=0, mode="simple", name="Active particles")

        if history != "none":
            self.history_points = np.zeros((length, count, 3), dtype=np.float32)
            self.history_colors = np.zeros((length, count, 4), dtype=np.float32)
            if history == "trail":
                self.trail = subplot.add_scatter(
                    self.history_points.reshape(-1, 3), sizes=options.marker_size / 2,
                    colors=self.history_colors.reshape(-1, 4), edge_width=0,
                    mode="simple", name="Fading trails",
                )
            else:
                self.lines = tuple(
                    subplot.add_line(xyz, colors=rgba, thickness=1.75)
                    for xyz, rgba in zip(self.history_points.swapaxes(0, 1),
                                         self.history_colors.swapaxes(0, 1), strict=True)
                )

    @property
    def scale_label(self):
        if self.options.color_range is None:
            return ""
        low, high = self.options.color_range
        unit = SCALAR_UNITS[self.trace.color]
        return f"{self.trace.color.capitalize()} {low:.4g}–{high:.4g} {unit} ({self.options.cmap.name})"

    def _colors_at(self, rows):
        options = self.options
        if options.color_range is None:
            return self.base_colors
        values = self.trace.scalars(rows)
        if not np.isfinite(values).all():
            raise ValueError("Selected saved velocities yield nonfinite speed or kinetic energy")
        return self._scalar_colors(values)

    def _scalar_colors(self, values):
        options = self.options
        low, high = options.color_range
        normalized = np.clip((values - low) / (high - low), 0, 1) if high > low else 0.5
        return options.cmap(options.cmap_min + (1 - options.cmap_min) * normalized)

    def update(self, frame):
        trace = self.trace
        self.points[:] = trace.points(frame)
        self.colors[:] = self._colors_at(frame)
        active = trace.active(frame)
        if self.options.show_deposition:
            self.colors[~active, :3] = self.deposition_rgb
            self.colors[:, 3] = 1
        else:
            self.colors[:, 3] = active
        if not np.isfinite(self.points).all():
            raise ValueError(f"Nonfinite selected positions at saved frame {frame}")
        self.markers.data[:] = self.points
        self.markers.colors[:] = self.colors

        history, length = self.options.history, self.options.length
        if history != "none":
            points, rows, valid = trace.history(frame, length)
            self.history_points[:] = points
            if not np.isfinite(self.history_points).all():
                raise ValueError(f"Nonfinite selected history at saved frame {frame}")
            self.history_colors[:] = self._colors_at(rows)
            if history == "trail":
                # Fade by age in saved levels so a lost particle's trail recedes.
                fade = np.maximum(0, 1 - (frame - rows) / length)
                self.history_colors[..., 3] = 0.70 * valid * fade
                self.trail.data[:] = self.history_points.reshape(-1, 3)
                self.trail.colors[:] = self.history_colors.reshape(-1, 4)
            else:
                self.history_colors[..., 3] = 0.9 * valid
                for line, xyz, rgba in zip(self.lines, self.history_points.swapaxes(0, 1),
                                           self.history_colors.swapaxes(0, 1), strict=True):
                    line.data[:] = xyz
                    line.colors[:] = rgba

        title = f"Frame {frame}/{len(trace.steps)-1}  |  tₓ {trace.time_s[frame]:.4g} s"
        if self.options.color_range is not None:
            title += f"  |  tᵥ {trace.velocity_time_s[frame]:.4g} s  |  {self.scale_label}"
        self.subplot.title = title


def _ion_scene_factory(trace, options, size, *, log_scale=False):
    def make_scene(canvas):
        figure = _graphics_figure(canvas, size, trace.major_radius + trace.minor_radius)
        scene = _IonScene(figure, trace, options, size)
        if log_scale and scene.scale_label:
            _LOG.info("%s", scene.scale_label)
        return figure, scene

    return make_scene


def _play(trace, frames, fps, size, options, status):
    return _play_scene(frames, fps, size, _ion_scene_factory(trace, options, size),
                       "ILLIAD ion trajectories", status)


def _play_scene(frames, fps, size, make_scene, title, status):
    try:
        from PySide6 import QtCore, QtWidgets
        from rendercanvas.qt import QRenderWidget
    except ImportError as exc:
        raise ImportError('Interactive playback requires PySide6. Install with pip install ".[viewer]".') from exc

    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QtWidgets.QApplication([])

    class PlaybackWindow(QtWidgets.QWidget):
        def closeEvent(self, event):
            timer.stop()
            canvas.close()
            super().closeEvent(event)

    window = PlaybackWindow()
    window.setWindowTitle(title)
    window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
    canvas = QRenderWidget(parent=window, size=size)
    timer = QtCore.QTimer(window)
    try:
        figure, scene = make_scene(canvas)
        root = QtWidgets.QVBoxLayout(window)
        root.addWidget(canvas, stretch=1)
        root.addWidget(QtWidgets.QLabel(status))
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(0, len(frames) - 1)
        root.addWidget(slider)
        controls = QtWidgets.QHBoxLayout()
        root.addLayout(controls)

        def seek(index):
            scene.update(int(frames[index]))
            canvas.request_draw()

        def step(offset):
            slider.setValue(slider.value() + offset)

        for label, action in (
            ("First", lambda: slider.setValue(0)), ("Back", lambda: step(-1)),
            ("Forward", lambda: step(1)), ("Last", lambda: slider.setValue(len(frames) - 1)),
        ):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(action)
            controls.addWidget(button)

        play = QtWidgets.QPushButton("Play")
        play.setCheckable(True)
        controls.addWidget(play)
        loop = QtWidgets.QCheckBox("Loop")
        loop.setChecked(True)
        controls.addWidget(loop)
        controls.addWidget(QtWidgets.QLabel("FPS"))
        rate = QtWidgets.QDoubleSpinBox()
        rate.setDecimals(3)
        rate.setRange(0.001, max(240, fps))
        rate.setValue(fps)
        controls.addWidget(rate)
        controls.addStretch()

        def toggle(playing):
            play.setText("Pause" if playing else "Play")
            canvas.set_update_mode("ondemand", max_fps=max(30, rate.value()) if playing else 30)
            if playing:
                timer.start(max(1, round(1000 / rate.value())))
            else:
                timer.stop()

        def tick():
            if slider.value() < slider.maximum():
                step(1)
            elif loop.isChecked():
                slider.setValue(0)
            else:
                play.setChecked(False)

        slider.valueChanged.connect(seek)
        play.toggled.connect(toggle)
        rate.valueChanged.connect(lambda _: toggle(True) if timer.isActive() else None)
        timer.timeout.connect(tick)
        seek(0)
        figure.show(autoscale=False, axes_visible=False)
        window.resize(size[0], size[1] + 90)
        window.show()
    except BaseException:
        window.close()
        raise

    if owns_app:
        try:
            app.exec()
        finally:
            if not canvas.get_closed():
                window.close()
        return None
    return window


def _encoder():
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ImportError('MP4 export needs FFmpeg. Install with pip install ".[viewer,export]".') from exc
    try:
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError as exc:
        raise RuntimeError("No FFmpeg executable found for MP4 export. Check the export extra or IMAGEIO_FFMPEG_EXE.") from exc
    return imageio_ffmpeg, executable


def _write_movie(encoder, path, size, fps, images):
    decoder, executable = encoder
    width, height = size
    # Write the canvas' contiguous RGBA buffer directly. FFmpeg keeps the exact size.
    command = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18", str(path)]
    with TemporaryFile() as errors:
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
                try:
                    for image in images:
                        process.stdin.write(memoryview(image).cast("B"))
                    process.stdin.close()
                    if process.wait():
                        raise OSError("FFmpeg exited unsuccessfully")
                except BaseException:
                    if process.poll() is None:
                        process.kill()
                    with suppress(BrokenPipeError):
                        process.stdin.close()
                    raise
        except OSError as exc:
            errors.seek(0)
            detail = errors.read().decode(errors="replace").strip()
            raise RuntimeError(f"FFmpeg failed to encode {path.suffix} output: {detail or exc}") from exc

    try:
        with closing(decoder.read_frames(str(path))) as video:
            metadata = next(video)
            first_frame = next(video)
    except (OSError, RuntimeError, StopIteration) as exc:
        raise RuntimeError(f"Could not decode the exported MP4: {exc}") from exc
    if metadata["size"] != size or len(first_frame) != width * height * 3:
        raise RuntimeError(f"Decoded MP4 size {metadata['size']} does not match requested {size}")


def _write_png(image, path, size):
    from PIL import Image

    if image.shape != (size[1], size[0], 4) or image.dtype != np.uint8:
        raise RuntimeError(f"Fastplotlib rendered {image.shape} {image.dtype}, expected {size[::-1] + (4,)} uint8")
    Image.fromarray(image).save(path, format="PNG")
    with Image.open(path) as saved:
        if saved.size != size:
            raise RuntimeError(f"Decoded PNG size {saved.size} does not match requested {size}")


def _export(trace, frames, fps, size, output, options):
    make_scene = _ion_scene_factory(trace, options, size, log_scale=True)
    return _export_scene(frames, fps, size, output, make_scene)


def _export_scene(frames, fps, size, output, make_scene):
    encoder = _encoder() if output.suffix.lower() == ".mp4" else None
    try:
        from rendercanvas.offscreen import RenderCanvas
    except ImportError as exc:
        raise ImportError('Animation requires rendercanvas. Install with pip install ".[viewer]".') from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".illiad-", suffix=output.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        canvas = RenderCanvas(size=size, pixel_ratio=1)
        try:
            figure, scene = make_scene(canvas)
            figure[0, 0].title.font_size = min(max(16, size[1] / 52), max(4, size[0] / 34))
            completed_draws = 0

            def rendered():
                nonlocal completed_draws
                completed_draws += 1

            # The canvas can log draw errors instead of propagating them to .draw().
            figure.add_animations(rendered, pre_render=False, post_render=True)
            figure.show(autoscale=False, axes_visible=False)

            def images():
                for frame in frames:
                    scene.update(int(frame))
                    before = completed_draws
                    image = canvas.draw()
                    if completed_draws == before or image is None:
                        raise RuntimeError(f"Fastplotlib could not render saved frame {frame}")
                    expected = (size[1], size[0], 4)
                    if image.shape != expected or image.dtype != np.uint8:
                        raise RuntimeError(f"Fastplotlib rendered {image.shape} {image.dtype}, expected {expected} uint8")
                    yield image

            if encoder is None:
                _write_png(next(images()), temporary, size)
            else:
                _write_movie(encoder, temporary, size, fps, images())
        finally:
            canvas.close()
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def animate_ions(run, *, particle_ids=None, color="solid", history="trail", history_length=24,
                 frame=None, frame_stride=1, fps=30, resolution=None, output=None,
                 port_file="input_files/HIDRA_ports.csv", color_range=None, cmap="plasma",
                 marker_size=8, max_particles=None, max_history_samples=131_072,
                 show_compass=False, label_ports=False, wire_alpha=_WIRE_ALPHA,
                 show_deposition=False):
    """View a completed transport run or export a PNG/MP4 using fastplotlib.

    Select original particle IDs, or display up to 64 evenly sampled tracked
    columns by default. Set max_particles to change the automatic count and
    cap explicit selections. History is "trail", "path" or "none". Its length
    is measured in saved levels, and its capacity is max_history_samples
    across all selected particles. Each connected path has its own graphic.
    Use color="solid", "particle", "speed" (km/s) or "energy" (eV). The scalar
    range is fixed for the session. Values outside (low, high) are clipped.
    Scalar cmap accepts a Matplotlib name, a Colormap or "UIUC". The default
    "plasma" name retains its historical 0.20–1.00 portion.
    marker_size controls current markers in pixels. wire_alpha controls the
    vessel wireframe. Enable show_compass for the historical HIDRA north
    marker and label_ports for RLP and HIDRA-MAT. Pass port_file=None to
    omit the approximate HIDRA port outlines and labels.

    By default, a particle marker disappears at impact. Enable
    show_deposition to keep selected tracked markers at their stored
    first-outside positions from impact through the final saved level.
    Deposited markers use the color for 0 eV with energy coloring and
    Storm gray otherwise. The display color does not change saved impact
    energies or automatic scalar limits.

    frame is a zero-based saved index required for PNG export. Interactive
    playback and MP4 include the final saved level even when frame_stride
    skips it. FPS is the presentation rate. The position and velocity
    timestamps come from the numerical products.

    Export returns the output Path. Resolution is (width, height) in pixels
    and defaults to (1920, 1080) for exports. In a script, interaction blocks
    until the window closes and returns None. Inside an existing Qt
    application it returns a QWidget, which the caller should retain.
    """
    if color not in ("solid", "particle", "speed", "energy"):
        raise ValueError("color must be 'solid', 'particle', 'speed' or 'energy'")
    if history not in ("trail", "path", "none"):
        raise ValueError("history must be 'trail', 'path' or 'none'")
    length = _integer(history_length, "history_length", 2 if history == "path" else 1)
    if max_particles is not None:
        max_particles = _integer(max_particles, "max_particles", 1)
    max_history_samples = _integer(max_history_samples, "max_history_samples", 1)
    if not _finite_real(marker_size) or marker_size <= 0:
        raise ValueError("marker_size must be a finite positive number")
    if not _finite_real(wire_alpha) or not 0 <= wire_alpha <= 1:
        raise ValueError("wire_alpha must be a finite number between 0 and 1")
    stride = _integer(frame_stride, "frame_stride", 1)
    if not _finite_real(fps) or fps <= 0:
        raise ValueError("fps must be a finite positive number")
    fps = float(fps)
    output = Path(output).absolute() if output is not None else None
    mode = output.suffix.lower() if output is not None else None
    if mode not in (None, ".png", ".mp4"):
        raise ValueError("output must have a .png or .mp4 suffix")
    if (frame is not None) != (mode == ".png"):
        raise ValueError("Supply a zero-based saved frame for PNG output only")
    if resolution is None:
        resolution = (1060, 700) if output is None else (1920, 1080)
    try:
        width, height = resolution
    except (TypeError, ValueError) as exc:
        raise ValueError("resolution must be a (width, height) pair in pixels") from exc
    size = (_integer(width, "resolution width", 1), _integer(height, "resolution height", 1))
    if mode == ".mp4" and any(dimension % 2 for dimension in size):
        raise ValueError("MP4 with H.264/yuv420p requires even width and height")
    if color_range is not None:
        try:
            low, high = color_range
            if color not in SCALAR_UNITS or not (_finite_real(low) and _finite_real(high) and 0 <= low < high):
                raise ValueError
            color_range = float(low), float(high)
        except (TypeError, ValueError) as exc:
            raise ValueError("color_range requires speed/energy and finite 0 <= low < high in color units") from exc

    scalar = color in SCALAR_UNITS
    color_map = _resolve_cmap(cmap) if scalar else None
    cmap_min = 0.20 if scalar and isinstance(cmap, str) and cmap == "plasma" else 0.0
    trace = _load_trace_data(run, particle_ids, color, max_particles)
    count = len(trace.columns)
    status = (f"Particles {count:,} selected / {trace.positions.shape[1]:,} tracked / "
              f"{trace.population:,} simulated  |  History {history}")
    if history != "none":
        samples = count * length
        if samples > max_history_samples:
            raise ValueError(f"{count:,} particles with history='{history}' and history_length={length} "
                             f"require {samples:,} history samples. Increase max_history_samples "
                             f"from {max_history_samples:,} to at least {samples:,}, shorten history, "
                             "or use history='none'.")
        status += f" ({samples:,} samples"
        if history == "path":
            status += f", {count:,} line graphics"
        status += ")"
    if frame is not None:
        frame = _integer(frame, "frame", 0)
        if frame >= len(trace.steps):
            raise ValueError(f"Saved frame {frame} is outside 0–{len(trace.steps)-1}")
        frames = (frame,)
    else:
        frames = _frame_indices(len(trace.steps), stride)
    if scalar and color_range is None:
        color_range = trace.scalar_range()
    options = _SceneOptions(history, length, port_file, color_range, color_map, cmap_min,
                            float(marker_size), float(wire_alpha), show_compass, label_ports, show_deposition)
    _LOG.info("%s", status)
    if output is None:
        return _play(trace, frames, fps, size, options, status)
    return _export(trace, frames, fps, size, output, options)
