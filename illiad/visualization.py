"""Interactive playback and PNG/MP4 exports for completed ion transport runs."""

from contextlib import closing, suppress
import logging
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryFile

import numpy as np

from ._visualization_data import (
    HISTORY_LIMIT, PARTICLE_LIMIT, PATH_LIMIT, SCALAR_UNITS,
    _frame_indices, _load_trace_data, _port_outline, _vessel_lines,
)
from ._wall_display import load_hidra_port_records

__all__ = ["animate_ions"]

_LOG = logging.getLogger(__name__)


def _integer(value, label, minimum):
    if (not isinstance(value, Integral) or isinstance(value, (bool, np.bool_))
            or value < minimum):
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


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

    def __init__(self, figure, trace, history, length, port_file, color_range):
        from matplotlib import colormaps

        self.trace = trace
        self.history = history
        self.length = length
        self.normalization = color_range
        self.cmap = colormaps["plasma"]
        self.subplot = figure[0, 0]
        subplot = self.subplot
        subplot.background_color = ("#131d2a",)
        subplot.toolbar = False

        major, minor = trace.major_radius, trace.minor_radius
        wire = [curve.astype(np.float32) for curve in _vessel_lines(major, minor)]
        subplot.add_line_collection(wire, colors="#718da880", thickness=0.9)
        if port_file is not None:
            try:
                ports = load_hidra_port_records(port_file)
            except FileNotFoundError:
                _LOG.warning("HIDRA port CSV unavailable at %s. Showing the vessel without port outlines.", port_file)
            else:
                if ports:
                    outlines = [_port_outline(port, major, minor).astype(np.float32) for port in ports]
                    subplot.add_line_collection(outlines, colors="#8ccdb9", thickness=1.3)

        count = len(trace.columns)
        self.points = np.zeros((count, 3), dtype=np.float32)
        self.colors = np.empty((count, 4), dtype=np.float32)
        self.base_colors = np.empty_like(self.colors)
        self.base_colors[:] = (1, 0.78, 0.28, 1)
        if trace.color == "particle":
            hue = np.remainder(trace.particle_ids * 0.61803398875, 1)
            self.base_colors[:] = colormaps["hsv"](hue)
        self.markers = subplot.add_scatter(self.points, sizes=8, colors=self.base_colors,
                                           edge_width=0, mode="simple", name="Active particles")

        if history != "none":
            self.history_points = np.zeros((length, count, 3), dtype=np.float32)
            self.history_colors = np.zeros((length, count, 4), dtype=np.float32)
            if history == "trail":
                self.trail = subplot.add_scatter(
                    self.history_points.reshape(-1, 3), sizes=4,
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
        if self.normalization is None:
            return ""
        low, high = self.normalization
        unit = SCALAR_UNITS[self.trace.color]
        return f"{self.trace.color.capitalize()} {low:.4g}–{high:.4g} {unit} (purple to yellow)"

    def _colors_at(self, rows):
        if self.normalization is None:
            return self.base_colors
        low, high = self.normalization
        values = self.trace.scalars(rows)
        if not np.isfinite(values).all():
            raise ValueError("Selected saved velocities yield nonfinite speed or kinetic energy")
        normalized = np.clip((values - low) / (high - low), 0, 1) if high > low else 0.5
        return self.cmap(0.20 + 0.80 * normalized)

    def update(self, frame):
        trace = self.trace
        self.points[:] = trace.points(frame)
        self.colors[:] = self._colors_at(frame)
        self.colors[:, 3] = trace.active(frame)
        if not np.isfinite(self.points).all():
            raise ValueError(f"Nonfinite selected positions at saved frame {frame}")
        self.markers.data[:] = self.points
        self.markers.colors[:] = self.colors

        if self.history != "none":
            points, rows, valid = trace.history(frame, self.length)
            self.history_points[:] = points
            if not np.isfinite(self.history_points).all():
                raise ValueError(f"Nonfinite selected history at saved frame {frame}")
            self.history_colors[:] = self._colors_at(rows)
            if self.history == "trail":
                # Fade by age in saved levels so a lost particle's trail recedes.
                fade = np.maximum(0, 1 - (frame - rows) / self.length)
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
        if self.normalization is not None:
            title += f"  |  tᵥ {trace.velocity_time_s[frame]:.4g} s"
            low, high = self.normalization
            title += f"  |  {low:.3g}–{high:.3g} {SCALAR_UNITS[trace.color]}"
        self.subplot.title = title


def _play(trace, frames, fps, size, history, length, port_file, color_range, status):
    try:
        from PySide6 import QtCore, QtWidgets
        from rendercanvas.qt import QRenderWidget
    except ImportError as exc:
        raise ImportError('Interactive playback requires PySide6. Install with pip install ".[viewer]".') from exc

    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QtWidgets.QApplication([])

    class TraceWindow(QtWidgets.QWidget):
        def closeEvent(self, event):
            timer.stop()
            canvas.close()
            super().closeEvent(event)

    window = TraceWindow()
    window.setWindowTitle("ILLIAD ion trajectories")
    window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
    canvas = QRenderWidget(parent=window, size=size)
    timer = QtCore.QTimer(window)
    try:
        figure = _graphics_figure(canvas, size, trace.major_radius + trace.minor_radius)
        scene = _IonScene(figure, trace, history, length, port_file, color_range)
        root = QtWidgets.QVBoxLayout(window)
        root.addWidget(canvas, stretch=1)
        root.addWidget(QtWidgets.QLabel("  |  ".join(filter(None, (status, scene.scale_label)))))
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


def _export(trace, frames, fps, size, output, history, length, port_file, color_range):
    encoder = _encoder() if output.suffix.lower() == ".mp4" else None
    try:
        from rendercanvas.offscreen import RenderCanvas
    except ImportError as exc:
        raise ImportError('Ion visualization requires rendercanvas. Install with pip install ".[viewer]".') from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".ion-", suffix=output.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        canvas = RenderCanvas(size=size, pixel_ratio=1)
        try:
            figure = _graphics_figure(canvas, size, trace.major_radius + trace.minor_radius)
            scene = _IonScene(figure, trace, history, length, port_file, color_range)
            if scene.scale_label:
                _LOG.info("%s", scene.scale_label)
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
                from PIL import Image

                Image.fromarray(next(images())).save(temporary, format="PNG")
                with Image.open(temporary) as saved:
                    if saved.size != size:
                        raise RuntimeError(f"Decoded PNG size {saved.size} does not match requested {size}")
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
                 port_file="input_files/HIDRA_ports.csv", color_range=None):
    """View a completed transport run or export a PNG/MP4 using fastplotlib.

    Select original particle IDs, or display up to 64 evenly sampled tracked
    columns by default. Explicit selections are capped at 512 (128 with
    connected paths). History is "trail", "path" or "none". Its length is
    measured in saved levels, independent of the playback stride.
    Use color="solid", "particle", "speed" (km/s) or "energy" (eV). The scalar
    range is fixed for the session and can be overridden with (low, high).
    Pass port_file=None to omit the approximate HIDRA port outlines.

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
    length = _integer(history_length, "history_length", 1)
    if length > HISTORY_LIMIT or (history == "path" and length < 2):
        raise ValueError(f"history_length must be at most {HISTORY_LIMIT} and at least 2 for paths")
    stride = _integer(frame_stride, "frame_stride", 1)
    if isinstance(fps, (bool, np.bool_)) or not isinstance(fps, Real) or not isfinite(fps) or fps <= 0:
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
            if color not in SCALAR_UNITS or not (isfinite(low) and isfinite(high) and 0 <= low < high):
                raise ValueError
            color_range = float(low), float(high)
        except (TypeError, ValueError) as exc:
            raise ValueError("color_range requires speed/energy and finite 0 <= low < high in color units") from exc

    limit = PATH_LIMIT if history == "path" else PARTICLE_LIMIT
    trace = _load_trace_data(run, particle_ids, color, limit)
    if frame is not None:
        frame = _integer(frame, "frame", 0)
        if frame >= len(trace.steps):
            raise ValueError(f"Saved frame {frame} is outside 0–{len(trace.steps)-1}")
        frames = (frame,)
    else:
        frames = _frame_indices(len(trace.steps), stride)
    if color in SCALAR_UNITS and color_range is None:
        color_range = trace.scalar_range()
    status = f"Showing {len(trace.columns)} of {trace.positions.shape[1]} tracked particles"
    _LOG.info("%s", status)
    if output is None:
        return _play(trace, frames, fps, size, history, length, port_file, color_range, status)
    return _export(trace, frames, fps, size, output, history, length, port_file, color_range)
