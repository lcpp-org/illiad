"""Viewer-facing transport semantics without a window or graphics adapter."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

from matplotlib import colormaps
from matplotlib.colors import to_rgba
import numpy as np
import pytest

from illiad import visualization
from illiad._visualization_data import (
    _TraceData, _compass_rose_lines, _frame_indices, _load_trace_data, _port_label_positions, _port_outline,
    _select_columns, _torus_points, _vessel_lines,
)
from illiad._wall_display import HidraPort, load_hidra_port_records
from illiad.colors import UIUC_CMAP
from illiad.stages import StagePaths
from illiad.utilities.physical_constants import JOULES_PER_EV, KG_PER_AMU
from illiad.visualization import animate_ions

SOURCE = Path(__file__).resolve().parents[1]
PORTS = SOURCE / "input_files/HIDRA_ports.csv"


@pytest.fixture
def transport_run(tmp_path):
    paths = StagePaths("HIDRA", "standard", "test-field", "core", "seeded", output_root=tmp_path)
    paths.data.mkdir(parents=True)
    # Use manifest references other than the producer's default filenames.
    results = dict(N_PARTICLES=16, N_TRACKED=4, N_SAVED_LEVELS=4, INTEGRATION_UPDATES=7,
                   N_WALL_IMPACTS=2, INTEGRATED_TIME_S=7e-6, TRACE_POSITION_FILE="pos.npy", TRACE_VELOCITY_FILE="vel.npy",
                   TRACE_SAMPLING_FILE="levels.npz", IMPACTS_FILE="hits.npz", WALL_FILE="wall.npy")
    configuration = {
        "GEOMETRY": {"RMAJOR_M": 0.8, "RMINOR_M": 0.23},
        "ION": {"MASS_AMU": 6.0, "CHARGE_NUM": 3},
        "MAGNETIC": {"PHI_OFFSET_DEG": 47.5},
        "INTEGRATION": {"DT": 1e-6},
    }
    paths.manifest.write_text(json.dumps(dict(schema_version=3, stage=paths.stage, complete=True,
                                             configuration=configuration, results=results)))
    positions = np.zeros((4, 4, 3))
    positions[..., 0] = 0.8
    positions[:, 0, 2] = [0, 0.10, 0.24, 0.24]  # impact between levels 1 and 2
    positions[:, 2, 1] = [0, 0.67, 0.67, 0.67]  # impact exactly on level 1
    positions[:, 3, 2] = [0, 0.02, 0.04, 0.05]  # survivor, including the short last interval
    velocities = np.zeros_like(positions)
    velocities[:, 0, :2] = [[3000, 4000], [0, 1000], [0, 6000], [0, 6000]]
    velocities[:, 2, 0] = [2000, 5000, 5000, 5000]
    velocities[:, 3, 2] = [3000, 7000, 8000, 9000]
    np.save(paths.data / "pos.npy", positions)
    np.save(paths.data / "vel.npy", velocities)
    steps = np.array([0, 3, 6, 7])
    np.savez(paths.data / "levels.npz", particle_ids=[12, 2, 9, 5], steps=steps, time_s=steps * 1e-6,
             velocity_time_s=np.maximum(steps - 0.5, 0) * 1e-6)
    # Impact rows have their own order and use original particle IDs.
    np.savez(paths.data / "hits.npz", particle_ids=[9, 12], impact_step=[3, 4])
    wall = np.zeros((7, 2))
    wall[6] = [2, 3]
    np.save(paths.data / "wall.npy", wall)
    return paths


def test_selection_times_and_active_markers(transport_run):
    data = _load_trace_data(transport_run, [9, 5, 12, 2], "solid", 128)
    np.testing.assert_array_equal(data.columns, [2, 3, 0, 1])
    np.testing.assert_array_equal(data.particle_ids, [9, 5, 12, 2])
    np.testing.assert_array_equal(data.steps, [0, 3, 6, 7])
    np.testing.assert_allclose(data.time_s, [0, 3e-6, 6e-6, 7e-6], atol=1e-15)
    np.testing.assert_allclose(data.velocity_time_s, [0, 2.5e-6, 5.5e-6, 6.5e-6], atol=1e-15)
    np.testing.assert_array_equal(data.active(0), [True, True, True, True])
    np.testing.assert_array_equal(data.active(1), [False, True, True, True])
    np.testing.assert_array_equal(data.active(2), [False, True, False, True])
    np.testing.assert_array_equal(data.active(3), data.active(2))
    np.testing.assert_array_equal(data.points(3)[3], [0.8, 0, 0])
    np.testing.assert_array_equal(_frame_indices(4, 2), [0, 2, 3])
    np.testing.assert_array_equal(_frame_indices(4, 9), [0, 3])
    with pytest.raises(ValueError, match="Original particle ID 1 was not tracked"):
        animate_ions(transport_run, particle_ids=[1])
    with pytest.raises(ValueError, match="must be unique"):
        animate_ions(transport_run, particle_ids=[9, 9])


def test_bounded_history_includes_one_terminal_sample_and_is_seek_independent(transport_run):
    data = _load_trace_data(transport_run, [9, 12, 5], "solid", 128)
    np.testing.assert_array_equal(data.history_lengths, [2, 3, 4])
    xyz, rows, valid = data.history(3, 3)
    np.testing.assert_array_equal(rows, [[0, 0, 1], [0, 1, 2], [1, 2, 3]])
    np.testing.assert_array_equal(valid, [[False, True, True], [True, True, True], [True, True, True]])
    np.testing.assert_array_equal(xyz[valid[:, 0], 0, 1], [0, 0.67])
    np.testing.assert_array_equal(xyz[valid[:, 1], 1, 2], [0, 0.10, 0.24])
    np.testing.assert_array_equal(xyz[valid[:, 2], 2, 2], [0.02, 0.04, 0.05])
    data.history(0, 3)
    data.history(2, 3)
    data.history(1, 3)
    for actual, direct in zip(data.history(3, 3), (xyz, rows, valid), strict=True):
        np.testing.assert_array_equal(actual, direct)
    # A fading trail has aged out by the time its terminal sample falls outside the window.
    _, trail_rows, valid = data.history(3, 2)
    np.testing.assert_array_equal(valid & (3 - trail_rows < 2), [[False, False, True], [False, True, True]])


def test_velocity_colors_use_saved_values_and_resolved_mass(transport_run):
    speed = _load_trace_data(transport_run, [12, 2, 5], "speed", 512)
    energy = _load_trace_data(transport_run, [12, 2, 5], "energy", 512)
    assert isinstance(speed.velocities, np.memmap)
    np.testing.assert_array_equal(speed.scalars(0), [5, 0, 3])
    np.testing.assert_array_equal(speed.scalars(3), [6, 0, 9])
    factor = 0.5 * 6.0 * KG_PER_AMU / JOULES_PER_EV
    np.testing.assert_allclose(energy.scalars(0), factor * np.array([5000, 0, 3000])**2, rtol=1e-14)
    assert speed.scalar_range() == (0, 9)
    assert energy.scalar_range() == pytest.approx((0, factor * 9000**2), rel=1e-14)
    # A corrupt repeated tail must not affect the normalization of valid history.
    velocities = np.load(transport_run.data / "vel.npy", mmap_mode="r+")
    velocities[3, 0] = [1e10, 0, 0]
    assert speed.scalar_range() == (0, 9)


def test_sparse_selection_and_lazy_velocity_loading(transport_run):
    (transport_run.data / "vel.npy").unlink()
    data = _load_trace_data(transport_run, [2], "particle", 512)
    assert data.velocities is None
    assert isinstance(data.positions, np.memmap)
    assert data.positions.flags.writeable is False
    # Reject broad selections from the mapped history at the actual access boundary.
    class SparseOnly:
        def __getitem__(self, key):
            if isinstance(key, tuple):
                assert np.asarray(key[0]).shape == (2, 1)
                np.testing.assert_array_equal(key[1], [1])
            else:
                assert isinstance(key, int)
            return data_positions[key]

    data_positions = data.positions
    data.positions = SparseOnly()
    assert data.points(3).shape == (1, 3)
    assert data.history(3, 2)[0].shape == (2, 1, 3)
    with pytest.raises(FileNotFoundError, match="TRACE_VELOCITY_FILE"):
        _load_trace_data(transport_run, [2], "energy", 512)
    default = _select_columns(np.arange(2000), None, None)
    np.testing.assert_array_equal(default, np.linspace(0, 1999, 64, dtype=np.intp))


@pytest.mark.parametrize("tracked", [0, 1])
def test_single_level_and_no_tracking(transport_run, tracked):
    doc = json.loads(transport_run.manifest.read_text())
    doc["results"].update(N_TRACKED=tracked, N_SAVED_LEVELS=1, N_WALL_IMPACTS=0, INTEGRATION_UPDATES=0,
                          INTEGRATED_TIME_S=0.0)
    transport_run.manifest.write_text(json.dumps(doc))
    np.save(transport_run.data / "pos.npy", np.zeros((1, tracked, 3)))
    np.savez(transport_run.data / "levels.npz", particle_ids=np.arange(tracked), steps=[0],
             time_s=[0.0], velocity_time_s=[0.0])
    np.savez(transport_run.data / "hits.npz", particle_ids=np.empty(0, int), impact_step=np.empty(0, int))
    np.save(transport_run.data / "wall.npy", np.zeros((7, 0)))
    if tracked == 0:
        with pytest.raises(ValueError, match="No tracked particles"):
            animate_ions(transport_run)
    else:
        data = _load_trace_data(transport_run, None, "solid", 512)
        assert data.active(0).tolist() == [True]
        assert data.history(0, 3)[2][:, 0].tolist() == [False, False, True]
        assert _frame_indices(1, 9).tolist() == [0]


@pytest.mark.parametrize(("product", "replacement", "error"), [
    ("pos.npy", np.zeros((4, 4, 2)), "shape"),
    ("vel.npy", np.zeros((4, 3, 3)), "shape"),
    ("wall.npy", np.zeros((7, 2)), "disagrees"),
    ("hits.npz", {"particle_ids": [9, 9], "impact_step": [3, 4]}, "impact steps"),
    ("levels.npz", {"particle_ids": [12, 2, 9, 5], "steps": [0, 3, 6, 7],
                    "time_s": [0., 0., 6., 7.], "velocity_time_s": [0., 2.5, 5.5, 6.5]}, "timestamps"),
    ("levels.npz", b"This is not a NumPy archive.", "Invalid transport product"),
    ("pos.npy", None, "Missing TRACE_POSITION_FILE"),
])
def test_product_validation(transport_run, product, replacement, error):
    path = transport_run.data / product
    if replacement is None:
        path.unlink()
    elif isinstance(replacement, np.ndarray):
        np.save(path, replacement)
    elif isinstance(replacement, bytes):
        path.write_bytes(replacement)
    else:
        np.savez(path, **replacement)
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        animate_ions(transport_run, color="speed")


@pytest.mark.parametrize(("options", "message"), [
    ({"output": "preview.png"}, "saved frame"),
    ({"output": "preview.png", "frame": 4}, "outside"),
    ({"output": "preview.png", "frame": -1}, "frame"),
    ({"output": "movie.mp4", "frame": 0}, "saved frame"),
    ({"output": "movie.gif"}, "suffix"),
    ({"output": "movie.mp4", "resolution": (383, 256)}, "requires even"),
    ({"output": "movie.mp4", "resolution": (0, 256)}, "width"),
    ({"output": "movie.mp4", "resolution": (1920.5, 1080)}, "width"),
    ({"fps": float("nan")}, "positive"),
    ({"frame_stride": 0}, "frame_stride"),
    ({"color": "energy", "cmap": "missing"}, "Invalid cmap"),
    ({"color": "speed", "cmap": 3}, "Invalid cmap"),
    ({"color": "energy", "color_range": (20, 20)}, "color_range"),
    ({"color": "speed", "color_range": (-1, 20)}, "color_range"),
    ({"color": "speed", "color_range": (0, float("inf"))}, "color_range"),
    ({"color_range": (0, 20)}, "color_range"),
    ({"marker_size": 0}, "marker_size"),
    ({"marker_size": float("inf")}, "marker_size"),
    ({"marker_size": True}, "marker_size"),
    ({"wire_alpha": -0.1}, "wire_alpha"),
    ({"wire_alpha": 1.1}, "wire_alpha"),
    ({"wire_alpha": float("nan")}, "wire_alpha"),
    ({"max_particles": 0}, "max_particles"),
    ({"max_history_samples": 0}, "max_history_samples"),
    ({"particle_ids": [5, 2], "max_particles": 1}, "Increase max_particles"),
    ({"particle_ids": [5.0]}, "integer particle IDs"),
    ({"particle_ids": []}, "at least one"),
    ({"history": "path", "history_length": 1}, "history_length"),
])
def test_public_options_fail_before_rendering(transport_run, tmp_path, options, message):
    if "output" in options:
        options = {**options, "output": tmp_path / options["output"]}
    with pytest.raises(ValueError, match=message):
        animate_ions(transport_run, **options)
    assert not list(tmp_path.glob("movie.*"))
    assert not list(tmp_path.glob("preview.*"))


def test_transport_manifest_completion_and_type(transport_run):
    with pytest.raises(ValueError, match="completed ion transport"):
        animate_ions(transport_run.ancestors[1])
    doc = json.loads(transport_run.manifest.read_text())
    doc["complete"] = False
    transport_run.manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Stage is incomplete"):
        animate_ions(transport_run)


def test_vessel_and_port_geometry(transport_run):
    data = _load_trace_data(transport_run, None, "solid", 512)
    major, minor = data.major_radius, data.minor_radius
    assert (major, minor) == (0.8, 0.23)
    np.testing.assert_allclose(_vessel_lines(major, minor)[0][[0, 24, 48], :],
                               [[1.03, 0, 0], [0.8, 0, 0.23], [0.57, 0, 0]], atol=1e-12)
    doc = json.loads(transport_run.manifest.read_text())
    doc["configuration"]["MAGNETIC"]["PHI_OFFSET_DEG"] = 0.0
    transport_run.manifest.write_text(json.dumps(doc))
    without_offset = _load_trace_data(transport_run, None, "solid", 512)
    np.testing.assert_array_equal(_vessel_lines(major, minor),
                                  _vessel_lines(without_offset.major_radius, without_offset.minor_radius))
    compass, north_label = _compass_rose_lines(minor)
    other_compass, other_label = _compass_rose_lines(without_offset.minor_radius)
    for line, other in zip(compass, other_compass, strict=True):
        np.testing.assert_array_equal(line, other)
    np.testing.assert_array_equal(north_label, other_label)
    actual_ports = load_hidra_port_records(PORTS)
    for (_, point), (_, other) in zip(_port_label_positions(actual_ports, major, minor),
                                      _port_label_positions(actual_ports, without_offset.major_radius,
                                                            without_offset.minor_radius), strict=True):
        np.testing.assert_array_equal(point, other)
    np.testing.assert_allclose(_torus_points([0, np.pi/2, 2*np.pi], 0, major, minor),
                               [[1.03, 0, 0], [0, -1.03, 0], [1.03, 0, 0]], atol=1e-12)
    for csv_phi, expected in ((216, 306), (72, 90), (162, 0)):
        port = HidraPort(csv_phi, 30.0, 14.0, 5.0, "", "")
        outline = _port_outline(port, major, minor)
        np.testing.assert_allclose(outline[0], outline[-1], atol=1e-12)
        xyz = outline[16]  # zero toroidal displacement, upper poloidal extent
        assert np.degrees(-np.arctan2(xyz[1], xyz[0])) % 360 == pytest.approx(expected, abs=1e-5)
        assert xyz[2] == pytest.approx(minor * np.sin(np.radians(32.5)), abs=1e-12)


def test_historical_compass_positions():
    lines, label = _compass_rose_lines(0.19)
    center = np.array([0, 0, -0.205])
    north = np.array([-0.9510565163, -0.3090169944, 0.0])  # phi = 162 degrees clockwise
    east = np.array([-0.3090169944, 0.9510565163, 0.0])
    tip = 0.18 * north
    assert [len(line) for line in lines] == [96, 2, 2, 3]
    np.testing.assert_allclose(lines[0][[0, -1]], [center + tip] * 2, atol=2e-8)
    np.testing.assert_allclose(np.linalg.norm(lines[0] - center, axis=1), 0.18, atol=2e-8)
    np.testing.assert_allclose(lines[1] - center, [-0.78 * tip, tip], atol=2e-8)
    np.testing.assert_allclose(lines[2] - center, [-0.126 * east, 0.126 * east], atol=2e-8)
    np.testing.assert_allclose(lines[3] - center,
                               [0.77 * tip + 0.0234 * east, tip, 0.77 * tip - 0.0234 * east], atol=2e-8)
    np.testing.assert_allclose(label, center + 1.22 * tip, atol=2e-8)


def test_label_geometry_uses_actual_landmarks_and_csv_theta():
    ports = load_hidra_port_records(PORTS)
    labels = dict(_port_label_positions(ports + ports, 0.72, 0.19))
    assert len(list(_port_label_positions(ports + ports, 0.72, 0.19))) == 2
    assert set(labels) == {"RLP", "HIDRA-MAT"}
    for name, csv_phi, theta, phi in (("RLP", 216, 0, 306), ("HIDRA-MAT", 72, 0, 90)):
        port = next(port for port in ports if port.component == name)
        assert (port.phi_csv_deg, port.theta_deg) == (csv_phi, theta)
        outline = _port_outline(port, 0.72, 0.19)
        label = labels[name]
        assert np.degrees(-np.arctan2(label[1], label[0])) % 360 == pytest.approx(phi, abs=1e-12)
        assert np.degrees(-np.arctan2(outline[16, 1], outline[16, 0])) % 360 == pytest.approx(phi, abs=1e-5)
        assert label[2] == 0
        assert np.linalg.norm(label[:2]) == pytest.approx(0.955)
    above_midplane = HidraPort(216, 30, 14, 5, "RLP", "test")
    _, label = next(_port_label_positions([above_midplane], 0.72, 0.19))
    assert label[2] == pytest.approx(0.235 * np.sin(np.pi / 6))
    assert np.linalg.norm(label[:2]) == pytest.approx(0.72 + 0.235 * np.cos(np.pi / 6))


class RecordingSubplot:
    """Capture persistent graphics without importing the viewer extras."""

    def __init__(self):
        self.collections = []
        self.texts = []
        self.scatters = []

    def add_line_collection(self, lines, **kwargs):
        self.collections.append((lines, kwargs))

    def add_text(self, text, **kwargs):
        self.texts.append((text, kwargs))

    def add_scatter(self, data, *, colors, **kwargs):
        scatter = SimpleNamespace(data=data.copy(), colors=colors.copy(), **kwargs)
        self.scatters.append(scatter)
        return scatter

    def add_line(self, data, *, colors, **kwargs):
        return SimpleNamespace(data=data.copy(), colors=colors.copy(), **kwargs)


@pytest.fixture
def capture_scene(monkeypatch):
    def play(trace, frames, fps, size, options, status):
        subplot = RecordingSubplot()
        scene = visualization._IonScene({(0, 0): subplot}, trace, options, size)
        return scene, status

    monkeypatch.setattr(visualization, "_play", play)


@pytest.mark.parametrize(("kwargs", "expected", "minimum"), [
    ({}, colormaps["plasma"], 0.20),
    ({"cmap": "UIUC"}, UIUC_CMAP, 0),
    ({"cmap": UIUC_CMAP}, UIUC_CMAP, 0),
    ({"cmap": "viridis"}, colormaps["viridis"], 0),
    ({"cmap": colormaps["plasma"]}, colormaps["plasma"], 0),
])
def test_fixed_scalar_colors(transport_run, capture_scene, monkeypatch, kwargs, expected, minimum):
    def unexpected_scan(trace):
        pytest.fail("Explicit limits should skip scanning velocities")

    monkeypatch.setattr(_TraceData, "scalar_range", unexpected_scan)
    scene, _ = animate_ions(transport_run, color="energy", color_range=(0.1, 1), history="none", **kwargs)
    trace = scene.trace
    for frame in (0, 3, 1, 0):
        scene.update(frame)
        norm = np.clip((trace.scalars(frame) - 0.1) / 0.9, 0, 1)
        np.testing.assert_allclose(scene.colors[:, :3], expected(minimum + (1 - minimum) * norm)[:, :3],
                                   atol=3e-8, rtol=0)
        np.testing.assert_array_equal(scene.markers.colors[:, 3], trace.active(frame))
        assert f"Energy 0.1–1 eV ({expected.name})" in scene.subplot.title


@pytest.mark.parametrize(("color", "cmap", "limits", "deposition"), [
    ("energy", "UIUC", (0, 20), to_rgba("#707372")),
    ("energy", "viridis", (0.1, 1), colormaps["viridis"](0.0)),
    ("energy", "plasma", (0.1, 1), colormaps["plasma"](0.20)),
    ("solid", "UIUC", None, to_rgba("#707372")),
    ("particle", "UIUC", None, to_rgba("#707372")),
    ("speed", "viridis", (0, 10), to_rgba("#707372")),
])
def test_deposition_uses_fixed_color_and_saved_positions(transport_run, capture_scene, color, cmap, limits,
                                                         deposition):
    options = dict(particle_ids=[9, 12, 2, 5], color=color, cmap=cmap, color_range=limits, history="none")
    visible, _ = animate_ions(transport_run, **options, show_deposition=True)
    hidden, _ = animate_ions(transport_run, **options, show_deposition=False)
    expected_active = [[True, True, True, True], [False, True, True, True],
                       [False, False, True, True], [False, False, True, True]]
    initial = None
    for frame in (0, 3, 1, 2, 3, 0):
        visible.update(frame)
        hidden.update(frame)
        active = np.array(expected_active[frame])
        np.testing.assert_array_equal(visible.markers.colors[:, 3], 1)
        np.testing.assert_array_equal(hidden.markers.colors[:, 3], active)
        np.testing.assert_array_equal(visible.markers.colors[active], hidden.markers.colors[active])
        np.testing.assert_allclose(visible.markers.colors[~active],
                                   np.broadcast_to(deposition, ((~active).sum(), 4)), atol=3e-8, rtol=0)
        np.testing.assert_allclose(visible.markers.data, visible.trace.points(frame), atol=3e-8, rtol=0)
        if frame >= 1:
            np.testing.assert_allclose(visible.markers.data[0], [0.8, 0.67, 0], atol=3e-8, rtol=0)
        if frame >= 2:
            np.testing.assert_allclose(visible.markers.data[1], [0.8, 0, 0.24], atol=3e-8, rtol=0)
        if frame == 0 and initial is None:
            initial = visible.markers.colors.copy(), visible.markers.data.copy()
        elif frame == 0:
            np.testing.assert_array_equal(visible.markers.colors, initial[0])
            np.testing.assert_array_equal(visible.markers.data, initial[1])
    assert visible.markers.sizes == hidden.markers.sizes


def test_deposition_does_not_add_zero_to_automatic_limits(transport_run, capture_scene):
    options = dict(particle_ids=[9, 12, 5], color="energy", history="none")
    hidden, _ = animate_ions(transport_run, **options)
    visible, _ = animate_ions(transport_run, **options, show_deposition=True)
    assert visible.options.color_range == hidden.options.color_range == visible.trace.scalar_range()
    assert visible.options.color_range[0] > 0


@pytest.mark.parametrize("history", ["trail", "path"])
def test_deposition_does_not_extend_history(transport_run, capture_scene, history):
    options = dict(particle_ids=[9, 5], color="energy", history=history, history_length=2)
    visible, _ = animate_ions(transport_run, **options, show_deposition=True)
    hidden, _ = animate_ions(transport_run, **options)
    visible.update(3)
    final = visible.markers.colors.copy(), visible.markers.data.copy()
    for frame in (0, 1, 2, 3):
        visible.update(frame)
        hidden.update(frame)
        np.testing.assert_array_equal(visible.history_points, hidden.history_points)
        np.testing.assert_array_equal(visible.history_colors, hidden.history_colors)
    np.testing.assert_array_equal(visible.markers.colors, final[0])
    np.testing.assert_array_equal(visible.markers.data, final[1])
    assert visible.markers.colors[0, 3] == 1
    np.testing.assert_array_equal(visible.history_colors[:, 0, 3], 0 if history == "trail" else np.float32(0.9))
    np.testing.assert_allclose(visible.history_points[:, 0, 1], [0, 0.67], atol=3e-8, rtol=0)


def test_scene_annotations_opacity_and_marker_size(transport_run, capture_scene, monkeypatch):
    calls = []

    def read_ports(path):
        calls.append(path)
        return load_hidra_port_records(path)

    monkeypatch.setattr(visualization, "load_hidra_port_records", read_ports)
    scene, _ = animate_ions(transport_run, port_file=PORTS, show_compass=True, label_ports=True,
                            marker_size=6, wire_alpha=0.3)
    collections = scene.subplot.collections
    labels = scene.subplot.texts
    assert calls == [PORTS]
    assert [text for text, _ in labels] == ["RLP", "HIDRA-MAT", "N"]
    assert all(options["screen_space"] for _, options in labels)
    assert len(collections) == 3
    assert collections[0][1]["colors"] == pytest.approx((113/255, 141/255, 168/255, 0.3))
    assert collections[1][1]["colors"] == "#8ccdb9"
    assert collections[2][1]["colors"] == "#f5f7facc"
    assert [graphic.sizes for graphic in scene.subplot.scatters] == [6, 3]
    for frame in (3, 0, 2, 1):
        scene.update(frame)
    assert calls == [PORTS]
    assert len(collections) == 3 and len(labels) == 3

    high_res, _ = animate_ions(transport_run, port_file=PORTS, show_compass=True, label_ports=True,
                               resolution=(3840, 2160))
    assert [text_options["font_size"] for _, text_options in high_res.subplot.texts] == [48, 48, 54]
    assert [text_options["offset"] for _, text_options in high_res.subplot.texts] == [
        text_options["offset"] for _, text_options in labels
    ]


@pytest.mark.parametrize("port_mode", ("disabled", "omitted", "missing"))
def test_scene_optional_annotations(transport_run, capture_scene, caplog, tmp_path, port_mode):
    port_file = {"disabled": PORTS, "omitted": None, "missing": tmp_path / "not-found.csv"}[port_mode]
    scene, _ = animate_ions(transport_run, port_file=port_file, label_ports=port_mode != "disabled")
    assert not scene.subplot.texts
    assert len(scene.subplot.collections) == (2 if port_mode == "disabled" else 1)
    assert ("HIDRA port CSV unavailable" in caplog.text) == (port_mode == "missing")
    assert scene.markers.sizes == 8
    assert scene.subplot.collections[0][1]["colors"][-1] == 128/255


@pytest.fixture
def large_run(transport_run):
    count = 30_000
    doc = json.loads(transport_run.manifest.read_text())
    doc["results"].update(N_TRACKED=count, N_PARTICLES=count + 7)
    transport_run.manifest.write_text(json.dumps(doc))
    steps = np.array([0, 3, 6, 7])
    ids = np.arange(count)[::-1]
    np.savez(transport_run.data / "levels.npz", particle_ids=ids, steps=steps,
             time_s=steps * 1e-6, velocity_time_s=np.maximum(steps - 0.5, 0) * 1e-6)
    coordinates = np.zeros((4, count, 3), dtype=np.float32)
    coordinates[..., 0] = np.linspace(0.6, 1, count)
    coordinates[:, :, 2] = [[0], [0.1], [0.2], [0.22]]
    coordinates[2:, ids == 9] = coordinates[1, ids == 9]
    coordinates[3:, ids == 12] = coordinates[2, ids == 12]
    np.save(transport_run.data / "pos.npy", coordinates)
    np.save(transport_run.data / "vel.npy", coordinates * 6000)
    return transport_run


@pytest.mark.parametrize(("cap", "count", "deposition"), [
    (513, 513, False), (30_000, 30_000, False), (50_000, 30_000, False), (30_000, 30_000, True),
])
def test_large_selections_keep_one_scatter_and_impact_timing(large_run, capture_scene, cap, count, deposition):
    scene, status = animate_ions(large_run, max_particles=cap, color="energy", color_range=(0, 20),
                                 history="none", port_file=None, show_deposition=deposition)
    trace = scene.trace
    assert f"{count:,} selected / 30,000 tracked / 30,007 simulated" in status
    assert "History none" in status
    assert trace.columns.size == count
    assert isinstance(trace.positions, np.memmap) and isinstance(trace.velocities, np.memmap)
    assert not hasattr(scene, "history_points") and not hasattr(scene, "history_colors")
    assert len(scene.subplot.scatters) == 1
    scene.update(0)
    assert np.all(scene.markers.colors[:, 3] == 1)
    scene.update(3)
    np.testing.assert_array_equal(scene.markers.data, trace.positions[3, trace.columns])
    hidden = np.isin(trace.particle_ids, [9, 12]) & (not deposition)
    np.testing.assert_array_equal(scene.markers.colors[:, 3] == 0, hidden)


def test_explicit_large_selection_and_history_budget(large_run, capture_scene):
    ids = list(range(40, 960))
    scene, _ = animate_ions(large_run, particle_ids=ids, history="none", port_file=None)
    np.testing.assert_array_equal(scene.trace.particle_ids, ids)
    with pytest.raises(ValueError, match="require 720,000 history samples.*max_history_samples"):
        animate_ions(large_run, max_particles=30_000, history="trail")
    scene, status = animate_ions(large_run, particle_ids=ids, history="trail", port_file=None,
                                 history_length=300, max_history_samples=300_000)
    assert scene.history_points.shape == (300, len(ids), 3)
    assert "276,000 samples" in status


def test_automatic_range_chunks_large_scans(large_run, monkeypatch):
    trace = _load_trace_data(large_run, None, "speed", 30_000)
    full_range = trace.scalar_range()
    read_rows = []

    def scalars(rows):
        read_rows.extend(rows.ravel())
        assert rows.size * len(trace.columns) <= 256 * 1024
        return np.broadcast_to(rows, (rows.size, len(trace.columns)))

    monkeypatch.setattr(trace, "scalars", scalars)
    trace.history_lengths = np.full_like(trace.history_lengths, 23)
    assert trace.scalar_range() == (0.0, 22.0)
    np.testing.assert_array_equal(read_rows, np.arange(23))
    assert 0 < full_range[0] < full_range[1]


@pytest.fixture
def research_script(monkeypatch):
    calls = []
    monkeypatch.setattr(visualization, "animate_ions", lambda run, **options: calls.append((run, options)))
    script = runpy.run_path(str(SOURCE / "misc_scripts/animate_ions.py"))
    return script["main"], calls


@pytest.mark.parametrize(("args", "fps", "resolution", "frame"), [
    ([], 60, None, None),
    (["--output", "trace.mp4"], 120, (3840, 2160), None),
    (["--output", "trace.mp4", "--resolution", "1920", "1080", "--fps", "60"], 60, [1920, 1080], None),
    (["--output", "preview.png", "--frame", "35"], 60, None, 35),
])
def test_research_script_invocation_defaults(research_script, args, fps, resolution, frame):
    main, calls = research_script
    main(["test-field", "core", "seeded", *args])
    (run, options), = calls
    assert run == StagePaths("HIDRA", "standard", "test-field", "core", "seeded")
    assert options == dict(
        particle_ids=None, color="energy", cmap="UIUC", color_range=(0, 20), max_particles=30000,
        marker_size=4, history="none", history_length=24, frame_stride=2, fps=fps, resolution=resolution,
        output=Path(args[1]) if args else None, frame=frame, wire_alpha=0.3, show_compass=True,
        label_ports=True, port_file=Path("input_files/HIDRA_ports.csv"), show_deposition=True,
    )


def test_research_script_overrides(research_script, tmp_path):
    main, calls = research_script
    ids = ["test-field", "core", "seeded"]
    main([*ids, "--basis", "fine", "--output-root", str(tmp_path), "--vmin", "1", "--vmax", "100",
          "--max-particles", "50000", "--ids", "12", "2", "--history", "path", "--history-length", "128",
          "--marker-size", "3", "--stride", "4", "--wire-alpha", "0.15", "--cmap", "viridis",
          "--no-compass", "--no-label-ports", "--no-deposition", "--port-file", "other.csv"])
    (run, options), = calls
    assert run == StagePaths("HIDRA", "fine", *ids, output_root=tmp_path)
    assert options == dict(
        particle_ids=[12, 2], color="energy", cmap="viridis", color_range=(1, 100), max_particles=50000,
        marker_size=3, history="path", history_length=128, frame_stride=4, fps=60, resolution=None,
        output=None, frame=None, wire_alpha=0.15, show_compass=False, label_ports=False,
        port_file=Path("other.csv"), show_deposition=False,
    )
    main([*ids, "--color", "speed", "--no-ports", "--deposition"])
    _, options = calls[-1]
    assert options["port_file"] is None and not options["label_ports"]
    assert options["color"] == "speed" and options["color_range"] is None
    assert options["show_deposition"] is True


@pytest.mark.parametrize("args", [
    ["--output", "preview.png"], ["--output", "trace.mp4", "--frame", "1"],
    ["--frame", "1"], ["--output", "trace.gif"], ["--no-ports", "--port-file", "p.csv"],
    ["--color", "solid", "--vmin", "1"], ["--color", "speed", "--vmax", "1"],
])
def test_research_script_rejects_incompatible_arguments(research_script, args):
    main, calls = research_script
    with pytest.raises(SystemExit, match="^2$"):
        main(["test-field", "core", "seeded", *args])
    assert not calls


def test_research_script_help(research_script, capsys):
    main, _ = research_script
    with pytest.raises(SystemExit, match="^0$"):
        main(["--help"])
    help_text = capsys.readouterr().out
    assert "MAGNETIC_ID PROFILE_ID TRANSPORT_ID" in help_text
    assert "--compass | --no-compass" in help_text and "--max-particles" in help_text
    assert "--deposition | --no-deposition" in help_text


def test_import_and_missing_extras_in_headless_process(transport_run, tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    subprocess.run([sys.executable, "-c", """
import importlib.abc
import sys
from pathlib import Path

class BlockGraphics(importlib.abc.MetaPathFinder):
    allowed_requests = False

    def find_spec(self, fullname, path, target=None):
        if fullname.partition('.')[0] in {'fastplotlib', 'pygfx', 'wgpu', 'rendercanvas',
                                          'PySide6', 'PyQt6', 'PyQt5', 'imageio', 'imageio_ffmpeg'}:
            if not self.allowed_requests:
                raise AssertionError(f'Unexpected optional dependency import: {fullname}')
            raise ModuleNotFoundError(fullname)

blocker = BlockGraphics()
sys.meta_path.insert(0, blocker)
from matplotlib import colormaps
registry = set(colormaps)
from illiad.colors import UIUC, UIUC_CMAP
from illiad.visualization import animate_ions
from illiad.stages import StagePaths
assert set(colormaps) == registry
assert UIUC['il_blue'] == '#13294B' and UIUC_CMAP.N == 256
run = StagePaths("HIDRA", "standard", 'test-field', 'core', 'seeded', output_root=Path(sys.argv[1]))
blocker.allowed_requests = True
for operation, extra in (
    (lambda: animate_ions(run), '.[viewer]'),
    (lambda: animate_ions(run, frame=0, output='preview.png'), '.[viewer]'),
    (lambda: animate_ions(run, output='movie.mp4'), '.[viewer,export]'),
):
    try:
        operation()
    except ImportError as exc:
        assert extra in str(exc)
    else:
        raise AssertionError('Expected a missing-extra error')
assert not Path('preview.png').exists() and not Path('movie.mp4').exists()
""", str(transport_run.output_root)], check=True, cwd=tmp_path, env=env)
