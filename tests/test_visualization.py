"""Viewer-facing transport semantics without a window or graphics adapter."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from illiad._visualization_data import (
    _frame_indices, _load_trace_data, _port_outline, _select_columns, _torus_points, _vessel_lines,
)
from illiad._wall_display import HidraPort
from illiad.stages import StagePaths
from illiad.utilities.physical_constants import JOULES_PER_EV, KG_PER_AMU
from illiad.visualization import animate_ions


@pytest.fixture
def transport_run(tmp_path):
    paths = StagePaths("test-field", "core", "seeded", output_root=tmp_path)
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
    paths.manifest.write_text(json.dumps(dict(schema_version=2, stage=paths.stage, complete=True,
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
    assert len(_select_columns(np.arange(2000), None, 512)) == 64
    np.testing.assert_array_equal(_select_columns(np.arange(2000), None, 512)[[0, -1]], [0, 1999])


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
    np.testing.assert_allclose(_torus_points([0, np.pi/2, 2*np.pi], 0, major, minor),
                               [[1.03, 0, 0], [0, -1.03, 0], [1.03, 0, 0]], atol=1e-12)
    for csv_phi, expected in ((216, 306), (72, 90), (162, 0)):
        port = HidraPort(csv_phi, 30.0, 14.0, 5.0, "", "")
        outline = _port_outline(port, major, minor)
        np.testing.assert_allclose(outline[0], outline[-1], atol=1e-12)
        xyz = outline[16]  # zero toroidal displacement, upper poloidal extent
        assert np.degrees(-np.arctan2(xyz[1], xyz[0])) % 360 == pytest.approx(expected, abs=1e-5)
        assert xyz[2] == pytest.approx(minor * np.sin(np.radians(32.5)), abs=1e-12)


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
from illiad.visualization import animate_ions
from illiad.stages import StagePaths
run = StagePaths('test-field', 'core', 'seeded', output_root=Path(sys.argv[1]))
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
