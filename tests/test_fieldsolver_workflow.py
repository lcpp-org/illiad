"""Verify coil geometry, raw basis publication and the installed magnetic handoff."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import subprocess

import numpy as np
import pytest
import warp as wp

import illiad
from illiad import fieldsolver
from illiad._magnetic_basis import BASIS_LAYOUT
from illiad.config import ConfigError, resolve_config
from illiad.manifest import read_manifest
from illiad.mesh import Mesh, load_magnetic_field
from illiad.mesh.warp_mesh import upload_magnetic_grid
from illiad.poincare_solver import Poincare, launch_seeds
from illiad.poincare_io import FORWARD_COUNTS_FILENAME, load_plane, load_plane_coordinates
from illiad.workflows import fieldsolver as workflow


RESOURCES = Path(__file__).resolve().parents[1] / "input_files"
COIL_FILE = RESOURCES / "coils.wega_with_VFCoils"
SMOKE_INPUT = RESOURCES / "v2_fieldsolver_smoke.example.json"


@pytest.fixture(autouse=True)
def cpu():
    with wp.ScopedDevice("cpu"):
        yield


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input_files").mkdir()
    copyfile(COIL_FILE, tmp_path / "input_files" / COIL_FILE.name)
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs/solver.json"
    copyfile(SMOKE_INPUT, path)
    return path, json.loads(path.read_text())


def test_hidra_filaments_exclude_the_closing_markers():
    text = COIL_FILE.read_text()
    filaments = fieldsolver._parse_coils(text)
    by_label = defaultdict(list)
    for label, turns, xyz in filaments:
        by_label[label].append((len(xyz), turns))
        segments = xyz - np.roll(xyz, 1, axis=0)
        assert (np.linalg.norm(segments, axis=1) > 0).all()
        np.testing.assert_allclose(segments.sum(axis=0), 0, atol=1e-14)
    assert sorted(by_label["Helix"]) == [(80, -2)] * 7 + [(80, 2)] * 7
    assert by_label["toroidal_field"] == [(50, 13)] * 40
    assert by_label["Vertical_Field_Coil"] == [(99, 64)] * 2
    assert len(by_label) == 3

    # Every retained polygon starts at the next record after the previous tag.
    rows = iter(text.splitlines()[3:])
    for label, _, xyz in filaments:
        expected = [list(map(float, next(rows).split()[:3])) for _ in xyz]
        np.testing.assert_array_equal(xyz, expected)
        closing = next(rows).split()
        assert closing[-1] == label
        np.testing.assert_allclose(list(map(float, closing[:3])), xyz[0], atol=2e-6, rtol=0)
    assert next(rows).strip() == "end"


@pytest.mark.parametrize("bad, message", [
    ("0 0 0 0 1", "closing records"),
    ("0.1 0 0 0 1 label", "closing marker must be within"),
    ("0 0 0 0 1 label\n0 0 0 2", "complete filaments"),
    ("nan 0 0 0 1 label", "must be finite"),
    ("0 0 0 -2\n0 0 0 0 1 label", "consistent and nonzero"),
    ("0 0 0 2\n0 0 0 0 1 label", "zero-length segment"),
])
def test_rejects_malformed_coil_records(bad, message):
    document = f"periods 5\nbegin filament\nmirror NIL\n0 0 0 2\n1 0 0 2\n0 1 0 2\n{bad}\nend\n"
    with pytest.raises(ValueError, match=message):
        fieldsolver._parse_coils(document)


def test_offset_clockwise_covariance_of_direct_field():
    xyz = np.array([[1., 0., 0.], [1.3, .2, .1], [1.2, .35, -.1], [.8, .1, .08]])
    probes = np.array([[.7, .14, .21], [1.2, -.1, -.4], [-.2, .1, -.14]])
    original = xyz.copy()

    def direct(vertices, points):
        mesh = points.T[:, None, None, :]
        return fieldsolver._field_on_mesh(mesh, [("loop", -2, vertices)], {"loop": 1000})[:, 0, 0].T

    reference = direct(xyz, probes)
    offset = fieldsolver._offset_vertices
    effective = workflow._effective_offset
    assert offset(xyz, effective(360)) is xyz
    np.testing.assert_array_equal(direct(offset(xyz, 0), probes), reference)
    for sign in (1, -1):
        degrees = 90 * sign
        rotated = offset(xyz, degrees)
        np.testing.assert_array_equal(rotated, offset(xyz, effective(degrees + 360)))
        np.testing.assert_allclose(rotated[0], [0, -sign, 0], atol=1e-15)
        matrix = np.array([[0, -sign, 0], [sign, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(direct(rotated, probes @ matrix), reference @ matrix,
                                   rtol=5e-14, atol=2e-18)
    np.testing.assert_array_equal(xyz, original)


def test_vertical_filaments_match_two_coaxial_circular_loops():
    vertical = [filament for filament in fieldsolver._parse_coils(COIL_FILE.read_text())
                if filament[0] == "Vertical_Field_Coil"]
    z = np.array([-.3, 0, .3])
    probes = np.stack([np.zeros_like(z), np.zeros_like(z), z])[:, None, None, :]
    measured = fieldsolver._field_on_mesh(probes, vertical, {"Vertical_Field_Coil": 1000})[:, 0, 0]
    # Two counterclockwise 1.5 m loops at z = ±0.82 m, each with 64 turns.
    expected = sum(2e-7 * np.pi * 64_000 * 1.5**2 / (1.5**2 + (z - center)**2)**1.5
                   for center in (-.82, .82))
    assert (measured[2] > 0).all()
    np.testing.assert_allclose(measured[:2], 0, atol=3e-9)
    # Midpoint quadrature over the 99 chords shifts the axial field by about 0.05%.
    np.testing.assert_allclose(measured[2], expected, rtol=6e-4)
    np.testing.assert_allclose(measured[2], measured[2, ::-1], rtol=0, atol=1e-16)


@pytest.mark.parametrize("change, message", [
    ({"MESH_SIZE": [1, 12, 60]}, "MESH_SIZE"),
    ({"MESH_SIZE": [5, 12, 61]}, "divisible"),
    ({"MESH_SIZE": [5, 12.0, 60]}, "integer"),
    ({"GEOMETRY": {"RMAJOR_M": .19, "RMINOR_M": .19, "MAGNETIC_PERIODICITY": [0, 1, 5]}}, "RMAJOR_M"),
    ({"GEOMETRY": {"RMAJOR_M": .72, "RMINOR_M": .19, "MAGNETIC_PERIODICITY": [1, 1, 5]}}, "MAGNETIC_PERIODICITY"),
    ({"COIL_FILE": "missing"}, "readable geometry"),
    ({"COIL_SETS": []}, "at least one"),
    ({"LABEL": "missing"}, "Unknown coil set"),
    ({"REFERENCE_CURRENT_A": 0}, "nonzero"),
    ({"REFERENCE_CURRENT_A": float("inf")}, "finite number"),
    ({"PHI_OFFSET_DEG": float("nan")}, "finite number"),
    ({"OUTPUT_FILE": "hel.npy"}, "Duplicate output"),
    ({"OUTPUT_FILE": "hel.json"}, "must be a .npy filename"),
    ({"OUTPUT_FILE": "../wrong.npy"}, "within OUTPUT_DIR"),
])
def test_preflight_before_mesh(inputs, monkeypatch, change, message):
    path, config = inputs
    target = config if change.keys() <= config.keys() else config["COIL_SETS"][0]
    target.update(change)
    path.write_text(json.dumps(config))
    monkeypatch.setattr(fieldsolver, "_coil_mesh", lambda *args: pytest.fail("Mesh built before preflight"))
    with pytest.raises(ConfigError, match=message):
        workflow.run_fieldsolver(path)
    assert not Path(config["OUTPUT_DIR"]).exists()


@pytest.mark.parametrize("existing", ["vert.npy", "vert.json"])
def test_no_overwrite_even_on_later_output(inputs, monkeypatch, existing):
    path, config = inputs
    output = Path(config["OUTPUT_DIR"])
    output.mkdir(parents=True)
    previous = output / existing
    previous.write_bytes(b"protected")
    monkeypatch.setattr(fieldsolver, "_coil_mesh", lambda *args: pytest.fail("Mesh built before preflight"))
    with pytest.raises(ConfigError, match=f"Refusing to overwrite.*{existing}"):
        workflow.run_fieldsolver(path)
    assert list(output.iterdir()) == [previous]
    assert previous.read_bytes() == b"protected"


def test_failed_publication_cleans_its_pair(inputs, monkeypatch):
    path, config = inputs
    link = workflow.os.link

    def fail_helical_npy(source, target):
        if target.name == "hel.npy":
            raise OSError("simulated link failure")
        link(source, target)

    monkeypatch.setattr(workflow.os, "link", fail_helical_npy)
    with pytest.raises(RuntimeError, match="Helix.*simulated link failure"):
        workflow.run_fieldsolver(path)
    assert {p.name for p in Path(config["OUTPUT_DIR"]).iterdir()} == {"tor.npy", "tor.json"}


def test_nonfinite_solver_result_is_never_published(inputs, monkeypatch):
    path, config = inputs
    monkeypatch.setattr(fieldsolver, "_field_on_mesh", lambda mesh, *_: np.full(mesh.shape, np.nan))
    with pytest.raises(RuntimeError, match="nonfinite field"):
        workflow.run_fieldsolver(path)
    assert not list(Path(config["OUTPUT_DIR"]).iterdir())


def test_installed_generation_and_poincare_handoff(inputs, tmp_path, monkeypatch):
    path, config = inputs
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    run = subprocess.run(["illiad", "fieldsolver", str(path)], cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "Finished 3 basis fields" in run.stdout
    assert "device cpu" in run.stdout
    assert not (tmp_path / "output").exists()

    output = Path(config["OUTPUT_DIR"])
    # Offset by half the 9-degree spacing of the 40 toroidal coils, plus a full turn.
    variants = [(500, "half.npy", 360), (-1000, "negative.npy", 0), (1000, "offset.npy", 364.5)]
    config["COIL_SETS"] = [dict(LABEL="toroidal_field", REFERENCE_CURRENT_A=current,
                                OUTPUT_FILE=name, PHI_OFFSET_DEG=offset) for current, name, offset in variants]
    path.write_text(json.dumps(config))
    assert illiad.fieldsolve(path) is None

    source_digest = hashlib.sha256(COIL_FILE.read_bytes()).hexdigest()
    fields = {}
    for name, current, offset, counts in [
        ("tor", 1000, 0, (40, 2000)), ("hel", 1000, 0, (14, 1120)), ("vert", 1000, 0, (2, 198)),
        ("half", 500, 0, (40, 2000)), ("negative", -1000, 0, (40, 2000)), ("offset", 1000, 4.5, (40, 2000)),
    ]:
        basis = output / f"{name}.npy"
        fields[name] = field = np.load(basis)
        metadata = json.loads(basis.with_suffix(".json").read_text())
        assert field.shape == (3, 5, 12, 12) and field.dtype == np.float64
        assert np.isfinite(field).all() and np.any(field != 0)
        assert {key: metadata[key] for key in BASIS_LAYOUT} == BASIS_LAYOUT
        assert metadata["FULL_MESH_COUNTS"] == [5, 12, 60]
        assert metadata["STORED_MESH_COUNTS"] == [5, 12, 12]
        assert metadata["COIL_FILE_SHA256"] == source_digest
        assert metadata["NPY_SHA256"] == hashlib.sha256(basis.read_bytes()).hexdigest()
        assert (metadata["REFERENCE_CURRENT_A"], metadata["PHI_OFFSET_DEG"]) == (current, offset)
        assert (metadata["FILAMENT_COUNT"], metadata["RETAINED_VERTEX_COUNT"]) == counts
        assert metadata["MESH_COORDINATE_DTYPE"] == "float32"
        assert metadata["ARRAY_DTYPE"] == "float64"
    # Allow FP64 roundoff in independent segment sums, with a 1 fT floor near zero.
    np.testing.assert_allclose(fields["half"], .5 * fields["tor"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(fields["negative"], -fields["tor"], rtol=1e-12, atol=1e-15)
    assert not np.allclose(fields["offset"], fields["tor"], rtol=1e-12, atol=1e-15)
    combined = fieldsolver.field_from_coils(COIL_FILE, [5, 12, 60], [0, 1, 5], .72, .19,
                                          {"toroidal_field": 1000, "Helix": 1000, "Vertical_Field_Coil": 1000})
    # The combined solve accumulates segments in file order across coil sets.
    np.testing.assert_allclose(combined, fields["tor"] + fields["hel"] + fields["vert"], rtol=0, atol=1e-15)

    analysis = {
        "ANALYSIS": {"NAME": "smoke"},
        "MAGNETIC": {"FIELD_FILE_TOR": str(output / "tor.npy"), "FIELD_FILE_HEL": str(output / "hel.npy"),
                     "FIELD_FILE_VERT": str(output / "vert.npy"), "CURRENT_VERT": .02},
        "SAMPLING": {"NLINES": 4, "NPLANES": 4, "START_RADIUS": .14, "END_RADIUS": .05},
        "INTEGRATION": {"SPINS": 2, "RTOL": 1e-6, "SOLVER": "RK45", "DOUBLE_LINE": True, "NTHREADS": 1},
    }
    magnetic_input = path.with_name("magnetic.json")
    expected = .486 * .9448 * fields["tor"] - .9 * .902284 * fields["hel"] + .02 * fields["vert"]
    for name, reference in [("half", 500), ("negative", -1000), ("tor", 1000)]:
        analysis["MAGNETIC"]["FIELD_FILE_TOR"] = str(output / f"{name}.npy")
        magnetic_input.write_text(json.dumps(analysis))
        resolved = resolve_config(magnetic_input, "magnetic")
        assert resolved.configuration["MAGNETIC"]["REFERENCE_CURRENT_A_TOR"] == reference
        mesh = Mesh(.72, .19)
        load_magnetic_field(mesh, resolved.configuration["MAGNETIC"])
        np.testing.assert_allclose(np.stack((mesh.Bx, mesh.By, mesh.Bz)), expected, rtol=0, atol=3e-16)
        grid = upload_magnetic_grid(mesh, device="cpu")
        np.testing.assert_allclose(grid.values.numpy(), np.moveaxis(expected, 0, -1), rtol=0, atol=3e-16)

    run = subprocess.run(["illiad", "poincare", str(magnetic_input)], cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    manifest = read_manifest(resolved.paths)
    assert manifest["results"]["NPLANES"] == 4
    assert manifest["results"]["FORWARD_COUNTS_FILE"] == FORWARD_COUNTS_FILENAME
    data = resolved.paths.data
    angles = load_plane_coordinates(data)
    np.testing.assert_array_equal(angles, [90., 180., 270., 360.])
    mesh = Mesh(.72, .19)
    load_magnetic_field(mesh, resolved.configuration["MAGNETIC"])
    seeds = launch_seeds(resolved.configuration["SAMPLING"])
    tracer = Poincare(mesh, solver="RK45", rtol=1e-6, atol=1e-8, workers=1)
    forward = [[len(hits) for hits in trace.crossings] for trace in tracer.trace_lines(seeds, 2, 4)]
    counts = np.load(data / FORWARD_COUNTS_FILENAME)
    np.testing.assert_array_equal(counts, forward)
    combined = np.column_stack([np.isfinite(load_plane(data, i)[:, 0]).sum(axis=1) for i in range(len(angles))])
    assert np.all(combined >= counts) and np.any(combined > counts)
