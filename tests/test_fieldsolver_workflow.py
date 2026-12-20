"""Verify coil geometry, raw basis publication and the installed magnetic handoff."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

import numpy as np
import pytest
import warp as wp

import illiad
from illiad import fieldsolver
from illiad._magnetic_basis import BASIS_LAYOUT
from basis_fixture import publish_circles
from illiad.config import ConfigError, _effective_offset, resolve_config
from illiad.manifest import read_manifest
from illiad.mesh import Mesh, load_field, load_magnetic_field
from illiad.mesh.warp_mesh import sample_vectors, upload_magnetic_grid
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
    effective = _effective_offset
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
    ({"COIL_FILE": "missing"}, "readable file"),
    ({"LABEL": "Helix"}, "Duplicate coil set"),
    ({"COIL_SETS": []}, "at least one"),
    ({"LABEL": "missing"}, "Unknown coil set"),
    ({"REFERENCE_CURRENT_A": 0}, "nonzero"),
    ({"REFERENCE_CURRENT_A": float("inf")}, "finite number"),
    ({"PHI_OFFSET_DEG": float("nan")}, "finite number"),
    ({"OUTPUT_FILE": "custom.npy"}, "Unknown key"),
])
def test_preflight_before_mesh(inputs, monkeypatch, change, message):
    path, config = inputs
    settings = config["FIELDSOLVER"]
    target = settings if change.keys() <= settings.keys() else settings["COIL_SETS"][0]
    target.update(change)
    path.write_text(json.dumps(config))
    monkeypatch.setattr(fieldsolver, "_coil_mesh", lambda *args: pytest.fail("Mesh built before preflight"))
    with pytest.raises(ConfigError, match=message):
        workflow.run_fieldsolver(path)
    assert not Path("output").exists()


def test_partial_basis_stays_incomplete(inputs, monkeypatch):
    path, config = inputs
    paths = resolve_config(path, "fieldsolver").paths
    solve = fieldsolver._field_on_mesh

    def fail_on_helix(mesh, coils, currents):
        if "Helix" in currents:
            return np.full_like(mesh, np.nan)
        return solve(mesh, coils, currents)

    monkeypatch.setattr(fieldsolver, "_field_on_mesh", fail_on_helix)
    with pytest.raises(ValueError, match="nonfinite"):
        illiad.fieldsolve(path)
    assert not read_manifest(paths, require_complete=False)["complete"]
    assert {p.name for p in paths.data.iterdir()} == {"tor.npy"}
    assert not (paths.directory / ".writer").exists()
    assert "nonfinite" in (paths.logs / "fieldsolver.log").read_text()
    path.write_text(json.dumps({"ANALYSIS": {**config["ANALYSIS"], "BFIELD": "invalid"}}))
    with pytest.raises(ConfigError, match="incomplete"):
        resolve_config(path, "magnetic")
    assert not (paths.directory / "magnetic").exists()


def test_sibling_mesh_and_immutable_basis(inputs):
    path, config = inputs
    first = resolve_config(path, "fieldsolver").paths
    illiad.fieldsolve(path)
    before = first.manifest.read_bytes()
    config["FIELDSOLVER"]["MESH_SIZE"] = [9, 24, 120]
    path.write_text(json.dumps(config))
    with pytest.raises(FileExistsError):
        illiad.fieldsolve(path)
    config["ANALYSIS"]["BASIS"] = "fine"
    path.write_text(json.dumps(config))
    second = resolve_config(path, "fieldsolver").paths
    illiad.fieldsolve(path)
    assert read_manifest(second)["results"]["STORED_MESH_COUNTS"] == [9, 24, 24]
    assert first.manifest.read_bytes() == before
    assert not (first.directory.parent / "manifest.json").exists()


def test_installed_generation_and_poincare_handoff(inputs, tmp_path, monkeypatch):
    path, config = inputs
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    run = subprocess.run(["illiad", "fieldsolver", str(path)], cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "Finished 3 basis fields" in run.stdout and "device cpu" in run.stdout
    paths = resolve_config(path, "fieldsolver").paths
    doc = read_manifest(paths)
    assert doc["configuration"]["GEOMETRY"] == {
        "RMAJOR_M": .72, "RMINOR_M": .19, "MAGNETIC_PERIODICITY": [0, 1, 5]}
    assert doc["configuration"]["FIELDSOLVER"]["MESH_SIZE"] == [5, 12, 60]
    metadata = doc["results"]
    assert metadata["LAYOUT"] == BASIS_LAYOUT
    assert metadata["STORED_MESH_COUNTS"] == [5, 12, 12]
    assert metadata["COIL_FILE_SHA256"] == hashlib.sha256(COIL_FILE.read_bytes()).hexdigest()
    assert metadata["MESH_COORDINATE_DTYPE"] == "float32"
    assert {p.name for p in paths.data.iterdir()} == {"tor.npy", "hel.npy", "vert.npy"}
    fields = {}
    for role, counts in [("TOR", (40, 2000)), ("HEL", (14, 1120)), ("VERT", (2, 198))]:
        basis = paths.data / metadata[f"FIELD_FILE_{role}"]
        details = metadata["COILS"][role]
        fields[role] = field = np.load(basis)
        assert field.shape == (3, 5, 12, 12) and field.dtype == np.float64
        assert np.isfinite(field).all() and np.any(field != 0)
        assert details["NPY_SHA256"] == hashlib.sha256(basis.read_bytes()).hexdigest()
        assert (details["FILAMENT_COUNT"], details["RETAINED_VERTEX_COUNT"]) == counts
        assert details["ARRAY_DTYPE"] == "float64"
    combined = fieldsolver.field_from_coils(COIL_FILE, [5, 12, 60], [0, 1, 5], .72, .19,
                                          {"toroidal_field": 1000, "Helix": 1000, "Vertical_Field_Coil": 1000})
    np.testing.assert_allclose(combined, sum(fields.values()), rtol=0, atol=1e-15)
    config["ANALYSIS"]["BASIS"] = "offset"
    config["FIELDSOLVER"]["COIL_SETS"] = config["FIELDSOLVER"]["COIL_SETS"][:1]
    config["FIELDSOLVER"]["COIL_SETS"][0]["PHI_OFFSET_DEG"] = 364.5
    path.write_text(json.dumps(config))
    assert illiad.fieldsolve(path) is None
    rotated = resolve_config(path, "fieldsolver").paths
    assert read_manifest(rotated)["configuration"]["FIELDSOLVER"]["COIL_SETS"][0]["PHI_OFFSET_DEG"] == 4.5
    assert not np.allclose(np.load(rotated.data / "tor.npy"), fields["TOR"], rtol=1e-12, atol=1e-15)

    analysis = {
        "ANALYSIS": {"MACHINE": "HIDRA", "BASIS": "smoke", "BFIELD": "trace"},
        "MAGNETIC": {"CURRENT_VERT": .02},
        "SAMPLING": {"NLINES": 4, "NPLANES": 4, "START_RADIUS": .14, "END_RADIUS": .05},
        "INTEGRATION": {"SPINS": 2, "RTOL": 1e-6, "SOLVER": "RK45", "DOUBLE_LINE": True, "NTHREADS": 1},
    }
    magnetic_input = path.with_name("magnetic.json")
    magnetic_input.write_text(json.dumps(analysis))
    resolved = resolve_config(magnetic_input, "magnetic")
    run = subprocess.run([sys.executable, "-m", "illiad", "poincare", str(magnetic_input)], cwd=tmp_path,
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


def test_reference_current_invariance_through_absolute_flux(inputs):
    path, config = inputs
    xyz = np.array([[.78, -.02, .03], [0., .81, -.05], [-.70, .10, .01]])
    magnetic_path = path.with_name("magnetic.json")
    profile_path = path.with_name("profile.json")
    transport_path = path.with_name("transport.json")
    np.save("potential.npy", np.zeros((60, 12, 5)))
    for reference in (1000., 500., -1000.):
        config["ANALYSIS"]["BASIS"] = f"ref{reference:g}"
        config["FIELDSOLVER"]["COIL_SETS"][0].update(REFERENCE_CURRENT_A=reference, PHI_OFFSET_DEG=360.)
        path.write_text(json.dumps(config))
        illiad.fieldsolve(path)
        identity = {**config["ANALYSIS"], "BFIELD": "nominal"}
        magnetic_path.write_text(json.dumps({
            "ANALYSIS": identity, "MAGNETIC": {"CURRENT_TOR": .486, "CURRENT_VERT": .02},
            "SAMPLING": {"NLINES": 4, "NPLANES": 6},
        }))
        resolved = resolve_config(magnetic_path, "magnetic")
        basis, = resolved.paths.ancestors
        raw = np.load(basis.data / "tor.npy")
        settings = resolved.configuration["MAGNETIC"]
        assert settings["REFERENCE_CURRENT_A_TOR"] == reference
        assert settings["MULTIPLIER_TOR"] == pytest.approx(.9448 * 486 / reference)
        field = load_field(resolved.configuration)
        assembled = np.stack((field.Bx, field.By, field.Bz))
        grid = upload_magnetic_grid(field, device="cpu")
        samples = field.evaluate(xyz)
        np.testing.assert_allclose(sample_vectors(grid, xyz), samples, rtol=0, atol=2e-15)
        if reference == 1000.:
            tor = raw
            expected = .486 * .9448 * tor - .9 * .902284 * np.load(basis.data / "hel.npy")
            expected += .02 * np.load(basis.data / "vert.npy")
            probes = samples
        np.testing.assert_allclose(raw, (reference / 1000.) * tor, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(assembled, expected, rtol=0, atol=3e-16)
        np.testing.assert_allclose(grid.values.numpy(), np.moveaxis(expected, 0, -1), rtol=0, atol=3e-16)
        np.testing.assert_allclose(samples, probes, rtol=0, atol=2e-15)

        # Use identical synthetic contours to isolate amplitude from field-line integration.
        publish_circles(resolved)
        identity["PROFILE"] = "core"
        profile_path.write_text(json.dumps({
            "ANALYSIS": identity,
            "FLUX": {"NPHI": 2, "NTHETA": 24, "MAX_SUBSETS": 1, "FOURIER_MODES": 8,
                     "LCFS_INDEX": 1, "PLOT_ALL": False, "STRAIGHT_ANGLE": False},
            "INTERPOLATION": {"NPHI": 60},
            "GRADIENT": {"INPUT_FIELD_FILE": "potential.npy", "FILTER_OUTSIDE_LCFS": False},
        }))
        profile = resolve_config(profile_path, "flux_profile")
        result = illiad.flux_profile(profile)
        flux = np.load(profile.paths.data / result["TOROIDAL_FLUX_FILE"])
        assert np.all(flux[1] > 0.)
        if reference == 1000.:
            baseline = flux
        np.testing.assert_allclose(flux, baseline, rtol=1e-12, atol=1e-15)
        transport_path.write_text(json.dumps({
            "ANALYSIS": {**identity, "RUN": "ions"}, "SAMPLING": {"NPHI": 6}, "TRACKING": {"NPHI": 1},
        }))
        transport = resolve_config(transport_path, "ion_transport")
        assert settings == profile.configuration["MAGNETIC"] == transport.configuration["MAGNETIC"]
        with pytest.raises(FileExistsError):
            illiad.fieldsolve(path)
