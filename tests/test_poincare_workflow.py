"""Magnetic-stage lifecycle, installed entry point and NumPy handoff tests."""

from contextlib import contextmanager
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from illiad.config import resolve_config
from illiad.manifest import ManifestError, read_manifest, start_stage
from illiad.poincare_io import PHI_FILENAME, load_plane, load_plane_coordinates, plane_path
from illiad.workflows import poincare as workflow


@pytest.fixture
def magnetic_input(tmp_path):
    # A clockwise toroidal field with a small vertical pitch. The two outer
    # launches hit the wall within one spin and the two inner launches survive.
    angular_grid = 2 * np.pi * np.arange(1, 13) / (5 * 12)
    basis = np.empty((3, 4, 8, len(angular_grid)))
    basis[0] = -np.sin(angular_grid)
    basis[1] = -np.cos(angular_grid)
    basis[2] = 0.03
    np.save(tmp_path / "tor.npy", basis)
    np.save(tmp_path / "hel.npy", np.zeros_like(basis))
    path = tmp_path / "magnetic.json"
    config = {
        "ANALYSIS": {"NAME": "torus", "OUTPUT_ROOT": "runs"},
        "MAGNETIC": {"FIELD_FILE_TOR": "tor.npy", "FIELD_FILE_HEL": "hel.npy", "ENABLE_ERRFIELD": False},
        "SAMPLING": {"IC_PHI_DEG": 9, "NLINES": 4, "NPLANES": 7,
                     "START_RADIUS": 0.18, "END_RADIUS": 0.08},
        "INTEGRATION": {"SPINS": 1, "NTHREADS": 1, "SOLVER": "RK45", "RTOL": 1e-7},
    }
    path.write_text(json.dumps(config))
    return path


def cli(cwd, *args):
    return subprocess.run(["illiad-poincare", *args], cwd=cwd, capture_output=True, text=True, timeout=120)


def snapshot(directory):
    return {path.relative_to(directory): (path.stat().st_mtime_ns, path.read_bytes())
            for path in directory.rglob("*") if path.is_file()}


def assert_incomplete(paths):
    with pytest.raises(ManifestError, match="incomplete"):
        read_manifest(paths)
    assert read_manifest(paths, require_complete=False)["results"] == {}
    assert not (paths.directory / ".writer").exists()


def test_installed_command_and_flux_handoff(magnetic_input, tmp_path):
    cfg = json.loads(magnetic_input.read_text())
    del cfg["INTEGRATION"]["SOLVER"]  # Exercise the installed LSODA default.
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    run = cli(tmp_path, magnetic_input.name)
    assert run.returncode == 0, run.stderr
    paths = resolved.paths
    assert paths.directory == tmp_path / "runs/torus"
    assert {p.name for p in paths.directory.iterdir()} == {"manifest.json", "data", "plots", "logs"}
    manifest = read_manifest(paths)
    assert manifest["configuration"] == resolved.configuration
    assert manifest["results"] == {
        "DETECTED_LCFS_INDEX": 2, "AVAILABLE_SURFACE_INDICES": [2, 3],
        "NPLANES": 7, "PHI_DEG_FILE": PHI_FILENAME, "TRACE_WORKERS": 1, "OUTPUT_WORKERS": 1,
    }
    angles = load_plane_coordinates(paths.data)
    np.testing.assert_array_equal(angles, [360 * i / 7 for i in range(1, 8)])
    assert len(list(paths.data.iterdir())) == 8
    for index in range(len(angles)):
        plane = load_plane(paths.data, index, mmap_mode="r")
        assert isinstance(plane, np.memmap)
        assert plane.shape[:2] == (4, 2)
        assert np.all(np.isfinite(plane[2:, :, 0]))
        assert np.array_equal(np.isfinite(plane[:, 0]), np.isfinite(plane[:, 1]))
        assert (paths.plots / f"poincare_{index:04d}.png").read_bytes().startswith(b"\x89PNG")
    assert (paths.plots / "connectLengths.png").is_file()
    assert "Wrote 7 planes" in (paths.logs / "poincare.log").read_text()
    assert not (tmp_path / "output").exists()

    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"ANALYSIS": {"NAME": "torus", "PROFILE": "core", "OUTPUT_ROOT": "runs"},
                                   "FLUX": {"PRODUCT": "reconstruction", "NPHI": 1}}))
    assert resolve_config(profile, "flux_profile", tmp_path).configuration["FLUX"]["LCFS_INDEX"] == 2

    original = snapshot(paths.directory)
    rejected = cli(tmp_path, "--inputs", magnetic_input.name)
    assert rejected.returncode != 0 and "already exists" in rejected.stderr
    assert snapshot(paths.directory) == original


@pytest.mark.parametrize("args,contents,error", [
    ([], None, "required"),
    (["missing.json"], None, "missing.json"),
    (["--inputs", "bad.json"], "{", "bad.json"),
    (["bad.json"], '{"OUTPUT_DIR":"old"}', "OUTPUT_DIR"),
    (["bad.json"], '{"ANALYSIS":{"NAME":"bad"},"SAMPLING":{"NLINES":1}}', "SAMPLING.NLINES"),
    (["bad.json"], '{"ANALYSIS":{"NAME":"bad"}}', "MAGNETIC.FIELD_FILE_TOR"),
])
def test_cli_preflight(tmp_path, args, contents, error):
    if contents:
        (tmp_path / "bad.json").write_text(contents)
    before = set(tmp_path.iterdir())
    failure = cli(tmp_path, *args)
    assert failure.returncode != 0 and error in failure.stderr
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("problem", ["mismatch", "nonfinite", "not-npy"])
def test_unusable_basis_rejected_before_rerun(magnetic_input, tmp_path, problem):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    with start_stage(resolved.paths, resolved.configuration) as run:
        (resolved.paths.data / "prior").touch()
        run.mark_complete({"prior": True})
    before = snapshot(resolved.paths.output_root)
    path = tmp_path / "hel.npy"
    if problem == "not-npy":
        path.write_bytes(b"invalid")
    else:
        shape = (3, 4, 2, 12) if problem == "mismatch" else (3, 4, 8, 12)
        np.save(path, np.full(shape, np.nan if problem == "nonfinite" else 0))
    with pytest.raises(ValueError, match="MAGNETIC.FIELD_FILE_HEL"):
        workflow.run_poincare(resolved, rerun=True)
    assert snapshot(resolved.paths.output_root) == before


def test_solver_failure_prevents_completion(magnetic_input, tmp_path, monkeypatch):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    monkeypatch.setattr("illiad.poincare.solve_ivp", lambda *args, **kwargs:
                        SimpleNamespace(status=-1, message="step size too small"))
    with pytest.raises(RuntimeError, match="step size too small"):
        workflow.run_poincare(resolved)
    assert_incomplete(resolved.paths)
    assert "step size too small" in (resolved.paths.logs / "poincare.log").read_text()


def test_null_field_fails_the_installed_run(magnetic_input, tmp_path):
    np.save(tmp_path / "tor.npy", np.zeros((3, 4, 8, 12)))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    run = cli(tmp_path, magnetic_input.name)
    assert run.returncode != 0 and "Field-line integration failed" in run.stderr
    assert_incomplete(resolved.paths)


def test_interrupted_output_leaves_stage_incomplete(magnetic_input, tmp_path, monkeypatch):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(workflow, "_write_plane", interrupt)
    with pytest.raises(KeyboardInterrupt):
        workflow.run_poincare(resolved)
    assert_incomplete(resolved.paths)


def test_all_wall_terminations_prevent_completion(magnetic_input, tmp_path):
    basis = np.zeros((3, 4, 8, 12))
    basis[2] = 1.0
    np.save(tmp_path / "tor.npy", basis)
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    with pytest.raises(ValueError, match="No launch surface"):
        workflow.run_poincare(resolved)
    assert_incomplete(resolved.paths)


def test_output_process_failure_cannot_reuse_archived_plane(magnetic_input, tmp_path, monkeypatch):
    cfg = json.loads(magnetic_input.read_text())
    cfg["INTEGRATION"]["NTHREADS"] = 2
    cfg["SAMPLING"]["NPLANES"] = 2
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    paths = resolved.paths
    success = cli(tmp_path, "--inputs", magnetic_input.name)
    assert success.returncode == 0, success.stderr
    before = snapshot(paths.directory)

    @contextmanager
    def obstruct_plane(*args, **kwargs):
        with start_stage(*args, **kwargs) as run:
            # np.save in a real output process will encounter a directory.
            plane_path(paths.data, 1).mkdir()
            yield run

    monkeypatch.setattr(workflow, "start_stage", obstruct_plane)
    with pytest.raises(IsADirectoryError, match="poincare_0001"):
        workflow.run_poincare(resolved, rerun=True)
    assert_incomplete(paths)
    archive, = paths.output_root.glob(".illiad/torus/archive-*/torus")
    assert snapshot(archive) == before


def test_subdegree_plane_names_and_endpoints(magnetic_input, tmp_path):
    cfg = json.loads(magnetic_input.read_text())
    cfg["SAMPLING"]["NPLANES"] = 720
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    coordinates = resolved.configuration["SAMPLING"]["PHI_DEG"]
    assert coordinates[:3] == [0.5, 1, 1.5]
    assert coordinates[-1] == 360
    assert len({plane_path(tmp_path, i) for i in range(len(coordinates))}) == 720
    assert plane_path(tmp_path, 719).name == "poincare_0719.npy"
