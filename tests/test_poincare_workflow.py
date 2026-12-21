"""Magnetic-stage lifecycle, installed entry point and NumPy handoff tests."""

from contextlib import contextmanager
from datetime import datetime
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest

from basis_fixture import publish_basis

import illiad
from illiad import manifest
from illiad.config import resolve_config
from illiad.manifest import ManifestError, read_manifest, start_stage
from illiad.poincare_io import (
    CONNECTION_LENGTHS_FILENAME, FORWARD_COUNTS_FILENAME, PHI_FILENAME,
    load_plane, load_plane_coordinates, plane_path,
)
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
    publish_basis(tmp_path / "runs", basis, np.zeros_like(basis))
    path = tmp_path / "magnetic.json"
    config = {
        "ANALYSIS": {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "torus", "OUTPUT_ROOT": "runs"},
        "MAGNETIC": {"ENABLE_ERRFIELD": False},
        "SAMPLING": {"IC_PHI_DEG": 9, "NLINES": 4, "NPLANES": 7,
                     "START_RADIUS": 0.18, "END_RADIUS": 0.08},
        "INTEGRATION": {"SPINS": 1, "NTHREADS": 1, "SOLVER": "RK45", "RTOL": 1e-7},
    }
    path.write_text(json.dumps(config))
    return path


def cli(cwd, *args):
    return subprocess.run(["illiad", "poincare", *args], cwd=cwd, capture_output=True, text=True, timeout=120)


def snapshot(directory):
    return {path.relative_to(directory): (path.stat().st_mtime_ns, path.read_bytes())
            for path in directory.rglob("*") if path.is_file()}


def assert_incomplete(paths):
    with pytest.raises(ManifestError, match="incomplete"):
        read_manifest(paths)
    assert read_manifest(paths, require_complete=False)["results"] == {}
    assert not (paths.directory / ".writer").exists()


def assert_failure_log(paths, error):
    log = (paths.logs / "poincare.log").read_text()
    assert "poincare failed at " in log and re.search(r"^Elapsed \d+\.\d{3} s$", log, re.MULTILINE)
    assert "Traceback (most recent call last)" in log and error in log
    assert not re.search(r"^Completed \d", log, re.MULTILINE)
    return log


def test_changed_basis_stops_resolved_launch(magnetic_input, tmp_path):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    basis, = resolved.paths.ancestors
    document = read_manifest(basis)
    document["configuration"]["FIELDSOLVER"]["COIL_SETS"][0]["REFERENCE_CURRENT_A"] = -1000.
    replacement = tmp_path / "changed.json"
    replacement.write_text(json.dumps(document))
    replacement.replace(basis.manifest)
    with pytest.raises(ManifestError, match="Ancestor manifest changed"):
        illiad.poincare(resolved)
    assert not resolved.paths.directory.exists()


def test_installed_command_and_flux_handoff(magnetic_input, tmp_path):
    cfg = json.loads(magnetic_input.read_text())
    del cfg["INTEGRATION"]["SOLVER"]  # Exercise the installed LSODA default.
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    run = cli(tmp_path, magnetic_input.name)
    assert run.returncode == 0, run.stderr
    paths = resolved.paths
    assert "torus: tracing 4 launch surfaces (forward only). Solver workers: 1" in run.stdout
    assert "Writing 7 planes and generating figures. Output workers: 1" in run.stdout
    assert f"Completed {paths.directory}" in run.stdout
    assert "Tracing:" not in run.stderr
    assert re.findall(r"^Tracing: (\d/4) traces \((\d+%)\), elapsed \d+\.\d s$",
                      run.stdout, re.MULTILINE) == [
        ("1/4", "25%"), ("2/4", "50%"), ("3/4", "75%"), ("4/4", "100%"),
    ]
    assert paths.directory == tmp_path / "runs/HIDRA/standard/magnetic/torus"
    assert {p.name for p in paths.directory.iterdir()} == {"manifest.json", "data", "plots", "logs"}
    manifest = read_manifest(paths)
    assert manifest["configuration"] == resolved._snapshot
    assert manifest["results"] == {
        "DETECTED_LCFS_INDEX": 2, "AVAILABLE_SURFACE_INDICES": [2, 3],
        "NPLANES": 7, "PHI_DEG_FILE": PHI_FILENAME, "TRACE_WORKERS": 1, "OUTPUT_WORKERS": 1,
        "CONNECTION_LENGTHS_FILE": CONNECTION_LENGTHS_FILENAME,
    }
    angles = load_plane_coordinates(paths.data)
    np.testing.assert_array_equal(angles, [360 * i / 7 for i in range(1, 8)])
    assert len(list(paths.data.iterdir())) == 9
    lengths = np.load(paths.data / CONNECTION_LENGTHS_FILENAME)
    assert lengths.shape == (4,) and np.all(np.isfinite(lengths) & (lengths > 0))
    for index in range(len(angles)):
        plane = load_plane(paths.data, index, mmap_mode="r")
        assert isinstance(plane, np.memmap)
        assert plane.shape[:2] == (4, 2)
        assert np.all(np.isfinite(plane[2:, :, 0]))
        assert np.array_equal(np.isfinite(plane[:, 0]), np.isfinite(plane[:, 1]))
        assert (paths.plots / "poincare" / f"poincare_{index:04d}.png").read_bytes().startswith(b"\x89PNG")
    assert (paths.plots / "connectLengths.png").is_file()
    assert {p.name for p in paths.plots.iterdir()} == {"connectLengths.png", "poincare"}
    log = (paths.logs / "poincare.log").read_text()
    for entry in (
        "Magnetic analysis: torus", "Preflight: ", f"Input {magnetic_input}", f"Stage {paths.directory}",
        f"Toroidal basis: {paths.ancestors[0].data / 'tor.npy'}", f"Helical basis: {paths.ancestors[0].data / 'hel.npy'}",
        "Toroidal current: 0.486 kA, reference 1000 A, gain 1, polarity default (basis multiplier 0.486)",
        "Helical current: 0.9 kA, reference 1000 A, gain 1, polarity default (basis multiplier -0.9)",
        "Error field enabled: False", "major radius 0.72 m, minor radius 0.19 m",
        "periodicity (r, theta, phi) [0, 1, 5]", "Launch radii: 0.18 to 0.08 m, step -0.0333333 m",
        "theta 180.0 deg, phi 9", "Solver: LSODA, rtol 1e-07, atol 1e-08",
        "Toroidal spins: 1, output planes: 7", "Completed integrations: 4 of 4",
        "Wall-terminated integrations: 2", "Surfaces meeting the full-integration criterion: 2",
        "Surfaces short of full integration: 2", "Detected LCFS index: 2", "Wrote 7 planes",
        f"Data: {paths.data}", f"Plots: {paths.plots}", "Integration time: ",
    ):
        assert entry in log
    assert re.search(r"^Elapsed \d+\.\d{3} s$", log, re.MULTILINE)
    for label in ("Started", "Completed"):
        timestamp, = re.findall(rf"^{label} (\d\S*)$", log, re.MULTILINE)
        assert datetime.fromisoformat(timestamp).utcoffset() is not None
    assert not (tmp_path / "output").exists()

    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"ANALYSIS": {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "torus", "PROFILE": "core", "OUTPUT_ROOT": "runs"},
                                   "FLUX": {"PRODUCT": "reconstruction", "NPHI": 1}}))
    assert resolve_config(profile, "flux_profile", tmp_path).configuration["FLUX"]["LCFS_INDEX"] == 2

    original = snapshot(paths.directory)
    rejected = cli(tmp_path, magnetic_input.name)
    assert rejected.returncode == 1 and "already exists" in rejected.stderr
    assert snapshot(paths.directory) == original


@pytest.mark.parametrize("args,contents,error", [
    ([], None, "required"),
    (["missing.json"], None, "missing.json"),
    (["bad.json"], "{", "bad.json"),
    (["bad.json"], '{"OUTPUT_DIR":"old"}', "OUTPUT_DIR"),
    (["bad.json"], '{"ANALYSIS":{"MACHINE":"HIDRA","BASIS":"standard","BFIELD":"bad"},"SAMPLING":{"NLINES":1}}', "SAMPLING.NLINES"),
    (["bad.json"], '{"ANALYSIS":{"MACHINE":"HIDRA","BASIS":"standard","BFIELD":"bad"}}', "Ancestor manifest"),
])
def test_cli_preflight(tmp_path, args, contents, error):
    if contents:
        (tmp_path / "bad.json").write_text(contents)
    before = set(tmp_path.iterdir())
    failure = cli(tmp_path, *args)
    assert failure.returncode == 2 and error in failure.stderr
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("problem", ["mismatch", "nonfinite", "not-npy"])
def test_unusable_basis_rejected_before_rerun(magnetic_input, tmp_path, problem):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    with start_stage(resolved.paths, resolved._snapshot) as run:
        (resolved.paths.data / "prior").touch()
        run.mark_complete({"prior": True})
    path = resolved.paths.ancestors[0].data / "hel.npy"
    if problem == "not-npy":
        path.write_bytes(b"invalid")
    else:
        shape = (3, 4, 2, 12) if problem == "mismatch" else (3, 4, 8, 12)
        np.save(path, np.full(shape, np.nan if problem == "nonfinite" else 0))
    before = snapshot(resolved.paths.output_root)
    with pytest.raises(ValueError, match="MAGNETIC.FIELD_FILE_HEL"):
        workflow.run_poincare(resolved, rerun=True)
    assert snapshot(resolved.paths.output_root) == before


@pytest.mark.parametrize("method", ["cartesian", "toroidal_angle"])
def test_solver_failure_prevents_completion(magnetic_input, tmp_path, monkeypatch, method):
    cfg = json.loads(magnetic_input.read_text())
    cfg["INTEGRATION"]["TRACE_METHOD"] = method
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    monkeypatch.setattr("illiad.poincare_solver.solve_ivp", lambda *args, **kwargs:
                        SimpleNamespace(status=-1, message="step size too small"))
    with pytest.raises(RuntimeError, match="step size too small"):
        workflow.run_poincare(resolved)
    assert_incomplete(resolved.paths)
    log = assert_failure_log(resolved.paths, "RuntimeError: Field-line integration failed: step size too small")
    assert "Completed integrations: 0 of 4" in log


def test_null_field_fails_the_installed_run(magnetic_input, tmp_path):
    np.save(tmp_path / "runs/HIDRA/standard/data/tor.npy", np.zeros((3, 4, 8, 12)))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    run = cli(tmp_path, magnetic_input.name)
    assert run.returncode != 0 and "Field-line integration failed" in run.stderr
    assert_incomplete(resolved.paths)


def test_parallel_tracing_workers_map_the_field_without_torch(magnetic_input, tmp_path):
    script = tmp_path / "trace_workers.py"
    script.write_text(dedent("""\
        import os
        import sys

        import numpy as np

        from illiad.config import resolve_config
        from illiad.workflows import poincare

        class AuditedPoincare(poincare.Poincare):
            def trace_line(self, *args, **kwargs):
                assert os.getpid() != self.parent_pid
                for component, reference in zip((self.field.Bx, self.field.By, self.field.Bz),
                                                self.components, strict=True):
                    assert isinstance(component, np.memmap)
                    assert not component.flags.writeable
                    assert component.tobytes() == reference
                trace = super().trace_line(*args, **kwargs)
                assert 'torch' not in sys.modules
                return trace

        if __name__ == '__main__':
            resolved = resolve_config(sys.argv[1], 'magnetic', os.getcwd())
            field = poincare.load_field(resolved.configuration)
            assert 'torch' not in sys.modules
            tracer = AuditedPoincare(field, workers=2)
            tracer.parent_pid = os.getpid()
            tracer.components = [a.tobytes() for a in (field.Bx, field.By, field.Bz)]
            seeds = poincare.launch_seeds(resolved.configuration['SAMPLING'])
            assert len(list(tracer.trace_lines(seeds, 1, 7))) == len(seeds)
        """))
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    run = subprocess.run([sys.executable, "-I", str(script), str(magnetic_input)], cwd=tmp_path,
                         env=env, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert not list(tmp_path.glob("illiad-poincare-*"))


def test_mapped_traces_match_serial_after_field_change(magnetic_input, tmp_path, monkeypatch):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    field = workflow.load_field(resolved.configuration)
    seeds = workflow.launch_seeds(resolved.configuration["SAMPLING"])
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    serial = workflow.Poincare(field, solver="RK45", workers=1)
    parallel = workflow.Poincare(field, solver="RK45", workers=2)
    previous = None
    for double_line, error in ((False, 0.0), (True, -0.008)):
        field.setErrorField([0, 0, error])

        def trace(tracer):
            directions = []

            def record(line):
                directions.append((line.length, line.reached_endpoint, line.wall_xyz, tuple(line.crossings)))

            result = tracer.run(seeds, 1, 7, double_line=double_line, on_trace=record)
            assert not list(tmp_path.glob("illiad-poincare-*"))
            return result, directions

        reference, ref_directions = trace(serial)
        result, directions = trace(parallel)
        assert any(len(line[2]) for line in directions)
        for actual, expected in zip(directions, ref_directions, strict=True):
            assert actual[:2] == expected[:2]
            np.testing.assert_array_equal(actual[2], expected[2], strict=True)
            for hits, ref_hits in zip(actual[3], expected[3], strict=True):
                np.testing.assert_array_equal(hits, ref_hits, strict=True)
        assert result.available_surface_indices == reference.available_surface_indices
        assert result.detected_lcfs_index == reference.detected_lcfs_index
        np.testing.assert_array_equal(result.connection_lengths, reference.connection_lengths, strict=True)
        if double_line:
            np.testing.assert_array_equal(result.forward_counts, reference.forward_counts, strict=True)
        else:
            assert result.forward_counts is None
        for actual, expected in zip(zip(*result.crossings), zip(*reference.crossings), strict=True):
            np.testing.assert_array_equal(workflow.pack_plane(actual, field.R0),
                                          workflow.pack_plane(expected, field.R0), strict=True)
        if previous is not None:
            assert directions[0][0] != previous  # Compare the same forward trace.
        previous = directions[0][0]


@pytest.mark.parametrize("worker_failure", [True, False])
def test_mapped_field_cleanup_after_trace_failure(magnetic_input, tmp_path, monkeypatch, worker_failure):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    field = workflow.load_field(resolved.configuration)
    seeds = workflow.launch_seeds(resolved.configuration["SAMPLING"])
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def fail_in_caller(line):
        assert len(list(tmp_path.glob("illiad-poincare-*"))) == 1
        raise ValueError("progress callback failed")

    solver, error = ("invalid", "method") if worker_failure else ("RK45", "progress callback failed")
    tracer = workflow.Poincare(field, solver=solver, workers=2)
    with pytest.raises(ValueError, match=error):
        tracer.run(seeds, 1, 7, on_trace=fail_in_caller)
    assert not list(tmp_path.glob("illiad-poincare-*"))


def test_bidirectional_saved_counts_match_forward_run(magnetic_input, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = resolve_config(magnetic_input, "magnetic", tmp_path)
    illiad.poincare(magnetic_input.name)
    expected = np.column_stack([np.isfinite(load_plane(parent.paths.data, i)[:, 0]).sum(axis=1)
                                for i in range(7)])
    cfg = json.loads(magnetic_input.read_text())
    cfg["INTEGRATION"]["DOUBLE_LINE"] = True
    cfg["INTEGRATION"]["NTHREADS"] = 2
    magnetic_input.write_text(json.dumps(cfg))
    parent = resolve_config(magnetic_input, "magnetic", tmp_path)
    published = illiad.poincare(magnetic_input, rerun=True)
    output = capsys.readouterr()
    assert "Tracing: 8/8 traces (100%), elapsed " in output.out
    assert "\r" not in output.out
    result = read_manifest(parent.paths)["results"]
    assert published == result
    assert result["FORWARD_COUNTS_FILE"] == FORWARD_COUNTS_FILENAME
    saved = np.load(parent.paths.data / result["FORWARD_COUNTS_FILE"])
    assert saved.dtype == np.int64
    np.testing.assert_array_equal(saved, expected)


def test_bidirectional_terminal_progress(magnetic_input, tmp_path, monkeypatch, capsys):
    cfg = json.loads(magnetic_input.read_text())
    cfg["INTEGRATION"]["DOUBLE_LINE"] = True
    cfg["SAMPLING"]["NPLANES"] = 1
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    workflow.run_poincare(resolved)
    output = capsys.readouterr()
    assert "Tracing: 100%" in output.err
    assert "8/8 [" in output.err and "active~0" in output.err
    assert "Tracing:" not in output.out
    log = (resolved.paths.logs / "poincare.log").read_text()
    assert "Completed integrations: 8 of 8" in log
    assert "Wall-terminated integrations: 4" in log
    assert "Surfaces short of full integration: 2" in log


def test_trace_bar_formats_active_traces_and_throttles_refresh(monkeypatch, capsys):
    with workflow._TraceBar(total=20, workers=4) as bar:
        bar.ascii = False
        bar.dynamic_ncols = lambda _: (80, 24)
        capsys.readouterr()
        now = bar.last_print_t
        monkeypatch.setattr(bar, "_time", lambda: now)

        now += 0.5
        bar.update(8)
        assert capsys.readouterr().err == ""
        now += 0.5
        bar.update(2)
        display = capsys.readouterr().err
        assert re.search(r"Tracing: +50%\|█+░+ +\| 10/20 \[00:01<00:01,.*trace/s, active~4\]",
                         display)
        bar.update(10)
        assert capsys.readouterr().err == ""

    assert re.search(r"Tracing: 100%\|█+\| 20/20 .*active~0\]", capsys.readouterr().err)


def test_redirected_trace_progress_reports_deciles(monkeypatch, capsys):
    def run(*args, on_trace, **kwargs):
        for _ in range(23):
            on_trace(SimpleNamespace(wall_xyz=[]))

    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    workflow._trace(SimpleNamespace(run=run), None, {"SPINS": 1, "DOUBLE_LINE": False},
                    1, 23, 1, logging.Logger("test"))
    output = capsys.readouterr()
    assert output.err == ""
    assert "\r" not in output.out and output.out.endswith("\n")
    counts = re.findall(r"^Tracing: (\d+)/23 traces", output.out, re.MULTILINE)
    assert list(map(int, counts)) == [3, 5, 7, 10, 12, 14, 17, 19, 21, 23]


def test_interrupted_output_leaves_stage_incomplete(magnetic_input, tmp_path, monkeypatch):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(workflow, "_write_plane", interrupt)
    with pytest.raises(KeyboardInterrupt):
        workflow.run_poincare(resolved)
    assert_incomplete(resolved.paths)
    assert_failure_log(resolved.paths, "KeyboardInterrupt")


def test_failed_manifest_publication_is_logged(magnetic_input, tmp_path, monkeypatch):
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    publish = manifest._publish

    def fail_on_completion(path, contents):
        if json.loads(contents)["complete"]:
            raise OSError("could not publish completion")
        publish(path, contents)

    monkeypatch.setattr(manifest, "_publish", fail_on_completion)
    with pytest.raises(OSError, match="could not publish completion"):
        workflow.run_poincare(resolved)
    assert_incomplete(resolved.paths)
    assert_failure_log(resolved.paths, "OSError: could not publish completion")


def test_all_wall_terminations_prevent_completion(magnetic_input, tmp_path):
    basis = np.zeros((3, 4, 8, 12))
    basis[2] = 1.0
    np.save(tmp_path / "runs/HIDRA/standard/data/tor.npy", basis)
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    with pytest.raises(ValueError, match="No launch surface"):
        workflow.run_poincare(resolved)
    assert_incomplete(resolved.paths)
    log = assert_failure_log(resolved.paths, "ValueError: No launch surface")
    assert "Wall-terminated integrations: 4" in log


def test_output_process_failure_cannot_reuse_archived_plane(magnetic_input, tmp_path, monkeypatch):
    cfg = json.loads(magnetic_input.read_text())
    cfg["INTEGRATION"]["NTHREADS"] = 2
    cfg["SAMPLING"]["NPLANES"] = 2
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    paths = resolved.paths
    success = cli(tmp_path, magnetic_input.name)
    assert success.returncode == 0, success.stderr
    assert "Output workers: 2" in success.stdout
    assert {p.relative_to(paths.plots).as_posix() for p in paths.plots.rglob("*.png")} == {
        "connectLengths.png", "poincare/poincare_0000.png", "poincare/poincare_0001.png",
    }
    before = snapshot(paths.directory)

    @contextmanager
    def obstruct_plane(*args, **kwargs):
        with start_stage(*args, **kwargs) as run:
            # np.save in a real output process will encounter a directory.
            plane_path(paths.data, 1).mkdir()
            yield run

    monkeypatch.setattr(workflow, "start_stage", obstruct_plane)
    with pytest.raises((IsADirectoryError, PermissionError), match="poincare_0001") as error:
        workflow.run_poincare(resolved, rerun=True)
    assert_incomplete(paths)
    assert_failure_log(paths, f"{type(error.value).__name__}:")
    archive, = paths.output_root.glob(".illiad/HIDRA/standard/archive-*/HIDRA/standard/magnetic/torus")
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


def test_sol_boundary_reads_only_the_selected_indexed_plane(tmp_path):
    from illiad.sol import load_lcfs_boundary

    np.save(tmp_path / PHI_FILENAME, [119.75, 120.25, 360.0])
    theta = np.linspace(0, 2*np.pi, 64, endpoint=False)
    plane = np.array([[theta, np.full_like(theta, r)] for r in (0.09, 0.04)])
    path = plane_path(tmp_path, 1)
    np.save(path, plane)
    boundary, source = load_lcfs_boundary(tmp_path, 120.25, 1, spline_smoothing=0)
    assert source == path
    np.testing.assert_allclose(np.linalg.norm(boundary, axis=1), 0.04, atol=2e-6)
    with pytest.raises(ValueError, match="120.0 degrees"):
        load_lcfs_boundary(tmp_path, 120.0, 1)


def test_angular_null_field_rejected_before_stage_creation(magnetic_input, tmp_path):
    cfg = json.loads(magnetic_input.read_text())
    cfg["MAGNETIC"]["CURRENT_TOR"] = 0.
    cfg["INTEGRATION"]["TRACE_METHOD"] = "toroidal_angle"
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    with pytest.raises(ValueError, match="B_phi"):
        illiad.poincare(resolved)
    assert not resolved.paths.directory.exists()


def test_angular_products_and_wall_termination(magnetic_input, tmp_path, monkeypatch):
    cfg = json.loads(magnetic_input.read_text())
    cfg["INTEGRATION"].update(TRACE_METHOD="toroidal_angle", DOUBLE_LINE=True, MAX_STEP_RAD=0.2)
    magnetic_input.write_text(json.dumps(cfg))
    resolved = resolve_config(magnetic_input, "magnetic", tmp_path)
    paths = resolved.paths
    save = workflow.save_figure

    def check_figure(figure, path):
        if path.name == "toroidalTurns.png":
            assert figure.axes[0].get_ylabel() == "Toroidal turns"
            assert "Toroidal turns" in figure.axes[0].get_title()
        save(figure, path)

    monkeypatch.setattr(workflow, "save_figure", check_figure)
    results = illiad.poincare(resolved)
    document = read_manifest(paths)
    assert document["configuration"] == resolved._snapshot
    assert document["results"] == results
    # At the second seed, the wall is about 1.12 turns away but less than
    # 2*pi*R0 metres away. Only the outer seed terminates within one turn.
    assert results["DETECTED_LCFS_INDEX"] == 1 and results["AVAILABLE_SURFACE_INDICES"] == [1, 2, 3]
    assert results["TOROIDAL_DIRECTION"] == 1
    assert "CONNECTION_LENGTHS_FILE" not in results and not (paths.data / CONNECTION_LENGTHS_FILENAME).exists()
    assert results["TOROIDAL_TURNS_FILE"] == "toroidal_turns.npy"
    assert {p.name for p in paths.plots.iterdir()} == {"toroidalTurns.png", "poincare"}
    turns = np.load(paths.data / results["TOROIDAL_TURNS_FILE"])
    assert turns.dtype == np.float64 and 0 < turns[0] < 2
    np.testing.assert_array_equal(turns[1:], [2., 2., 2.])
    counts = np.load(paths.data / results["FORWARD_COUNTS_FILE"])
    np.testing.assert_array_equal(counts[1:], np.ones((3, 7), dtype=np.int64))
    for i, phi in enumerate(load_plane_coordinates(paths.data)):
        assert phi == 360 * (i + 1) / 7
        plane = load_plane(paths.data, i)
        assert plane.shape == (4, 2, 2)
        z = plane[:, 1] * np.sin(plane[:, 0])
        np.testing.assert_array_equal(np.sum(z > 0., axis=1), counts[:, i])
        assert np.all(z[1:, 1] < 0.)
    log = (paths.logs / "poincare.log").read_text()
    for entry in ("Trace method: toroidal_angle", "1 toroidal turns per direction", "Block size (turns): 8",
                  "Maximum step (rad): 0.2", "minimum nodal |B_phi|:", "Wall-terminated integrations: 2",
                  "Integration time:"):
        assert entry in log


def test_angular_cli_to_flux_reconstruction(tmp_path, monkeypatch):
    from illiad.mesh import Mesh

    # d(R-R0)/dphi = -iota Z, dZ/dphi = iota (R-R0) at nodes.
    # A small rotation per turn supplies closed contours for the flux fitter.
    rho = np.linspace(0., 0.19, 20)[:, None, None]
    theta = 2*np.pi * np.arange(1, 33)[None, :, None] / 32
    phi = 2*np.pi * np.arange(1, 9) / 40
    x, z = rho * np.cos(theta), rho * np.sin(theta)
    br, bp = -0.12*z, 0.72 + x
    basis = np.empty((3, 20, 32, 8))
    basis[0] = br * np.cos(phi) - bp * np.sin(phi)
    basis[1] = -br * np.sin(phi) - bp * np.cos(phi)
    basis[2] = 0.12*x
    publish_basis(tmp_path / "output", basis, np.zeros_like(basis))
    analysis = {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "circles"}
    path = tmp_path / "magnetic.json"
    path.write_text(json.dumps({
        "ANALYSIS": analysis, "MAGNETIC": {"ENABLE_ERRFIELD": False},
        "SAMPLING": {"IC_PHI_DEG": 360., "NLINES": 4, "NPLANES": 2, "END_RADIUS": 0.},
        "INTEGRATION": {"SPINS": 10, "TRACE_METHOD": "toroidal_angle", "DOUBLE_LINE": True, "NTHREADS": 1},
    }))
    run = cli(tmp_path, path.name)
    assert run.returncode == 0, run.stderr
    magnetic = resolve_config(path, "magnetic", tmp_path)
    step = 2*np.pi/5/8
    assert read_manifest(magnetic.paths)["configuration"]["INTEGRATION"]["MAX_STEP_RAD"] == step
    assert f"Maximum step (rad): {step}" in (magnetic.paths.logs / "poincare.log").read_text()
    # Flux integration still needs Cartesian components at polar quadrature
    # points. Inferring a second direction from the launch XYZ is unsafe.
    interpolate = Mesh.interpField

    def quadrature_only(self, point, Cart=True):
        assert not Cart
        return interpolate(self, point, Cart=False)

    monkeypatch.setattr(Mesh, "interpField", quadrature_only)
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "ANALYSIS": {**analysis, "PROFILE": "core"},
        "FLUX": {"PRODUCT": "reconstruction", "NPHI": 2, "FOURIER_MODES": 4, "NTHETA": 24,
                 "MAX_SUBSETS": 1, "STRAIGHT_ANGLE": True, "PLOT_STRAIGHT_ANGLE": False},
    }))
    resolved = resolve_config(profile, "flux_profile", tmp_path)
    results = illiad.flux_profile(resolved)
    assert "STRAIGHT_ANGLE_DIAGNOSTICS_FILE" in results
    assert results["SELECTED_LCFS_INDEX"] == 1
    psi = np.load(resolved.paths.data / results["NORMALIZED_FLUX_FILE"])
    np.testing.assert_array_equal(psi[1], [1., 1.])
    # Half the radius gives a quarter of the flux. Allow coarse mesh and fit error.
    np.testing.assert_allclose(psi[2], 0.25, atol=0.02, rtol=0)
