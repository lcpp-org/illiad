"""CPU-only lifecycle tests using independent temporary analysis trees."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest

from illiad import manifest
from illiad.manifest import ManifestError, read_manifest, start_stage
from illiad.stages import StagePaths


@pytest.fixture
def field(tmp_path):
    paths = StagePaths("HIDRA", "standard", "IOTA3", output_root=tmp_path / "output")
    finish(paths.ancestors[0])
    return paths


def finish(paths, results=None):
    with start_stage(paths, {}) as run:
        run.mark_complete(results or {})


def test_active_basis_blocks_consumers_but_allows_sibling(tmp_path):
    magnetic = StagePaths("HIDRA", "standard", "IOTA3", output_root=tmp_path)
    basis, = magnetic.ancestors
    other = StagePaths("HIDRA", "fine", output_root=tmp_path)
    with start_stage(basis, {}) as owner:
        with pytest.raises(FileExistsError, match="cannot be replaced"):
            finish(basis)
        with pytest.raises(ManifestError, match="incomplete"):
            finish(magnetic)
        assert not magnetic.directory.exists()
        finish(other)
        owner.mark_complete({})
    finish(magnetic)
    assert read_manifest(other)["complete"]


def test_missing_basis_creates_no_output_root(tmp_path):
    magnetic = StagePaths("HIDRA", "missing", "IOTA3", output_root=tmp_path / "output")
    with pytest.raises(FileNotFoundError):
        finish(magnetic)
    assert not magnetic.output_root.exists()


def test_atomic_manifest_lifecycle(field, monkeypatch):
    replace = Path.replace
    observations = []

    def observe(temporary, target):
        assert temporary.parent == field.directory
        assert target == field.manifest
        visible = read_manifest(field, require_complete=False) if target.exists() else None
        observations.append((visible, json.loads(temporary.read_text())))
        return replace(temporary, target)

    monkeypatch.setattr(Path, "replace", observe)
    configuration = {"MAGNETIC": {"values": [0, 0.486, True, None, "ι"]}}
    with start_stage(field, configuration) as run:
        assert all(p.is_dir() for p in (field.data, field.plots, field.logs))
        assert run.archived_directory is None
        initial = read_manifest(field, require_complete=False)
        assert initial == dict(schema_version=3, stage="magnetic", complete=False,
                               configuration=configuration, results={})
        configuration.clear()
        results = {"last_surface": 32}
        run.mark_complete(results)
        results.clear()
        with pytest.raises(ManifestError, match="incomplete"):
            read_manifest(field)

    final = dict(initial, complete=True, results={"last_surface": 32})
    assert read_manifest(field) == final
    assert observations == [(None, initial), (initial, final)]
    assert set(field.directory.iterdir()) == {field.manifest, field.data, field.logs, field.plots}


@pytest.mark.parametrize("patch, error", [
    ({"schema_version": 2}, "Regenerate"), ({"schema_version": 1}, "schema_version"), ({"schema_version": 2.0}, "schema_version"),
    ({"stage": "ion_transport"}, "stage"), ({"complete": 1}, "boolean"),
    ({"configuration": []}, "configuration"), ({"results": None}, "results"),
    ({"complete": False}, "incomplete"),
])
def test_reject_bad_parent_envelope(field, patch, error):
    field.directory.mkdir(parents=True)
    contents = dict(schema_version=3, stage="magnetic", complete=True,
                    configuration={}, results={})
    contents.update(patch)
    original = json.dumps(contents).encode()
    field.manifest.write_bytes(original)
    profile = StagePaths("HIDRA", "standard", field.bfield, "LCFS32", output_root=field.output_root)
    with pytest.raises(ManifestError, match=error):
        finish(profile)
    assert set(field.directory.iterdir()) == {field.manifest}
    assert field.manifest.read_bytes() == original


@pytest.mark.parametrize("invalid", ["[", "[]", "{}", '{"complete": false, "complete": true}'])
def test_reject_invalid_manifest(field, invalid):
    field.directory.mkdir(parents=True)
    field.manifest.write_text(invalid)
    with pytest.raises(ManifestError, match="manifest.json"):
        read_manifest(field)


def test_transport_requires_magnetic_and_profile_before_touching_target(field):
    run = StagePaths("HIDRA", "standard", field.bfield, "profile", "run", output_root=field.output_root)
    _, magnetic, profile = run.ancestors
    with pytest.raises(FileNotFoundError) as error:
        finish(run)
    assert error.value.filename == str(magnetic.manifest)
    assert not field.directory.exists()
    finish(magnetic)
    with pytest.raises(FileNotFoundError) as error:
        finish(run)
    assert error.value.filename == str(profile.manifest)
    finish(profile)
    magnetic.manifest.write_text("invalid")
    with pytest.raises(ManifestError):
        finish(run)
    assert not run.directory.parent.exists()


def test_existing_stage_rejected_before_claim(field):
    field.data.mkdir(parents=True)
    product = field.data / "old-array"
    product.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        finish(field)
    assert set(field.directory.rglob("*")) == {field.data, product}
    assert product.read_bytes() == b"old"


def test_parent_revalidated_under_setup_claim(field, monkeypatch):
    finish(field)
    profile = StagePaths("HIDRA", "standard", field.bfield, "profile", output_root=field.output_root)
    claim_tree = manifest._claim_tree

    @contextmanager
    def intervening_rerun(paths):
        if paths == profile:
            # A competing parent rerun starts after preflight, before this claim.
            with start_stage(field, {}, rerun=True):
                pass
        with claim_tree(paths) as state:
            yield state

    monkeypatch.setattr(manifest, "_claim_tree", intervening_rerun)
    with pytest.raises(ManifestError, match="incomplete"):
        finish(profile)
    assert not profile.directory.parent.exists()


@pytest.mark.parametrize("invalid", [
    {"v": float("nan")}, {"v": float("inf")}, {"v": Path("file")},
    {"v": [{"key": (1, 2)}]}, {2: "non-string"}, [],
])
def test_json_native_configuration_and_results(field, invalid):
    with pytest.raises(ManifestError):
        with start_stage(field, invalid):
            pytest.fail("invalid configuration accepted")
    assert not field.directory.exists()
    with pytest.raises(ManifestError):
        with start_stage(field, {}) as run:
            run.mark_complete(invalid)
    assert read_manifest(field, require_complete=False)["complete"] is False


def test_unsuccessful_runs_stay_incomplete(field):
    with start_stage(field, {}):
        pass
    with pytest.raises(ManifestError, match="incomplete"):
        read_manifest(field)
    with pytest.raises(KeyboardInterrupt):
        with start_stage(field, {}, rerun=True) as run:
            run.mark_complete({"candidate": 1})
            raise KeyboardInterrupt
    with pytest.raises(ManifestError, match="incomplete"):
        read_manifest(field)


def test_process_exit_leaves_claim_and_incomplete_manifest(field):
    script = """
import os, sys
from illiad.manifest import start_stage
from illiad.stages import StagePaths
with start_stage(StagePaths("HIDRA", "standard", sys.argv[1], output_root=sys.argv[2]), {}) as attempt:
    attempt.mark_complete({"candidate": 1})
    os._exit(7)
"""
    proc = subprocess.run([sys.executable, "-c", script, field.bfield, field.output_root])
    assert proc.returncode == 7
    with pytest.raises(ManifestError, match="incomplete"):
        read_manifest(field)
    with pytest.raises(FileExistsError, match="claimed"):
        with start_stage(field, {}, rerun=True):
            pytest.fail("orphaned writer claim was silently taken over")


@pytest.mark.parametrize("during", ["initial", "completion"])
def test_partial_temp_write_is_never_published(field, monkeypatch, during):
    real_temp = manifest.NamedTemporaryFile

    @contextmanager
    def failing_temp(**kwargs):
        with real_temp(**kwargs) as stream:
            def fail(contents):
                stream.file.write(contents[:12])
                raise OSError("simulated short write")
            stream.write = fail
            yield stream

    with pytest.raises(OSError, match="short write"):
        if during == "initial":
            monkeypatch.setattr(manifest, "NamedTemporaryFile", failing_temp)
        with start_stage(field, {}) as run:
            monkeypatch.setattr(manifest, "NamedTemporaryFile", failing_temp)
            run.mark_complete({})
    if during == "initial":
        assert not field.manifest.exists()
    else:
        assert read_manifest(field, require_complete=False)["complete"] is False
    assert not list(field.directory.glob(".manifest-*"))
    assert not (field.directory / ".writer").exists()


def test_failed_replacement_during_rerun(field, monkeypatch):
    finish(field, {"old": True})

    def fail(temporary, target):
        raise OSError("simulated replace failure")

    with pytest.raises(OSError, match="replace failure"):
        with start_stage(field, {}, rerun=True) as run:
            archived = run.archived_directory
            monkeypatch.setattr(Path, "replace", fail)
            run.mark_complete({"new": True})
    assert read_manifest(field, require_complete=False)["results"] == {}
    with pytest.raises(ManifestError, match="incomplete"):
        read_manifest(field)
    assert json.loads((archived / "manifest.json").read_text())["results"] == {"old": True}
    assert not list(field.directory.glob(".manifest-*"))


def test_failed_rerun_setup_does_not_leave_old_success_at_target(field, monkeypatch):
    finish(field, {"original": 1})
    old_manifest = field.manifest.read_bytes()
    (field.data / "verified-array").write_bytes(b"original product")

    def fail(temporary, target):
        raise OSError("initial publication failed")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="initial publication failed"):
        with start_stage(field, {}, rerun=True):
            pytest.fail("writer started before initial publication")
    with pytest.raises(FileNotFoundError):
        read_manifest(field)
    state = field.output_root / ".illiad" / field.machine / field.basis
    archive_root, = state.glob("archive-*")
    archived = StagePaths("HIDRA", "standard", field.bfield, output_root=archive_root)
    assert archived.manifest.read_bytes() == old_manifest
    assert (archived.data / "verified-array").read_bytes() == b"original product"
    assert list(field.data.iterdir()) == []


def test_explicit_rerun_archives_every_old_product(field):
    finish(field)
    old = field.data / "old-array"
    old.write_bytes(b"old")
    (field.directory / "untracked").touch()
    before = field.manifest.read_bytes()
    with pytest.raises(FileExistsError):
        finish(field)
    with pytest.raises(TypeError, match="boolean"):
        with start_stage(field, {}, rerun="false"):
            pytest.fail("non-boolean rerun option accepted")
    assert field.manifest.read_bytes() == before
    assert old.read_bytes() == b"old"

    with start_stage(field, {"new": True}, rerun=True) as run:
        assert (run.archived_directory / "data/old-array").read_bytes() == b"old"
        assert (run.archived_directory / "untracked").exists()
        assert (run.archived_directory / "manifest.json").read_bytes() == before
        assert not (field.directory / "untracked").exists()
        assert list(field.data.iterdir()) == []
        run.mark_complete({"new": True})
    assert read_manifest(field)["results"] == {"new": True}


def test_relocate_tree_and_preserve_descendants(field, tmp_path):
    trace = StagePaths("HIDRA", "standard", field.bfield, "profile", "trace", output_root=field.output_root)
    for stage in (*trace.ancestors[1:], trace):
        finish(stage, {"id": stage.directory.name})
    field.output_root.rename(tmp_path / "moved")
    moved = StagePaths("HIDRA", "standard", field.bfield, "profile", "trace", output_root=tmp_path / "moved")
    with pytest.raises(FileExistsError, match="cannot be replaced"):
        with start_stage(moved.ancestors[0], {}, rerun=True):
            pytest.fail("basis was replaced")
    for ancestor in moved.ancestors[1:]:
        assert read_manifest(ancestor)["results"] == {"id": ancestor.directory.name}
        with pytest.raises(FileExistsError, match="downstream"):
            with start_stage(ancestor, {}, rerun=True):
                pytest.fail("rerun invalidates descendants")
    assert read_manifest(moved)["results"] == {"id": "trace"}
    sibling = StagePaths("HIDRA", "standard", field.bfield, "profile", "next", output_root=moved.output_root)
    finish(sibling)


def test_concurrent_claims_protect_writer_and_allow_siblings(field):
    profile = StagePaths("HIDRA", "standard", field.bfield, "profile", output_root=field.output_root)
    sibling = StagePaths("HIDRA", "standard", field.bfield, "sibling", output_root=field.output_root)
    finish(field)
    ready = Event()
    release = Event()

    def worker():
        with start_stage(profile, {}) as run:
            ready.set()
            assert release.wait(10)
            run.mark_complete({"owner": 1})

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(worker)
        try:
            assert ready.wait(10)
            with pytest.raises(FileExistsError):
                finish(profile)
            with pytest.raises(FileExistsError, match="claimed"):
                with start_stage(profile, {}, rerun=True):
                    pytest.fail("active writer displaced")
            finish(sibling)
        finally:
            release.set()
        task.result()
    assert read_manifest(profile)["results"] == {"owner": 1}


def test_stage_directory_symlink_cannot_redirect_write(field, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    field.directory.parent.mkdir()
    field.directory.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        with start_stage(field, {}, rerun=True):
            pytest.fail("symlink followed")
    assert list(outside.iterdir()) == []
