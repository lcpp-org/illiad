"""Stage names and relationships are independent of the filesystem layout."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from illiad.stages import StagePaths, StageType


def test_stage_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    magnetic = StagePaths("IOTA3")
    profile = StagePaths("IOTA3", "LCFS32")
    run = StagePaths("IOTA3", "LCFS32", "trace-001")
    expected = tmp_path / "output" / "IOTA3"
    for paths, stage, directory, ancestors in (
        (magnetic, StageType.MAGNETIC, expected, ()),
        (profile, StageType.FLUX_PROFILE, expected / "profiles/LCFS32", (magnetic,)),
        (run, StageType.ION_TRANSPORT, profile.directory / "transport/trace-001",
         (magnetic, profile)),
    ):
        assert paths.stage == stage
        assert paths.directory == directory
        assert paths.data == directory / "data"
        assert paths.plots == directory / "plots"
        assert paths.logs == directory / "logs"
        assert paths.manifest == directory / "manifest.json"
        assert paths.ancestors == ancestors

    sibling = StagePaths("IOTA3", "LCFS32", "trace-002", output_root="output")
    assert sibling.ancestors == run.ancestors
    assert sibling.directory != run.directory
    assert StagePaths("IOTA3", "LCFS31").directory.parent == profile.directory.parent
    other = StagePaths("IOTA3", "LCFS32", "trace-001", output_root="elsewhere")
    monkeypatch.chdir(tmp_path.parent)
    assert other.directory == tmp_path / "elsewhere/IOTA3/profiles/LCFS32/transport/trace-001"
    assert other.ancestors[0].output_root == tmp_path / "elsewhere"
    assert magnetic.directory == expected
    with pytest.raises(FrozenInstanceError):
        magnetic.name = "other"


def test_resolution_neither_creates_nor_inspects_directories(tmp_path, monkeypatch):
    root = tmp_path / "missing"
    def unexpected(*args, **kwargs):
        pytest.fail("pure path resolution inspected the filesystem")

    with monkeypatch.context() as patch:
        for name in ("stat", "lstat", "resolve", "iterdir", "mkdir"):
            patch.setattr(Path, name, unexpected)
        run = StagePaths("field", "profile", "run", output_root=root)
        assert run.ancestors[1].manifest == root / "field/profiles/profile/manifest.json"
        assert run.logs == root / "field/profiles/profile/transport/run/logs"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", [
    "", ".", "..", "../field", "/tmp/field", "a/b", r"a\b", r"\root",
    r"\\server\share", r"C:\field", "C:field", "NUL", "a\0b", "x.", "a:stream",
])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_unsafe_identifiers_fail_at_every_level(value, position, tmp_path):
    identifiers = ["field", "profile", "run"]
    identifiers[position] = value
    with pytest.raises(ValueError, match="identifier"):
        StagePaths(*identifiers, output_root=tmp_path)


def test_reserved_root_and_missing_profile(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        StagePaths(".ILLIAD", output_root=tmp_path)
    with pytest.raises(ValueError, match="requires a profile"):
        StagePaths("field", run="run", output_root=tmp_path)
