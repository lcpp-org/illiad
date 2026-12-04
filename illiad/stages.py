"""Identity, paths and exclusive directory creation for v2 analysis stages."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PureWindowsPath
from tempfile import mkdtemp

try:
    from ntpath import isreserved
except ImportError:  # Python 3.11 and 3.12
    def isreserved(name):
        return PureWindowsPath(name).is_reserved()


class StageType(StrEnum):
    MAGNETIC = "magnetic"
    FLUX_PROFILE = "flux_profile"
    ION_TRANSPORT = "ion_transport"


def _validate_name(value):
    if (
        not isinstance(value, str)
        or not value
        or value.endswith((".", " "))
        or any(c in '/\\:<>"|?*' or ord(c) < 32 for c in value)
        or isreserved(value)
    ):
        raise ValueError(f"Unsafe stage identifier: {value!r}")


@dataclass(frozen=True)
class StagePaths:
    """A stage under one output root, anchored to cwd at construction."""

    name: str
    profile: str | None = None
    run: str | None = None
    output_root: Path = field(default=Path("output"), kw_only=True)

    def __post_init__(self):
        _validate_name(self.name)
        if self.name.casefold() == ".illiad":
            raise ValueError("The .illiad name is reserved for stage administration")
        if self.profile is not None:
            _validate_name(self.profile)
        if self.run is not None:
            _validate_name(self.run)
            if self.profile is None:
                raise ValueError("A transport run requires a profile")
        object.__setattr__(self, "output_root", Path(self.output_root).absolute())

    @property
    def stage(self) -> StageType:
        if self.run is not None:
            return StageType.ION_TRANSPORT
        if self.profile is not None:
            return StageType.FLUX_PROFILE
        return StageType.MAGNETIC

    @property
    def ancestors(self) -> tuple["StagePaths", ...]:
        """Required upstream stages, ordered from magnetic analysis to profile."""
        if self.profile is None:
            return ()
        magnetic = StagePaths(self.name, output_root=self.output_root)
        if self.run is None:
            return (magnetic,)
        return (magnetic, StagePaths(self.name, self.profile, output_root=self.output_root))

    @property
    def directory(self) -> Path:
        directory = self.output_root / self.name
        if self.profile is not None:
            directory = directory / "profiles" / self.profile
        if self.run is not None:
            directory = directory / "transport" / self.run
        return directory

    @property
    def data(self) -> Path:
        return self.directory / "data"

    @property
    def plots(self) -> Path:
        return self.directory / "plots"

    @property
    def logs(self) -> Path:
        return self.directory / "logs"

    @property
    def manifest(self) -> Path:
        return self.directory / "manifest.json"


@contextmanager
def _claim_tree(paths):
    """Serialize changes to the directory hierarchy during stage setup."""
    state = paths.output_root / ".illiad" / paths.name
    paths.output_root.mkdir(parents=True, exist_ok=True)
    for directory in (state.parent, state):
        if directory.is_symlink():
            raise ValueError(f"Stage administration directory is a symlink: {directory}")
        directory.mkdir(exist_ok=True)
    claim = state / "setup"
    try:
        claim.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(f"Analysis tree setup already claimed: {claim}") from exc
    try:
        yield state
    finally:
        claim.rmdir()


def _check_stage_directory(paths, rerun):
    """Check the target and its path components without modifying the tree."""
    directory = paths.output_root
    for part in paths.directory.relative_to(paths.output_root).parts:
        directory = directory / part
        if directory.is_symlink():
            raise ValueError(f"Stage directory is a symlink: {directory}")
    target = paths.directory
    if not target.exists():
        return
    if not rerun or not target.is_dir():
        raise FileExistsError(f"Stage target already exists: {target}")
    if (target / ".writer").exists():
        raise FileExistsError(f"Stage already claimed: {target}")
    children = {StageType.MAGNETIC: "profiles", StageType.FLUX_PROFILE: "transport"}
    if paths.stage in children:
        downstream = target / children[paths.stage]
        if downstream.is_symlink() or (downstream.is_dir() and any(downstream.iterdir())):
            raise FileExistsError(f"Stage has a downstream directory in use: {downstream}")


def _create_stage_directory(paths, state, rerun):
    """Prepare a checked target while the caller holds its tree claim."""
    target = paths.directory
    archive = None
    if rerun and target.is_dir():
        archive_root = Path(mkdtemp(dir=state, prefix="archive-"))
        archive = archive_root / target.relative_to(paths.output_root)
        archive.parent.mkdir(parents=True, exist_ok=True)
        target.rename(archive)
    target.mkdir(parents=True, exist_ok=False)
    for directory in (paths.data, paths.plots, paths.logs):
        directory.mkdir()
    return archive
