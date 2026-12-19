"""Read and publish v2 stage manifests without importing scientific workflows."""

from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .stages import StagePaths, _check_stage_directory, _claim_tree, _create_stage_directory


SCHEMA_VERSION = 3


class ManifestError(ValueError):
    """The manifest cannot be consumed as requested."""


def _check_json(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ManifestError(f"Expected a JSON string key, got {key!r}")
            _check_json(item)
    elif isinstance(value, list):
        for item in value:
            _check_json(item)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ManifestError("Expected a finite JSON number")
    elif value is not None and not isinstance(value, (str, int)):
        raise ManifestError(f"Unsupported JSON value: {type(value).__name__}")


def _check_object(value, name):
    if not isinstance(value, dict):
        raise ManifestError(f"{name} must be a JSON object")
    try:
        _check_json(value)
    except RecursionError as exc:
        raise ManifestError(f"{name} contains circular or excessively nested data") from exc


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ManifestError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def read_manifest(paths: StagePaths, *, require_complete: bool = True) -> dict:
    """Read this exact stage. Missing files raise FileNotFoundError."""
    try:
        with paths.manifest.open(encoding="utf-8") as stream:
            document = json.load(stream, object_pairs_hook=_unique_keys)
        if not isinstance(document, dict):
            raise ManifestError("Expected a manifest object")
        version = document.get("schema_version")
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ManifestError(f"Expected schema_version {SCHEMA_VERSION}, got {version!r}. "
                                "Regenerate the hierarchy starting with illiad fieldsolver in a new tree.")
        if document.get("stage") != paths.stage:
            raise ManifestError(f"Expected stage {paths.stage.value!r}, got {document.get('stage')!r}")
        if type(document.get("complete")) is not bool:
            raise ManifestError("complete must be a boolean")
        for name in ("configuration", "results"):
            if not isinstance(document.get(name), dict):
                raise ManifestError(f"{name} must be a JSON object")
        _check_json(document)
        if require_complete and not document["complete"]:
            raise ManifestError("Stage is incomplete")
    except (ValueError, RecursionError) as exc:
        raise ManifestError(f"{paths.manifest}: {exc}") from exc
    return document


def _encode(document):
    return json.dumps(document, allow_nan=False, indent=2) + "\n"


def _publish(path, contents):
    """Readers see either the preceding manifest or the entire replacement."""
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".manifest-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class StageRun:
    """A single publication attempt inside start_stage()."""

    def __init__(self, initial, archived_directory):
        self.archived_directory = archived_directory
        self._initial = initial
        self._completion = None

    def mark_complete(self, results: dict):
        """After checking products, request publication on successful context exit."""
        _check_object(results, "results")
        self._completion = _encode({**self._initial, "complete": True, "results": results})


def manifest_revision(paths):
    """Identity of the manifest used for input preflight, including in-place edits."""
    stat = paths.manifest.stat()
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns


def _preflight(paths, rerun, ancestor_revisions):
    _check_stage_directory(paths, rerun)
    for ancestor in paths.ancestors:
        read_manifest(ancestor)
    if ancestor_revisions and tuple(map(manifest_revision, paths.ancestors)) != ancestor_revisions:
        raise ManifestError("Ancestor manifest changed since configuration resolution")


@contextmanager
def start_stage(paths: StagePaths, configuration: dict, *, rerun: bool = False, ancestor_revisions=()):
    """Claim a stage, validate all parents and publish an incomplete, clean stage."""
    if type(rerun) is not bool:
        raise TypeError("rerun must be a boolean")
    _check_object(configuration, "configuration")
    initial = _encode({
        "schema_version": SCHEMA_VERSION,
        "stage": paths.stage,
        "complete": False,
        "configuration": configuration,
        "results": {},
    })
    _preflight(paths, rerun, ancestor_revisions)
    with ExitStack() as attempt:
        with _claim_tree(paths) as state:
            # A competing writer could have changed the hierarchy before our claim.
            _preflight(paths, rerun, ancestor_revisions)
            archive = _create_stage_directory(paths, state, rerun)
            writer = paths.directory / ".writer"
            writer.mkdir()
            attempt.callback(writer.rmdir)
            _publish(paths.manifest, initial)
        # Keep the published configuration independent of caller mutations.
        run = StageRun(json.loads(initial), archive)
        yield run
        if run._completion is not None:
            _publish(paths.manifest, run._completion)
