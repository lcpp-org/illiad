"""Publish one complete, named set of magnetic reference fields."""

from contextlib import ExitStack
import hashlib
from pathlib import Path

import numpy as np
import warp as wp

from .. import __version__, fieldsolver
from .._hidra import BASIS_FILENAMES, COIL_ROLES
from .._magnetic_basis import BASIS_LAYOUT
from ..config import ConfigError, _stored_counts, resolve_config
from ..manifest import start_stage
from ..stages import StageType
from ._logging import stage_log, status


def run_fieldsolver(input_file: str | Path) -> None:
    """Solve all requested coil families under one exclusive basis claim."""
    resolved = resolve_config(input_file, StageType.FIELDSOLVER)
    paths = resolved.paths
    config = resolved.configuration
    settings, geometry = config["FIELDSOLVER"], config["GEOMETRY"]
    coil_path = Path(settings["COIL_FILE"])
    try:
        source = coil_path.read_bytes()
        filaments = fieldsolver._parse_coils(source.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"COIL_FILE {coil_path}: {exc}") from exc
    labels = {label for label, _, _ in filaments}
    for coil in settings["COIL_SETS"]:
        if coil["LABEL"] not in labels:
            raise ConfigError(f"Missing coil set {coil['LABEL']!r} in {coil_path}")

    full = settings["MESH_SIZE"]
    stored = _stored_counts(full, geometry)
    with ExitStack() as logs, start_stage(paths, config) as attempt:
        log = logs.enter_context(stage_log(resolved, "fieldsolver"))
        status(log, f"Basis {paths.directory}, full mesh {full}, stored mesh {stored}, device {wp.get_device()}")
        mesh = fieldsolver._coil_mesh(full, geometry["MAGNETIC_PERIODICITY"],
                                      geometry["RMAJOR_M"], geometry["RMINOR_M"])
        results = {
            "LAYOUT": BASIS_LAYOUT,
            "STORED_MESH_COUNTS": stored,
            "COIL_FILE_SHA256": hashlib.sha256(source).hexdigest(),
            "TURN_WEIGHT_CONVENTION": "signed_file_turns_times_reference_current_along_vertex_order",
            "ILLIAD_VERSION": __version__,
            "SOLVER_METHOD": "closed_filament_midpoint_biot_savart",
            "MESH_COORDINATE_DTYPE": mesh.dtype.name,
            "COILS": {},
        }
        for coil in settings["COIL_SETS"]:
            label, current = coil["LABEL"], coil["REFERENCE_CURRENT_A"]
            role = COIL_ROLES[label]
            offset = coil["PHI_OFFSET_DEG"]
            selected = [(name, turns, fieldsolver._offset_vertices(xyz, offset))
                        for name, turns, xyz in filaments if name == label]
            status(log, f"Starting {label} at {current:g} A, {offset:g} degrees, {len(selected)} filaments")
            field = fieldsolver._field_on_mesh(mesh, selected, {label: current})
            if field.shape != (3, *stored) or not np.isfinite(field).all():
                raise ValueError(f"{label}: solver produced an incorrect shape or a nonfinite field")
            path = paths.data / BASIS_FILENAMES[role]
            np.save(path, field, allow_pickle=False)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            results[f"FIELD_FILE_{role}"] = path.name
            results["COILS"][role] = {
                "FILAMENT_COUNT": len(selected),
                "RETAINED_VERTEX_COUNT": sum(len(xyz) for _, _, xyz in selected),
                "ARRAY_DTYPE": field.dtype.name,
                "NPY_SHA256": digest,
            }
            del field
        attempt.mark_complete(results)
    print(f"Finished {len(settings['COIL_SETS'])} basis fields in {paths.data}", flush=True)
