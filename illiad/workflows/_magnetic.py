"""Magnetic preflight and mesh loading shared by v2 workflows."""

from pathlib import Path

from ..mesh import Mesh, _load_field


def load_field(config, stage_directory, *, mesh_type=Mesh):
    magnetic = config["MAGNETIC"]
    for key in ("FIELD_FILE_TOR", "FIELD_FILE_HEL", "FIELD_FILE_VERT"):
        if key in magnetic and Path(magnetic[key]).is_relative_to(stage_directory):
            raise ValueError(f"MAGNETIC.{key} must survive stage replacement: {magnetic[key]}")
    return _load_field(config, mesh_type)
