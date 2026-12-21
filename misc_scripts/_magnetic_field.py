"""Adapt resonance and wall-quiver settings to the HIDRA field loader."""

from pathlib import Path

from illiad._hidra_calibration import FITTED_ERROR_XYZ_T
from illiad._magnetic_basis import mesh_multiplier
from illiad.config import _basis_metadata
from illiad.mesh import load_field
from illiad.stages import StagePaths


def build_magnetic_field(params):
    """Load the configured toroidal, helical, and optional error fields."""
    basis = StagePaths("HIDRA", params["BASIS"], output_root=Path(__file__).resolve().parents[1] / "output")
    geometry, fields = _basis_metadata(basis)
    for radius in ("RMAJOR", "RMINOR"):
        if radius in params and params[radius] != geometry[f"{radius}_M"]:
            raise ValueError(f"{radius} conflicts with the named HIDRA basis")

    magnetic = {
        "STORED_MESH_COUNTS": fields["STORED_MESH_COUNTS"],
        "MULTIPLIER_VERT": 0.0,
        "ERROR_FIELD_XYZ_T": FITTED_ERROR_XYZ_T if params["ENABLE_ERRFIELD"] else (0.0, 0.0, 0.0),
    }
    for coil in ("TOR", "HEL"):
        key = f"FIELD_FILE_{coil}"
        magnetic[key] = basis.data / fields[key]
        current = params[f"CURRENT_{coil}"] * 1000 / fields[f"REFERENCE_CURRENT_A_{coil}"]
        magnetic[f"MULTIPLIER_{coil}"] = mesh_multiplier(params[f"CONFIG_{coil}"], current)
    return load_field({"GEOMETRY": geometry, "MAGNETIC": magnetic})
