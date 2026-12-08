"""Geometry and array conventions shared by magnetic configuration and loading."""

import numpy as np

from ._hidra_calibration import DEFAULT_COIL_SIGNS, FITTED_COIL_GAINS


BASIS_LAYOUT = {
    "ANGULAR_GRID": {
        "UNITS": "rad",
        "THETA": "outboard_toward_positive_z",
        "PHI": "clockwise_from_positive_x",
        "SAMPLING": "positive_step_to_sector_end",
    },
    "COMPONENT_ORDER": ["x", "y", "z"],
    "AXIS_ORDER": ["component", "r", "theta", "phi"],
    "UNITS": "T",
}

# Names accepted by the low-level mesh methods used by research scripts.
_TOR_DEFAULT = DEFAULT_COIL_SIGNS["TOR"] * FITTED_COIL_GAINS["TOR"]
_HEL_DEFAULT = DEFAULT_COIL_SIGNS["HEL"] * FITTED_COIL_GAINS["HEL"]
_MESH_PRESETS = {
    "default_toroidal": _TOR_DEFAULT,
    "reverse_toroidal": -_TOR_DEFAULT,
    "default_helical": _HEL_DEFAULT,
    "reverse_helical": -_HEL_DEFAULT,
    "default_helical_rev": -_HEL_DEFAULT,
    "default_poloidal": _HEL_DEFAULT,
    "default_poloidal_rev": -_HEL_DEFAULT,
    "ideal_toroidal": 1.0,
    "ideal_poloidal": -1.0,
}


def mesh_multiplier(attenuation, current):
    if isinstance(attenuation, str):
        if attenuation not in _MESH_PRESETS:
            raise ValueError(f"Unknown mesh attenuation {attenuation!r}")
        attenuation = _MESH_PRESETS[attenuation]
    multiplier = attenuation * current
    if not np.isfinite(multiplier):
        raise ValueError("Mesh multiplier must be finite")
    return multiplier


def read_basis(path, key):
    """Memory-map a real Cartesian NPY basis without reading its values."""
    try:
        basis = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(basis, np.ndarray):
            basis.close()
            raise ValueError("expected a single NPY array")
        if (basis.ndim != 4 or basis.shape[0] != 3 or basis.shape[1] < 2
                or min(basis.shape[2:]) < 1 or basis.dtype.kind not in "fiu"):
            raise ValueError("expected a real (3, nr >= 2, ntheta, nphi) basis field")
        return basis
    except (ValueError, EOFError, OSError) as exc:
        raise ValueError(f"MAGNETIC.{key} ({path}): {exc}") from exc
