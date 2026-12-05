"""Magnetic basis preflight and mesh loading shared by v2 workflows."""

from pathlib import Path

import numpy as np

from ..mesh import Mesh, load_magnetic_field


def load_field(config, stage_directory, *, mesh_type=Mesh):
    magnetic = config["MAGNETIC"]
    shape = None
    for key in ("FIELD_FILE_TOR", "FIELD_FILE_HEL"):
        path = Path(magnetic[key])
        if path.is_relative_to(stage_directory):
            raise ValueError(f"MAGNETIC.{key} must survive stage replacement: {path}")
        try:
            basis = np.load(path, mmap_mode="r", allow_pickle=False)
            if not isinstance(basis, np.ndarray):
                basis.close()  # An NPZ archive
                raise ValueError("expected a single NPY array")
            if (basis.ndim != 4 or basis.shape[0] != 3 or basis.shape[1] < 2
                    or min(basis.shape[2:]) < 1 or basis.dtype.kind not in "fiu"):
                raise ValueError("expected a real (3, nr >= 2, ntheta, nphi) basis field")
            if shape is not None and basis.shape != shape:
                raise ValueError(f"basis shape {basis.shape} differs from toroidal basis {shape}")
            if not all(np.isfinite(component).all() for component in basis):
                raise ValueError("basis contains nonfinite values")
            shape = basis.shape
        except (ValueError, EOFError, OSError) as exc:
            raise ValueError(f"MAGNETIC.{key} ({path}): {exc}") from exc

    geometry = config["GEOMETRY"]
    mesh = mesh_type(R0=geometry["RMAJOR_M"], a=geometry["RMINOR_M"])
    with np.errstate(over="raise", invalid="raise"):
        load_magnetic_field(mesh, magnetic, periodicity=geometry["MAGNETIC_PERIODICITY"])
    return mesh
