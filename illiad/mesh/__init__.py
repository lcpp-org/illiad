"""NumPy- and PyTorch-backed field meshes."""

from typing import TYPE_CHECKING

import numpy as np

from .._magnetic_basis import read_basis
from .numpy_mesh import Mesh

if TYPE_CHECKING:
    from .torch_mesh import TorchMesh

__all__ = ["Mesh", "TorchMesh", "load_field", "load_magnetic_field"]


def __getattr__(name):
    if name == "TorchMesh":
        from .torch_mesh import TorchMesh

        return TorchMesh
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_field(configuration) -> Mesh:
    """Assemble a NumPy mesh from a resolved configuration without writing outputs."""
    return _load_field(configuration, Mesh)


def _load_field(configuration, mesh_type):
    geometry = configuration["GEOMETRY"]
    mesh = mesh_type(R0=geometry["RMAJOR_M"], a=geometry["RMINOR_M"])
    load_magnetic_field(mesh, configuration["MAGNETIC"], periodicity=geometry["MAGNETIC_PERIODICITY"])
    return mesh


def load_magnetic_field(mesh, magnetic, *, periodicity=(0, 1, 5)):
    """Load the bases and effective Cartesian error from a resolved MAGNETIC section."""
    bases = {}
    counts = tuple(magnetic["STORED_MESH_COUNTS"])
    for coil in ("TOR", "HEL", "VERT"):
        key = f"FIELD_FILE_{coil}"
        if key not in magnetic:
            continue
        path = magnetic[key]
        basis = read_basis(path, key)
        if basis.shape[1:] != counts:
            raise ValueError(f"MAGNETIC.{key} ({path}): basis shape {basis.shape[1:]} "
                             f"differs from recorded mesh counts {counts}")
        if not all(np.isfinite(component).all() for component in basis):
            raise ValueError(f"MAGNETIC.{key} ({path}): basis contains nonfinite values")
        bases[coil] = basis

    with np.errstate(over="raise", invalid="raise"):
        mesh.loadCartesianField(bases["TOR"], periodicity, att_mult=magnetic["MULTIPLIER_TOR"])
        for coil in ("HEL", "VERT"):
            multiplier = magnetic[f"MULTIPLIER_{coil}"]
            if multiplier:
                mesh.addFieldPerturbation(bases[coil], att_mult=multiplier)
    mesh.setErrorField(magnetic["ERROR_FIELD_XYZ_T"])
