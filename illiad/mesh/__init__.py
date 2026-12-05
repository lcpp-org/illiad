"""NumPy- and PyTorch-backed field meshes."""

from ..utilities.physical_constants import HELICAL_ATTENUATION, TOROIDAL_ATTENUATION
from .numpy_mesh import Mesh
from .torch_mesh import TorchMesh

__all__ = ["Mesh", "TorchMesh", "load_magnetic_field"]


def load_magnetic_field(mesh, magnetic, *, periodicity=(0, 1, 5)):
    """Load both 1 kA basis files from a resolved MAGNETIC section into a mesh."""
    mesh.setErrorField()
    mesh.loadCartesianField(magnetic["FIELD_FILE_TOR"], periodicity, coilCurrent=magnetic["CURRENT_TOR"],
                            att_mult=TOROIDAL_ATTENUATION[magnetic["CONFIG_TOR"]],
                            errField=magnetic["ENABLE_ERRFIELD"])
    mesh.addFieldPerturbation(file_path=magnetic["FIELD_FILE_HEL"], coilCurrent=magnetic["CURRENT_HEL"],
                              att_mult=HELICAL_ATTENUATION[magnetic["CONFIG_HEL"]])
