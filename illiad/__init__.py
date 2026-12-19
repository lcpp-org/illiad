"""Illinois Lagrangian Ion Advection and Deposition."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workflows.fieldsolver import run_fieldsolver as fieldsolve
    from .workflows.flux import run_flux_profile as flux_profile
    from .workflows.poincare import run_poincare as poincare
    from .workflows.transport import run_ion_transport as boris

__version__ = "2.0.0a1"

__all__ = ["__version__", "fieldsolve", "poincare", "flux_profile", "boris"]


def __getattr__(name: str):
    """Load only the requested workflow and its scientific dependencies."""
    if name == "fieldsolve":
        from .workflows.fieldsolver import run_fieldsolver
        return run_fieldsolver
    if name == "poincare":
        from .workflows.poincare import run_poincare
        return run_poincare
    if name == "flux_profile":
        from .workflows.flux import run_flux_profile
        return run_flux_profile
    if name == "boris":
        from .workflows.transport import run_ion_transport
        return run_ion_transport
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
