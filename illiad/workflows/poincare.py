"""Run and publish the v2 magnetic stage."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..config import ResolvedConfig
from ..manifest import start_stage
from ..mesh import Mesh, load_magnetic_field
from ..plotting import connection_length_figure, poincare_figure
from ..poincare import Poincare, pack_plane
from ..poincare_io import PHI_FILENAME, plane_path
from ..stages import StageType


def _load_field(config, stage_directory):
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
    mesh = Mesh(R0=geometry["RMAJOR_M"], a=geometry["RMINOR_M"])
    with np.errstate(over="raise", invalid="raise"):
        load_magnetic_field(mesh, magnetic)
    return mesh


def _save_figure(figure, path):
    try:
        figure.savefig(path, dpi=300)
        if path.stat().st_size == 0:
            raise OSError(f"Empty Poincaré figure: {path}")
    finally:
        plt.close(figure)


def _write_plane(index, phi_deg, crossings, *, paths, major_radius, minor_radius):
    plane = pack_plane(crossings, major_radius)
    path = plane_path(paths.data, index)
    np.save(path, plane, allow_pickle=False)
    _save_figure(poincare_figure(plane, phi_deg, minor_radius), paths.plots / path.with_suffix(".png").name)


def _write_products(paths, result, field, radii, launch_phi_deg, phi_deg, output_workers):
    write = partial(_write_plane, paths=paths, major_radius=field.R0, minor_radius=field.a)
    # Only the XYZ hits for the worker's own plane cross the process boundary.
    indices = range(len(phi_deg))
    planes = ([surface[i] for surface in result.crossings] for i in indices)
    if output_workers == 1:
        for i, hits in enumerate(planes):
            write(i, phi_deg[i], hits)
    else:
        with ProcessPoolExecutor(max_workers=output_workers) as pool:
            list(pool.map(write, indices, phi_deg, planes))
    np.save(paths.data / PHI_FILENAME, phi_deg, allow_pickle=False)
    figure = connection_length_figure(radii, result.connection_lengths,
                                      result.detected_lcfs_index, launch_phi_deg)
    _save_figure(figure, paths.plots / "connectLengths.png")


def run_poincare(resolved: ResolvedConfig, *, rerun=False):
    """Execute a resolved magnetic configuration and return the published results."""
    paths = resolved.paths
    if paths.stage != StageType.MAGNETIC:
        raise ValueError("run_poincare requires a magnetic-stage configuration")
    config = resolved.configuration
    field = _load_field(config, paths.directory)
    sampling = config["SAMPLING"]
    integration = config["INTEGRATION"]
    phi_deg = np.asarray(sampling["PHI_DEG"])
    radii = np.linspace(sampling["START_RADIUS"], sampling["END_RADIUS"], sampling["NLINES"])
    seeds = np.column_stack((radii, np.full_like(radii, np.deg2rad(sampling["IC_THETA_DEG"])),
                             np.full_like(radii, np.deg2rad(sampling["IC_PHI_DEG"]))))
    tracer = Poincare(field, solver=integration["SOLVER"], rtol=integration["RTOL"],
                      atol=integration["ATOL"], workers=integration["NTHREADS"])
    double = integration["DOUBLE_LINE"]
    trace_workers = min(tracer.workers, len(seeds) * (2 if double else 1))
    output_workers = min(tracer.workers, 9, len(phi_deg))

    with start_stage(paths, config, rerun=rerun) as attempt:
        with (paths.logs / "poincare.log").open("w", encoding="utf-8", buffering=1) as log:
            print(f"Tracing {len(seeds)} seeds with {integration['SOLVER']} "
                  f"using {trace_workers} solver workers. Input: {resolved.input_file}", file=log)
            try:
                result = tracer.run(seeds, integration["SPINS"], len(phi_deg), double_line=double)
                print(f"Detected inner LCFS at surface {result.detected_lcfs_index}. "
                      f"Writing {len(phi_deg)} planes using {output_workers} output workers.", file=log)
                _write_products(paths, result, field, radii, sampling["IC_PHI_DEG"],
                                phi_deg, output_workers)
                results = {
                    "DETECTED_LCFS_INDEX": result.detected_lcfs_index,
                    "AVAILABLE_SURFACE_INDICES": result.available_surface_indices,
                    "NPLANES": len(phi_deg),
                    "PHI_DEG_FILE": PHI_FILENAME,
                    "TRACE_WORKERS": trace_workers,
                    "OUTPUT_WORKERS": output_workers,
                }
                print(f"Wrote {len(phi_deg)} planes.", file=log)
                attempt.mark_complete(results)
            except Exception as exc:
                print(f"Magnetic stage failed: {exc}", file=log)
                raise
    return results
