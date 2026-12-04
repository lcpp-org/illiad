"""Run and publish the v2 magnetic stage."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter
import traceback

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from ..config import ResolvedConfig
from ..manifest import start_stage
from ..mesh import Mesh, load_magnetic_field
from ..plotting import connection_length_figure, poincare_figure
from ..poincare import Poincare, pack_plane
from ..poincare_io import PHI_FILENAME, plane_path
from ..stages import StageType
from ..utilities.physical_constants import HELICAL_ATTENUATION, TOROIDAL_ATTENUATION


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


@contextmanager
def _run_log(resolved, started_at, started):
    paths = resolved.paths
    with (paths.logs / "poincare.log").open("w", encoding="utf-8", buffering=1) as log:
        print(f"Magnetic analysis: {paths.name}\nStarted: {started_at.isoformat()}\n"
              f"Input: {resolved.input_file}\nStage directory: {paths.directory}", file=log)
        try:
            yield log
        except BaseException:
            print(f"Failed: {datetime.now(UTC).isoformat()}", file=log)
            traceback.print_exc(file=log)
            raise
        else:
            print(f"Completed: {datetime.now(UTC).isoformat()}", file=log)
        finally:
            print(f"Total elapsed: {perf_counter() - started:.3f} s", file=log)


def _log_settings(log, config, radii):
    magnetic = config["MAGNETIC"]
    for coil, key, factors in (("Toroidal", "TOR", TOROIDAL_ATTENUATION),
                               ("Helical", "HEL", HELICAL_ATTENUATION)):
        setting = magnetic[f"CONFIG_{key}"]
        print(f"{coil} basis: {magnetic[f'FIELD_FILE_{key}']}\n"
              f"{coil} current: {magnetic[f'CURRENT_{key}']} kA, attenuation: {setting} "
              f"(multiplier {factors[setting]:g})", file=log)
    geometry = config["GEOMETRY"]
    sampling = config["SAMPLING"]
    integration = config["INTEGRATION"]
    print(f"Error field enabled: {magnetic['ENABLE_ERRFIELD']}\n"
          f"Geometry: major radius {geometry['RMAJOR_M']} m, minor radius {geometry['RMINOR_M']} m, "
          f"periodicity (r, theta, phi) {geometry['MAGNETIC_PERIODICITY']}\n"
          f"Launch radii: {radii[0]} to {radii[-1]} m, step {radii[1] - radii[0]:g} m\n"
          f"Launch angles: theta {sampling['IC_THETA_DEG']} deg, phi {sampling['IC_PHI_DEG']} deg\n"
          f"Solver: {integration['SOLVER']}, rtol {integration['RTOL']}, atol {integration['ATOL']}\n"
          f"Toroidal spins: {integration['SPINS']}, output planes: {sampling['NPLANES']}", file=log)


def _trace(tracer, seeds, integration, nplanes, total, log):
    completed = wall_hits = 0
    started = perf_counter()
    with tqdm(total=total, desc="Tracing field lines", unit="line", disable=None) as bar:
        def on_trace(trace):
            nonlocal completed, wall_hits
            completed += 1
            wall_hits += int(len(trace.wall_xyz) > 0)
            bar.update()

        try:
            return tracer.run(seeds, integration["SPINS"], nplanes,
                              double_line=integration["DOUBLE_LINE"], on_trace=on_trace)
        finally:
            print(f"Completed integrations: {completed} of {total}\n"
                  f"Wall-terminated integrations: {wall_hits}\n"
                  f"Integration time: {perf_counter() - started:.3f} s", file=log)


def run_poincare(resolved: ResolvedConfig, *, rerun=False):
    """Execute a resolved magnetic configuration and return the published results."""
    paths = resolved.paths
    if paths.stage != StageType.MAGNETIC:
        raise ValueError("run_poincare requires a magnetic-stage configuration")
    started_at = datetime.now(UTC)
    started = perf_counter()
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
    total = len(seeds) * (2 if double else 1)
    trace_workers = min(tracer.workers, total)
    output_workers = min(tracer.workers, 9, len(phi_deg))

    # Open the log only after setup, but keep it through final manifest publication.
    with ExitStack() as logs, start_stage(paths, config, rerun=rerun) as attempt:
        log = logs.enter_context(_run_log(resolved, started_at, started))
        _log_settings(log, config, radii)
        directions = "forward and reverse" if double else "forward only"
        status = (f"{paths.name}: tracing {len(seeds)} launch surfaces ({directions}). "
                  f"Solver workers: {trace_workers}.")
        print(status, file=log)
        print(status, flush=True)
        result = _trace(tracer, seeds, integration, len(phi_deg), total, log)
        full = len(result.available_surface_indices)
        print(f"Surfaces meeting the full-integration criterion: {full}\n"
              f"Surfaces short of full integration: {len(seeds) - full}\n"
              f"Detected LCFS index: {result.detected_lcfs_index}", file=log)
        status = f"Integration complete. Writing {len(phi_deg)} planes. Output workers: {output_workers}."
        print(status, file=log)
        print(status, flush=True)
        _write_products(paths, result, field, radii, sampling["IC_PHI_DEG"], phi_deg, output_workers)
        print(f"Wrote {len(phi_deg)} planes.\nData: {paths.data}\nPlots: {paths.plots}", file=log)
        results = {
            "DETECTED_LCFS_INDEX": result.detected_lcfs_index,
            "AVAILABLE_SURFACE_INDICES": result.available_surface_indices,
            "NPLANES": len(phi_deg),
            "PHI_DEG_FILE": PHI_FILENAME,
            "TRACE_WORKERS": trace_workers,
            "OUTPUT_WORKERS": output_workers,
        }
        attempt.mark_complete(results)
    return results
