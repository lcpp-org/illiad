"""Run and publish the v2 magnetic stage."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .._plot_style import save_figure
from ..config import ResolvedConfig, resolve_config
from ..manifest import start_stage
from ..mesh import load_field
from ..plotting import poincare_figure, toroidal_turns_figure
from ..poincare_solver import Poincare, launch_seeds, pack_plane
from ..poincare_io import (
    FORWARD_COUNTS_FILENAME, PHI_FILENAME, TOROIDAL_TURNS_FILENAME, plane_path,
)
from ..stages import StageType
from ._logging import stage_log, status


def _write_plane(index, phi_deg, crossings, *, paths, plot_dir, major_radius, minor_radius):
    plane = pack_plane(crossings, major_radius)
    path = plane_path(paths.data, index)
    np.save(path, plane, allow_pickle=False)
    save_figure(poincare_figure(plane, phi_deg, minor_radius), plot_dir / path.with_suffix(".png").name)


def _write_products(paths, result, field, radii, launch_phi_deg, phi_deg, output_workers):
    plot_dir = paths.plots / "poincare"
    plot_dir.mkdir()
    write = partial(_write_plane, paths=paths, plot_dir=plot_dir, major_radius=field.R0, minor_radius=field.a)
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
    np.save(paths.data / TOROIDAL_TURNS_FILENAME, result.toroidal_turns, allow_pickle=False)
    figure = toroidal_turns_figure(radii, result.toroidal_turns, result.detected_lcfs_index, launch_phi_deg)
    save_figure(figure, paths.plots / "toroidalTurns.png")


def _log_settings(log, config, radii):
    magnetic = config["MAGNETIC"]
    for coil, key in (("Toroidal", "TOR"), ("Helical", "HEL"), ("Vertical", "VERT")):
        if f"FIELD_FILE_{key}" not in magnetic:
            continue
        log.info("%s basis: %s\n%s current: %s kA, reference %g A, gain %g, polarity %s (basis multiplier %g)",
                 coil, magnetic[f"FIELD_FILE_{key}"], coil, magnetic[f"CURRENT_{key}"],
                 magnetic[f"REFERENCE_CURRENT_A_{key}"], magnetic[f"CONFIG_{key}"],
                 magnetic[f"POLARITY_{key}"], magnetic[f"MULTIPLIER_{key}"])
    geometry = config["GEOMETRY"]
    sampling = config["SAMPLING"]
    integration = config["INTEGRATION"]
    log.info(f"Error field enabled: {magnetic['ENABLE_ERRFIELD']}\n"
             f"Laboratory Cartesian error field (T): {magnetic['ERROR_FIELD_XYZ_T']}\n"
             f"Geometry: major radius {geometry['RMAJOR_M']} m, minor radius {geometry['RMINOR_M']} m, "
             f"periodicity (r, theta, phi) {geometry['MAGNETIC_PERIODICITY']}\n"
             f"Launch radii: {radii[0]} to {radii[-1]} m, step {radii[1] - radii[0]:g} m\n"
             f"Launch angles: theta {sampling['IC_THETA_DEG']} deg, phi {sampling['IC_PHI_DEG']} deg\n"
             f"Solver: {integration['SOLVER']}, rtol {integration['RTOL']}, atol {integration['ATOL']}\n"
             f"Maximum step (rad): {integration['MAX_STEP_RAD']}\n"
             f"Toroidal turns per direction: {integration['SPINS']} (stop at vessel wall)\n"
             f"Output planes: {sampling['NPLANES']}")


class _TraceBar(tqdm):
    def __init__(self, *, total, workers):
        self.workers = workers
        super().__init__(total=total, desc="Tracing", unit="trace", mininterval=1.0,
                         miniters=1, dynamic_ncols=True, leave=True)

    def __str__(self):
        # Keep tqdm's timing, rate and dynamic width based on completed traces.
        active = min(self.workers, self.total - self.n)
        stats = self.format_dict
        stats["postfix"] = f"active~{active}"
        meter = self.format_meter(**stats)
        parts = meter.split("|", 2)
        if len(parts) != 3:
            return meter
        left, bar, right = parts
        width = len(bar)
        done = width * self.n // self.total
        occupied = max(done + bool(active), width * (self.n + active) // self.total)
        solid, shaded = ("#", ".") if self.ascii else ("█", "░")
        return f"{left}|{solid * done}{shaded * (occupied - done)}{' ' * (width - occupied)}|{right}"


def _trace(tracer, seeds, integration, nplanes, total, workers, log):
    completed = wall_hits = 0
    last_decile = 0
    started = perf_counter()
    with ExitStack() as progress:
        bar = (progress.enter_context(_TraceBar(total=total, workers=workers))
               if sys.stdout.isatty() and sys.stderr.isatty() else None)

        def on_trace(trace):
            nonlocal completed, wall_hits, last_decile
            completed += 1
            wall_hits += int(len(trace.wall_xyz) > 0)
            if bar is not None:
                bar.update()
            else:
                decile = completed * 10 // total
                if decile > last_decile:
                    last_decile = decile
                    print(f"Tracing: {completed}/{total} traces ({completed / total:.0%}), "
                          f"elapsed {perf_counter() - started:.1f} s", flush=True)

        try:
            return tracer.run(seeds, integration["SPINS"], nplanes,
                              double_line=integration["DOUBLE_LINE"], on_trace=on_trace)
        finally:
            log.info("Completed integrations: %d of %d\nWall-terminated integrations: %d\nIntegration time: %.3f s",
                     completed, total, wall_hits, perf_counter() - started)


def run_poincare(resolved: str | Path | ResolvedConfig, *, rerun: bool = False) -> dict:
    """Trace Poincaré planes from JSON or a resolved configuration and return the published results."""
    if not isinstance(resolved, ResolvedConfig):
        resolved = resolve_config(resolved, StageType.MAGNETIC)
    paths = resolved.paths
    if paths.stage != StageType.MAGNETIC:
        raise ValueError("run_poincare requires a magnetic-stage configuration")
    started = perf_counter()
    config = resolved.configuration
    sampling = config["SAMPLING"]
    integration = config["INTEGRATION"]
    phi_deg = np.asarray(sampling["PHI_DEG"])
    seeds = launch_seeds(sampling)
    radii = seeds[:, 0]
    tracer = Poincare(load_field(config), solver=integration["SOLVER"], rtol=integration["RTOL"],
                      atol=integration["ATOL"], workers=integration["NTHREADS"],
                      max_step_rad=integration["MAX_STEP_RAD"])
    double = integration["DOUBLE_LINE"]
    total = len(seeds) * (2 if double else 1)
    trace_workers = min(tracer.workers, total)
    output_workers = min(tracer.workers, 9, len(phi_deg))

    # Open the log only after setup, but keep it through final manifest publication.
    with ExitStack() as logs, start_stage(paths, resolved._snapshot, rerun=rerun,
                                          ancestor_revisions=resolved.ancestor_revisions) as attempt:
        log = logs.enter_context(stage_log(resolved, "poincare"))
        log.info("Magnetic analysis: %s\nPreflight: %.3f s", paths.bfield, perf_counter() - started)
        _log_settings(log, config, radii)
        log.info("Trilinear nodal derivatives, minimum nodal |B_phi|: %g T, toroidal direction: %+d",
                 tracer.field.min_nodal_bphi, tracer.field.sign)
        directions = "forward and reverse" if double else "forward only"
        status(log, f"{paths.bfield}: tracing {len(seeds)} launch surfaces ({directions}). "
               f"Solver workers: {trace_workers}.")
        result = _trace(tracer, seeds, integration, len(phi_deg), total, trace_workers, log)
        full = len(result.available_surface_indices)
        log.info("Surfaces meeting the full-integration criterion: %d\nSurfaces short of full integration: %d\n"
                 "Detected LCFS index: %d", full, len(seeds) - full, result.detected_lcfs_index)
        status(log, f"Writing {len(phi_deg)} planes and generating figures. Output workers: {output_workers}.")
        _write_products(paths, result, tracer.field, radii, sampling["IC_PHI_DEG"], phi_deg, output_workers)
        log.info("Wrote %d planes.\nData: %s\nPlots: %s", len(phi_deg), paths.data, paths.plots)
        results = {
            "DETECTED_LCFS_INDEX": result.detected_lcfs_index,
            "AVAILABLE_SURFACE_INDICES": result.available_surface_indices,
            "NPLANES": len(phi_deg),
            "PHI_DEG_FILE": PHI_FILENAME,
            "TOROIDAL_TURNS_FILE": TOROIDAL_TURNS_FILENAME,
            "TOROIDAL_DIRECTION": tracer.field.sign,
            "TRACE_WORKERS": trace_workers,
            "OUTPUT_WORKERS": output_workers,
        }
        if result.forward_counts is not None:
            np.save(paths.data / FORWARD_COUNTS_FILENAME, result.forward_counts, allow_pickle=False)
            results["FORWARD_COUNTS_FILE"] = FORWARD_COUNTS_FILENAME
        attempt.mark_complete(results)
    print(f"Completed {paths.directory} with {results['NPLANES']} planes "
          f"and detected LCFS index {results['DETECTED_LCFS_INDEX']}.")
    return results
