"""Run and publish the v2 magnetic stage."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from functools import partial
import sys
from time import perf_counter
import traceback

import numpy as np
from tqdm import tqdm

from .._plot_style import save_figure
from ..config import ResolvedConfig
from ..manifest import start_stage
from ._magnetic import load_field
from ..plotting import connection_length_figure, poincare_figure
from ..poincare import IntegrationError, Poincare, launch_seeds, pack_plane
from ..poincare_io import CONNECTION_LENGTHS_FILENAME, FORWARD_COUNTS_FILENAME, PHI_FILENAME, plane_path
from ..stages import StageType


CONNECTION_TURNS_FILENAME = "connection_turns.npy"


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
    turns = result.extent_unit == "turns"
    filename = CONNECTION_TURNS_FILENAME if turns else CONNECTION_LENGTHS_FILENAME
    np.save(paths.data / filename, result.connection_lengths, allow_pickle=False)
    figure = connection_length_figure(radii, result.connection_lengths,
                                      result.detected_lcfs_index, launch_phi_deg, turns=turns)
    save_figure(figure, paths.plots / ("connectTurns.png" if turns else "connectLengths.png"))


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
    for coil, key in (("Toroidal", "TOR"), ("Helical", "HEL"), ("Vertical", "VERT")):
        if f"FIELD_FILE_{key}" not in magnetic:
            continue
        print(f"{coil} basis: {magnetic[f'FIELD_FILE_{key}']}\n"
              f"{coil} current: {magnetic[f'CURRENT_{key}']} kA, reference {magnetic[f'REFERENCE_CURRENT_A_{key}']:g} A, "
              f"gain {magnetic[f'CONFIG_{key}']:g}, polarity {magnetic[f'POLARITY_{key}']} "
              f"(basis multiplier {magnetic[f'MULTIPLIER_{key}']:g})", file=log)
    geometry = config["GEOMETRY"]
    sampling = config["SAMPLING"]
    integration = config["INTEGRATION"]
    print(f"Error field enabled: {magnetic['ENABLE_ERRFIELD']}\n"
          f"Laboratory Cartesian error field (T): {magnetic['ERROR_FIELD_XYZ_T']}\n"
          f"Geometry: major radius {geometry['RMAJOR_M']} m, minor radius {geometry['RMINOR_M']} m, "
          f"periodicity (r, theta, phi) {geometry['MAGNETIC_PERIODICITY']}\n"
          f"Launch radii: {radii[0]} to {radii[-1]} m, step {radii[1] - radii[0]:g} m\n"
          f"Launch angles: theta {sampling['IC_THETA_DEG']} deg, phi {sampling['IC_PHI_DEG']} deg\n"
          f"Solver: {integration['SOLVER']}, rtol {integration['RTOL']}, atol {integration['ATOL']}\n"
          f"Toroidal spins: {integration['SPINS']}, output planes: {sampling['NPLANES']}", file=log)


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
    completed = wall_hits = nfev = crossings = failures = calls = 0
    last_decile = 0
    started = perf_counter()
    with ExitStack() as progress:
        bar = (progress.enter_context(_TraceBar(total=total, workers=workers))
               if sys.stdout.isatty() and sys.stderr.isatty() else None)

        def on_trace(trace):
            nonlocal completed, wall_hits, last_decile, nfev, crossings, calls
            completed += 1
            wall_hits += int(len(trace.wall_xyz) > 0)
            calls += getattr(trace, "solver_calls", 1)
            nfev += getattr(trace, "nfev", 0)
            crossings += sum(map(len, getattr(trace, "crossings", ())))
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
        except IntegrationError as exc:
            failures += 1
            calls += exc.solver_calls
            nfev += exc.nfev
            raise RuntimeError(str(exc)) from exc
        finally:
            elapsed = perf_counter() - started
            print(f"Completed integrations: {completed} of {total}\n"
                  f"Successful integrations (including wall events): {completed}\n"
                  f"Unsuccessful integrations: {failures}\n"
                  f"Unreported integrations: {total - completed - failures}\n"
                  f"Wall-terminated integrations: {wall_hits}\n"
                  f"Recorded Poincaré crossings: {crossings}\n"
                  f"Total solver invocations: {calls}\n"
                  f"Total RHS evaluations (nfev): {nfev}\n"
                  f"Integration time: {elapsed:.6f} s\n"
                  f"Aggregate RHS evaluations per second: {nfev / elapsed:.1f}", file=log)


def run_poincare(resolved: ResolvedConfig, *, rerun=False):
    """Execute a resolved magnetic configuration and return the published results."""
    paths = resolved.paths
    if paths.stage != StageType.MAGNETIC:
        raise ValueError("run_poincare requires a magnetic-stage configuration")
    started_at = datetime.now(UTC)
    started = perf_counter()
    config = resolved.configuration
    field = load_field(config, paths.directory)
    loaded = perf_counter()
    sampling = config["SAMPLING"]
    integration = config["INTEGRATION"]
    phi_deg = np.asarray(sampling["PHI_DEG"])
    seeds = launch_seeds(sampling)
    radii = seeds[:, 0]
    preparing = perf_counter()
    tracer = Poincare(field, solver=integration["SOLVER"], rtol=integration["RTOL"],
                      atol=integration["ATOL"], workers=integration["NTHREADS"],
                      trace_method=integration.get("TRACE_METHOD", "cartesian"),
                      max_step_m=integration.get("MAX_STEP_M"), max_step_rad=integration.get("MAX_STEP_RAD"),
                      trace_block_spins=integration.get("TRACE_BLOCK_SPINS", 8))
    prepared = perf_counter()
    double = integration["DOUBLE_LINE"]
    total = len(seeds) * (2 if double else 1)
    trace_workers = min(tracer.workers, total)
    output_workers = min(tracer.workers, 9, len(phi_deg))

    # Open the log only after setup, but keep it through final manifest publication.
    with ExitStack() as logs, start_stage(paths, config, rerun=rerun) as attempt:
        log = logs.enter_context(_run_log(resolved, started_at, started))
        _log_settings(log, config, radii)
        unit = "rad" if tracer.trace_method == "toroidal_angle" else "m"
        print(f"Trace method: {tracer.trace_method}\n"
              f"Maximum integration step: {tracer.max_step} {unit}\n"
              f"Fieldlines: {len(seeds)}, directional traces: {total}\n"
              f"Field loading and assembly time: {loaded - started:.6f} s\n"
              f"Field preprocessing time: {prepared - preparing:.6f} s", file=log)
        if tracer.trace_method == "toroidal_angle":
            print(f"Termination: {integration['SPINS']} toroidal turns per direction or vessel wall\n"
                  f"Integration block size: {tracer.trace_block_spins} turns (0 disables subdivision)", file=log)
        else:
            print(f"Termination: {2 * np.pi * field.R0 * integration['SPINS']:g} m per direction or vessel wall",
                  file=log)
        directions = "forward and reverse" if double else "forward only"
        status = (f"{paths.name}: tracing {len(seeds)} launch surfaces ({directions}). "
                  f"Solver workers: {trace_workers}.")
        print(status, file=log)
        print(status, flush=True)
        result = _trace(tracer, seeds, integration, len(phi_deg), total, trace_workers, log)
        full = len(result.available_surface_indices)
        print(f"Surfaces meeting the full-integration criterion: {full}\n"
              f"Surfaces short of full integration: {len(seeds) - full}\n"
              f"Detected LCFS index: {result.detected_lcfs_index}", file=log)
        status = f"Writing {len(phi_deg)} planes and generating figures. Output workers: {output_workers}."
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
        if result.extent_unit == "turns":
            results["CONNECTION_TURNS_FILE"] = CONNECTION_TURNS_FILENAME
        else:
            results["CONNECTION_LENGTHS_FILE"] = CONNECTION_LENGTHS_FILENAME
        if result.forward_counts is not None:
            np.save(paths.data / FORWARD_COUNTS_FILENAME, result.forward_counts, allow_pickle=False)
            results["FORWARD_COUNTS_FILE"] = FORWARD_COUNTS_FILENAME
        attempt.mark_complete(results)
    return results
