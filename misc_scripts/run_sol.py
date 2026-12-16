import argparse
import inspect
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np

from illiad.config import resolve_config
from illiad.manifest import read_manifest
from illiad.sol import tracer, crossings, direct_grid, direct_plots


def make_writer(data_dir, n_planes, major_radius):
    # Find the existing raw-shard writer.
    candidates = [
        cls for _, cls in inspect.getmembers(crossings, inspect.isclass)
        if all(hasattr(cls, name) for name in
               ("append_xyz", "append_rtp", "finish"))
    ]

    if len(candidates) != 1:
        raise RuntimeError("Could not uniquely identify the raw SOL writer.")

    writer_type = candidates[0]

    plane_phi_deg = np.linspace(
    360.0 / n_planes, 360.0, n_planes
    )

    return writer_type(data_dir, plane_phi_deg, major_radius)


def main(input_file, **plot_options):
    started = perf_counter()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s"
    )
    log = logging.getLogger("SOL")

    with open(input_file) as f:
        p = json.load(f)

    # Recover the magnetic analysis.
    resolved = resolve_config(p["MAGNETIC_INPUT"], "magnetic")
    manifest = read_manifest(resolved.paths)

    magnetic = manifest["configuration"]["MAGNETIC"]
    geometry = manifest["configuration"]["GEOMETRY"]
    magnetic_data = resolved.paths.data

    # Use the magnetic stage's detected LCFS unless overridden.
    if p["LCFS_INDEX"] is None:
        p["LCFS_INDEX"] = manifest["results"]["DETECTED_LCFS_INDEX"]

    p["MAJOR_RADIUS_M"] = geometry["RMAJOR_M"]
    p["VESSEL_RADIUS_M"] = geometry["RMINOR_M"]
    p["ENABLE_ERRFIELD"] = magnetic["ENABLE_ERRFIELD"]

    output = resolved.paths.directory / "sol" / p["SOL_RUN"]
    method = p.get("TRACE_METHOD", "crossings")
    if method == "direct_grid":
        return direct_grid.run(p, manifest["configuration"], magnetic_data, output, log, started, **plot_options)
    if method != "crossings":
        raise ValueError('TRACE_METHOD must be "crossings" or "direct_grid".')

    if plot_options:
        raise ValueError("Metric and scale options require direct_grid.")
    tracer.validate_runtime_settings(p)

    # Assemble the magnetic field on the selected device.
    device = tracer.resolve_device(p["DEVICE"])

    field = tracer.build_sol_magnetic_field(
        magnetic, geometry, device
    )

    # Generate sparse launch grids outside the LCFS.
    seeds = tracer.make_seed_initial_conditions(
        magnetic_data=magnetic_data,
        lcfs_index=p["LCFS_INDEX"],
        n_seed_planes=p["N_SEED_PLANES"],
        seed_phi_deg=p["SEED_PHI_DEG"],
        n_rho=p["N_RHO"],
        n_theta=p["N_THETA"],
        rho_min=p["RHO_MIN"],
        rho_max=p["RHO_MAX"],
        lcfs_clearance=p["LCFS_CLEARANCE_M"],
        vessel_radius=p["VESSEL_RADIUS_M"],
        n_planes=p["N_PLANES"],
        spline_smoothing=p["LCFS_SPLINE_SMOOTHING"],
        boundary_points=p["LCFS_BOUNDARY_POINTS"]
    )

    log.info("Device: %s", device)
    log.info("LCFS index: %d", p["LCFS_INDEX"])
    log.info("Field lines: %d",
             len(seeds["initial_conditions_rtp"]))

    # Establish a new output directory.
    output.mkdir(parents=True, exist_ok=False)

    data_dir = output / "data"
    plot_dir = output / "plots"

    data_dir.mkdir()
    plot_dir.mkdir()

    with open(output / "settings.json", "w") as f:
        json.dump(p, f, indent=4)

    # Initialize raw crossing storage.
    writer = make_writer(
        data_dir, p["N_PLANES"], p["MAJOR_RADIUS_M"]
    )

    store = tracer.PlaneCrossingStore(
        p["N_PLANES"],
        p["CROSSING_BUFFER_SIZE"],
        writer
    )

    # Trace both directions.
    try:
        result = tracer.trace_connection_length_volume(
            seed_data=seeds,
            settings=p,
            magnetic_field=field,
            step_size=p["STEP_SIZE_M"],
            batch_size=p["BATCH_SIZE"],
            crossing_store=store,
            log=log,
            show_progress=p["SHOW_PROGRESS"],
            chunk_size=p["STEP_CHUNK_SIZE"],
            integrator=p["INTEGRATOR"],
            minimum_field_magnitude=p["MIN_FIELD_MAGNITUDE"],
            wall_bisection_steps=p["WALL_BISECTION_STEPS"],
            progress_refresh_steps=p["PROGRESS_REFRESH_STEPS"],
            progress_interval_steps=p["PROGRESS_INTERVAL_STEPS"]
        )

        tracer.save_trace_outputs(
            data_dir, seeds, result, writer,
            p["MAJOR_RADIUS_M"], log
        )
    except BaseException:
        if hasattr(writer, "abort"):
            writer.abort()
        raise

    log.info("Wall-to-wall lines: %d",
             np.all(result["hit_wall"], axis=1).sum())

    log.info("Length-capped lines: %d",
             np.any(result["reached_limit"], axis=1).sum())

    # Generate connection-length plots.
    if p["GENERATE_PLOTS"]:
        tracer.plot_all_planes(
            magnetic_data,
            p["LCFS_INDEX"],
            result,
            plot_dir,
            log,
            p
        )

    log.info("SOL results: %s", output)


def replot(run_dir, max_samples, phi, **plot_options):
    with (run_dir / "settings.json").open() as f:
        params = json.load(f)
    if max_samples is not None:
        params["PLOT_MAX_SAMPLES"] = max_samples

    data_dir = run_dir / "data"
    direct = params.get("TRACE_METHOD") == "direct_grid"
    if direct:
        angles = np.asarray(params["PLANE_PHI_DEG"])
    else:
        if plot_options:
            raise ValueError("Metric and scale options require direct_grid.")
        source = crossings.ShardedPlaneCrossingSource(data_dir)
        angles = np.asarray(source.plane_phi_deg)
    indices = None
    if phi is not None:
        indices = []
        for angle in phi:
            distance = np.abs((angles - angle + 180.0) % 360.0 - 180.0)
            matches = np.flatnonzero(distance <= 1e-6)
            if matches.size != 1:
                raise ValueError(f"No unique saved computational plane matches {angle:g} degrees.")
            indices.append(int(matches[0]))
        indices = list(dict.fromkeys(indices))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    log = logging.getLogger("SOL")
    if direct:
        return direct_grid.plot(run_dir, params, log, range(len(angles)) if indices is None else indices,
                                **plot_options)
    trace_data = {
        "crossing_source": source,
        "plane_phi_deg": angles,
        "fieldline_connection_length": np.load(data_dir / "fieldline_connection_length_m.npy"),
    }
    magnetic = resolve_config(params["MAGNETIC_INPUT"], "magnetic")
    plot_dir = run_dir / "plots_replot"
    plot_dir.mkdir(exist_ok=True)
    tracer.plot_all_planes(
        magnetic.paths.data, params["LCFS_INDEX"], trace_data, plot_dir, log,
        params, plane_indices=indices,
    )
    log.info("SOL replots: %s", plot_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inputs", help="JSON settings for a new trace.")
    mode.add_argument("--replot", type=Path, help="Plot an existing SOL run directory.")
    parser.add_argument("--plot-max-samples", type=int, help="Override the saved plot sample limit.")
    parser.add_argument("--phi", type=float, nargs="+", help="Saved computational plane angles for replotting.")
    parser.add_argument("--metric", nargs="+", choices=["all", *direct_plots.LABELS],
                        help="Direct-grid metrics to plot (default: connection_length).")
    parser.add_argument("--scale", choices=["linear", "log"], help="Scale for lengths and distances.")
    parser.add_argument("--vmin", type=float, help="Lower color limit in metres.")
    parser.add_argument("--vmax", type=float, help="Upper color limit in metres.")
    args = parser.parse_args()
    options = {k: v for k, v in vars(args).items()
               if k in ("metric", "scale", "vmin", "vmax") and v is not None}
    if not np.isfinite([args.vmin or 0, args.vmax or 0]).all():
        parser.error("Color limits must be finite.")
    if args.vmin is not None and args.vmax is not None and args.vmin >= args.vmax:
        parser.error("--vmin must be less than --vmax")
    if args.replot is None:
        if args.plot_max_samples is not None or args.phi is not None:
            parser.error("--plot-max-samples and --phi require --replot")
        main(args.inputs, **options)
    else:
        if args.plot_max_samples is not None and args.plot_max_samples <= 0:
            parser.error("--plot-max-samples must be positive")
        replot(args.replot, args.plot_max_samples, args.phi, **options)
