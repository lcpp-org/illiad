"""Launch ions on a selected magnetic surface and publish a v2 transport run."""

from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch

from .. import plotting
from .._plot_style import save_figure
from .._wall_display import scatter_wall_angles_deg
from ..boris import Boris
from ..boris_diagnostics import deposition_histogram, impact_diagnostics, residence_time
from ..config import ResolvedConfig
from ..manifest import read_manifest, start_stage
from ..mesh import TorchMesh
from ..poincare_io import PHI_FILENAME, load_plane, load_plane_coordinates
from ..stages import StageType, _check_stage_directory
from ..utilities.point_generators import ionInitializer
from ._logging import stage_log, status
from ._magnetic import load_field


def _launch_surfaces(parent, angles, launch_index):
    document = read_manifest(parent)
    sampling = document["configuration"]["SAMPLING"]
    result = document["results"]
    source = load_plane_coordinates(parent.data)
    if (result.get("PHI_DEG_FILE") != PHI_FILENAME or result.get("NPLANES") != len(source)
            or not np.array_equal(source, sampling["PHI_DEG"])):
        raise ValueError(f"Indexed Poincaré coordinates disagree with {parent.manifest}")
    stride = len(source) // len(angles)
    indices = np.arange(stride - 1, len(source), stride)
    if not np.allclose(source[indices], angles, rtol=0, atol=1e-12):
        raise ValueError("Emitter angles disagree with the magnetic plane grid")
    surfaces = []
    for index in indices:
        plane = load_plane(parent.data, index, mmap_mode="r")
        if (not isinstance(plane, np.ndarray) or plane.ndim != 3
                or plane.shape[:2] != (sampling["NLINES"], 2) or plane.dtype.kind != "f"):
            raise ValueError(f"Invalid (surface, theta/radius, hit) array on magnetic plane {index}")
        # Retain only the selected crossings and release each plane's memory map.
        surfaces.append(plane[launch_index].copy())
    return surfaces


def _plasma_fields(paths, config, magnetic):
    plasma = config["PLASMA"]
    profile = paths.ancestors[1]
    parent = read_manifest(profile)
    results = parent["results"]
    count = magnetic.nphi * magnetic.periodicity[2]
    # The profile producer takes r and theta directly from the magnetic mesh.
    # A bare external NPY declares the same node locations by convention.
    def load(key, expected_shape):
        path = (profile.data / plasma[key]).resolve()
        if path.is_relative_to(paths.directory):
            raise ValueError(f"PLASMA.{key} must survive stage replacement: {path}")
        published = profile.data / results[key] if key in results else None
        if published is not None and published.is_file() and path.samefile(published):
            if key == "FIELD_FILE_ELECTRIC":
                units = results.get("ELECTRIC_FIELD_UNITS")
                if (units != "1/m" or results.get("POTENTIAL_UNITS") == "volts"
                        or parent["configuration"].get("GRADIENT", {}).get("INPUT_FIELD_UNITS") == "volts"):
                    raise ValueError(f"Profile electric field requires normalized 1/m units, found {units!r}")
            if config["INTERPOLATION"]["NPHI"] != count:
                raise ValueError(f"Profile INTERPOLATION.NPHI must match the full magnetic grid ({count})")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError(f"PLASMA.{key} requires a single NPY array")
        if array.shape != expected_shape or array.dtype.kind not in "fiu":
            raise ValueError(f"PLASMA.{key} requires a real array of shape {expected_shape}, got {array.shape}")
        if not all(np.isfinite(slab).all() for slab in array):
            raise ValueError(f"Nonfinite values in PLASMA.{key}: {path}")
        return array

    full_period = [0, 1, 1]
    electric = TorchMesh(magnetic.R0, magnetic.a)
    density = None
    with np.errstate(over="raise", invalid="raise"):
        vector = load("FIELD_FILE_ELECTRIC", (3, magnetic.nr, magnetic.ntheta, count))
        electric.loadCartesianField(vector, period_=full_period, att_mult=plasma["PLASMA_POTENTIAL"])
        if config["COLLISIONS"]["ION_ION"] is not None:
            scalar = load("FIELD_FILE_DENSITY", (count, magnetic.ntheta, magnetic.nr))
            density = TorchMesh(magnetic.R0, magnetic.a)
            ion_density_scale = plasma["ELECTRON_DENSITY"] / plasma["BACKGROUND_ION_CHARGE_NUM"]
            density.loadScalarField(scalar, period_=full_period, att_mult=ion_density_scale)
    return electric, density


def tracked_indices(sampling, tracking):
    """Evenly sample phi, theta and particle copies on the first launch shell."""
    def indices(key):
        return np.rint(np.linspace(0, sampling[key] - 1, tracking[key])).astype(int)

    phi, theta, copies = (indices(key) for key in ("NPHI", "NTHETA", "NPARTICLES_PER_EMITTER"))
    emitters = phi[:, None] * len(sampling["DELTRS"]) * sampling["NTHETA"] + theta
    return (emitters[:, :, None] * sampling["NPARTICLES_PER_EMITTER"] + copies).ravel()


def _write_products(paths, history, ids, dt, mass, field, log, launch_temperature):
    hit_ids = history.impact_ids.cpu().numpy()
    last_inside = history.last_inside_step.cpu().numpy()
    wall, energy, angles, toroidal = impact_diagnostics(
        history.wall_xyz.cpu().numpy(), history.wall_velocity.cpu().numpy(),
        last_inside[hit_ids], mass, field.R0)
    # The original wall table records the last inside step. Residence ends
    # at the first outside update. Survivors are censored at the final update.
    end_steps = last_inside.copy()
    end_steps[hit_ids] = np.minimum(last_inside[hit_ids] + 1, history.updates)
    impact_steps = end_steps[hit_ids]
    time = np.arange(history.updates + 1) * dt
    active = len(last_inside) - np.cumsum(np.bincount(impact_steps, minlength=len(time)))
    survival = active / len(last_inside)
    residence, tail, slope = residence_time(survival, dt)
    histogram = deposition_histogram(wall[:3])
    positions = history.positions.cpu().numpy()
    steps = np.asarray(history.saved_steps)
    status(log, "Saving transport arrays and figures")
    np.save(paths.data / "Ion_traces.npy", positions)
    np.save(paths.data / "Ion_velocities.npy", history.velocities.cpu().numpy())
    np.savez(paths.data / "trace_sampling.npz", particle_ids=ids, steps=steps, time_s=steps*dt,
             velocity_time_s=np.maximum(steps - 0.5, 0)*dt)
    np.save(paths.data / "Wallpt_OUTPUT.npy", wall)
    np.savez(paths.data / "impacts.npz", particle_ids=hit_ids, energy_eV=energy, normal_angle_deg=angles,
             toroidal_angle_deg=toroidal, impact_step=impact_steps)
    counts, phi_edges, theta_edges = histogram
    np.savez(paths.data / "deposition.npz", counts=counts, phi_edges_deg=phi_edges, theta_edges_deg=theta_edges)
    np.savez(paths.data / "residence.npz", end_time_s=end_steps*dt, time_s=time, active_count=active)
    figure = plotting.boris_plotParticlesOverTime(
        dt=dt, survival_data=(time, survival, residence, tail, slope), logger=log)
    save_figure(figure, paths.plots / "IonsVtime.png", logger=log)
    deposition_plots = paths.plots / "deposition"
    deposition_plots.mkdir()
    figure = plotting.boris_plotWallHist(histogram=histogram, logger=log, launch_temp_eV=launch_temperature)
    save_figure(figure, deposition_plots / "Wall_Histogram.png", logger=log)
    if len(energy):
        phi, theta = scatter_wall_angles_deg(wall[2], wall[1])
        for data, name, label, cmap, limits, center in (
            (angles, "AngleCombined", "Angle from wall normal [deg]", "viridis", (0, 90), None),
            (energy, "EnergyCombined", "Impact kinetic energy [eV]", "magma", None, None),
            (toroidal, "PHIAngleCombined", "Angle to positive toroidal direction [deg]", "coolwarm", (0, 180), 90),
        ):
            figure = plotting.boris_plotCombined(
                phi, theta, data, limits, label, cmap, logger=log,
                launch_temp_eV=launch_temperature, midpoint=center)
            save_figure(figure, deposition_plots / f"WallPts_{name}.png", logger=log)
    if len(ids) and len(steps):
        figure = plotting.boris_plotTraces(positions, field, saved_steps=steps, particle_ids=ids,
                                          impact_ids=hit_ids, impact_steps=impact_steps)
        save_figure(figure, paths.plots / "IonTraces.png", logger=log)
    return {"N_WALL_IMPACTS": len(hit_ids), "N_SURVIVORS": len(last_inside) - len(hit_ids),
            "N_SAVED_LEVELS": len(steps), "INTEGRATION_UPDATES": history.updates,
            "INTEGRATED_TIME_S": history.updates * dt,
            "RESTRICTED_RESIDENCE_S": residence, "RESIDENCE_TAIL_CORRECTION_S": tail,
            "INITIAL_CONDITIONS_FILE": "initVelPos.npy", "WALL_FILE": "Wallpt_OUTPUT.npy",
            "IMPACTS_FILE": "impacts.npz", "DEPOSITION_FILE": "deposition.npz", "RESIDENCE_FILE": "residence.npz",
            "TRACE_POSITION_FILE": "Ion_traces.npy", "TRACE_VELOCITY_FILE": "Ion_velocities.npy",
            "TRACE_SAMPLING_FILE": "trace_sampling.npz"}


def run_ion_transport(resolved: ResolvedConfig, *, rerun=False, method="torch"):
    """Run a resolved ion transport configuration and return its published results."""
    paths = resolved.paths
    if paths.stage != StageType.ION_TRANSPORT:
        raise ValueError("run_ion_transport requires an ion-transport configuration")
    _check_stage_directory(paths, rerun)
    config = resolved.configuration
    collisions = config["COLLISIONS"]
    collision_options = dict(ion_neutral_collisions=collisions["ION_NEUTRAL"],
                             ion_ion_collisions=collisions["ION_ION"])
    if method not in ("torch", "warp"):
        raise ValueError("ILLIAD_BORIS_METHOD must be 'torch' or 'warp'")
    if method == "warp":
        try:
            from .. import boris_warp
        except ModuleNotFoundError as exc:
            if exc.name != "warp":
                raise
            raise RuntimeError("Warp Boris requires the optional warp-lang package") from exc
        boris_warp.require_collisionless(**collision_options)

    magnetic, profile = paths.ancestors
    started = perf_counter()
    print(f"Loading magnetic and plasma fields for {paths.directory}", flush=True)
    field = load_field(config, paths.directory, mesh_type=TorchMesh)
    electric, density = _plasma_fields(paths, config, field)
    if method == "warp":
        warp_fields = boris_warp.prepare_grids(field, electric)
    sampling, tracking = config["SAMPLING"], config["TRACKING"]
    launch_index = sampling["LAUNCH_SURFACE_INDEX"]
    surfaces = _launch_surfaces(magnetic, sampling["PHI_DEG"], launch_index)
    ion, plasma = config["ION"], config["PLASMA"]
    integration = config["INTEGRATION"]
    lcfs = config["FLUX"]["LCFS_INDEX"]
    ids = tracked_indices(sampling, tracking)

    with ExitStack() as logs, start_stage(paths, config, rerun=rerun,
                                          ancestor_revisions=resolved.ancestor_revisions) as attempt:
        log = logs.enter_context(stage_log(resolved, "boris"))
        log.info("Magnetic parent %s\nProfile parent %s\nProfile LCFS index: %d\nIon launch surface index: %d",
                 magnetic.directory, profile.directory, lcfs, launch_index)
        for name in ("MAGNETIC", "GEOMETRY", "ION", "PLASMA", "COLLISIONS", "INTEGRATION"):
            log.info("%s %s", name, config[name])
        log.info("Scaling normalized E = -grad(psi) [1/m] by %g V (%s)",
                 plasma["PLASMA_POTENTIAL"], plasma["POTENTIAL_SOURCE"])
        device = field.B.device
        log.info("Boris method %s, Torch %s on %s; preflight %.3f s", method, torch.__version__,
                 torch.cuda.get_device_name(device) if device.type == "cuda" else device, perf_counter()-started)
        status(log, f"Generating {sampling['N_PARTICLES']} ions on {sampling['N_EMITTERS']} emitters at surface {launch_index}")
        launch_plots = paths.plots / "launch"
        ions, initial, normals = ionInitializer(
            [launch_index, sampling["NPHI"], sampling["NTHETA"], sampling["DELTRS"], sampling["NPARTICLES_PER_EMITTER"]],
            [ion["MASS_AMU"], ion["CHARGE_NUM"], ion["INITIAL_TEMP_EV"]], field, electric, plot_dir=launch_plots, logger=log,
            phi_deg=sampling["PHI_DEG"], surfaces=surfaces,
            fourier_settings=dict(modes=config["FLUX"]["FOURIER_MODES"],
                                  regularization=config["FLUX"]["FOURIER_REGULARIZATION"],
                                  max_gap=np.deg2rad(config["FLUX"]["FOURIER_MAX_GAP_DEG"])))
        np.save(paths.data / "initVelPos.npy", initial)
        figure = plotting.boris_plotInitEnergies(initial, ion["MASS_AMU"], launch_temp_eV=ion["INITIAL_TEMP_EV"])
        save_figure(figure, launch_plots / "E0_Dist.png", logger=log)
        figure = plotting.boris_plotInitVelocities(initial, normals, field.R0)
        save_figure(figure, launch_plots / "V0_Dist.png", logger=log)
        del initial, normals, surfaces
        solver = Boris(logger=log)
        solver.setConditions(ions, dt=integration["DT"], tmax=integration["TMAX"],
                             T_gas_eV=plasma.get("NEUTRAL_GAS_TEMP_EV"), T_b_eV=plasma.get("BACKGROUND_ION_TEMP_EV"),
                             n_gas=plasma.get("NEUTRAL_GAS_DENSITY"),
                             m_gas_amu=plasma["BACKGROUND_MASS_AMU"],
                             Z_b=plasma["BACKGROUND_ION_CHARGE_NUM"], max_time_levels=integration["MAX_TIME_LEVELS"])
        status(log, f"Running Boris on {device}, tracking {len(ids)} ions")
        history_options = dict(trace_IDs=ids, trace_stride=tracking["STRIDE"],
                               max_saved_levels=tracking["MAX_SAVED_LEVELS"], **collision_options)
        if method == "warp":
            history = boris_warp.integrate_warp(solver, ions, *warp_fields, **history_options)
        else:
            history = solver.integrate(ions, field, electric, density, **history_options)
        status(log, "Processing wall impacts and trajectories")
        results = _write_products(paths, history, ids, integration["DT"], ions[0].mass, field, log, ion["INITIAL_TEMP_EV"])
        results.update(SELECTED_LCFS_INDEX=lcfs, LAUNCH_SURFACE_INDEX=launch_index,
                       N_EMITTERS=sampling["N_EMITTERS"], N_PARTICLES=len(ions),
                       N_TRACKED=len(ids), COLLISIONS=collisions, PLASMA_POTENTIAL=plasma["PLASMA_POTENTIAL"],
                       POTENTIAL_SOURCE=plasma["POTENTIAL_SOURCE"], ELECTRIC_FIELD_UNITS="1/m",
                       ELECTRIC_FIELD_CONVENTION="-grad(psi)",
                       ELECTRIC_FIELD_MULTIPLIER_V=plasma["PLASMA_POTENTIAL"], DEVICE=str(device), BORIS_METHOD=method)
        log.info("Results %s\nData %s\nPlots %s", results, paths.data, paths.plots)
        attempt.mark_complete(results)
    print(f"Completed {paths.directory} ({results['N_WALL_IMPACTS']} wall impacts, "
          f"{results['N_SURVIVORS']} survivors).", flush=True)
    return results
