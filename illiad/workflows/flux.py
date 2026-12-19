"""Reconstruct and publish a v2 flux profile under a completed magnetic stage."""

from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .._plot_style import save_figure
from ..config import ResolvedConfig, resolve_config
from ..flux import FluxCalculator, FluxGradientor, FluxInterpolator, shape_profile
from ..flux.interpolator import nearest_plane, source_plane_indices
from ..flux.straight_angle_output import StraightAngleOutput
from ..manifest import read_manifest, start_stage
from ..plotting import profile_field_figure
from ..poincare_solver import launch_seeds, omitted_seed_planes
from ..poincare_io import FORWARD_COUNTS_FILENAME, PHI_FILENAME, load_plane, load_plane_coordinates
from ..stages import StageType
from ._magnetic import load_field
from ._logging import stage_log, status as _status


@contextmanager
def _plane_progress(log, label, total):
    started = perf_counter()
    _status(log, f"{label} on {total} planes...")
    if sys.stdout.isatty() and sys.stderr.isatty():
        with tqdm(total=total, desc=label, unit="plane", mininterval=1.0,
                  miniters=1, dynamic_ncols=True, leave=True) as bar:
            yield bar.update
    else:
        completed = last_decile = 0

        def advance():
            nonlocal completed, last_decile
            completed += 1
            decile = completed * 10 // total
            if decile > last_decile:
                last_decile = decile
                print(f"{label}: {completed}/{total} planes ({completed / total:.0%}), "
                      f"elapsed {perf_counter() - started:.1f} s", flush=True)

        yield advance
    log.info("%s: completed %d planes in %.3f s", label, total, perf_counter() - started)


@contextmanager
def _timed_status(log, message):
    print(f"{message}...", flush=True)
    started = perf_counter()
    yield
    _status(log, f"{message}... done ({perf_counter() - started:.1f} s)")


def _lcfs_plane_index(source, phi, field_periods):
    """Match the target itself first, then exact magnetic-period images."""
    for image in range(field_periods):
        angle = phi + image * 360.0 / field_periods
        delta = (source - angle + 180.0) % 360.0 - 180.0
        matches = np.flatnonzero(np.abs(delta) <= 1e-10)
        if matches.size:
            return int(matches[0])
    raise ValueError(f"LCFS exterior filtering requires a corresponding Poincaré plane "
                     f"for target {phi:g} deg")


def _physical_field_periods(config):
    bx, by, _ = config["MAGNETIC"]["ERROR_FIELD_XYZ_T"]
    return 1 if bx or by else config["GEOMETRY"]["MAGNETIC_PERIODICITY"][2]


def _crossing_info(parent, magnetic, result, source):
    """Look up the forward count and any excluded launch point on a source plane."""
    if not magnetic["INTEGRATION"]["DOUBLE_LINE"]:
        return None
    if result["FORWARD_COUNTS_FILE"] != FORWARD_COUNTS_FILENAME:
        raise ValueError(f"Forward crossing count filename disagrees with {parent.manifest}")
    counts = np.load(parent.data / FORWARD_COUNTS_FILENAME, mmap_mode="r", allow_pickle=False)
    seeds = launch_seeds(magnetic["SAMPLING"])
    if counts.shape != (len(seeds), len(source)) or counts.dtype.kind not in "iu":
        raise ValueError("Forward crossing counts must be an integer (launch surface, plane) array")
    seed_planes = omitted_seed_planes(seeds, magnetic["GEOMETRY"]["RMAJOR_M"], len(source))
    indices = {phi: i for i, phi in enumerate(source)}

    def lookup(surface, phi):
        i = indices[phi]
        radius, theta, _ = seeds[surface]
        seed = (theta, radius) if seed_planes[surface] == i else None
        return int(counts[surface, i]), seed

    return lookup


def _plane_inputs(config, parent):
    document = read_manifest(parent)
    magnetic = document["configuration"]
    result = document["results"]
    if (config["MAGNETIC"] != magnetic["MAGNETIC"] or config["GEOMETRY"] != magnetic["GEOMETRY"]
            or config["FLUX"]["LCFS_INDEX"] not in result["AVAILABLE_SURFACE_INDICES"]):
        raise ValueError(f"Profile configuration conflicts with parent {parent.manifest}")
    sampling = magnetic["SAMPLING"]
    source = load_plane_coordinates(parent.data)
    if (result.get("PHI_DEG_FILE") != PHI_FILENAME or result.get("NPLANES") != sampling["NPLANES"]
            or not np.array_equal(source, sampling["PHI_DEG"])):
        raise ValueError(f"Indexed Poincaré coordinates disagree with {parent.manifest}")
    count = config["FLUX"]["NPHI"]
    if len(source) % count:
        raise ValueError("FLUX.NPHI must divide the magnetic plane count")
    stride = len(source) // count
    indices = np.arange(stride - 1, len(source), stride)
    needed = set(indices)
    lcfs_indices = []
    if config["FLUX"]["PRODUCT"] == "fields":
        gradient = config["GRADIENT"]
        target = config["INTERPOLATION"]["PHI_DEG"]
        if "INPUT_FIELD_FILE" not in gradient:
            periods = _physical_field_periods(magnetic)
            lcfs_indices = [_lcfs_plane_index(source, phi, periods) for phi in target]
            needed.update(lcfs_indices)
            # RBF windows and bracketing 2-D fits use magnetic crossing planes.
            fit = config["INTERPOLATION"]
            for phi in target:
                needed.update(source_plane_indices(source, phi, fit["MODE"], fit.get("RBF_PHI_HALF_WINDOW", 0)))
        if gradient["FILTER_OUTSIDE_LCFS"]:
            needed.update(nearest_plane(source, phi) for phi in target)

    # Read only headers at preflight. Keep file descriptors bounded even for a
    # fine magnetic grid; the interpolator caches the labeled samples it uses.
    reader = partial(load_plane, parent.data, mmap_mode="r")
    for index in sorted(needed):
        plane = reader(index)
        if not isinstance(plane, np.ndarray):
            plane.close()
            raise ValueError(f"Magnetic plane {index} requires a single NPY array")
        if plane.ndim != 3 or plane.shape[:2] != (sampling["NLINES"], 2) or plane.dtype.kind != "f":
            raise ValueError(f"Magnetic plane {index} must contain (launch surface, theta/r, hit)")
    return source, indices, reader, lcfs_indices, _crossing_info(parent, magnetic, result, source)


def _external_scalar(gradient, paths, shape):
    if "INPUT_FIELD_FILE" not in gradient:
        return None
    path = Path(gradient["INPUT_FIELD_FILE"])
    if path.is_relative_to(paths.directory):
        raise ValueError(f"GRADIENT.INPUT_FIELD_FILE must survive profile replacement: {path}")
    scalar = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(scalar, np.ndarray):
        scalar.close()
        raise ValueError(f"GRADIENT.INPUT_FIELD_FILE requires a single NPY array: {path}")
    if scalar.shape != shape or scalar.dtype.kind not in "fiu":
        raise ValueError(f"GRADIENT.INPUT_FIELD_FILE requires a real (phi, theta, radius) array of shape {shape}")
    if not np.isfinite(scalar).all():
        raise ValueError(f"Nonfinite potential in GRADIENT.INPUT_FIELD_FILE: {path}")
    return np.asarray(scalar, dtype=np.float64)


def _reconstruct(paths, settings, field, source, indices, read_plane, log, crossing_info, *, sampling=None):
    phi = source[indices]
    params = {**settings, "PHI_DEG": phi}
    calc = FluxCalculator(field, params, logger=log, crossing_info=crossing_info)
    angle_output = (StraightAngleOutput(paths, calc, settings, sampling, len(source))
                    if settings.get("STRAIGHT_ANGLE") or settings.get("PLOT_STRAIGHT_ANGLE") else None)
    with _plane_progress(log, "Reconstructing flux", len(indices)) as advance:
        calc.process_all_phi_angles((read_plane(i) for i in indices),
                                    plot_dir=paths.plots / "reconstruction", on_plane=advance,
                                    on_reconstruction=angle_output)
    with _timed_status(log, "Calculating normalized flux"):
        calc.normalize_fluxes()
    with _timed_status(log, "Saving reconstructed flux and surface geometry"):
        np.save(paths.data / "toroidal_flux.npy", calc.tot_flux_array)
        np.save(paths.data / "psi_norm.npy", calc.psi_norm)
        np.save(paths.data / "valid_surfaces.npy", calc.valid_surfs)
        np.save(paths.data / "centers.npy", calc.centers_array)
        np.save(paths.data / "smallest_island_index.npy", calc.island_indices)
        np.save(paths.data / "reconstruction_phi_deg.npy", phi)
        mesh_file = "surface_points.npy" if calc.big_mesh else "lcfs_points.npy"
        np.save(paths.data / mesh_file, calc.flat_point_meshes if calc.big_mesh else calc.lcfs_flat_point)
        save_figure(calc.flux_figure(outward=True), paths.plots / "flux_by_surface.png")
    return calc, {
        "SELECTED_LCFS_INDEX": calc.lcfs_index, "PRODUCT": settings["PRODUCT"], "ALPHA": None,
        "TOROIDAL_FLUX_FILE": "toroidal_flux.npy", "NORMALIZED_FLUX_FILE": "psi_norm.npy",
        "VALID_SURFACES_FILE": "valid_surfaces.npy", "CENTERS_FILE": "centers.npy",
        "ISLAND_INDEX_FILE": "smallest_island_index.npy", "POINT_MESH_FILE": mesh_file,
        "RECONSTRUCTION_PHI_FILE": "reconstruction_phi_deg.npy",
        **(angle_output.finish() if angle_output is not None else {}),
    }


def _fields(paths, config, field, source, read_plane, lcfs_indices, calc, scalar, results, log):
    settings = config["INTERPOLATION"]
    gradient = config["GRADIENT"]
    target = settings["PHI_DEG"]
    if scalar is None:
        with _plane_progress(log, "Interpolating normalized flux", len(target)) as advance:
            fit = FluxInterpolator(field, {**settings, "LCFS_INDEX": calc.lcfs_index},
                                   plane_reader=read_plane, source_phi=source, logger=log)
            raw = fit.interpolate_normalized(calc.psi_norm, calc.valid_surfs, calc.centers_array,
                                             calc.phi_gens, on_plane=advance)
        with _timed_status(log, "Preparing scalar profile"):
            for grid, index in zip(raw, lcfs_indices, strict=True):
                calc.filter_profile_exterior(grid, fit.grid_theta[1:], fit.grid_rad[1:], read_plane(index), source[index])
            np.save(paths.data / "psi_norm_grid.npy", raw)
            fig = fit.selected_profile_figure()
            diagnostic = paths.plots / "selected_flux_profile.png"
            save_figure(fig, diagnostic)
            if fit.debug:
                log.info("Interpolation DEBUG: selected source profile diagnostic saved to %s", diagnostic)
            scalar = shape_profile(raw, settings["ALPHA"])
        results.update(ALPHA=settings["ALPHA"], NORMALIZED_GRID_FILE="psi_norm_grid.npy",
                       PROFILE_PLANE_INDEX=int(fit.best_phi_index), FIELD_FILE_DENSITY="profile.npy")
        scalar_file = "profile.npy"
        del fit, raw  # Release cached source samples before differentiation.
    else:
        scalar_file = "supplied_potential.npy"
    units = gradient.get("INPUT_FIELD_UNITS", "normalized")
    grad = FluxGradientor(field, {**gradient, "PHI_DEG": target}, logger=log)

    def lcfs_points(phi):
        return read_plane(nearest_plane(source, phi))[calc.lcfs_index]

    with _timed_status(log, f"Computing electric field from the {units} potential"), \
            np.errstate(over="raise", invalid="raise", divide="raise"):
        electric = grad.electric_field(scalar, lcfs_reader=lcfs_points)
    with _timed_status(log, "Saving scalar and Cartesian electric field"):
        np.save(paths.data / scalar_file, scalar)
        np.save(paths.data / "electric_xyz.npy", electric)
    if calc.plot_all:
        with _timed_status(log, f"Generating {len(target)} electric field figures"):
            grad.calculate_gradient_magnitude()
            plot_dir = paths.plots / "fields"
            plot_dir.mkdir()
            for i, phi in enumerate(target):
                fig = profile_field_figure(grad, scalar[i], i, phi, units)
                save_figure(fig, plot_dir / f"fields_{i:04d}.png")
    results.update(POTENTIAL_FILE=scalar_file, POTENTIAL_UNITS=units,
                   FIELD_FILE_ELECTRIC="electric_xyz.npy",
                   ELECTRIC_FIELD_UNITS="V/m" if units == "volts" else "1/m")


def run_flux_profile(resolved: str | Path | ResolvedConfig, *, rerun: bool = False) -> dict:
    """Reconstruct a flux profile from JSON or a resolved configuration and return the published results."""
    if not isinstance(resolved, ResolvedConfig):
        resolved = resolve_config(resolved, StageType.FLUX_PROFILE)
    paths = resolved.paths
    if paths.stage != StageType.FLUX_PROFILE:
        raise ValueError("run_flux_profile requires a flux-profile configuration")
    started = perf_counter()
    config = resolved.configuration
    parent, = paths.ancestors
    print(f"Loading Poincaré planes from {parent.data}", flush=True)
    parent_manifest = parent.manifest.stat()
    source, indices, read_plane, lcfs_indices, crossing_info = _plane_inputs(config, parent)
    field = load_field(config, paths.directory)
    fields = config["FLUX"]["PRODUCT"] == "fields"
    scalar = None
    if fields:
        if min(field.nr, field.ntheta) < 3:
            raise ValueError("Gradient differences require at least three radial and poloidal grid points")
        scalar = _external_scalar(config["GRADIENT"], paths,
                                  (config["INTERPOLATION"]["NPHI"], field.ntheta, field.nr))
    with ExitStack() as logs, start_stage(paths, config, rerun=rerun) as attempt:
        log = logs.enter_context(stage_log(resolved, "flux_profile"))
        # A parent rerun could have completed during preflight. Once the new
        # child exists, the stage lifecycle prevents replacement of its parent.
        if parent.manifest.stat().st_ino != parent_manifest.st_ino:
            raise ValueError(f"Magnetic parent changed during profile preflight: {parent.manifest}")
        log.info("Parent %s (%d magnetic planes)", parent.directory, len(source))
        for section in ("FLUX", "INTERPOLATION", "GRADIENT"):
            if section in config:
                log.info("%s %s", section, {k: v for k, v in config[section].items() if k != "PHI_DEG"})
        log.info("Mesh: %d radial and %d poloidal nodes", field.nr, field.ntheta)
        settings = config["FLUX"]
        sampling = (read_manifest(parent)["configuration"]["SAMPLING"]
                    if settings["STRAIGHT_ANGLE"] else None)
        calc, results = _reconstruct(paths, settings, field, source, indices, read_plane, log, crossing_info,
                                     sampling=sampling)
        if fields:
            _fields(paths, config, field, source, read_plane, lcfs_indices, calc, scalar, results, log)
        log.info("Products in %s: %s\nFigures in %s", paths.data, results, paths.plots)
        attempt.mark_complete(results)
    print(f"Completed {paths.directory} ({results['PRODUCT']}, LCFS {results['SELECTED_LCFS_INDEX']}) "
          f"in {perf_counter() - started:.1f} s.", flush=True)
    return results
