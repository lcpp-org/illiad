"""Build the piecewise LCFS / connection-length electrostatic potential.

This post-processing script implements
``input_files/piecewise_electrostatic_potential_model.pdf``.  It consumes an
existing interior nField, an existing regular SOL connection-length field,
and saved Poincare surfaces; it performs no field-line tracing.

The input nField is the linear interior profile

    q = 1 - Psi_tor.

The selected profile exponent is applied here using the same transformation
as ``FluxInterpolator``:

    psi_in = 1 - (1 - q)**alpha = 1 - Psi_tor**alpha.

At every toroidal plane the script derives the local LCFS potential scale
length from the transformed profile's inward slope, traces outward-normal
mapping paths from the LCFS to the wall, bridges any unsampled gap between
the LCFS and the first valid SOL sample, and integrates
``chi = integral(ds / lambda_phi)`` along those paths.

The saved scalar field retains the original stitcher's gradientor-compatible
``(phi, theta, rho)`` float64 layout and filename.  With the default potential
settings it is normalized to one at the magnetic axis and zero at the wall;
the Boris workflow may therefore continue to apply ``PLASMA_POTENTIAL`` when
loading the resulting electric field.
"""

from contextlib import nullcontext
import gc
import os
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.path import Path as MplPath
import numpy as np

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .tracer import load_lcfs_boundary
from . import stitching as common


# Surface mapping and numerical differentiation.  The nField is sampled one
# and two steps inward from the LCFS for a second-order one-sided derivative.
BOUNDARY_RESAMPLE_POINTS = 720
PATH_SAMPLES = 256
NORMAL_DERIVATIVE_STEP_M = 0.002
SURFACE_SLOPE_SMOOTHING_SIGMA = 2.0
TREE_WORKERS = -1

# Optional bounds from the model PDF.  None leaves that side unbounded.
LAMBDA_PHI_MIN_M = None
LAMBDA_PHI_MAX_M = None

# Output and plot settings
FIGSIZE = (7, 6)
DPI = 250
COLORMAP = "afmhot"
N_LEVELS = 12
CONTOUR_EXTEND = "neither"
PHYSICAL_PHI_OFFSET_DEG = 198.0
MIDPLANE_TRACE_PHI_DEG = (324.0, 360.0)
MIDPLANE_TRACE_FIGSIZE = (8, 5)

# Output file names
OUTPUT_PLOT_FILENAME = "stitched_potential_{phi_deg:03.0f}.png"
MIDPLANE_TRACE_FILENAME = "midplane_potential_trace.png"

def validate_settings(phi_wall, delta_phi_0w, delta_phi_sol, alpha, sol_beta):
    if not np.isfinite(phi_wall):
        raise ValueError("PHI_WALL must be finite.")
    if not 0.0 < delta_phi_sol < delta_phi_0w:
        raise ValueError("Require 0 < DELTA_PHI_SOL < DELTA_PHI_0W.")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("ALPHA must be positive and finite.")
    if not 0.0 < sol_beta <= 1.0:
        raise ValueError("SOL_BETA must lie in (0, 1].")
    if BOUNDARY_RESAMPLE_POINTS < 32:
        raise ValueError("BOUNDARY_RESAMPLE_POINTS must be at least 32.")
    if PATH_SAMPLES < 3:
        raise ValueError("PATH_SAMPLES must be at least 3.")
    if NORMAL_DERIVATIVE_STEP_M <= 0.0:
        raise ValueError("NORMAL_DERIVATIVE_STEP_M must be positive.")
    if SURFACE_SLOPE_SMOOTHING_SIGMA < 0.0:
        raise ValueError("SURFACE_SLOPE_SMOOTHING_SIGMA cannot be negative.")
    if LAMBDA_PHI_MIN_M is not None and LAMBDA_PHI_MIN_M <= 0.0:
        raise ValueError("LAMBDA_PHI_MIN_M must be positive or None.")
    if LAMBDA_PHI_MAX_M is not None and LAMBDA_PHI_MAX_M <= 0.0:
        raise ValueError("LAMBDA_PHI_MAX_M must be positive or None.")
    if (LAMBDA_PHI_MIN_M is not None and LAMBDA_PHI_MAX_M is not None and LAMBDA_PHI_MIN_M > LAMBDA_PHI_MAX_M):
        raise ValueError("LAMBDA_PHI_MIN_M cannot exceed LAMBDA_PHI_MAX_M.")
    if CONTOUR_EXTEND not in {"neither", "both", "min", "max"}:
        raise ValueError("Invalid CONTOUR_EXTEND setting.")

def construct_plane(sol_plane, core_plane,
                    theta, rho, grid_points, lcfs_points,
                    vessel_radius, l_parallel_0,
                    phi_wall,
                    delta_phi_0w, delta_phi_sol,
                    alpha, sol_beta):

    boundary = common.resample_closed_curve(lcfs_points, BOUNDARY_RESAMPLE_POINTS)
    normals = common.outward_normals(boundary)

    closed = np.vstack((boundary, boundary[0]))
    shape = (theta.size, rho.size)
    inside = MplPath(closed).contains_points(grid_points).reshape(shape)
    if not np.any(inside) or not np.any(~inside):
        raise ValueError("LCFS mask does not divide the computational mesh.")


    delta_phi_core = delta_phi_0w - delta_phi_sol
    output = np.empty((theta.size, rho.size), dtype=np.float64)

    linear_profile = np.clip(np.asarray(core_plane, dtype=np.float64), 0.0, 1.0)
    interior_plane_data = 1.0 - (1.0 - linear_profile) ** alpha

    output[inside] = (phi_wall + delta_phi_sol + delta_phi_core * interior_plane_data[inside])

    chi, diagnostics = common.construct_path_attenuation( sol_plane, interior_plane_data,
                                                         theta, rho, boundary, normals,
                                                         vessel_radius, l_parallel_0, delta_phi_core, delta_phi_sol, sol_beta,
                                                         path_samples=PATH_SAMPLES, derivative_step=NORMAL_DERIVATIVE_STEP_M,
                                                         smoothing_sigma=SURFACE_SLOPE_SMOOTHING_SIGMA,
                                                         lambda_min=LAMBDA_PHI_MIN_M, lambda_max=LAMBDA_PHI_MAX_M)

    output[~inside] = common.evaluate_exterior_profile(grid_points[~inside.ravel()], boundary, normals, chi,
                                                       vessel_radius, phi_wall, delta_phi_sol, tree_workers=TREE_WORKERS)
    if not np.all(np.isfinite(output)):
        raise ValueError("Constructed potential contains non-finite values.")

    diagnostics["boundary"] = boundary
    diagnostics["normal"] = normals
    diagnostics["inside_cells"] = int(np.count_nonzero(inside))
    diagnostics["outside_cells"] = int(np.count_nonzero(~inside))
    diagnostics["potential_min"] = float(np.min(output))
    diagnostics["potential_max"] = float(np.max(output))
    return output, diagnostics

def build_piecewise_field(analysis_dir, sol_data, core_data,
                          rho, theta, phi_deg, lcfs_index,
                          vessel_radius, l_parallel_0,
                          phi_wall,
                          delta_phi_0w, delta_phi_sol,
                          alpha, sol_beta,
                          output_path, sim_io, show_progress):

    diagnostic_shape = (phi_deg.size, BOUNDARY_RESAMPLE_POINTS)
    boundary_all = np.empty(diagnostic_shape + (2,), dtype=np.float64)
    normal_all = np.empty_like(boundary_all)
    lambda_phi_0_all = np.empty(diagnostic_shape, dtype=np.float64)
    lambda_phi_min_all = np.empty(diagnostic_shape, dtype=np.float64)
    lambda_phi_max_all = np.empty(diagnostic_shape, dtype=np.float64)
    slope_all = np.empty(diagnostic_shape, dtype=np.float64)
    wall_distance_all = np.empty(diagnostic_shape, dtype=np.float64)
    bridge_width_all = np.empty(diagnostic_shape, dtype=np.float64)
    chi_wall_all = np.empty(diagnostic_shape, dtype=np.float64)


    temporary_path = output_path.with_name(f".{output_path.stem}.building.npy")
    output = np.lib.format.open_memmap(temporary_path, mode="w+", dtype=np.float64, shape=sol_data.shape)

    _, _, _, grid_points = common.make_grid(rho, theta)

    ## SET UP PHI LOOP
    start_time = perf_counter()
    progress = tqdm( range(phi_deg.size), desc="Constructing piecewise potential", unit="plane", dynamic_ncols=True, disable=not show_progress)
    log_context = (logging_redirect_tqdm(loggers=[sim_io.log]) if show_progress else nullcontext())
    try:
        with log_context:
            for phi_index in progress:

                lcfs_points, _ = load_lcfs_boundary(analysis_dir, float(phi_deg[phi_index]), lcfs_index, spline_smoothing=1e-5, boundary_points=1000)
                plane, diagnostics = construct_plane(sol_data[phi_index], core_data[phi_index], theta, rho,
                                                     grid_points, lcfs_points, vessel_radius, l_parallel_0,
                                                     phi_wall,
                                                     delta_phi_0w, delta_phi_sol, alpha, sol_beta)
                output[phi_index] = plane
                boundary_all[phi_index] = diagnostics["boundary"]
                normal_all[phi_index] = diagnostics["normal"]
                lambda_phi_0_all[phi_index] = diagnostics["lambda_0"]
                lambda_phi_min_all[phi_index] = diagnostics["lambda_min"]
                lambda_phi_max_all[phi_index] = diagnostics["lambda_max"]
                slope_all[phi_index] = diagnostics["slope"]
                wall_distance_all[phi_index] = diagnostics["path_wall_distance"]
                bridge_width_all[phi_index] = diagnostics["bridge_width"]
                chi_wall_all[phi_index] = diagnostics["chi_wall"]
                sim_io.log.info(f"Constructed phi=%03.0f: %d interior/%d exterior cells, lambda_phi_0 %.6g/%.6g/%.6g m, bridge "
                                "%.6g/%.6g/%.6g m, chi_w min %.6g, potential %.6g to %.6g.",
                                phi_deg[phi_index], diagnostics["inside_cells"], diagnostics["outside_cells"],
                                np.min(diagnostics["lambda_0"]), np.median(diagnostics["lambda_0"]), np.max(diagnostics["lambda_0"]),
                                np.min(diagnostics["bridge_width"]), np.median(diagnostics["bridge_width"]), np.max(diagnostics["bridge_width"]),
                                np.min(diagnostics["chi_wall"]),
                                diagnostics["potential_min"], diagnostics["potential_max"])

                if phi_index % 10 == 0:
                    output.flush()
                    gc.collect()
        output.flush()
        del output
        os.replace(temporary_path, output_path)
    except BaseException:
        del output
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    elapsed = perf_counter() - start_time
    sim_io.log.info("Constructed %d planes in %.3f s (%.3f s/plane).", phi_deg.size, elapsed, elapsed / phi_deg.size)
    metadata = {
        "phi_grid_deg": phi_deg,
        "lcfs_boundary_xz_m": boundary_all,
        "lcfs_outward_normal_xz": normal_all,
        "surface_profile_inward_slope_per_m": slope_all,
        "lambda_phi_0_m": lambda_phi_0_all,
        "lambda_phi_min_along_path_m": lambda_phi_min_all,
        "lambda_phi_max_along_path_m": lambda_phi_max_all,
        "path_wall_distance_m": wall_distance_all,
        "connection_length_bridge_width_m": bridge_width_all,
        "chi_wall": chi_wall_all,
        "l_parallel_0_m": np.array(l_parallel_0),
        "delta_phi_0w": np.array(delta_phi_0w),
        "delta_phi_sol": np.array(delta_phi_sol),
        "alpha": np.array(alpha),
        "nfield_input_profile": np.array("1 - Psi_bar (alpha=1)"),
        "phi_wall": np.array(phi_wall),
        "sol_beta": np.array(sol_beta),
        "lcfs_index": np.array(lcfs_index),
        "vessel_radius_m": np.array(vessel_radius),
    }
    return np.load(output_path, mmap_mode="r"), metadata

def plot_plane(field_plane, grid_x, grid_z, boundary, vessel_radius, phi_deg, color_scale, plot_vmin, plot_vmax, show_lcfs, sim_io, output_subdir):
    plot_x = np.vstack((grid_x[-1], grid_x))
    plot_z = np.vstack((grid_z[-1], grid_z))
    plot_field = np.vstack((field_plane[-1], field_plane))
    if color_scale == "log":
        plot_field = np.maximum(plot_field, plot_vmin)
        levels = np.geomspace(plot_vmin, plot_vmax, N_LEVELS)
        color_norm = LogNorm(vmin=plot_vmin, vmax=plot_vmax)
    else:
        levels = np.linspace(plot_vmin, plot_vmax, N_LEVELS)
        color_norm = None

    fig, ax = plt.subplots(figsize=FIGSIZE)
    contour = ax.contourf(plot_x, plot_z, plot_field, levels=levels, cmap=COLORMAP, norm=color_norm, extend=CONTOUR_EXTEND)
    if show_lcfs:
        closed_boundary = np.vstack((boundary, boundary[0]))
        ax.plot(closed_boundary[:, 0], closed_boundary[:, 1], color="white", linewidth=1.0, label="LCFS")

    wall_angle = np.linspace(0.0, 2.0 * np.pi, 720)
    ax.plot( vessel_radius * np.cos(wall_angle), vessel_radius * np.sin(wall_angle), color="0.35", linewidth=1.0, label="Vessel wall")

    phi_phys = (phi_deg + PHYSICAL_PHI_OFFSET_DEG) % 360.0
    ax.set_title(f"Piecewise electrostatic potential\n$\\phi_{{comp}}={phi_deg:.0f}^\\circ$, $\\phi_{{phys}}={phi_phys:.0f}^\\circ$")
    ax.set_xlabel(r"$x=\rho\cos\theta$ [m]")
    ax.set_ylabel(r"$z=\rho\sin\theta$ [m]")
    ax.set_aspect("equal")
    ax.set_xlim(-vessel_radius, vessel_radius)
    ax.set_ylim(-vessel_radius, vessel_radius)
    ax.grid(color="0.75", linewidth=0.4)
    ax.legend(loc="upper right")
    colorbar = fig.colorbar(contour, ax=ax, pad=0.03)
    colorbar.set_label("Electrostatic potential")
    fig.tight_layout()

    plot_name = OUTPUT_PLOT_FILENAME.format(phi_deg=phi_deg)
    sim_io.saveFig(plot_name, subdir=output_subdir, dpi=DPI)
    plt.close(fig)

def generate_plots(field, rho, theta, phi_deg, boundaries, vessel_radius, color_scale, plot_vmin, plot_vmax, show_lcfs, sim_io, output_subdir, show_progress,):
    _, grid_x, grid_z, _ = common.make_grid(rho, theta)
    progress = tqdm(range(phi_deg.size), desc="Plotting piecewise potential", unit="plane", dynamic_ncols=True, disable=not show_progress,)
    log_context = (logging_redirect_tqdm(loggers=[sim_io.log]) if show_progress else nullcontext())
    with log_context:
        for phi_index in progress:
            plot_plane(np.asarray(field[phi_index]), grid_x, grid_z, boundaries[phi_index], vessel_radius,
                       float(phi_deg[phi_index]), color_scale, plot_vmin, plot_vmax, show_lcfs, sim_io, output_subdir)
            if phi_index % 10 == 0:
                gc.collect()

def generate_midplane_trace_plot(field, rho, theta, phi_deg, vessel_radius,
                                 phi_wall, delta_phi_0w, delta_phi_sol,
                                 sim_io, output_subdir,):
    """Plot LFS-to-HFS horizontal-midplane potential at selected phi."""
    theta_lfs_index = common.nearest_coordinate_index(theta, 2.0 * np.pi, "theta_LFS")
    theta_hfs_index = common.nearest_coordinate_index(theta, np.pi, "theta_HFS")
    distance_from_lfs = np.concatenate( (vessel_radius - rho[::-1], vessel_radius + rho[1:]) )

    fig, ax = plt.subplots(figsize=MIDPLANE_TRACE_FIGSIZE)
    for requested_phi in MIDPLANE_TRACE_PHI_DEG:
        phi_index = common.nearest_coordinate_index(phi_deg, requested_phi, "phi_comp")
        potential = np.concatenate( (np.asarray(field[phi_index, theta_lfs_index, ::-1]), np.asarray(field[phi_index, theta_hfs_index, 1:])) )
        normalized_potential = (potential - phi_wall) / delta_phi_0w
        ax.plot(distance_from_lfs, normalized_potential, linewidth=1.5, label=rf"$\phi_{{comp}}={phi_deg[phi_index]:.0f}^\circ$")

    phi_sol_normalized = delta_phi_sol / delta_phi_0w
    ax.axhline(phi_sol_normalized, color="black", linestyle="--", linewidth=1.2, label=rf"$\Phi_{{SOL}}={phi_sol_normalized:g}$",)
    ax.set_title("Horizontal-midplane electrostatic-potential profile")
    ax.set_xlabel("Distance from low-field-side wall [m]")
    ax.set_ylabel("Normalized potential")
    ax.set_xlim(0.0, 2.0 * vessel_radius)
    ax.set_ylim(0.0, 1.02)
    ax.grid(color="0.75", linewidth=0.5)
    ax.legend(loc="best")
    fig.tight_layout()
    sim_io.saveFig(MIDPLANE_TRACE_FILENAME, subdir=output_subdir, dpi=DPI)
    plt.close(fig)
