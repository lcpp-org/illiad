"""Matplotlib figures for magnetic, profile and ion transport diagnostics."""

import logging
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib import colormaps, colors, patches
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image
from tqdm import tqdm

from ._plot_style import SCIENTIFIC_STYLE, save_figure
from ._wall_display import (
    HIDRA_OPPOSITE_SPLIT_OFFSET_DEG, HIDRA_SPLIT_OFFSET_DEG,
    histogram_phi_deg, histogram_theta_deg, load_hidra_port_records,
    poincare_device_phi_deg, port_csv_phi_to_repo_phi, scatter_wall_angles_deg,
)
from .boris_diagnostics import (
    deposition_histogram, residence_time, tracked_impact_steps, trajectory_history_lengths,
)
from .utilities.physical_constants import JOULES_PER_EV, KG_PER_AMU

BLUE = "#1b4965"
ORANGE = "#bd581c"


def _finish(fig, plot_dir, filename, logger):
    """Retain explicit directory-based saving for established Boris callers."""
    if plot_dir is None:
        return fig
    save_figure(fig, Path(plot_dir) / filename, logger=logger)


def _cross_section(ax, minor_radius_cm):
    ax.add_patch(patches.Circle((0, 0), minor_radius_cm, fill=False,
                                edgecolor="0.35", linewidth=1.25, label="Vessel wall"))
    limit = 1.08 * minor_radius_cm
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
           xlabel=r"$R-R_0$ [cm]", ylabel=r"$Z$ [cm]")
    ax.xaxis.set_major_locator(MaxNLocator(6, symmetric=True))
    ax.yaxis.set_major_locator(MaxNLocator(6, symmetric=True))
    ax.grid()


def _section_xy(theta, radius_m):
    return 100 * radius_m * np.cos(theta), 100 * radius_m * np.sin(theta)


def global_plotPorts(ax_, port_file="input_files/HIDRA_ports.csv", *, display="csv", logger=None):
    """Overlay HIDRA ports in histogram, scatter, or raw CSV coordinates."""
    if display not in ("histogram", "scatter", "csv"):
        raise ValueError("Port display must be 'histogram', 'scatter', or 'csv'")
    try:
        ports = load_hidra_port_records(port_file)
    except FileNotFoundError:
        (logger or logging.getLogger(__name__)).info("Port overlay omitted (%s unavailable)", port_file)
        return
    for port in ports:
        phi, theta = port.phi_csv_deg, port.theta_deg
        if display != "csv":
            phi = float(port_csv_phi_to_repo_phi(phi))
            theta_rad = np.radians(theta)
            if display == "histogram":
                phi, theta = histogram_phi_deg(phi), histogram_theta_deg(theta_rad)
            else:
                phi, theta = scatter_wall_angles_deg(np.radians(phi), theta_rad)
        # Draw the portions of the same outline on both sides of a display seam.
        for dphi in (0, -360, 360):
            x = phi + dphi
            if x + port.width_deg / 2 < 0 or x - port.width_deg / 2 > 360:
                continue
            for dtheta in (0, -360, 360):
                y = theta + dtheta
                if y + port.height_deg / 2 < -180 or y - port.height_deg / 2 > 180:
                    continue
                ax_.add_patch(patches.Ellipse(
                    (x, y), port.width_deg, port.height_deg,
                    facecolor="none", edgecolor="0.35", linewidth=0.65, alpha=0.6,
                ))


def _wall_axes(ax, offset_deg, name, launch_temperature):
    ax.set(xlim=(0, 360), ylim=(-180, 180),
           xlabel=rf"{name} toroidal angle (${offset_deg:g}^\circ - \phi_{{\mathrm{{comp}}}}$) [deg]",
           ylabel="Poloidal angle [deg]")
    ax.set_xticks(np.arange(0, 361, 60))
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.grid()
    if launch_temperature is not None:
        ax.set_title(f"Launch temperature {launch_temperature:g} eV", loc="left")


@mpl.rc_context(SCIENTIFIC_STYLE)
def boris_plotWallHist(wallPtArray=None, *, plot_dir=None, launch_temp_eV=None, logger=None, histogram=None):
    """Draw angular probability density from saved (theta, phi) impact counts."""
    counts, phi_edges, theta_edges = deposition_histogram(wallPtArray) if histogram is None else histogram
    area = np.diff(theta_edges)[:, None] * np.diff(phi_edges)
    density = counts / (max(1, counts.sum()) * area)
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    image = ax.pcolormesh(phi_edges, theta_edges, density, cmap="Blues",
                         vmin=0, vmax=density.max() or 1, rasterized=True)
    global_plotPorts(ax, display="histogram", logger=logger)
    _wall_axes(ax, HIDRA_OPPOSITE_SPLIT_OFFSET_DEG, "Histogram", launch_temp_eV)
    ax.set_aspect(0.42)
    if counts.sum():
        fig.colorbar(image, ax=ax, label=r"Angular probability density [deg$^{-2}$]")
    else:
        ax.text(0.5, 0.5, "No wall impacts", transform=ax.transAxes, ha="center", va="center",
                bbox={"facecolor": "white", "edgecolor": "none"})
    return _finish(fig, plot_dir, "Wall_Histogram.png", logger)


@mpl.rc_context(SCIENTIFIC_STYLE)
def boris_plotInitEnergies(init_file, mass, *, plot_dir=None, logger=None, launch_temp_eV=None):
    """Draw counts by initial kinetic energy and the historical tail fit."""
    initial = np.load(init_file, allow_pickle=False) if isinstance(init_file, (str, os.PathLike)) else np.asarray(init_file)
    vx, vy, vz = initial[:, :3].T
    energy = 0.5 * mass * KG_PER_AMU * (vx**2 + vy**2 + vz**2) / JOULES_PER_EV
    counts, edges = np.histogram(energy, bins=500)
    centers = (edges[:-1] + edges[1:]) / 2
    tail = (np.arange(len(counts)) >= np.argmax(counts) + 100) & (counts > 0)
    estimate = None
    if np.count_nonzero(tail) >= 2:
        slope = np.polyfit(centers[tail], np.log(counts[tail]), 1)[0]
        if slope < 0:
            estimate = -1 / slope

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.stairs(counts, edges, color=BLUE, fill=True, alpha=0.7)
    ax.set(xlabel="Initial kinetic energy [eV]", ylabel="Particle count", title="Launch energy distribution")
    ax.set_xlim(left=0, right=min(estimate * 6, 5000) if estimate else None)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    notes = []
    if launch_temp_eV is not None:
        notes.append(f"Configured ion temperature {launch_temp_eV:g} eV")
    if estimate is not None:
        notes.append(f"High-energy tail estimate {estimate:.2f} eV")
    if notes:
        ax.text(0.98, 0.97, "\n".join(notes), transform=ax.transAxes, ha="right", va="top")
    ax.grid()
    return _finish(fig, plot_dir, "E0_Dist.png", logger)


@mpl.rc_context(SCIENTIFIC_STYLE)
def boris_plotInitVelocities(init_conds, initial_normals, Rmajor=0.72, *, plot_dir=None, logger=None):
    """Draw local toroidal velocity components and angle from the launch normal."""
    init_conds, initial_normals = np.asarray(init_conds), np.asarray(initial_normals)
    velocities, positions = init_conds[:, :3], init_conds[:, 3:6]
    if velocities.shape != initial_normals.shape:
        raise ValueError("Initial velocities and normals must have matching (N_particles, 3) shapes")

    speeds = np.linalg.norm(velocities, axis=1)
    normal_magnitudes = np.linalg.norm(initial_normals, axis=1)
    valid = (np.isfinite(velocities).all(axis=1) & np.isfinite(positions).all(axis=1)
             & np.isfinite(initial_normals).all(axis=1) & (speeds > 0) & (normal_magnitudes > 0))
    if not np.any(valid):
        raise ValueError("No finite, nonzero initial velocities and normals are available to plot")
    velocities = velocities[valid]
    normals = initial_normals[valid] / normal_magnitudes[valid, None]
    unit_velocities = velocities / speeds[valid, None]

    x, y, z = positions[valid].T
    theta = np.arctan2(z, np.sqrt(x**2 + y**2) - Rmajor)
    phi = -np.arctan2(y, x)
    ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    vx, vy, vz = velocities.T
    components = (
        ct*cp*vx - ct*sp*vy + st*vz,
        -st*cp*vx + st*sp*vy + ct*vz,
        -sp*vx - cp*vy,
    )
    cos_angle = np.einsum("ij,ij->i", unit_velocities, normals)
    angles = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    for ax, values, name in zip(axes.flat, components, (r"$v_\rho$", r"$v_\theta$", r"$v_\phi$")):
        ax.hist(values / 1000, bins=100, color=BLUE, histtype="stepfilled", alpha=0.7)
        ax.set(xlabel=f"{name} [km/s]", ylabel="Particle count")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid()

    ax = axes[1, 1]
    if np.any((angles >= 0) & (angles <= 90)):
        ax.hist(angles, bins=90, range=(0, 90), density=True, color=BLUE,
                histtype="stepfilled", alpha=0.7, label="Sampled")
    grid = np.linspace(0, 90, 361)
    ax.plot(grid, np.sin(2*np.radians(grid)) * np.pi / 180, color=ORANGE, label="Cosine-weighted reference")
    ax.set(xlim=(0, 90), xlabel="Angle from launch normal [deg]", ylabel=r"Probability density [deg$^{-1}$]")
    ax.grid()
    ax.legend()
    fig.suptitle("Launch velocity distributions")
    return _finish(fig, plot_dir, "V0_Dist.png", logger)


@mpl.rc_context(SCIENTIFIC_STYLE)
def boris_plotCombined(phi_plot_deg, theta_plot_deg, data, colorRange=None, colorLabel=None,
                       myColormap="viridis", runString="default", *, plot_dir=None,
                       launch_temp_eV=None, logger=None, midpoint=None):
    """Draw each impact and its count marginal over the specified display range."""
    values = np.asarray(data)
    finite = values[np.isfinite(values)]
    if colorRange is None:
        upper = 3 * np.mean(finite) if finite.size else 0
        colorRange = (0, upper if upper > 0 else 1)
    low, high = colorRange
    label = colorLabel or "Impact value"
    norm = (colors.Normalize(low, high) if midpoint is None
            else colors.TwoSlopeNorm(vmin=low, vcenter=midpoint, vmax=high))
    cmap = colormaps[myColormap].with_extremes(bad="0.55")
    fig, (ax, marginal) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained",
                                      gridspec_kw={"width_ratios": (3, 1.25)})
    global_plotPorts(ax, display="scatter", logger=logger)
    scatter = ax.scatter(phi_plot_deg, theta_plot_deg, c=values, cmap=cmap, norm=norm,
                         s=6, linewidths=0, rasterized=True, plotnonfinite=True)
    _wall_axes(ax, HIDRA_SPLIT_OFFSET_DEG, "Impact map", launch_temp_eV)
    bar = fig.colorbar(scatter, ax=ax, location="bottom", label=label,
                       extend="max" if np.any(finite > high) else "neither")
    bar.ax.tick_params(labelsize=9)

    _, edges, bars = marginal.hist(finite, range=(low, high), bins=90, linewidth=0)
    for left, patch in zip(edges[:-1], bars):
        patch.set_facecolor(cmap(norm(left)))
    marginal.set(xlim=(low, high), xlabel=label, ylabel="Impact count",
                 title=f"Marginal range {low:.3g}–{high:.3g}")
    marginal.yaxis.set_major_locator(MaxNLocator(integer=True))
    marginal.grid()
    return _finish(fig, plot_dir, f"WallPts_{runString}.png", logger)


@mpl.rc_context(SCIENTIFIC_STYLE)
def boris_plotParticlesOverTime(maxN_array=None, tot_particles=None, tmax=None, dt=None, *,
                               plot_dir=None, logger=None, survival_data=None):
    """Draw full-population survival and report restricted and estimated residence."""
    if survival_data is None:
        time = np.arange(0, tmax, dt)
        end = np.sort(maxN_array) * dt
        active = len(end) - np.searchsorted(end, time, side="right")
        fraction = (active - active[0]) / tot_particles + 1
        restricted, tail, slope = residence_time(fraction, dt)
    else:
        time, fraction, restricted, tail, slope = survival_data

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    time_ms = 1000 * time
    ax.plot(time_ms, fraction, color=BLUE, label="Observed active fraction", marker="." if len(time) == 1 else None)
    ax.fill_between(time_ms, fraction, color=BLUE, alpha=0.17,
                    label=f"Restricted integral {1000*restricted:.3g} ms")
    if tail > 0:
        ax.plot([], [], linestyle="none", label=f"Extrapolated tail contribution {1000*tail:.3g} ms")
    ax.set(xlabel="Time [ms]", ylabel="Active fraction", ylim=(0, 1.05),
           xlim=(0, time_ms[-1] if time_ms[-1] > 0 else (dt or 0.001) * 1000),
           title=f"Estimated residence time {1000*(restricted + tail):.3g} ms")
    ax.grid()
    ax.legend(loc="lower left")
    if logger is not None:
        logger.info("Residence restricted %.6g s, tail %.6g s, tail slope %.6g 1/s", restricted, tail, slope)
    return _finish(fig, plot_dir, "IonsVtime.png", logger)


@mpl.rc_context(SCIENTIFIC_STYLE)
def boris_plotTraces(ion_traces, b_hidra, *, plot_dir=None, logger=None,
                     saved_steps=None, particle_ids=None, impact_ids=None, impact_steps=None):
    """Draw saved Cartesian histories through the first available terminal sample.

    Supply all four sampling/event arrays from v2 trace products to truncate
    each impacted history by particle ID. With positions alone, draw every row.
    """
    metadata = (saved_steps, particle_ids, impact_ids, impact_steps)
    if all(item is not None for item in metadata):
        if ion_traces.shape[:2] != (len(saved_steps), len(particle_ids)):
            raise ValueError("Trace shape must match saved steps and particle IDs")
        stops = tracked_impact_steps(particle_ids, impact_ids, impact_steps)
        lengths = trajectory_history_lengths(saved_steps, stops)
    elif any(item is not None for item in metadata):
        raise ValueError("Supply saved steps, particle IDs, impact IDs and impact steps together")
    else:
        lengths = np.full(ion_traces.shape[1], len(ion_traces), dtype=int)

    fig, ax = plt.subplots(figsize=(7, 5.6), subplot_kw={"projection": "3d"}, layout="constrained")
    theta, phi = np.meshgrid(np.linspace(-np.pi, 0, 25), np.linspace(0, 2*np.pi, 73))
    radius = b_hidra.R0 + b_hidra.a * np.cos(theta)
    ax.plot_surface(radius * np.cos(phi), -radius * np.sin(phi), b_hidra.a * np.sin(theta),
                    color="0.8", linewidth=0, alpha=0.32, rasterized=True)
    for column, length in enumerate(lengths):
        points = ion_traces[:length, column]
        if len(points):
            line, = ax.plot(*points.T, linewidth=1)
            # A marker makes both single-sample and stationary tracks visible.
            ax.plot(*points[:1].T, linestyle="none", marker=".", color=line.get_color())

    limit = b_hidra.R0 + b_hidra.a
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-b_hidra.a, b_hidra.a),
           xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]", title="Tracked ion trajectories")
    ax.set_box_aspect((limit, limit, b_hidra.a))
    ax.zaxis.set_major_locator(MaxNLocator(3))
    return _finish(fig, plot_dir, "IonTraces.png", logger)


@mpl.rc_context(SCIENTIFIC_STYLE)
def poincare_figure(radtheta_pts, phi_deg, minor_radius):
    """Draw one section from (surface, theta/r, hit) crossing arrays."""
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    palette = colormaps["viridis"]
    hits = sum(np.count_nonzero(np.isfinite(theta)) for theta, _ in radtheta_pts)
    size = 8 if hits < 400 else 2
    for index, (theta, radius) in enumerate(radtheta_pts):
        color = palette(0.12 + 0.73 * index / max(1, len(radtheta_pts) - 1))
        ax.scatter(*_section_xy(theta, radius), color=color, s=size, linewidths=0, rasterized=True)
    _cross_section(ax, 100 * minor_radius)
    ax.set_title(f"Poincaré section · computational φ {phi_deg:g}°\n"
                 f"Historical HIDRA plane angle {poincare_device_phi_deg(phi_deg):g}°")
    ax.legend(loc="upper right")
    return fig


@mpl.rc_context(SCIENTIFIC_STYLE)
def connection_length_figure(radii, lengths, detected, launch_phi_deg):
    """Mark the detected LCFS on the connection-length diagnostic."""
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(radii, lengths, "-o", color=BLUE)
    ax.plot(radii[detected], lengths[detected], "^", color=ORANGE, markersize=7,
            label=f"Detected LCFS index {detected}")
    ax.set(title=f"Connection lengths · launch φ {launch_phi_deg:g}°",
           xlabel="Launch minor radius [m]", ylabel="Connection length [m]", yscale="log")
    ax.grid(True, which="both")
    ax.legend()
    return fig


@mpl.rc_context(SCIENTIFIC_STYLE)
def launch_plane_figure(crossings, fitted_contour, shells, normal_rtp, minor_radius,
                        phi_deg, surface_index, normal_offset=None):
    """Draw prepared (theta, radius) geometry and local unit-basis normal components."""
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.scatter(*_section_xy(*crossings), s=4, color="0.5", linewidths=0,
               rasterized=True, label="Poincaré crossings")
    ax.plot(*_section_xy(*fitted_contour), color=BLUE, label="Fourier fit")
    for i, shell in enumerate(shells):
        ax.scatter(*_section_xy(*shell.T), color=ORANGE, s=9, linewidths=0,
                   label="Emitters" if i == 0 else None, rasterized=True)
    if normal_rtp is not None:
        theta, radius = shells[-1].T
        radial, poloidal = normal_rtp[:, :2].T
        # Convert orthonormal local components into cross-section Cartesian arrows.
        u = radial*np.cos(theta) - poloidal*np.sin(theta)
        v = radial*np.sin(theta) + poloidal*np.cos(theta)
        valid = np.hypot(u, v) > 1e-12
        label = "Projected normals (final shell)"
        if normal_offset is not None:
            label = f"Projected normals, shell Δr {normal_offset:g} m"
        ax.quiver(*_section_xy(theta[valid], radius[valid]), u[valid], v[valid],
                  angles="xy", scale_units="xy", scale=1 / (7 * minor_radius),
                  color=BLUE, width=0.003, label=label)
    _cross_section(ax, 100 * minor_radius)
    ax.set_title(f"Launch surface {surface_index} · computational φ {phi_deg:g}°")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
    return fig


@mpl.rc_context(SCIENTIFIC_STYLE)
def flux_by_surface_figure(toroidal_flux, normalized_flux, phi_deg, *, outward=True, lcfs_index=None):
    """Draw saved plane-by-plane toroidal flux and prepared normalized values."""
    fig, (absolute, normalized) = plt.subplots(2, 1, figsize=(7, 5.4), sharex=True, layout="constrained")
    palette = colormaps["viridis"]
    for i, phi in enumerate(phi_deg):
        color = palette(0.12 + 0.73 * i / max(1, len(phi_deg) - 1))
        absolute.plot(toroidal_flux[:, i], color=color, label=f"{phi:g}°")
        normalized.plot(normalized_flux[:, i], color=color)
    if len(phi_deg) <= 9:
        absolute.legend(title="Computational φ", ncols=3)
    else:
        used_colors = colors.ListedColormap(palette(np.linspace(0.12, 0.85, len(phi_deg))))
        scale = mpl.cm.ScalarMappable(norm=colors.Normalize(0, len(phi_deg) - 1), cmap=used_colors)
        ticks = np.linspace(0, len(phi_deg) - 1, 5, dtype=int)
        fig.colorbar(scale, ax=[absolute, normalized], ticks=ticks, format=lambda i, _: f"{phi_deg[int(i)]:g}°",
                     label="Computational φ")
    if lcfs_index is not None:
        for ax in (absolute, normalized):
            ax.axvline(lcfs_index, color="0.4", linestyle="--")
        absolute.set_title(f"Clipped flux by launch surface · selected LCFS index {lcfs_index}")
    absolute.set_ylabel("Toroidal flux [Wb]")
    ylabel = r"Outward normalized flux" if outward else r"Inward complement ($1-\psi_\mathrm{norm}$)"
    normalized.set(xlabel="Launch surface index", ylabel=ylabel)
    normalized.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (absolute, normalized):
        ax.grid()
    return fig


@mpl.rc_context(SCIENTIFIC_STYLE)
def selected_flux_profile_figure(values, fit_mask, phi_deg, plane_index):
    """Draw clipped outward values and identify labels eligible for fitting."""
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    indices = np.arange(len(values))
    ax.bar(indices[~fit_mask], values[~fit_mask], color="0.7", label="Displayed only")
    ax.bar(indices[fit_mask], values[fit_mask], color=BLUE, label="Eligible for profile fit")
    missing = ~np.isfinite(values)
    if np.any(missing):
        ax.scatter(indices[missing], np.zeros(np.count_nonzero(missing)), marker="x",
                   color="0.3", label="Undefined")
    ax.set(xlabel="Launch surface index", ylabel="Clipped outward normalized flux",
           title=f"Selected reconstruction plane {plane_index} · computational φ {phi_deg:g}°")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid()
    ax.legend()
    return fig


@mpl.rc_context(SCIENTIFIC_STYLE)
def profile_field_figure(gradient, scalar, index, phi_deg, units):
    """Draw potential and the prepared orthonormal components of its negative gradient."""
    fig, axes = plt.subplots(1, 5, subplot_kw={"projection": "polar"},
                             figsize=(13.5, 4.1), layout="constrained")
    phi_unit, e_unit = ("V", "V/m") if units == "volts" else ("dimensionless", "m⁻¹")
    panels = [(scalar, "Potential", phi_unit),
              (gradient.flux_grad_magnitude[index], r"$|E|$", e_unit),
              (gradient.flux_grad_radial[index], r"$E_\rho$", e_unit),
              (gradient.flux_grad_poloidal[index], r"$E_\theta$", e_unit),
              (gradient.flux_grad_toroidal[index], r"$E_\phi$", e_unit)]
    theta = np.r_[0.0, gradient.thetas]
    undefined_color = "#62676e"
    has_undefined = False
    for i, (ax, (array, label, unit)) in enumerate(zip(axes, panels)):
        values = np.ma.masked_invalid(array)
        values = np.ma.concatenate((values[-1:], values), axis=0).T
        undefined = np.any(np.ma.getmaskarray(values))
        has_undefined |= undefined
        all_zero = values.count() and np.all(values.compressed() == 0)
        if i >= 2:
            extent = float(np.ma.max(np.ma.abs(values))) if values.count() else 0
            norm = colors.CenteredNorm(halfrange=extent or 1)
            cmap = colormaps["coolwarm"]
        else:
            norm = colors.Normalize()
            cmap = colormaps["viridis"]
        ax.set_facecolor(undefined_color if undefined else "white")
        mesh = ax.pcolormesh(theta, 100 * gradient.rads, values, shading="gouraud", norm=norm,
                             cmap=cmap.with_extremes(bad=undefined_color), rasterized=True)
        ax.set(title=label, rlim=(0, 100 * gradient.rads[-1]))
        ax.set_thetagrids([0, 90, 180, 270])
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=8, pad=1)
        bar = fig.colorbar(mesh, ax=ax, location="bottom", label=unit, pad=0.12)
        if all_zero:
            bar.set_ticks([0])
        else:
            bar.locator = MaxNLocator(4)
            bar.update_ticks()
    title = f"Potential and electric field · computational φ {phi_deg:g}° · radius [cm]"
    fig.suptitle(title + (" · gray marks undefined values" if has_undefined else ""))
    return fig


# ANIMATION & SUPPORT FUNCTIONS
_TRACE_ANIM_STYLE_PRESETS = {
    'classic': {
        'background_color': '#FFFFFF',
        'torus_facecolor': 'lightgrey',
        'torus_edgecolor': '#000000',
        'torus_linewidth': 0.10,
        'torus_alpha': 1.00,
        'torus_shade': True,
        'camera_dist': 3.0,
        'camera_elev': None,
        'camera_azim': None,
        'title_color': '#13294B',
        'title_fontsize': 18,
    },
    'research_clean': {
        'background_color': '#F4F6F8',
        'torus_facecolor': '#D8DEE6',
        'torus_edgecolor': '#9AA6B2',
        'torus_linewidth': 0.045,
        'torus_alpha': 0.36,
        'torus_shade': True,
        'camera_dist': 3.0,
        'camera_elev': None,
        'camera_azim': None,
        'title_color': '#1F2933',
        'title_fontsize': 20,
    },
    'conference_slide': {
        'background_color': '#111821',
        'torus_facecolor': '#AAB7C4',
        'torus_edgecolor': '#65717D',
        'torus_linewidth': 0.045,
        'torus_alpha': 0.22,
        'torus_shade': True,
        'camera_dist': 3.0,
        'camera_elev': None,
        'camera_azim': None,
        'title_color': '#E7EEF5',
        'title_fontsize': 20,
    },
    'cinematic_uiuc': {
        'background_color': '#081A29',
        'torus_facecolor': '#C7D0D9',
        'torus_edgecolor': '#5F6C79',
        'torus_linewidth': 0.035,
        'torus_alpha': 0.18,
        'torus_shade': True,
        'camera_dist': 3.0,
        'camera_elev': None,
        'camera_azim': None,
        'title_color': '#F2F6FA',
        'title_fontsize': 20,
    },
    'poster_overdriveplus': {
        'background_color': '#02070D',
        'torus_facecolor': '#C7D0D9',
        'torus_edgecolor': '#2D3E4A',
        'torus_linewidth': 0.013,
        'torus_alpha': 0.06,
        'torus_shade': True,
        'camera_dist': 1.22,
        'camera_elev': 34,
        'camera_azim': -86,
        'camera_fov_deg': 132,
        'axes_zoom': 1.32,
        'allow_scene_clip': True,
        'limits_scale': 0.72,
        'limits_offset': (0.12, 0.12, 0.00),
        'title_color': '#FFF4EA',
        'title_fontsize': 32,
    },
    'poster_manual_1': {
        'background_color': '#02070D',
        'torus_facecolor': '#C7D0D9',
        'torus_edgecolor': '#334450',
        'torus_linewidth': 0.014,
        'torus_alpha': 0.07,
        'torus_shade': True,
        'camera_dist': 0.80,
        'camera_elev': 10,
        'camera_azim': -85,
        'camera_fov_deg': 160,
        'axes_zoom': 1.39,
        'allow_scene_clip': True,
        'limits_scale': 1.36,
        'limits_offset': (-0.23, 0.27, 0.23),
        'title_color': '#FFF4EA',
        'title_fontsize': 30,
    },
}


def _resolve_trace_anim_style(style='classic', style_overrides=None):
    """Resolves a named trace-animation style and merges any explicit overrides."""
    if style is None:
        style = 'classic'

    style_config = dict(_TRACE_ANIM_STYLE_PRESETS['classic'])

    if isinstance(style, dict):
        style_config.update(style)
    else:
        style_key = str(style).lower()
        if style_key not in _TRACE_ANIM_STYLE_PRESETS:
            valid_styles = ', '.join(sorted(_TRACE_ANIM_STYLE_PRESETS))
            raise ValueError(f'Unknown trace animation style "{style}". Valid styles: {valid_styles}')
        style_config.update(_TRACE_ANIM_STYLE_PRESETS[style_key])

    if style_overrides:
        style_config.update(style_overrides)

    return style_config


def _normalize_resolution(resolution):
    """Normalizes resolution names so preset lookup is case-insensitive."""
    if resolution is None:
        return '1080p'
    return str(resolution).strip().lower()


def _normalize_trace_sources(ion_traces=None, trace_sources=None, skip_indices=None,
                             linecolor=None, markercolor=None):
    """Normalizes animation inputs into a list of trace-source dictionaries."""
    if trace_sources is None:
        if ion_traces is None:
            raise ValueError('boris_plotTraceAnim requires ion_traces or trace_sources.')
        trace_sources = [{'ion_traces': ion_traces}]
    elif not isinstance(trace_sources, (list, tuple)):
        trace_sources = [trace_sources]

    default_skip = list(skip_indices or [])
    normalized = []
    for source in trace_sources:
        spec = dict(source) if isinstance(source, dict) else {'ion_traces': source}
        if spec.get('ion_traces') is None and spec.get('path') is None:
            raise ValueError('Each trace source requires either ion_traces or path.')
        spec.setdefault('skip_indices', default_skip)
        spec['skip_indices'] = sorted(set(spec.get('skip_indices', [])))
        spec.setdefault('linecolor', linecolor)
        spec.setdefault('markercolor', markercolor)
        if spec.get('path') is not None and 'mmap_mode' not in spec:
            spec['mmap_mode'] = 'r'
        normalized.append(spec)

    return normalized


def _get_trace_source_array(spec):
    """Returns the ndarray or memmap backing a trace source."""
    if '_ion_traces' in spec:
        return spec['_ion_traces']

    ion_traces = spec.get('ion_traces')
    if ion_traces is None:
        ion_traces = np.load(spec['path'], mmap_mode=spec.get('mmap_mode', 'r'))
    spec['_ion_traces'] = ion_traces
    return ion_traces


def _infer_valid_lengths(ion_traces):
    """Counts non-zero samples per particle without building trimmed copies."""
    valid_lengths = np.zeros(ion_traces.shape[1], dtype=np.int64)
    for particle_idx in range(ion_traces.shape[1]):
        particle_trace = ion_traces[:, particle_idx, :]
        valid_lengths[particle_idx] = int(np.count_nonzero(np.any(particle_trace != 0, axis=1)))
    return valid_lengths


def _get_source_valid_lengths(spec):
    """Gets or lazily infers valid particle lengths for a source."""
    if '_valid_lengths' in spec:
        return spec['_valid_lengths']

    valid_lengths = spec.get('valid_lengths')
    if valid_lengths is None:
        valid_lengths = _infer_valid_lengths(_get_trace_source_array(spec))
    valid_lengths = np.asarray(valid_lengths, dtype=np.int64)
    spec['_valid_lengths'] = valid_lengths
    return valid_lengths


def _build_trace_entries(trace_sources, stride):
    """Builds per-particle metadata while keeping trace data file-backed."""
    trace_entries = []
    for source_idx, spec in enumerate(trace_sources):
        ion_traces = _get_trace_source_array(spec)
        valid_lengths = _get_source_valid_lengths(spec)
        skip_indices = set(spec.get('skip_indices', []))

        for particle_idx in range(ion_traces.shape[1]):
            if particle_idx in skip_indices:
                continue
            valid_length = int(valid_lengths[particle_idx])
            if valid_length < 2:
                continue
            strided_length = (valid_length + stride - 1) // stride
            if strided_length < 2:
                continue
            trace_entries.append({
                'source_idx': source_idx,
                'particle_idx': particle_idx,
                'ion_traces': ion_traces,
                'valid_length': valid_length,
                'strided_length': strided_length,
                'linecolor': spec.get('linecolor'),
                'markercolor': spec.get('markercolor'),
            })

    return trace_entries


def _setup_trace_anim_axes(fig, R0, a_radius, style_config=None):
    """Creates the shared 3D vessel scene for trace animations."""
    style_config = _resolve_trace_anim_style(style_config)

    ax = fig.add_subplot(111, projection='3d')
    background_color = style_config['background_color']
    fig.patch.set_facecolor(background_color)
    ax.set_facecolor(background_color)
    pane_color = colors.to_rgba(background_color, alpha=1.0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.set_pane_color(pane_color)
        except AttributeError:
            pass

    nphi = ntheta = 180
    ptheta = np.linspace(-np.pi, 0, int(np.ceil(ntheta / 2)))
    pphi = np.linspace(0, 2. * np.pi, nphi)
    ptheta, pphi = np.meshgrid(ptheta, pphi)
    px = (R0 + a_radius * np.cos(ptheta)) * np.cos(pphi)
    py = (R0 + a_radius * np.cos(ptheta)) * np.sin(pphi)
    pz = a_radius * np.sin(ptheta)
    ax.plot_surface(px, py, pz, rstride=9, cstride=9,
                    facecolor=style_config['torus_facecolor'],
                    edgecolor=style_config['torus_edgecolor'],
                    linewidth=style_config['torus_linewidth'],
                    alpha=style_config['torus_alpha'],
                    shade=style_config['torus_shade'], zorder=1)

    limits_scale = float(style_config.get('limits_scale', 1.0) or 1.0)
    if limits_scale <= 0.0:
        raise ValueError('limits_scale must be > 0')
    allow_scene_clip = bool(style_config.get('allow_scene_clip', False))
    effective_limits_scale = limits_scale if allow_scene_clip else max(1.0, limits_scale)

    limits_offset = style_config.get('limits_offset', (0.0, 0.0, 0.0))
    if limits_offset is None:
        limits_offset = (0.0, 0.0, 0.0)
    elif np.isscalar(limits_offset):
        limits_offset = (float(limits_offset),) * 3
    else:
        limits_offset = tuple(float(value) for value in limits_offset)
    if len(limits_offset) != 3:
        raise ValueError('limits_offset must be a scalar or a length-3 sequence.')
    axis_offsets = dict(zip(('xlim', 'ylim', 'zlim'), limits_offset))

    xy_extent = max(0.61, float(R0 + a_radius + 0.02))
    z_extent = max(0.41, float(a_radius + 0.02))
    default_limits = {
        'xlim': (-xy_extent, xy_extent),
        'ylim': (-xy_extent, xy_extent),
        'zlim': (-z_extent, z_extent),
    }
    for limit_name, base_limits in default_limits.items():
        limits = style_config.get(limit_name)
        if limits is None:
            center = 0.5 * (base_limits[0] + base_limits[1])
            half_span = 0.5 * (base_limits[1] - base_limits[0]) * effective_limits_scale
            offset = axis_offsets[limit_name]
            center += offset
            if not allow_scene_clip:
                half_span += abs(offset)
            limits = (center - half_span, center + half_span)
        getattr(ax, f'set_{limit_name}')([limits[0], limits[1]])

    box_aspect = style_config.get('box_aspect', (1.0, 1.0, 0.67))
    if box_aspect is not None:
        axes_zoom = style_config.get('axes_zoom')
        try:
            if axes_zoom is None:
                ax.set_box_aspect(box_aspect)
            else:
                ax.set_box_aspect(box_aspect, zoom=axes_zoom)
        except TypeError:
            ax.set_box_aspect(box_aspect)

    camera_fov_deg = style_config.get('camera_fov_deg')
    camera_focal_length = style_config.get('camera_focal_length')
    if camera_fov_deg is not None:
        if not 0.0 < float(camera_fov_deg) < 180.0:
            raise ValueError('camera_fov_deg must be between 0 and 180 degrees.')
        camera_focal_length = 1.0 / np.tan(np.radians(float(camera_fov_deg)) / 2.0)
    if camera_focal_length is not None:
        try:
            ax.set_proj_type('persp', focal_length=float(camera_focal_length))
        except TypeError:
            ax.set_proj_type('persp')

    ax.set_axis_off()
    if style_config.get('camera_dist') is not None:
        ax.dist = style_config['camera_dist']
    if style_config.get('camera_elev') is not None:
        ax.elev = style_config['camera_elev']
    if style_config.get('camera_azim') is not None:
        ax.azim = style_config['camera_azim']
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return ax


def _trace_frame_to_rgba(fig):
    """Draws the current figure canvas and returns an RGBA pixel buffer."""
    fig.canvas.draw()
    return np.array(fig.canvas.buffer_rgba(), copy=True)


def _measure_trace_frame_bbox(fig, background_color, padding_frac=0.08):
    """Measures a tight scene bbox against the solid figure background color."""
    rgba = _trace_frame_to_rgba(fig)
    bg_rgb = np.rint(np.array(colors.to_rgba(background_color)[:3]) * 255.0).astype(np.uint8)
    diff_mask = np.any(rgba[..., :3] != bg_rgb, axis=2)

    if not np.any(diff_mask):
        return (0, 0, rgba.shape[1], rgba.shape[0])

    ys, xs = np.nonzero(diff_mask)
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1

    pad_px = int(np.ceil(max(x1 - x0, y1 - y0) * float(padding_frac)))
    if pad_px > 0:
        x0 = max(0, x0 - pad_px)
        x1 = min(rgba.shape[1], x1 + pad_px)
        y0 = max(0, y0 - pad_px)
        y1 = min(rgba.shape[0], y1 + pad_px)

    return (x0, y0, x1, y1)


def _compose_trace_frame(fig, target_size_px, background_color, crop_bbox):
    """Crops the active scene and fits it into the requested output frame."""
    target_w, target_h = target_size_px
    rgba = _trace_frame_to_rgba(fig)
    x0, y0, x1, y1 = crop_bbox
    cropped = rgba[y0:y1, x0:x1, :]

    if cropped.size == 0:
        bg_rgba = tuple(int(round(channel * 255.0)) for channel in colors.to_rgba(background_color))
        return np.full((target_h, target_w, 4), bg_rgba, dtype=np.uint8)

    resampling = getattr(Image, 'Resampling', Image).LANCZOS
    crop_img = Image.fromarray(cropped, mode='RGBA')
    scale = min(target_w / crop_img.width, target_h / crop_img.height)
    new_w = max(1, int(round(crop_img.width * scale)))
    new_h = max(1, int(round(crop_img.height * scale)))
    resized = crop_img.resize((new_w, new_h), resampling)

    bg_rgba = tuple(int(round(channel * 255.0)) for channel in colors.to_rgba(background_color))
    canvas = Image.new('RGBA', (target_w, target_h), bg_rgba)
    offset = ((target_w - new_w) // 2, (target_h - new_h) // 2)
    canvas.alpha_composite(resized, dest=offset)
    return np.asarray(canvas)


def _attach_trace_artists(ax, trace_entries, linewidth, line_alpha, trail_length, markersize):
    """Allocates line and trail artists for each trace entry."""
    for entry in trace_entries:
        if entry['linecolor']:
            line = ax.plot([], [], [], linewidth=linewidth, color=entry['linecolor'], alpha=line_alpha, zorder=5)[0]
        else:
            line = ax.plot([], [], [], linewidth=linewidth, alpha=line_alpha, zorder=5)[0]
        line_color = entry['linecolor'] if entry['linecolor'] else line.get_color()
        marker_color = entry['markercolor'] if entry['markercolor'] else line_color
        trail_dots = [
            ax.plot([], [], [], '.', markersize=markersize, markeredgewidth=0,
                    color=marker_color, alpha=0.0, zorder=6)[0]
            for _ in range(trail_length)
        ]
        entry['line'] = line
        entry['line_alpha'] = line_alpha
        entry['trail_dots'] = trail_dots


def _set_artist_empty(artist):
    """Hides a 3D artist without dropping it from the animation graph."""
    artist.set_data_3d([0.], [0.], [0.])
    artist.set_alpha(0.0)


def _update_trace_artists(frame_idx, trace_entries, steps_per_frame, stride,
                          line_window, trail_length, trail_alphas):
    """Updates all trace artists for a specific animation frame."""
    all_artists = []
    for entry in trace_entries:
        strided_end = min(frame_idx * steps_per_frame + 1, entry['strided_length'])
        line = entry['line']
        trail_dots = entry['trail_dots']

        if strided_end <= 0:
            _set_artist_empty(line)
            all_artists.append(line)
            for dot in trail_dots:
                _set_artist_empty(dot)
                all_artists.append(dot)
            continue

        strided_start = max(0, strided_end - line_window) if line_window else 0
        raw_start = strided_start * stride
        raw_stop = min(entry['valid_length'], (strided_end - 1) * stride + 1)
        trace_segment = entry['ion_traces'][raw_start:raw_stop:stride, entry['particle_idx'], :]

        line.set_data_3d(trace_segment[:, 0], trace_segment[:, 1], trace_segment[:, 2])
        line.set_alpha(entry['line_alpha'])
        all_artists.append(line)

        for k, dot in enumerate(trail_dots):
            strided_idx = strided_end - trail_length + k
            if strided_idx < 0:
                _set_artist_empty(dot)
            else:
                raw_idx = strided_idx * stride
                point = entry['ion_traces'][raw_idx, entry['particle_idx'], :]
                dot.set_data_3d([point[0]], [point[1]], [point[2]])
                dot.set_alpha(float(trail_alphas[k]))
            all_artists.append(dot)

    return all_artists


def _serialize_trace_sources(trace_sources):
    """Strips runtime caches before passing sources to worker processes."""
    serialized = []
    for spec in trace_sources:
        source_out = {
            'skip_indices': list(spec.get('skip_indices', [])),
            'linecolor': spec.get('linecolor'),
            'markercolor': spec.get('markercolor'),
        }
        if spec.get('path') is not None:
            source_out['path'] = spec['path']
            source_out['mmap_mode'] = spec.get('mmap_mode', 'r')
        else:
            source_out['ion_traces'] = spec.get('ion_traces', spec.get('_ion_traces'))

        valid_lengths = spec.get('valid_lengths', spec.get('_valid_lengths'))
        if valid_lengths is not None:
            source_out['valid_lengths'] = np.asarray(valid_lengths, dtype=np.int64)
        serialized.append(source_out)

    return serialized


def boris_saveTracePreviewFrame(ion_traces, b_hidra, frame_idx, save_path,
                                trace_sources=None, skip_indices=None, stride=1, steps_per_frame=1,
                                linewidth=1.0, linecolor=None, line_alpha=1.0, line_window=None,
                                trail_length=10, markersize=4, markercolor=None,
                                resolution='720p', render_dpi=100,
                                style='classic', style_overrides=None,
                                title=None, title_kwargs=None):
    """Renders a single still frame using the same lazy-loading path as the animation."""
    if skip_indices is None:
        skip_indices = []
    if stride < 1:
        raise ValueError('stride must be >= 1')
    if steps_per_frame < 1:
        raise ValueError('steps_per_frame must be >= 1')

    trace_sources = _normalize_trace_sources(
        ion_traces=ion_traces,
        trace_sources=trace_sources,
        skip_indices=skip_indices,
        linecolor=linecolor,
        markercolor=markercolor,
    )
    trace_entries = _build_trace_entries(trace_sources, stride)
    if len(trace_entries) == 0:
        raise ValueError('boris_saveTracePreviewFrame: no valid traces to render.')

    resolution_key = _normalize_resolution(resolution)
    w_px, h_px = _RESOLUTION_MAP.get(resolution_key, _RESOLUTION_MAP['1080p'])
    scene_figsize = (h_px / render_dpi, h_px / render_dpi)
    figsize = (w_px / render_dpi, h_px / render_dpi)
    trail_alphas = np.linspace(0.0, 1.0, trail_length + 1)[1:]
    style_config = _resolve_trace_anim_style(style, style_overrides)

    fig = plt.figure(figsize=scene_figsize, dpi=render_dpi)
    ax = _setup_trace_anim_axes(fig, b_hidra.R0, b_hidra.a, style_config=style_config)
    _attach_trace_artists(ax, trace_entries, linewidth, line_alpha, trail_length, markersize)
    _update_trace_artists(int(frame_idx), trace_entries, steps_per_frame, stride,
                          line_window, trail_length, trail_alphas)
    crop_bbox = _measure_trace_frame_bbox(fig, style_config['background_color'])
    frame_image = _compose_trace_frame(fig, (w_px, h_px), style_config['background_color'], crop_bbox)
    plt.close(fig)

    final_fig = plt.figure(figsize=figsize, dpi=render_dpi)
    final_fig.patch.set_facecolor(style_config['background_color'])
    final_ax = final_fig.add_axes([0.0, 0.0, 1.0, 1.0])
    final_ax.imshow(frame_image)
    final_ax.axis('off')

    if title:
        title_defaults = {
            'x': 0.03,
            'y': 0.94,
            's': title,
            'color': style_config['title_color'],
            'fontsize': style_config['title_fontsize'],
            'fontweight': 'bold',
            'ha': 'left',
            'va': 'top',
        }
        if title_kwargs:
            title_defaults.update(title_kwargs)
        final_fig.text(**title_defaults)

    final_fig.savefig(save_path, dpi=render_dpi, facecolor=final_fig.get_facecolor())
    plt.close(final_fig)
    return save_path


def _anim_render_chunk(args):
    """Renders a consecutive frame chunk using one figure and file-backed traces."""
    (frame_start, frame_stop, frame_dir, trace_sources, steps_per_frame, stride,
     line_window, trail_length, trail_alphas, linewidth, line_alpha, markersize,
    scene_figsize, target_size_px, dpi, style_config, R0, a_radius, bbox_frame_idx) = args

    import os

    plt.switch_backend('Agg')

    local_sources = [dict(spec) for spec in trace_sources]
    trace_entries = _build_trace_entries(local_sources, stride)
    if len(trace_entries) == 0:
        return 0

    fig = plt.figure(figsize=scene_figsize, dpi=dpi)
    ax = _setup_trace_anim_axes(fig, R0, a_radius, style_config=style_config)
    _attach_trace_artists(ax, trace_entries, linewidth, line_alpha, trail_length, markersize)
    _update_trace_artists(bbox_frame_idx, trace_entries, steps_per_frame, stride,
                          line_window, trail_length, trail_alphas)
    crop_bbox = _measure_trace_frame_bbox(fig, style_config['background_color'])

    for frame_idx in range(frame_start, frame_stop):
        _update_trace_artists(frame_idx, trace_entries, steps_per_frame, stride,
                              line_window, trail_length, trail_alphas)
        frame_image = _compose_trace_frame(fig, target_size_px, style_config['background_color'], crop_bbox)
        Image.fromarray(frame_image).save(os.path.join(frame_dir, f'frame_{frame_idx:06d}.png'))

    plt.close(fig)
    return frame_stop - frame_start


_RESOLUTION_MAP = {
    '480p':  (854,  480),
    '720p':  (1280, 720),
    '1080p': (1920, 1080),
    '1440p': (2560, 1440),
    '4k':    (3840, 2160),
}

def boris_plotTraceAnim(ion_traces, b_hidra, runString='default', *, plot_dir, logger=None,
                        interval=50, skip_indices=None, stride=1, max_frames=None, steps_per_frame=1,
                        linewidth=1.0, linecolor=None, line_alpha=1.0, line_window=None,
                        trail_length=10, markersize=4, markercolor=None,
                        parallel=True, n_workers=None, resolution='1080p',
                        trace_sources=None, parallel_chunk_size=120,
                        style='classic', style_overrides=None):
    """Animates the ion traces in 3D, growing each trace step by step.

    Speed control:
      - steps_per_frame (int): data points advanced per frame; faster playback,
        no data loss. Prefer over stride.
      - stride (int): sub-samples stored trace (memory reduction only; loses accuracy).
      - interval (ms): ms between frames (GIF capped ~20ms; MP4 handles any value).
      - line_window (int|None): cap displayed line to last N points. Avoids the O(N)
        data copy per frame that makes later frames slow. None = show full trail.
      - parallel (bool): render frames as PNGs in parallel across CPU cores, then
        stitch with ffmpeg. Dramatically faster for large frame counts. Requires ffmpeg.
      - n_workers (int|None): number of worker processes. Defaults to cpu_count().
            - resolution (str): output resolution preset. One of '480p', '720p', '1080p',
                '1440p', '4K'. Lookup is case-insensitive. Default: '1080p'.
            - trace_sources (list|None): optional list of source specs. Each spec may
                provide `path` or `ion_traces`, plus optional `valid_lengths`,
                `skip_indices`, `linecolor`, `markercolor`, and `mmap_mode`.
            - parallel_chunk_size (int): frames rendered per worker task in the parallel
                path. Larger chunks reduce process overhead and repeated scene setup.
            - style (str|dict): named torus/background style preset, or a style dict.
            - style_overrides (dict|None): optional explicit style overrides applied on
                top of the selected preset.
    Trail effect:
      - trail_length (int): number of recent positions shown as scatter dots with
        alpha fading from 0 (oldest) to 1 (newest).
    """
    log = logger or logging.getLogger(__name__)
    import os

    if skip_indices is None:
        skip_indices = []
    if stride < 1:
        raise ValueError('stride must be >= 1')
    if steps_per_frame < 1:
        raise ValueError('steps_per_frame must be >= 1')

    trace_sources = _normalize_trace_sources(
        ion_traces=ion_traces,
        trace_sources=trace_sources,
        skip_indices=skip_indices,
        linecolor=linecolor,
        markercolor=markercolor,
    )

    trace_entries = _build_trace_entries(trace_sources, stride)
    if len(trace_entries) == 0:
        log.info('boris_plotTraceAnim: no valid traces to animate.')
        return

    max_data_pts = max(entry['strided_length'] for entry in trace_entries)
    num_frames = (max_data_pts + steps_per_frame - 1) // steps_per_frame
    if max_frames:
        num_frames = min(num_frames, max_frames)

    trail_alphas = np.linspace(0.0, 1.0, trail_length + 1)[1:]
    fps = max(1, round(1000 / interval))
    resolution_key = _normalize_resolution(resolution)
    w_px, h_px = _RESOLUTION_MAP.get(resolution_key, _RESOLUTION_MAP['1080p'])
    render_dpi = 100
    scene_figsize = (h_px / render_dpi, h_px / render_dpi)
    figsize = (w_px / render_dpi, h_px / render_dpi)
    style_config = _resolve_trace_anim_style(style, style_overrides)
    plotname_mp4 = 'IonTraceAnim.mp4'
    plotname_gif = 'IonTraceAnim.gif'

    ## ── PARALLEL PATH ────────────────────────────────────────────────────────
    if parallel:
        import multiprocessing, tempfile, subprocess, shutil
        frame_dir = tempfile.mkdtemp(prefix='boris_anim_')
        try:
            n = n_workers or multiprocessing.cpu_count()
            chunk_size = max(1, int(parallel_chunk_size))
            serialized_sources = _serialize_trace_sources(trace_sources)
            worker_args = [
                (frame_start, min(frame_start + chunk_size, num_frames), frame_dir,
                 serialized_sources, steps_per_frame, stride, line_window,
                 trail_length, trail_alphas, linewidth, line_alpha, markersize,
                 scene_figsize, (w_px, h_px), render_dpi, style_config,
                 b_hidra.R0, b_hidra.a, num_frames - 1)
                for frame_start in range(0, num_frames, chunk_size)
            ]
            log.info(
                f'boris_plotTraceAnim: rendering {num_frames} frames in {len(worker_args)} chunks on {n} workers...'
            )
            ctx = multiprocessing.get_context('fork')   # fork avoids re-importing on Linux
            with ctx.Pool(n) as pool:
                with tqdm(total=num_frames, desc=f'Frame generation: {runString}', unit='frame') as pbar:
                    for frames_done in pool.imap_unordered(_anim_render_chunk, worker_args):
                        pbar.update(frames_done)

            save_path = Path(plot_dir) / plotname_mp4
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            ffmpeg_bin = animation.FFMpegWriter.bin_path()
            ffmpeg_cmd = [ffmpeg_bin, '-y',
                '-framerate', str(fps),
                '-i', os.path.join(frame_dir, 'frame_%06d.png'),
                '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-crf', '18', save_path]
            subprocess.run(ffmpeg_cmd, check=True, capture_output=True)

            log.info('OUTPUT PLOT: {} (parallel, steps_per_frame={}, fps={})'.format(plotname_mp4, steps_per_frame, fps))
        except subprocess.CalledProcessError as e:
            if isinstance(e.stderr, bytes):
                stderr = e.stderr.decode('utf-8', errors='replace').strip()
            else:
                stderr = str(e.stderr).strip() if e.stderr else 'ffmpeg produced no stderr output.'
            log.warning(f'boris_plotTraceAnim parallel path failed ({e}); ffmpeg stderr: {stderr}; falling back to serial.')
            parallel = False   # fall through to serial below
        except Exception as e:
            log.warning(f'boris_plotTraceAnim parallel path failed ({e}); falling back to serial.')
            parallel = False   # fall through to serial below
        finally:
            shutil.rmtree(frame_dir, ignore_errors=True)
        if parallel:
            return

    ## ── SERIAL PATH (FuncAnimation) ──────────────────────────────────────────
    fig = plt.figure(figsize=figsize, dpi=render_dpi)
    ax = _setup_trace_anim_axes(fig, b_hidra.R0, b_hidra.a, style_config=style_config)
    _attach_trace_artists(ax, trace_entries, linewidth, line_alpha, trail_length, markersize)

    def update_lines(num):
        return _update_trace_artists(num, trace_entries, steps_per_frame, stride,
                                     line_window, trail_length, trail_alphas)

    ani = animation.FuncAnimation(
        fig, update_lines, frames=num_frames, interval=interval, blit=True)

    try:
        writer = animation.FFMpegWriter(fps=fps, bitrate=-1)
        save_path = Path(plot_dir) / plotname_mp4
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        ani.save(save_path, writer=writer)
        log.info('OUTPUT PLOT: {} (serial, steps_per_frame={}, fps={})'.format(
            plotname_mp4, steps_per_frame, fps))
    except Exception:
        log.warning('FFMpeg not available; falling back to GIF (fps capped at ~50).')
        writer = animation.PillowWriter(fps=fps)
        save_path = Path(plot_dir) / plotname_gif
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        ani.save(save_path, writer=writer)
        log.info('OUTPUT PLOT: {} (serial GIF, steps_per_frame={}, fps={})'.format(
            plotname_gif, steps_per_frame, fps))
    plt.close()
