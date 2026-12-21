"""Matplotlib figures for magnetic, profile and ion transport diagnostics."""

import logging
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colormaps, colors, patches
from matplotlib.ticker import MaxNLocator
import numpy as np

from ._hidra import RMAJOR_M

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
def boris_plotInitVelocities(init_conds, initial_normals, Rmajor=RMAJOR_M, *, plot_dir=None, logger=None):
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


def _launch_profile(radii, values, detected):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(radii, values, "-o", color=BLUE)
    ax.plot(radii[detected], values[detected], "^", color=ORANGE, markersize=7,
            label=f"Detected LCFS index {detected}")
    ax.set_xlabel("Launch minor radius [m]")
    ax.grid(True, which="both")
    ax.legend()
    return fig, ax


@mpl.rc_context(SCIENTIFIC_STYLE)
def toroidal_turns_figure(radii, turns, detected, launch_phi_deg):
    """Mark the detected LCFS on the Poincaré turn totals."""
    fig, ax = _launch_profile(radii, turns, detected)
    ax.set(title=f"Toroidal turns · launch φ {launch_phi_deg:g}°", ylabel="Toroidal turns")
    return fig


@mpl.rc_context(SCIENTIFIC_STYLE)
def connection_length_figure(radii, lengths, detected, launch_phi_deg):
    """Plot a supplied physical connection-length profile in metres."""
    fig, ax = _launch_profile(radii, lengths, detected)
    ax.set(title=f"Connection lengths · launch φ {launch_phi_deg:g}°", ylabel="Connection length [m]", yscale="log")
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
