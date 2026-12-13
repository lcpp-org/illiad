"""Numerical diagnostics of full-orbit ion transport."""

import numpy as np

from ._wall_display import histogram_phi_deg, histogram_theta_deg
from .utilities.coordtrans import XYZ_to_RTP_many, RTP_XYZ_JAC
from .utilities.physical_constants import JOULES_PER_EV


def impact_diagnostics(wall_xyz, wall_velocity, last_inside_step, mass_kg, major_radius):
    """Legacy seven-row wall array and aligned energy, normal and toroidal angles."""
    rtp = XYZ_to_RTP_many(wall_xyz, major_radius)
    wall = np.vstack((rtp.T, wall_velocity.T, last_inside_step))
    speed = np.linalg.norm(wall_velocity, axis=1)
    energy = 0.5 * mass_kg * speed**2 / JOULES_PER_EV
    direction = np.divide(wall_velocity, speed[:, None], where=speed[:, None] > 0,
                          out=np.full_like(wall_velocity, np.nan))

    def angles(basis_vector):
        unit = np.array([RTP_XYZ_JAC(point, basis_vector, form="rtp2xyz") for point in rtp]).reshape(-1, 3)
        return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", direction, unit), -1, 1)))

    return wall, energy, angles([1, 0, 0]), angles([0, 0, 1])


def deposition_histogram(wall):
    """Return raw (theta, phi) impact counts and the historical histogram bin edges."""
    phi = histogram_phi_deg(np.degrees(wall[2]))
    theta = histogram_theta_deg(wall[1])
    counts, phi_edges, theta_edges = np.histogram2d(
        phi, theta, bins=(np.arange(361), np.arange(-180, 181, 2)))
    return counts.T.astype(np.int64), phi_edges, theta_edges


def tracked_impact_steps(particle_ids, impact_ids, impact_steps):
    """Align impact steps to trace columns by particle ID.

    A saved marker is active while its saved step is less than the returned
    value. Survivors use the maximum int64 value so final samples stay active.
    """
    stops = np.full(np.shape(particle_ids), np.iinfo(np.int64).max, dtype=np.int64)
    hits = dict(zip(impact_ids, impact_steps, strict=True))
    for column, particle_id in enumerate(particle_ids):
        if particle_id in hits:
            stops[column] = hits[particle_id]
    return stops


def trajectory_history_lengths(saved_steps, stop_steps):
    """Include the first terminal sample, including when a stride spans the impact."""
    return np.minimum(np.searchsorted(saved_steps, stop_steps, side="left") + 1, len(saved_steps))


def residence_time(fraction, dt):
    """Trapezoidal survival integral and the legacy exponential tail estimate (seconds)."""
    residence = dt * float(np.sum((fraction[1:] + fraction[:-1]) * 0.5))
    span = min(100, len(fraction) - 1)
    correction = slope = 0.0
    if span and 0 < fraction[-1] < fraction[-1-span]:
        slope = min(np.log(fraction[-1] / fraction[-1-span]) / (span * dt), -0.1)
        correction = -float(fraction[-1]) / slope
    return residence, correction, slope
