"""Bounded Warp tallies of transparent computational-phi plane crossings."""

import numpy as np
import warp as wp

from .mesh.warp_mesh import minor_radius
from .utilities.physical_constants import JOULES_PER_EV


PLANE_TOLERANCE_M = 1e-14


@wp.struct
class PlaneTallies:
    normals: wp.array(dtype=wp.vec3d)
    energy_factor: wp.array(dtype=wp.float64)
    counts: wp.array4d(dtype=wp.int64)
    energy: wp.array4d(dtype=wp.float64)
    dr: wp.float64
    dtheta: wp.float64
    steps_per_bin: wp.float64
    nr: int
    ntheta: int


@wp.func
def _wall_derivative(x: wp.vec3d, d: wp.vec3d, t: wp.float64, R0: wp.float64):
    p = x + t * d
    R = wp.length(wp.vec2d(p[0], p[1]))
    return wp.dot(p, d) - R0 * (p[0] * d[0] + p[1] * d[1]) / R


@wp.func
def _inside_wall_prefix(x: wp.vec3d, point: wp.vec3d, R0: wp.float64, a: wp.float64):
    # Both endpoints are checked by the caller. The squared minor radius is
    # convex except where R^3 < R0 * det(x_xy, d_xy)^2 / dot(d,d).
    # Only that concave interval can contain an interior maximum (inner wall).
    d = point - x
    h2 = d[0] * d[0] + d[1] * d[1]
    if h2 == wp.float64(0.0):
        return True
    closest = -(x[0] * d[0] + x[1] * d[1]) / h2
    if closest > wp.float64(0.0) and closest < wp.float64(1.0):
        p = x + closest * d
        if minor_radius(p, R0) >= a:
            return False
    cross = x[0] * d[1] - x[1] * d[0]
    offset2 = cross * cross / h2
    threshold = wp.pow(R0 * cross * cross / wp.dot(d, d), wp.float64(1.0) / wp.float64(3.0))
    if threshold * threshold <= offset2:
        return True
    half_width = wp.sqrt((threshold * threshold - offset2) / h2)
    lo = wp.max(wp.float64(0.0), closest - half_width)
    hi = wp.min(wp.float64(1.0), closest + half_width)
    if lo >= hi or _wall_derivative(x, d, lo, R0) <= wp.float64(0.0) or _wall_derivative(x, d, hi, R0) >= wp.float64(0.0):
        return True
    for _ in range(48):
        mid = (lo + hi) * wp.float64(0.5)
        if _wall_derivative(x, d, mid, R0) > wp.float64(0.0):
            lo = mid
        else:
            hi = mid
    return minor_radius(x + ((lo + hi) * wp.float64(0.5)) * d, R0) < a


@wp.func
def tally_crossings(tallies: PlaneTallies, x: wp.vec3d, end: wp.vec3d, v: wp.vec3d,
                    R0: wp.float64, a: wp.float64, particle: int, step: int):
    for plane in range(tallies.normals.shape[0]):
        normal = tallies.normals[plane]
        s0 = wp.dot(normal, x)
        s1 = wp.dot(normal, end)
        if wp.abs(s0) <= wp.float64(PLANE_TOLERANCE_M):
            continue
        if wp.abs(s1) <= wp.float64(PLANE_TOLERANCE_M):
            s1 = wp.float64(0.0)
        if not ((s0 > wp.float64(0.0) and s1 <= wp.float64(0.0))
                or (s0 < wp.float64(0.0) and s1 >= wp.float64(0.0))):
            continue
        fraction = s0 / (s0 - s1)
        point = x + fraction * (end - x)
        R = point[0] * normal[1] - point[1] * normal[0]
        u = R - R0
        rho = wp.length(wp.vec2d(u, point[2]))
        if R <= wp.float64(0.0) or rho >= a or minor_radius(x, R0) >= a:
            continue
        if not _inside_wall_prefix(x, point, R0, a):
            continue
        theta = wp.atan2(point[2], u)
        if theta < wp.float64(0.0):
            theta += wp.float64(6.283185307179586)
        ir = wp.min(int(rho / tallies.dr), tallies.nr - 1)
        it = wp.min(int(theta / tallies.dtheta), tallies.ntheta - 1)
        time_bin = wp.min(int((wp.float64(step - 1) + fraction) / tallies.steps_per_bin),
                          tallies.counts.shape[1] - 1)
        # phi = -atan2(y,x), so positive phi crosses toward negative signed distance.
        direction = int(s0 < wp.float64(0.0))
        wp.atomic_add(tallies.counts, plane, time_bin, direction, ir * tallies.ntheta + it, wp.int64(1))
        energy = tallies.energy_factor[particle] * wp.dot(v, v)
        wp.atomic_add(tallies.energy, plane, time_bin, direction, ir * tallies.ntheta + it, energy)


class PlaneCrossingHistogram:
    def __init__(self, settings, geometry, ions, steps, device):
        self.angles = np.asarray(settings["PHI_DEG"], dtype=float) % 360
        nr, ntheta, nt = (settings[key] for key in ("NR", "NTHETA", "TIME_BINS"))
        if (self.angles.ndim != 1 or not len(self.angles) or not np.isfinite(self.angles).all()
                or len(np.unique(self.angles)) != len(self.angles)):
            raise ValueError("PLANE_CROSSINGS.PHI_DEG requires unique finite angles modulo 360")
        if not (0 < 2 * len(self.angles) * nt * nr * ntheta < 2**31) or min(nr, ntheta, nt) < 1:
            raise ValueError("PLANE_CROSSINGS histogram dimensions exceed Warp indexing limits")
        self.R0, self.a = geometry.R0, geometry.a
        self.n_particles = len(ions)
        self.rho_edges = np.linspace(0, self.a, nr + 1)
        self.theta_edges = np.linspace(0, 2 * np.pi, ntheta + 1)
        self.step_edges = np.linspace(0, steps, nt + 1)
        phase = np.deg2rad(self.angles)
        normals = np.column_stack((np.sin(phase), np.cos(phase), np.zeros(len(phase))))
        self.tallies = tallies = PlaneTallies()
        tallies.normals = wp.array(normals, dtype=wp.vec3d, device=device)
        tallies.energy_factor = wp.array([0.5 * ion.mass / JOULES_PER_EV for ion in ions],
                                         dtype=wp.float64, device=device)
        shape = (len(self.angles), nt, 2, nr * ntheta)
        tallies.counts = wp.zeros(shape, dtype=wp.int64, device=device)
        tallies.energy = wp.zeros(shape, dtype=wp.float64, device=device)
        tallies.nr, tallies.ntheta = nr, ntheta
        tallies.dr, tallies.dtheta = self.a / nr, 2 * np.pi / ntheta
        tallies.steps_per_bin = steps / nt if steps else 1.0

    def products(self, dt, updates):
        edges = self.step_edges * dt
        observed = np.minimum(edges, updates * dt)
        shape = (*self.tallies.counts.shape[:3], self.tallies.nr, self.tallies.ntheta)
        return dict(
            schema_version=3, phi_deg=self.angles, counts=self.tallies.counts.numpy().reshape(shape),
            energy_sum_eV=self.tallies.energy.numpy().reshape(shape),
            rho_edges_m=self.rho_edges, theta_edges_rad=self.theta_edges,
            cell_area_m2=0.5 * np.diff(self.rho_edges**2)[:, None] * np.diff(self.theta_edges),
            R0_m=self.R0, vessel_radius_m=self.a, dt_s=dt, time_edges_s=edges,
            observation_intervals_s=np.column_stack((observed[:-1], observed[1:])),
            observation_duration_s=updates * dt, n_particles=self.n_particles,
            normalization="unweighted events; per-launch quantities divide by n_particles",
            direction_labels=["increasing_phi", "decreasing_phi"],
            axes=["plane", "time", "direction", "rho", "theta"],
            plane_tolerance_m=PLANE_TOLERANCE_M,
            segment_convention="(start, end]; open vessel interior",
            energy_method="kinetic energy of the Cartesian Boris drift velocity",
        )
