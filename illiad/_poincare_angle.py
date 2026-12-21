"""Clockwise-phi Poincaré derivatives on the geometric toroidal mesh."""

import math

import numpy as np
from scipy.optimize import brentq


class AngleField:
    """Node ratios for the two-component (R, Z) ODE, in metres per radian."""

    def __init__(self, mesh):
        if tuple(mesh.periodicity[:2]) != (0, 1) or mesh.periodicity[2] < 1 or mesh.R0 <= mesh.a:
            raise ValueError("Toroidal-angle tracing requires a periodic torus with R0 > a")
        self.R0, self.a = mesh.R0, mesh.a
        self.dr, self.dtheta, self.dphi = mesh.dr, mesh.dtheta, mesh.dphi
        self.nr, self.ntheta = mesh.nr, mesh.ntheta
        theta = np.arange(1, mesh.ntheta + 1) * mesh.dtheta
        self.cos_theta = np.cos(theta)
        rho = np.arange(mesh.nr) * mesh.dr
        radius = mesh.R0 + rho[:, None, None] * self.cos_theta[None, :, None]
        phi = np.arange(1, mesh.nphi + 1) * mesh.dphi

        # e_R = (cos phi, -sin phi, 0), e_phi = (-sin phi, -cos phi, 0).
        # The coil field co-rotates with its sector. A horizontal laboratory
        # error does not, so only in that case store all physical sectors.
        ex, ey, ez = mesh.err_adder if mesh.errField else (0., 0., 0.)
        sectors = int(mesh.periodicity[2]) if ex or ey else 1
        self.period = mesh.phi_max * sectors
        self.nphi = mesh.nphi * sectors
        self.fr = np.empty((mesh.nr, mesh.ntheta, self.nphi), dtype=np.float64)
        self.fz = np.empty_like(self.fr)
        # Test the projected field explicitly, including nonfinite inputs.
        with np.errstate(invalid="ignore", over="ignore"):
            br = mesh.Bx * np.cos(phi) - mesh.By * np.sin(phi)
            bp = -mesh.Bx * np.sin(phi) - mesh.By * np.cos(phi)
            bz = mesh.Bz + ez
        # Reject ill-conditioned denominators relative to the mesh field
        # scale, including cancellations between the coils and error field.
        scale = np.max([np.abs(b).max() for b in (br, bp, bz, ex, ey, ez)])
        threshold = math.sqrt(np.finfo(np.float64).eps) * scale
        self.sign = 0
        self.max_speed = 0.
        for sector in range(sectors):
            angle = phi + sector * mesh.phi_max
            bphi = bp - ex * np.sin(angle) - ey * np.cos(angle)
            low, high = bphi.min(), bphi.max()
            if not np.isfinite([low, high, scale]).all() or np.abs(bphi).min() <= threshold:
                raise ValueError(f"Nonfinite or near-zero B_phi in sector {sector} "
                                 f"(|B_phi| must exceed {threshold:g} T)")
            sign = 1 if low > 0 else -1
            if low < 0 < high or (self.sign and sign != self.sign):
                raise ValueError("B_phi changes sign across the tracing mesh")
            self.sign = sign
            section = slice(sector * mesh.nphi, (sector + 1) * mesh.nphi)
            self.fr[..., section] = radius * ((br + ex * np.cos(angle) - ey * np.sin(angle)) / bphi)
            self.fz[..., section] = radius * (bz / bphi)
            # The interpolated velocity is a convex combination of nodal velocities.
            self.max_speed = max(self.max_speed, np.hypot(self.fr[..., section], self.fz[..., section]).max())

    def rhs(self, phi, rz):
        """Share Mesh.interpField's eight opposite-volume weights between ratios."""
        dr = float(rz[0]) - self.R0
        z = float(rz[1])
        # Extend the wall value continuously for trial steps beyond the vessel.
        rho = min(math.hypot(dr, z), self.a)
        theta = math.atan2(z, dr) % math.tau if rho else 0.
        i, u = divmod(rho, self.dr)
        j, v = divmod(theta, self.dtheta)
        k, w = divmod(phi % self.period, self.dphi)
        i, j, k = int(i), int(j) % self.ntheta, int(k) % self.nphi
        if rho == self.a or i >= self.nr - 1:
            i, u = self.nr - 2, self.dr

        r0 = i * self.dr
        lower = (r0 + .5 * u) * u
        upper = (rho + .5 * (self.dr - u)) * (self.dr - u)
        c0, c1 = math.cos(theta), float(self.cos_theta[j])
        a = (self.R0 + r0 * c1) * lower * v
        b = (self.R0 + rho * c1) * upper * v
        c = (self.R0 + r0 * c0) * lower * (self.dtheta - v)
        d = (self.R0 + rho * c0) * upper * (self.dtheta - v)
        norm = 1. / ((a + b + c + d) * self.dphi)

        # Angular nodes run from one step to the sector end, so -1 wraps.
        def interpolate(f):
            hi = (a * f[i+1, j, k] + b * f[i, j, k]
                  + c * f[i+1, j-1, k] + d * f[i, j-1, k])
            lo = (a * f[i+1, j, k-1] + b * f[i, j, k-1]
                  + c * f[i+1, j-1, k-1] + d * f[i, j-1, k-1])
            return (w * hi + (self.dphi - w) * lo) * norm

        return interpolate(self.fr), interpolate(self.fz)


def first_wall(solution, field, tolerance, *, previous_steps, step_error):
    """Find the earliest exit, including excursions hidden inside an accepted step."""
    phi = solution.t
    radius, height = solution.y
    gaps = field.a - np.hypot(radius - field.R0, height)
    # An exit and return must cover at least the sum of the endpoint gaps.
    # Use the mesh speed bound to skip steps safely away from the wall.
    reach = field.max_speed * np.abs(np.diff(phi))
    candidates = np.flatnonzero(gaps[:-1] + gaps[1:] <= reach + 2*tolerance)

    def gap(angle):
        r, z = solution.sol(angle)
        return field.a - np.hypot(r - field.R0, z)

    for i in candidates:
        start, stop = phi[i:i+2]
        if start == stop:  # Terminal event at launch.
            return start
        # At a turning point the sign of a tiny clearance can be dominated
        # by truncation error. Use root-sum-square local error scales as a
        # warning threshold, never as a wall displacement or an error bound.
        grazing = max(tolerance, step_error * math.sqrt(previous_steps + i + 1))

        # On a single step the supported solve_ivp dense outputs are polynomials
        # of degree <= 12 (LSODA). Squared minor radius therefore has degree
        # <= 24. Partition at its extrema, in trace order even for decreasing phi.
        def squared_distance(x):
            r, z = solution.sol(start + (x + 1) * (stop - start) / 2)
            return (r - field.R0)**2 + z**2 - field.a**2

        polynomial = np.polynomial.Chebyshev.interpolate(squared_distance, 24)
        if polynomial.coef[0] + np.abs(polynomial.coef[1:]).sum() < -2*field.a*grazing:
            continue  # |T_k(x)| <= 1 on [-1, 1].
        roots = polynomial.deriv().roots()
        extrema = np.sort(roots.real[np.isreal(roots) & (np.abs(roots.real) < 1)])
        left = start
        for right in np.r_[start + (extrema + 1) * (stop - start) / 2, stop]:
            clearance = gap(right)
            # A peak may also fall on the join between two dense polynomials.
            at_peak = (right != stop or
                       (i+2 < len(phi) and gaps[i] > gaps[i+1] <= gaps[i+2]))
            if at_peak and abs(clearance) <= grazing:
                raise RuntimeError(f"Unresolved grazing wall contact at phi={right:g} rad "
                                   f"(gap {clearance:g} m, uncertainty scale {grazing:g} m). "
                                   "Refine the integration tolerances and maximum step.")
            if clearance < 0:
                if gap(left) <= 0:  # Launch on the wall.
                    return left
                return brentq(gap, left, right, xtol=np.finfo(float).eps)
            left = right

    if solution.status == 1:
        return solution.t_events[0][0]
    if gaps[-1] <= tolerance and gaps[-1] < gaps[-2]:
        return phi[-1]  # Outward arrival at a block or prescribed endpoint.
    return None
