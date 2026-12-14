"""Experimental clockwise-phi Poincaré tracing on the geometric toroidal mesh."""

import math

import numpy as np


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
        self.sign = 0
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            br = mesh.Bx * np.cos(phi) - mesh.By * np.sin(phi)
            bp = -mesh.Bx * np.sin(phi) - mesh.By * np.cos(phi)
            bz = mesh.Bz + ez
            # Reject ill-conditioned denominators relative to the mesh field
            # scale, including cancellations between the coils and error field.
            scale = np.max([np.abs(b).max() for b in (br, bp, bz)])
            threshold = math.sqrt(np.finfo(np.float64).eps) * max(scale, abs(ex), abs(ey), abs(ez))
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
                factor = radius / bphi
                self.fr[..., section] = factor * (br + ex * np.cos(angle) - ey * np.sin(angle))
                self.fz[..., section] = factor * bz

    def rhs(self, phi, rz):
        """Share Mesh.interpField's eight opposite-volume weights between ratios."""
        dr = float(rz[0]) - self.R0
        z = float(rz[1])
        rho = math.hypot(dr, z)
        theta = math.atan2(z, dr) % math.tau if rho else 0.
        i, u = divmod(rho, self.dr)
        j, v = divmod(theta, self.dtheta)
        k, w = divmod(phi % self.period, self.dphi)
        i, j, k = int(i), int(j) % self.ntheta, int(k) % self.nphi
        # Match the Cartesian mesh at the wall and for trial steps outside it.
        if rho > self.a:
            i = self.nr - 2
        elif rho == self.a or i >= self.nr - 1:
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
