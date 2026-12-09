"""Ion-neutral and ion-ion collision operators."""

import math
from typing import NamedTuple

from .utilities.physical_constants import ELEMENTARY_CHARGE, JOULES_PER_EV, VACUUM_PERMITTIVITY

_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_PSI_SERIES_AT_ZERO = 4.0 / (3.0 * math.sqrt(math.pi))


class CoulombFactors(NamedTuple):
    """Run-constant factors for a single test species and Maxwellian ion bath."""

    thermal_speed: float
    drag_per_density: float
    diffusion_per_density: float


def coulomb_factors(*, T_b_eV, Z_a, Z_b, m_a_kg, m_b_kg, lnLambda=10.0):
    """Prepare Coulomb factors from masses in kg and a bath temperature in eV."""
    thermal_speed = math.sqrt(2.0 * JOULES_PER_EV * T_b_eV / m_b_kg)
    interaction = Z_a * Z_b * ELEMENTARY_CHARGE**2 / (VACUUM_PERMITTIVITY * m_a_kg)
    prefactor_per_density = interaction**2 * lnLambda / (4.0 * math.pi)
    return CoulombFactors(
        thermal_speed,
        prefactor_per_density * (1.0 + m_a_kg / m_b_kg) / thermal_speed**3,
        prefactor_per_density / thermal_speed,
    )


class Collisions:
    def langevin(self, v, *, dt, n_gas, neutral_velocity_variance, sigma_mt=1e-19):
        """Apply approximate stochastic relaxation in a stationary neutral gas.

        The momentum transfer cross-section is constant. neutral_velocity_variance
        is the neutral thermal variance per component in (m/s)^2.
        """
        import torch

        v_mag = torch.linalg.norm(v, axis=-1)
        nu = n_gas * sigma_mt * v_mag
        alpha = torch.exp(-nu * dt)
        sigma = torch.sqrt(neutral_velocity_variance * (1.0 - alpha**2))
        eta = torch.randn_like(v)
        return v * alpha[:, None] + sigma[:, None] * eta

    def coulomb_fp_coefficients(self, speed, n_b, *, factors):
        """Return drag (s^-1), parallel and per-component transverse variance rates.

        speed is relative to the ion bath in m/s and n_b is its number density
        in m^-3. The variance rates are in (m/s)^2 per second.
        """
        import torch

        x = (speed / factors.thermal_speed).square()
        # Balance cancellation O(eps/x) against the omitted series term x^4/88.
        cutoff = 1.0e-3 if speed.dtype == torch.float64 else 0.04
        x_series = x.clamp_max(cutoff)
        x_direct = x.clamp_min(cutoff)
        root = torch.sqrt(x_direct)
        exp_term = _TWO_OVER_SQRT_PI * torch.exp(-x)
        direct = (torch.erf(root) - root * exp_term) / (x_direct * root)
        series = _PSI_SERIES_AT_ZERO * (
            1.0 + x_series * (-3.0 / 5.0 + x_series * (3.0 / 14.0 - x_series / 18.0))
        )
        regular_psi = torch.where(x < cutoff, series, direct)

        n_b = torch.as_tensor(n_b, dtype=speed.dtype, device=speed.device)
        nu_s = (n_b * factors.drag_per_density) * regular_psi
        diffusion_scale = n_b * factors.diffusion_per_density
        d_parallel = diffusion_scale * regular_psi
        d_perp = diffusion_scale * ((x - 0.5) * regular_psi + exp_term)
        return nu_s, d_parallel, d_perp

    def fokker_planck(self, v, n_b, *, dt, factors, u_b=None):
        """Advance a batch of test ions in a Maxwellian bath of density n_b (m^-3).

        v and the optional background flow u_b are Cartesian velocities in m/s.
        factors are prepared with coulomb_factors.
        """
        import torch

        w = v if u_b is None else v - torch.as_tensor(u_b, dtype=v.dtype, device=v.device)
        speed = torch.linalg.vector_norm(w, dim=-1)
        nu_s, d_parallel, d_perp = self.coulomb_fp_coefficients(speed, n_b, factors=factors)

        direction = w / torch.where(speed > 0, speed, 1.0)[..., None]
        eta = torch.randn_like(w)
        parallel_noise = (eta * direction).sum(dim=-1, keepdim=True) * direction
        parallel_std = torch.sqrt(d_parallel * dt)
        transverse_std = torch.sqrt(d_perp * dt)
        return (v - (nu_s * dt)[..., None] * w + transverse_std[..., None] * eta
                + (parallel_std - transverse_std)[..., None] * parallel_noise)
