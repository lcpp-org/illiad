"""Ion-neutral and ion-ion collision operators."""

import math

import torch

## SOME PHYSICAL CONSTANTS
kg_per_amu = 1.660_539_068E-27
kboltz = 1.602_176_634E-19 # Joules/eV
eps0 = 8.854_187_8128E-12
sqrt_pi = math.sqrt(math.pi)
Li_mass = 6.941 #amu
He_mass = 4.002602 #amu

class Collisions:
    def langevin(self, v, *, dt, n_gas=3e18, sigma_mt=1e-19,
                 kbTgasqMi=(kboltz * 0.025) / (He_mass * kg_per_amu)):
        """Relax velocities in a stationary neutral gas over dt seconds.

        The momentum transfer cross-section is constant. kbTgasqMi is the
        neutral thermal variance per velocity component in (m/s)^2.
        """
        v_mag = torch.linalg.norm(v, axis=-1)
        nu = n_gas * sigma_mt * v_mag
        alpha = torch.exp(-nu * dt)
        sigma = torch.sqrt(kbTgasqMi * (1.0 - alpha**2))
        eta = torch.randn_like(v)
        return v * alpha[:, None] + sigma[:, None] * eta

    def chandrasekhar_psi(self, x):
        """Stable Chandrasekhar function psi(x) for Coulomb FP rates."""

        x = torch.clamp(x, min=0.0)
        sqrt_x = torch.sqrt(x)

        psi_direct = torch.erf(sqrt_x) - (2.0 / sqrt_pi) * sqrt_x * torch.exp(-x)
        psi_series = (
            4.0 / (3.0 * sqrt_pi)
            * x * sqrt_x
            * (1.0 - 3.0 * x / 5.0 + 3.0 * x * x / 14.0 - x * x * x / 18.0)
        )

        return torch.where(x < 1.0e-3, psi_series, psi_direct)

    def chandrasekhar_psi_prime(self, x):
        """Derivative psi'(x) for Coulomb FP rates."""

        x = torch.clamp(x, min=0.0)
        return (2.0 / sqrt_pi) * torch.sqrt(x) * torch.exp(-x)

    def coulomb_fp_rates_li_he(
        self,
        w,
        n_b,
        T_b_eV,
        lnLambda=10.0,
        Z_a=1.0,
        Z_b=1.0,
        m_a_amu=Li_mass,
        m_b_amu=He_mass,
        w_floor=1.0e-30,
        x_floor=1.0e-30,
    ):
        """Coulomb FP rates for Li test ions on a Maxwellian helium background.

        Parameters:
            -w (torch.Tensor): Relative velocity v_Li - u_He, shape (..., 3), in m/s.
            -n_b (torch.Tensor or float): Background helium ion density in m^-3.
            -T_b_eV (torch.Tensor or float): Background helium ion temperature in eV.
            -lnLambda (torch.Tensor or float): Coulomb logarithm.
            -Z_a (float): Test ion charge state.
            -Z_b (float): Background helium charge state.
            -m_a_amu (float): Test ion mass in amu.
            -m_b_amu (float): Background ion mass in amu.
        Returns:
            -nu_s, nu_perp, nu_parallel (torch.Tensor): FP rates in s^-1.
        """

        dtype = w.dtype
        device = w.device

        n_b = torch.as_tensor(n_b, dtype=dtype, device=device)
        T_b_eV = torch.as_tensor(T_b_eV, dtype=dtype, device=device)
        lnLambda = torch.as_tensor(lnLambda, dtype=dtype, device=device)

        m_a = m_a_amu * kg_per_amu
        m_b = m_b_amu * kg_per_amu

        w2 = torch.sum(w * w, dim=-1)
        wmag = torch.sqrt(torch.clamp(w2, min=w_floor * w_floor))

        kT_b = kboltz * T_b_eV
        x = m_b * w2 / (2.0 * kT_b)
        x_safe = torch.clamp(x, min=x_floor)

        psi = self.chandrasekhar_psi(x_safe)
        psi_prime = self.chandrasekhar_psi_prime(x_safe)

        prefactor = (
            n_b
            * (Z_a * Z_b * kboltz**2)**2
            * lnLambda
            / (4.0 * math.pi * eps0**2 * m_a**2)
        )
        nu0 = prefactor / (wmag**3)

        nu_s = (1.0 + m_a / m_b) * psi * nu0
        nu_perp = 2.0 * ((1.0 - 1.0 / (2.0 * x_safe)) * psi + psi_prime) * nu0
        nu_parallel = (psi / x_safe) * nu0

        nu_s = torch.clamp(nu_s, min=0.0)
        nu_perp = torch.clamp(nu_perp, min=0.0)
        nu_parallel = torch.clamp(nu_parallel, min=0.0)

        return nu_s, nu_perp, nu_parallel

    def fokker_planck(self, v, n_e=1e18, Ti_ev=2.0, *, dt, lnLambda=10.0, u_b=None,
                      Z_a=1.0, Z_b=1.0, m_a_amu=Li_mass, m_b_amu=He_mass, w_small=1.0e-6):
        """Apply Li-He Coulomb drag and diffusion over dt seconds.

        v is the test-ion velocity in m/s, n_e the helium-ion density in
        m^-3, Ti_ev the helium-ion temperature in eV, and u_b the optional
        background flow in m/s. The default background is at rest.
        """
        if u_b is None:
            u_b = torch.zeros_like(v)
        else:
            u_b = torch.as_tensor(u_b, dtype=v.dtype, device=v.device)

        w = v - u_b
        w2 = torch.sum(w * w, dim=-1, keepdim=True)
        wmag = torch.sqrt(torch.clamp(w2, min=w_small * w_small))

        nu_s, nu_perp, nu_parallel = self.coulomb_fp_rates_li_he(
            w,
            n_e,
            Ti_ev,
            lnLambda=lnLambda,
            Z_a=Z_a,
            Z_b=Z_b,
            m_a_amu=m_a_amu,
            m_b_amu=m_b_amu,
        )

        nu_s = nu_s[:, None]
        nu_perp = nu_perp[:, None]
        nu_parallel = nu_parallel[:, None]

        w_hat = w / wmag
        eta = torch.randn_like(v)
        eta_parallel = torch.sum(eta * w_hat, dim=-1, keepdim=True)
        eta_perp = eta - eta_parallel * w_hat

        var_parallel = torch.clamp(nu_parallel * w2 * dt, min=0.0)
        var_perp_each = torch.clamp(0.5 * nu_perp * w2 * dt, min=0.0)

        dw_drag = -nu_s * w * dt
        dw_parallel = torch.sqrt(var_parallel) * eta_parallel * w_hat
        dw_perp = torch.sqrt(var_perp_each) * eta_perp

        return u_b + w + dw_drag + dw_parallel + dw_perp
