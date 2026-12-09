from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING
from tqdm import tqdm
import numpy as np

from .collisions import Collisions, coulomb_factors
from .utilities.physical_constants import ELEMENTARY_CHARGE, JOULES_PER_EV, KG_PER_AMU, get_species_mass_amu

if TYPE_CHECKING:
    import torch


@dataclass
class BorisHistory:
    wall_xyz: np.ndarray | torch.Tensor
    wall_velocity: np.ndarray | torch.Tensor
    last_inside_step: np.ndarray | torch.Tensor
    impact_ids: np.ndarray | torch.Tensor
    positions: np.ndarray | torch.Tensor
    velocities: np.ndarray | torch.Tensor | None
    saved_steps: list[int]
    updates: int


def _magnetic_rotation(magnetic_field, qh_over_2m):
    """Build Boris rotation coefficients for the signed duration h."""
    import torch

    t0 = magnetic_field * qh_over_2m[:, None]
    alpha = torch.linalg.vector_norm(t0, dim=-1, keepdim=True)
    nonzero = alpha != 0
    divisor = torch.where(nonzero, alpha, 1.0)
    t = t0 * torch.where(nonzero, torch.tan(alpha) / divisor, 1.0)
    s = 2 * t / (1 + t.square().sum(dim=-1, keepdim=True))
    return t, s


def _rotate_velocity(velocity, t, s):
    import torch

    vprime = velocity + torch.linalg.cross(velocity, t)
    return velocity + torch.linalg.cross(vprime, s)


class Boris(Collisions):
    """Full-orbit Boris ion transport with optional mid-push collisions."""
    def __init__(self, *, logger=None):
        self.log = logger or logging.getLogger(__name__)

    def setConditions(self, ion_list, *, dt=1e-8, tmax=1e-3, T_gas_eV=0.025,
                      T_b_eV=2.0, n_gas=3e18, m_gas_amu=get_species_mass_amu("He"),
                      Z_b=1, max_time_levels=None):
        """Set prepared ions, time levels and background collision parameters.

        Args:
            ion_list (list): Prepared ions for this run.
            dt (float, optional): Time step for the simulation. Defaults to 1e-8.
            tmax (float, optional): Maximum time for the simulation. Defaults to 1e-3.
            n_gas (float, optional): Neutral gas density for neutral collision models.
            m_gas_amu (float, optional): Shared background neutral and ion mass in amu.
            T_b_eV (float, optional): Background ion temperature in eV.
            Z_b (int, optional): Background ion charge state.

        Returns:
            None
        """
        self.ion_list = ion_list
        self.dt = dt
        self.tmax = tmax
        self.nsteps = int(tmax // dt) + 1 if max_time_levels is None else max_time_levels

        self.T_gas_eV = T_gas_eV # eV, room temperature
        self.m_gas_amu = m_gas_amu #amu, background gas mass
        self.T_b_eV = T_b_eV
        self.Z_b = Z_b
        self.n_gas = n_gas

    def integrate(self, ions, Bfield, Efield=None, ion_density=None, trace_IDs=(), trace_stride=1,
                  ion_neutral_collisions=None, ion_ion_collisions=None, *,
                  max_saved_levels=None, save_velocities=True):
        """Advance prepared ions and retain only requested particle histories on the mesh device.

        Position samples are at integer steps. The launch velocity is at time zero.
        Subsequent velocities are the staggered velocities used for that position update.
        ion_density is a mesh or scalar background ion number density in m^-3.
        """
        import torch

        device = Bfield.B.device
        try:
            trace_stride = int(trace_stride)
        except (TypeError, ValueError) as exc:
            raise ValueError('trace_stride must be a positive integer') from exc
        if trace_stride < 1:
            raise ValueError('trace_stride must be a positive integer')

        log = self.log
        log.info('Starting integration of %d particles', len(ions))

        if ion_neutral_collisions not in (None, "langevin"):
            raise ValueError(f"Unknown ion-neutral collisions option {ion_neutral_collisions!r}.")
        if ion_ion_collisions not in (None, "fokker_planck"):
            raise ValueError(f"Unknown ion-ion collisions option {ion_ion_collisions!r}.")
        if ion_neutral_collisions:
            log.info("Ion-neutral collision model: %s", ion_neutral_collisions)
        if ion_ion_collisions:
            log.info("Ion-ion collision model: %s", ion_ion_collisions)
        collisions_enabled = ion_neutral_collisions or ion_ion_collisions
        rotation_fraction = 0.5 if collisions_enabled else 1.0

        t_startInd = perf_counter()
        Nparticles = len(ions)
        if ion_ion_collisions:
            if ion_density is None:
                raise ValueError("Ion-ion collisions require background ion density")
            mass, charge = ions[0].mass, ions[0].charge
            if any(ion.mass != mass or ion.charge != charge for ion in ions):
                raise ValueError("Ion-ion collisions require test ions with the same mass and charge")
            factors = coulomb_factors(T_b_eV=self.T_b_eV, Z_a=charge / ELEMENTARY_CHARGE,
                                      Z_b=self.Z_b, m_a_kg=mass, m_b_kg=self.m_gas_amu * KG_PER_AMU)
        density_mesh = hasattr(ion_density, "return_scalars")
        if max_saved_levels is None:
            max_saved_levels = 1 + (self.nsteps - 1 + trace_stride - 1) // trace_stride
        tracked = torch.as_tensor(trace_IDs, dtype=torch.long, device=device)
        trace_output = torch.empty((max_saved_levels, len(tracked), 3), dtype=torch.float64, device=device)
        velocity_output = torch.empty_like(trace_output) if save_velocities else None
        saved_steps = [0]
        final_step = 0
        with torch.no_grad():
            maxStep = torch.zeros(Nparticles, dtype=torch.int, device=device)
            qdt2m = torch.tensor([ion.charge_mass_ratio * self.dt / 2 for ion in ions], dtype=torch.float64, device=device)
            neutral_variance = (JOULES_PER_EV * self.T_gas_eV / (self.m_gas_amu * KG_PER_AMU)
                                if ion_neutral_collisions else None)

            v_k = torch.as_tensor(np.array([ion.vel0_XYZ for ion in ions]), dtype=torch.float64, device=device)

            pos_k = torch.as_tensor(np.array([ion.pos0_XYZ for ion in ions]), dtype=torch.float64, device=device)

            trace_output[0] = pos_k[tracked]
            if save_velocities:
                velocity_output[0] = v_k[tracked]

            # Initialize v(-dt/2) from the supplied v(0) with a backward Boris half-step.
            if self.nsteps > 1:
                half_qdt2m = -0.5 * qdt2m
                kick = (Efield.interpField(pos_k) * half_qdt2m).T if Efield is not None else 0.0
                Bvec = Bfield.interpField(pos_k).T
                t, s = _magnetic_rotation(Bvec, half_qdt2m)
                v_k = _rotate_velocity(v_k + kick, t, s) + kick

            r_k = torch.hypot(torch.hypot(pos_k[:, 0], pos_k[:, 1]) - Bfield.R0, pos_k[:, 2])
            running = torch.arange(0, Nparticles, 1, dtype=torch.int, device=device)

            with tqdm(range(1, self.nsteps), desc="Boris", unit="step", disable=None) as pbar:
                for k in pbar:
                    final_step = k
                    pos_active = pos_k[running]
                    qdt2m_active = qdt2m[running]
                    v_k_active = v_k[running]

                    actv_weights, actv_corner_indices, actv_ph_localN = Bfield.get_weights(pos_active)
                    b_vecs_active = Bfield.return_vecs(actv_weights, actv_corner_indices, actv_ph_localN)
                    full_phi_corner_indices = None
                    if Efield is not None or (ion_ion_collisions and density_mesh):
                        sector = torch.remainder(actv_ph_localN.to(torch.long), Bfield.periodicity[2])
                        phi_offset = sector.unsqueeze(0) * Bfield.nphi
                        full_phi_corner_indices = torch.stack([
                            actv_corner_indices[0],
                            actv_corner_indices[1],
                            actv_corner_indices[2] + phi_offset,
                        ])

                    if Efield is not None:
                        e_vecs_active = Efield.return_vecs(actv_weights, full_phi_corner_indices, ph_localN=None)
                        Evec_active = (e_vecs_active * qdt2m_active).T
                    else:
                        Evec_active = 0.0

                    if ion_ion_collisions:
                        n_b = (ion_density.return_scalars(actv_weights, full_phi_corner_indices)
                               if density_mesh else ion_density)

                    t, s = _magnetic_rotation(b_vecs_active.T, rotation_fraction * qdt2m_active)
                    v_k_active = _rotate_velocity(v_k_active + Evec_active, t, s)

                    # With collisions, the first rotation covers only half of the push.
                    if collisions_enabled:
                        if ion_neutral_collisions:
                            v_k_active = self.langevin(
                                v_k_active, dt=self.dt, n_gas=self.n_gas,
                                neutral_velocity_variance=neutral_variance,
                            )
                        if ion_ion_collisions:
                            v_k_active = self.fokker_planck(v_k_active, n_b, dt=self.dt, factors=factors)
                        v_k_active = _rotate_velocity(v_k_active, t, s)

                    v_k_active = v_k_active + Evec_active
                    pos_active += v_k_active * self.dt

                    # Update particle positions and velocities
                    pos_k[running] = pos_active
                    v_k[running] = v_k_active

                    r_k = torch.hypot(torch.hypot(pos_k[:, 0], pos_k[:, 1]) - Bfield.R0, pos_k[:, 2])
                    running = torch.where(r_k < Bfield.a)[0]

                    maxStep[running] = k  # Last step inside the vessel (legacy wall-output convention).

                    if k % trace_stride == 0:
                        trace_output[len(saved_steps)] = pos_k[tracked]
                        if save_velocities:
                            velocity_output[len(saved_steps)] = v_k[tracked]
                        saved_steps.append(k)

                    Nrunning = running.size(0)
                    if Nrunning == 0:
                        log.info('All particles terminated at step {}'.format(k))
                        break

                    pbar.set_postfix({'#Particles running': Nrunning}, refresh=False)


            if not (torch.isfinite(r_k).all() & torch.isfinite(v_k).all()):
                raise FloatingPointError("Nonfinite particle state after Boris integration")
            terminated = torch.where(r_k >= Bfield.a)[0]
            # Save the terminal point once even if it falls between stride samples.
            if saved_steps[-1] != final_step:
                trace_output[len(saved_steps)] = pos_k[tracked]
                if save_velocities:
                    velocity_output[len(saved_steps)] = v_k[tracked]
                saved_steps.append(final_step)

        t_stopInd = perf_counter()
        elapsed_timeInd = t_stopInd - t_startInd
        min_, sec_ = divmod(elapsed_timeInd, 60)
        hr_, min_ = divmod(min_, 60)

        log.info(
            'ELAPSED TIME({} Particles): {:02.0f}H:{:02.0f}M:{:02.3f}S'.format(
                Nparticles, hr_, min_, sec_
            )
        )

        return BorisHistory(pos_k[terminated], v_k[terminated], maxStep, terminated,
                            trace_output[:len(saved_steps)],
                            velocity_output[:len(saved_steps)] if save_velocities else None,
                            saved_steps, final_step)
