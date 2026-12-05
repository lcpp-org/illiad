import logging
from dataclasses import dataclass
from time import perf_counter
from tqdm import tqdm
import numpy as np

import matplotlib.pyplot as plt

from . import plotting as plotFuncs
plt.rcParams.update({'font.size': 10})
#plt.rcParams.update({'figure.autolayout':True})

import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from .boris_diagnostics import impact_diagnostics
from .collisions import Collisions, kg_per_amu, kboltz


@dataclass
class BorisHistory:
    wall_xyz: torch.Tensor
    wall_velocity: torch.Tensor
    last_inside_step: torch.Tensor
    impact_ids: torch.Tensor
    positions: torch.Tensor
    velocities: torch.Tensor | None
    saved_steps: list[int]
    updates: int


def _boris_velocity(velocity, electric_kick, rotation):
    """Electric half-kick, magnetic rotation, and electric half-kick."""
    vminus = velocity + electric_kick
    vprime = vminus + torch.linalg.cross(vminus, rotation)
    svec = 2 * rotation / (1 + torch.linalg.vector_norm(rotation, dim=-1).square()[:, None])
    return vminus + torch.linalg.cross(vprime, svec) + electric_kick


class Boris(Collisions):
    """Full-orbit Boris ion transport with optional split collision operators."""
    def __init__(self, io_handler=None, anlys_name='Boris', tag=None):
        """Attach the legacy diagnostics when using Boris as a standalone analysis.

        Args:
            io_handler: An object responsible for handling output operations, such as logging and directory creation.
            anlys_name (str, optional): Name of the analysis or subdirectory. Defaults to 'Boris'.
        """

        for name in dir(plotFuncs):
            func = getattr(plotFuncs, name)
            if name.startswith("boris_") and callable(func):
                setattr(self, name.removeprefix("boris_"), func)

        self.IO = io_handler
        self.anlys_name = anlys_name
        self.solver = 'boris_buneman'
        self.tag = tag

    def setConditions(self, ion_list, cond_string="", dt=1e-8, tmax=1e-3, T_gas_eV=0.025, Ti_eV=2.0, n_gas=3e18, n_e=1e18, m_gas_amu=4.002603, *, max_time_levels=None):
        """Set prepared ions, time levels and background collision parameters.

        Args:
            ion_list (list): List of Ion objects containing initial conditions and properties.
            dt (float, optional): Time step for the simulation. Defaults to 1e-8.
            tmax (float, optional): Maximum time for the simulation. Defaults to 1e-3.
            n_gas (float, optional): Neutral gas density for neutral collision models.
            n_e (float, optional): Plasma density for ion-ion collision models.
            m_gas_amu (float, optional): Mass of the background gas species in atomic mass units.

        Returns:
            None
        """
        self.dt = dt
        self.tmax = tmax
        self.nsteps = int(tmax // dt) + 1 if max_time_levels is None else max_time_levels
        self.ion_list = ion_list

        self.T_gas_eV = T_gas_eV # eV, room temperature
        self.m_gas_amu = m_gas_amu #amu, background gas mass
        self.Ti_eV = Ti_eV # eV, ion temperature for ion-ion collision model
        self.m_ion_amu = m_gas_amu  # The linear FP operator uses the background mass.
        self.n_gas = n_gas
        self.n_e = n_e

        self.cond_string = cond_string

    def integrate(self, ions, Bfield, Efield=None, nfield=None, trace_IDs=(), trace_stride=1,
                  freq_corr=False, ion_neutral_collisions=None, ion_ion_collisions=None, *,
                  max_saved_levels=None, save_velocities=True):
        """Advance prepared ions and retain only requested particle histories on the mesh device.

        Position samples are at integer steps. The launch velocity is at time zero.
        Subsequent velocities are the staggered velocities used for that position update.
        """
        try:
            trace_stride = int(trace_stride)
        except (TypeError, ValueError) as exc:
            raise ValueError('trace_stride must be a positive integer') from exc
        if trace_stride < 1:
            raise ValueError('trace_stride must be a positive integer')

        log = self.IO.log if self.IO is not None else logging.getLogger(__name__)
        log.info('Starting integration of %d particles', len(ions))

        ion_neutral_collision_model = self._resolve_ion_neutral_collision_model(ion_neutral_collisions)
        ion_ion_collision_model = self._resolve_ion_ion_collision_model(ion_ion_collisions)
        if ion_neutral_collision_model:
            log.info('Ion-neutral collision model: {}'.format(ion_neutral_collision_model))
        if ion_ion_collision_model:
            log.info('Ion-ion collision model: {}'.format(ion_ion_collision_model))

        t_startInd = perf_counter()
        Nparticles = len(ions)
        if ion_ion_collision_model and nfield is None:
            raise ValueError("Ion-ion collisions require a density field")
        density_mesh = hasattr(nfield, "return_scalars")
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
            kbTgasqMi = ((kboltz * self.T_gas_eV) / (self.m_gas_amu * kg_per_amu)
                         if ion_neutral_collision_model == "langevin" else None)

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
                tvec = Bvec * half_qdt2m[:, None]
                if freq_corr:
                    bmag = torch.linalg.vector_norm(Bvec, dim=-1)
                    tvec = Bvec * (torch.tan(half_qdt2m * bmag) / bmag)[:, None]
                v_k = _boris_velocity(v_k, kick, tvec)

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
                    if Efield is not None or (ion_ion_collision_model and density_mesh):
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

                    # First collisional half-step.
                    ne_active = None
                    if ion_ion_collision_model:
                        if density_mesh:
                            ne_active = nfield.return_scalars(actv_weights, full_phi_corner_indices)
                        else:
                            ne_active = torch.full((pos_active.shape[0],), nfield, dtype=v_k_active.dtype, device=v_k_active.device)

                    if ion_neutral_collision_model:
                        v_k_active = self._apply_collision_hstep(
                            ion_neutral_collision_model,
                            pos_active,
                            v_k_active,
                            n_gas=self.n_gas,
                            kbTgasqMi=kbTgasqMi,
                        )

                    if ion_ion_collision_model:
                        v_k_active = self._apply_collision_hstep(
                            ion_ion_collision_model,
                            pos_active,
                            v_k_active,
                            n_e=ne_active,
                            Ti_ev=self.Ti_eV,
                        )

                    if freq_corr:
                        Bmag_active = torch.linalg.norm(b_vecs_active, axis=0)
                        Bhat_active = b_vecs_active.T / Bmag_active[:, None]
                        tvec_active = torch.tan(qdt2m_active * Bmag_active)[:, None] * Bhat_active
                    else:
                        tvec_active = (b_vecs_active * qdt2m_active).T

                    v_k_active = _boris_velocity(v_k_active, Evec_active, tvec_active)
                    pos_active += v_k_active * self.dt

                    # Second collisional half-step.
                    if ion_neutral_collision_model:
                        v_k_active = self._apply_collision_hstep(
                            ion_neutral_collision_model,
                            pos_active,
                            v_k_active,
                            n_gas=self.n_gas,
                            kbTgasqMi=kbTgasqMi,
                        )
                    if ion_ion_collision_model:
                        v_k_active = self._apply_collision_hstep(
                            ion_ion_collision_model,
                            pos_active,
                            v_k_active,
                            n_e=ne_active,
                            Ti_ev=self.Ti_eV,
                        )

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

    def parallel_solver(self, ions, Bfield, Efield=None, nfield=None, trace_IDs=(),
                        trace_stride=1, freq_corr=False, ion_neutral_collisions=None, ion_ion_collisions=None):
        """Original low-level interface with zero-filled wall arrays for surviving ions."""
        for ion in ions:
            ion.setPosition(0, ion.pos0_XYZ)
        history = self.integrate(ions, Bfield, Efield, self.n_e if nfield is None else nfield,
                                 trace_IDs, trace_stride, freq_corr, ion_neutral_collisions,
                                 ion_ion_collisions, save_velocities=False)
        wall = history.wall_xyz.new_zeros((len(ions), 3))
        velocities = torch.zeros_like(wall)
        wall[history.impact_ids] = history.wall_xyz
        velocities[history.impact_ids] = history.wall_velocity
        return wall, velocities, history.last_inside_step, history.positions

    def post_solver(self, solver_output, Bfield):
        """Convert wall hits and tracked positions from the original low-level interface."""
        wall, velocity, last_inside, traces = solver_output
        hits = torch.any(wall != 0, dim=1)
        products = impact_diagnostics(wall[hits].cpu().numpy(), velocity[hits].cpu().numpy(),
                                      last_inside[hits].cpu().numpy(), self.ion_list[0].mass, Bfield.R0)
        return (*products, traces.cpu().numpy())

    def save_output(self, outputArray, ion_traces):
        """Saves the output data to files in the specified output directory."""
        trace_filename = 'Ion_traces'
        self.IO.saveNumpyData(ion_traces, trace_filename)
        self.IO.log.info('OUTPUT ION TRACES: {}'.format(trace_filename))

        wallpts_filename = 'Wallpt_OUTPUT'
        self.IO.saveNumpyData(outputArray, wallpts_filename)
        self.IO.log.info('OUTPUT RESULT DATA: {}'.format(wallpts_filename))

    def run(self, Bfield, Efield=None, nfield=None,
            ion_neutral_collisions=None, ion_ion_collisions=None, trace_IDs=[],
            trace_stride=1):
        """Runs the Boris solver and processes the results.

        Args:
            Bfield: Magnetic field object providing field interpolation methods.
            Efield: Electric field object providing field interpolation methods. Defaults to None.
            nfield: Neutral field object providing field interpolation methods. Defaults to None.
            ion_neutral_collisions: Ion-neutral collision model name, or None.
            ion_ion_collisions: Ion-ion collision model name, or None.
            trace_IDs: List of particle IDs to trace. Defaults to [].
            trace_stride: Save one trace sample every trace_stride timesteps.

        Returns:
            Tuple containing:
                outputArray (np.ndarray): Array of wall point and velocity data.
                energy_output (np.ndarray): Array of particle energies at termination (in eV).
                deposition_angles_deg (np.ndarray): Array of deposition angles (in degrees).
                toroidal_angles_deg (np.ndarray): Array of toroidal angles (in degrees).
                ion_traces (np.ndarray): Array of traced particle positions.
        """
        solv_out = self.parallel_solver(
            ions = self.ion_list,
            Bfield = Bfield,
            Efield = Efield,
            nfield = nfield,
            ion_neutral_collisions = ion_neutral_collisions,
            ion_ion_collisions = ion_ion_collisions,
            trace_IDs = trace_IDs,
            trace_stride = trace_stride
        )

        outputArray, energy_output, deposition_angles_deg, toroidal_angles_deg, ion_traces = self.post_solver(solv_out, Bfield)

        self.save_output(outputArray, ion_traces)

        return outputArray, energy_output, deposition_angles_deg, toroidal_angles_deg, ion_traces
