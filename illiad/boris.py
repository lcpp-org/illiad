"""Release Boris advance using the shared Warp field sampler.

Particle and trace storage is indexed by permanent launch ID, as in post_ISLA.
"""

from dataclasses import dataclass
import logging
from operator import index
from time import perf_counter

import numpy as np
import warp as wp
from tqdm import tqdm

from .collisions import CollisionConfig, collide, coulomb_factors, initialize_random_states
from .mesh.warp_mesh import (
    ScalarGrid,
    VectorGrid,
    full_torus_weights,
    get_weights,
    interpolate_scalar,
    interpolate_vector,
    minor_radius,
    xyz_to_rtp,
)
from .plane_crossings import PlaneCrossingHistogram, PlaneTallies, tally_crossings
from .utilities.physical_constants import ELEMENTARY_CHARGE, JOULES_PER_EV, KG_PER_AMU, get_species_mass_amu


wp.set_module_options({"enable_backward": False})


@dataclass
class BorisHistory:
    wall_xyz: np.ndarray
    wall_velocity: np.ndarray
    last_inside_step: np.ndarray
    impact_ids: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray | None
    saved_steps: list[int]
    updates: int
    plane_crossings: dict | None = None


class Boris:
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
                  ion_neutral_collisions=None, ion_ion_collisions=None, *, seed=None,
                  max_saved_levels=None, save_velocities=True,
                  step_chunk_size=16, compaction_interval=256, plane_crossings=None):
        """Advance prepared ions and return a BorisHistory of NumPy arrays.

        A chunk size of 1 and compaction interval of 0 allow single-step comparison.
        An explicit seed replays Warp collision draws. Ion density is in m^-3.
        """
        steps = self.nsteps - 1
        if not 0 <= steps < np.iinfo(np.int32).max:
            raise ValueError("Warp Boris requires a nonnegative int32 update count")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        try:
            stride = min(int(trace_stride), steps + 1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("trace_stride must be a positive integer") from exc
        if stride < 1:
            raise ValueError("trace_stride must be a positive integer")
        step_chunk_size = index(step_chunk_size)
        compaction_interval = index(compaction_interval)
        if step_chunk_size < 1 or compaction_interval < 0:
            raise ValueError("Warp Boris requires a positive chunk size and nonnegative compaction interval")

        started = perf_counter()
        n = len(ions)
        if not n:
            raise ValueError("Warp Boris requires at least one particle")
        if Efield is not None:
            _check_full_torus_grid(Bfield, Efield, "electric field")
        collisions = _collision_config(self, ions, Bfield, ion_density, ion_neutral_collisions, ion_ion_collisions)
        if collisions.neutral or collisions.ion:
            seed = int(np.random.default_rng().integers(2**31)) if seed is None else index(seed)
            if not 0 <= seed < 2**31:
                raise ValueError("Warp Boris seed must be an integer in [0, 2**31)")
            self.log.info("Warp collision seed %d", seed)
        ids = np.asarray(trace_IDs, dtype=np.int64)
        if ids.ndim != 1 or np.any(ids < -n) or np.any(ids >= n):
            raise ValueError("trace_IDs must be a one-dimensional sequence of particle indices")
        ids = (ids % n).astype(np.int32)
        x = np.asarray([ion.pos0_XYZ for ion in ions], dtype=np.float64)
        v = np.asarray([ion.vel0_XYZ for ion in ions], dtype=np.float64)
        qdt2m = np.asarray([ion.charge_mass_ratio * self.dt / 2 for ion in ions], dtype=np.float64)
        if not all(np.isfinite(array).all() for array in (x, v, qdt2m)):
            raise FloatingPointError("Nonfinite particle launch state for Warp Boris")

        levels = 1 + (steps + stride - 1) // stride
        if max_saved_levels is not None:
            levels = min(levels, max_saved_levels)
        if levels < 1:
            raise IndexError("No capacity for the Boris launch sample")
        self.log.info("Starting Warp %s integration of %d particles (chunk size %d, compaction interval %d)",
                        wp.__version__, n, step_chunk_size, compaction_interval)
        histogram = None
        if plane_crossings is not None and len(plane_crossings["PHI_DEG"]):
            histogram = PlaneCrossingHistogram(plane_crossings, Bfield.geometry, ions, steps, Bfield.values.device)
        history = _run_particles(x, v, qdt2m, ids, Bfield, Efield, self.dt, steps,
                                 stride, levels, save_velocities, step_chunk_size, compaction_interval,
                                 collisions, seed, histogram)
        self.log.info("Warp Boris integration of %d particles took %.3f s", n, perf_counter() - started)
        return history


@wp.struct
class ParticleState:
    x: wp.array(dtype=wp.vec3d)
    v: wp.array(dtype=wp.vec3d)
    qdt2m: wp.array(dtype=wp.float64)
    stop_step: wp.array(dtype=wp.int32)  # -1 is active, -2 is nonfinite.
    last_inside: wp.array(dtype=wp.int32)
    random_states: wp.array(dtype=wp.uint32)


@wp.struct
class TraceBuffers:
    positions: wp.array2d(dtype=wp.vec3d)
    velocities: wp.array2d(dtype=wp.vec3d)
    heads: wp.array(dtype=wp.int32)
    next_slot: wp.array(dtype=wp.int32)
    save_velocities: bool
    stride: int


@wp.func
def _magnetic_rotation(b: wp.vec3d, qh_over_2m: wp.float64):
    t = b * qh_over_2m
    alpha = wp.length(t)
    if alpha != wp.float64(0.0):
        t = t * (wp.tan(alpha) / alpha)
    s = t * (wp.float64(2.0) / (wp.float64(1.0) + wp.dot(t, t)))
    return t, s


@wp.func
def _rotate_velocity(v: wp.vec3d, t: wp.vec3d, s: wp.vec3d):
    v_prime = v + wp.cross(v, t)
    return v + wp.cross(v_prime, s)


@wp.func
def _record_trace(traces: TraceBuffers, row: int, slot: int, x: wp.vec3d, v: wp.vec3d):
    traces.positions[row, slot] = x
    if traces.save_velocities:
        traces.velocities[row, slot] = v


@wp.kernel
def record_trace(state: ParticleState, ids: wp.array(dtype=wp.int32), traces: TraceBuffers, row: int):
    slot = wp.tid()
    particle = ids[slot]
    _record_trace(traces, row, slot, state.x[particle], state.v[particle])


@wp.kernel
def initialize_velocity(state: ParticleState, magnetic: VectorGrid, electric: VectorGrid,
                        has_electric: bool, has_updates: bool):
    i = wp.tid()
    g = magnetic.geometry
    rtp = xyz_to_rtp(state.x[i], g.R0)
    if not wp.isfinite(rtp[0]):
        state.stop_step[i] = -2
        return
    if not has_updates:
        if rtp[0] >= g.a:
            state.stop_step[i] = 0
        return

    # Launch history already holds v(0). Initialize the pusher at v(-dt/2).
    q = -wp.float64(0.5) * state.qdt2m[i]
    kick = wp.vec3d()
    if has_electric:
        kick = interpolate_vector(electric, get_weights(electric.geometry, rtp, True)) * q
    b = interpolate_vector(magnetic, get_weights(g, rtp, True))
    t, s = _magnetic_rotation(b, q)
    state.v[i] = _rotate_velocity(state.v[i] + kick, t, s) + kick


@wp.kernel
def push_and_record_wall(state: ParticleState, traces: TraceBuffers, magnetic: VectorGrid,
                         electric: VectorGrid, has_electric: bool, collisions: CollisionConfig,
                         dt: wp.float64, first_step: int,
                         chunk_steps: int, active_ids: wp.array(dtype=wp.int32), use_compaction: bool,
                         planes: PlaneTallies, tally_planes: bool):
    i = wp.tid()
    if use_compaction:
        i = active_ids[i]
    if state.stop_step[i] != -1:
        return

    x = state.x[i]
    v = state.v[i]
    q = state.qdt2m[i]
    g = magnetic.geometry
    collisional = collisions.neutral or collisions.ion
    rotation_q = q
    rng = wp.uint32(0)
    if collisional:
        rotation_q = q * wp.float64(0.5)
        # Index the random stream by launch ID after resolving the active list.
        rng = state.random_states[i]

    # Keep this particle's state local across full physical updates.
    for offset in range(chunk_steps):
        step = first_step + offset
        weights = get_weights(g, xyz_to_rtp(x, g.R0), True)
        kick = wp.vec3d()
        n_b = collisions.constant_density
        if has_electric or collisions.has_density_grid:
            full_weights = full_torus_weights(g, weights)
            if has_electric:
                kick = interpolate_vector(electric, full_weights) * q
            if collisions.has_density_grid:
                n_b = interpolate_scalar(collisions.density_grid, full_weights)
        t, s = _magnetic_rotation(interpolate_vector(magnetic, weights), rotation_q)
        v = _rotate_velocity(v + kick, t, s)
        if collisional:
            v, rng = collide(v, n_b, collisions, dt, rng)
            v = _rotate_velocity(v, t, s)
        v = v + kick
        end = x + v * dt
        if tally_planes and wp.isfinite(end) and wp.isfinite(v):
            tally_crossings(planes, x, end, v, g.R0, g.a, i, step)
        x = end

        row = step // traces.stride
        if step % traces.stride == 0 and row < traces.positions.shape[0] and traces.positions.shape[1] > 0:
            slot = traces.heads[i]
            while slot >= 0:
                _record_trace(traces, row, slot, x, v)
                slot = traces.next_slot[slot]

        r = minor_radius(x, g.R0)
        if not (wp.isfinite(r) and wp.isfinite(v)):
            state.stop_step[i] = -2
            break
        if r >= g.a:
            state.stop_step[i] = step
            break
        state.last_inside[i] = step

    state.x[i] = x
    state.v[i] = v
    if collisional:
        state.random_states[i] = rng


@wp.kernel
def count_active(stop_step: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32)):
    if stop_step[wp.tid()] == -1:
        wp.atomic_add(count, 0, 1)


@wp.kernel
def compact_active_ids(stop_step: wp.array(dtype=wp.int32), source: wp.array(dtype=wp.int32),
                       destination: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32)):
    particle = source[wp.tid()]
    if stop_step[particle] == -1:
        slot = wp.atomic_add(count, 0, 1)
        destination[slot] = particle


@wp.kernel
def fill_terminated_traces(state: ParticleState, ids: wp.array(dtype=wp.int32), traces: TraceBuffers):
    row, slot = wp.tid()
    particle = ids[slot]
    stop = state.stop_step[particle]
    if stop >= 0 and row * traces.stride >= stop:
        _record_trace(traces, row, slot, state.x[particle], state.v[particle])


def _collision_config(solver, ions, magnetic, ion_density, ion_neutral_collisions, ion_ion_collisions):
    if ion_neutral_collisions not in (None, "langevin"):
        raise ValueError(f"Unknown ion-neutral collisions option {ion_neutral_collisions!r}.")
    if ion_ion_collisions not in (None, "fokker_planck"):
        raise ValueError(f"Unknown ion-ion collisions option {ion_ion_collisions!r}.")
    config = CollisionConfig()
    config.neutral = ion_neutral_collisions is not None
    config.ion = ion_ion_collisions is not None
    if config.neutral:
        config.n_gas = solver.n_gas
        config.neutral_velocity_variance = JOULES_PER_EV * solver.T_gas_eV / (solver.m_gas_amu * KG_PER_AMU)
    if config.ion:
        if ion_density is None:
            raise ValueError("Ion-ion collisions require background ion density")
        mass, charge = ions[0].mass, ions[0].charge
        if any(ion.mass != mass or ion.charge != charge for ion in ions):
            raise ValueError("Ion-ion collisions require test ions with the same mass and charge")
        factors = coulomb_factors(T_b_eV=solver.T_b_eV, Z_a=charge / ELEMENTARY_CHARGE, Z_b=solver.Z_b,
                                  m_a_kg=mass, m_b_kg=solver.m_gas_amu * KG_PER_AMU)
        config.thermal_speed, config.drag_per_density, config.diffusion_per_density = factors
        if isinstance(ion_density, ScalarGrid.cls):
            _check_full_torus_grid(magnetic, ion_density, "ion density")
            config.density_grid = ion_density
            config.has_density_grid = True
        else:
            config.constant_density = float(ion_density)
            if not np.isfinite(config.constant_density) or config.constant_density < 0:
                raise ValueError("Background ion density must be finite and nonnegative")
    return config


def _check_full_torus_grid(magnetic, grid, name):
    b, g = magnetic.geometry, grid.geometry
    if (grid.values.device != magnetic.values.device or g.periods != 1
            or (g.R0, g.a, g.nr, g.ntheta, g.nphi) != (b.R0, b.a, b.nr, b.ntheta, b.nphi * b.periods)):
        raise ValueError(f"Warp Boris requires aligned full-torus {name} on the magnetic device")


def _allocate_traces(ids, n, levels, stride, save_velocities, device):
    traces = TraceBuffers()
    traces.positions = wp.empty((levels, len(ids)), dtype=wp.vec3d, device=device)
    velocity_shape = traces.positions.shape if save_velocities else (0, 0)
    traces.velocities = wp.empty(velocity_shape, dtype=wp.vec3d, device=device)
    traces.save_velocities = save_velocities
    traces.stride = stride
    # A particle can appear in multiple requested trace columns.
    heads = np.full(n if len(ids) else 0, -1, dtype=np.int32)
    next_slot = np.empty(len(ids), dtype=np.int32)
    for slot, particle in enumerate(ids):
        next_slot[slot] = heads[particle]
        heads[particle] = slot
    traces.heads = wp.array(heads, dtype=wp.int32, device=device)
    traces.next_slot = wp.array(next_slot, dtype=wp.int32, device=device)
    return traces


def _launch_chunks(state, traces, magnetic, electric, has_electric, collisions, dt, steps,
                   chunk_size, compaction_interval, histogram):
    device = magnetic.values.device
    launch_count = len(state.x)
    use_compaction = compaction_interval > 0
    # Only the active ID list moves. Each launch uses the same particle and history buffers.
    ids = wp.array(np.arange(launch_count if use_compaction else 0, dtype=np.int32), device=device)
    spare_ids = wp.empty_like(ids)
    remaining = wp.empty(1, dtype=wp.int32, device=device)
    check_interval = compaction_interval or 256
    last_check = 0
    planes = histogram.tallies if histogram is not None else PlaneTallies()
    with tqdm(total=steps, desc="Boris (Warp)", unit="step", disable=None) as progress:
        for first_step in range(1, steps + 1, chunk_size):
            chunk_steps = min(chunk_size, steps - first_step + 1)
            wp.launch(push_and_record_wall, launch_count,
                      [state, traces, magnetic, electric, has_electric, collisions, dt, first_step,
                       chunk_steps, ids, use_compaction, planes, histogram is not None], device=device)
            progress.update(chunk_steps)
            end_step = first_step + chunk_steps - 1
            if end_step - last_check < check_interval or end_step == steps:
                continue
            # Check termination periodically and reuse the ID and count buffers.
            last_check = end_step
            remaining.zero_()
            if use_compaction:
                wp.launch(compact_active_ids, launch_count,
                          [state.stop_step, ids, spare_ids, remaining], device=device)
                ids, spare_ids = spare_ids, ids
            else:
                wp.launch(count_active, launch_count, [state.stop_step, remaining], device=device)
            active_count = int(remaining.numpy()[0])
            progress.set_postfix(active=active_count, refresh=False)
            if active_count == 0:
                break
            if use_compaction:
                launch_count = active_count
    return state.stop_step.numpy()


def _run_particles(x, v, qdt2m, ids, magnetic, electric, dt, steps, stride, levels, save_velocities,
                   chunk_size, compaction_interval, collisions, seed, histogram):
    device = magnetic.values.device
    n = len(x)
    state = ParticleState()
    state.x = wp.array(x, dtype=wp.vec3d, device=device)
    state.v = wp.array(v, dtype=wp.vec3d, device=device)
    state.qdt2m = wp.array(qdt2m, dtype=wp.float64, device=device)
    state.stop_step = wp.full(n, -1, dtype=wp.int32, device=device)
    state.last_inside = wp.zeros(n, dtype=wp.int32, device=device)
    stochastic = steps > 0 and (collisions.neutral or collisions.ion)
    state.random_states = wp.empty(n if stochastic else 0, dtype=wp.uint32, device=device)
    if stochastic:
        wp.launch(initialize_random_states, n, [state.random_states, seed], device=device)
    traces = _allocate_traces(ids, n, levels, stride, save_velocities, device)
    tracked = wp.array(ids, dtype=wp.int32, device=device)
    if len(ids):
        wp.launch(record_trace, len(ids), [state, tracked, traces, 0], device=device)
    has_electric = electric is not None
    if electric is None:
        electric = magnetic
    wp.launch(initialize_velocity, n, [state, magnetic, electric, has_electric, steps > 0], device=device)

    stopped = (_launch_chunks(state, traces, magnetic, electric, has_electric, collisions, dt, steps,
                              chunk_size, compaction_interval, histogram) if steps else state.stop_step.numpy())
    if np.any(stopped == -2):
        raise FloatingPointError("Nonfinite particle state after Warp Boris integration")
    hit_ids = np.flatnonzero(stopped >= 0)
    final_step = int(stopped.max()) if len(hit_ids) == n else steps
    saved_steps = list(range(0, final_step + 1, stride))
    stride_levels = len(saved_steps)
    if saved_steps[-1] != final_step:
        saved_steps.append(final_step)
    if len(saved_steps) > levels:
        raise IndexError("Insufficient capacity for the requested Boris history")
    if len(ids):
        if len(hit_ids):
            wp.launch(fill_terminated_traces, (stride_levels, len(ids)), [state, tracked, traces], device=device)
        if len(saved_steps) > stride_levels:
            wp.launch(record_trace, len(ids), [state, tracked, traces, stride_levels], device=device)
    rows = len(saved_steps)
    if len(ids):
        positions = traces.positions[:rows].numpy()
        velocities = traces.velocities[:rows].numpy() if save_velocities else None
    else:
        positions = np.empty((rows, 0, 3), dtype=np.float64)
        velocities = np.empty_like(positions) if save_velocities else None
    hits = wp.array(hit_ids, dtype=wp.int32, device=device)
    crossings = histogram.products(dt, final_step) if histogram is not None else None
    return BorisHistory(state.x[hits].numpy(), state.v[hits].numpy(), state.last_inside.numpy(),
                        hit_ids, positions, velocities, saved_steps, final_step, crossings)
