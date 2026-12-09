"""Fixed-step Warp SOL batch tracing adapted from the post_ISLA prototype."""

from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm
import warp as wp

from ..mesh.warp_mesh import (
    VectorGrid,
    get_weights,
    interpolate_vector,
    load_magnetic_grid,
    minor_radius,
    torch_grid_view,
    xyz_to_rtp,
)
from .tracer import validate_crossing_step


# Preserve the release radial cell selection near the wall and keep nested loops intact.
wp.set_module_options({"max_unroll": 0, "fuse_fp": False, "enable_backward": False})
_TAU = wp.constant(wp.float64(2.0 * np.pi))


@wp.func
def field_direction(grid: VectorGrid, x: wp.vec3d, sign: wp.float64, minimum: wp.float64):
    if not wp.isfinite(x):
        return wp.vec3d(), False
    g = grid.geometry
    rtp = xyz_to_rtp(x, g.R0, True)
    b = interpolate_vector(grid, get_weights(g, rtp, False, True))
    magnitude = wp.length(b)
    valid = wp.isfinite(b) and wp.isfinite(magnitude) and magnitude > minimum
    direction = wp.vec3d()
    if valid:
        direction = (b / magnitude) * sign
    return direction, valid


@wp.func
def sol_step(grid: VectorGrid, x: wp.vec3d, sign: wp.float64, h: wp.float64,
             rk4: bool, minimum: wp.float64):
    k1, valid1 = field_direction(grid, x, sign, minimum)
    k2, valid2 = field_direction(grid, x + wp.float64(0.5) * h * k1, sign, minimum)
    candidate = x + h * k2
    valid = valid1 and valid2
    if rk4:
        k3, valid3 = field_direction(grid, x + wp.float64(0.5) * h * k2, sign, minimum)
        k4, valid4 = field_direction(grid, x + h * k3, sign, minimum)
        candidate = x + (h / wp.float64(6.0)) * (k1 + wp.float64(2.0) * k2 + wp.float64(2.0) * k3 + k4)
        valid = valid and valid3 and valid4
    return candidate, valid and wp.isfinite(candidate)


@wp.func
def _wall_fraction(x: wp.vec3d, segment: wp.vec3d, R0: wp.float64, a: wp.float64, bisections: int):
    low = wp.float64(0.0)
    high = wp.float64(1.0)
    for _ in range(bisections):
        middle = wp.float64(0.5) * (low + high)
        if minor_radius(x + middle * segment, R0) < a:
            low = middle
        else:
            high = middle
    return high


@wp.func
def _plane_target(plane_id: wp.int64, spacing: wp.float64, single_precision: bool):
    # The release multiplies integer plane IDs in Torch's default float dtype.
    if single_precision:
        return wp.float64(wp.float32(plane_id) * wp.float32(spacing))
    return wp.float64(plane_id) * spacing


@wp.struct
class CrossingEvents:
    xyz: wp.array(dtype=wp.vec3d)
    plane: wp.array(dtype=wp.int32)
    row: wp.array(dtype=wp.int32)
    counters: wp.array(dtype=wp.int32)  # Events, active legs and overflow.


@wp.func
def _capture_crossing(start: wp.vec3d, end: wp.vec3d, phi: wp.float64, delta: wp.float64,
                      row: int, n_planes: int, single_precision: bool, events: CrossingEvents):
    spacing = _TAU / wp.float64(n_planes)
    epsilon = wp.float64(1.0e-10)
    if wp.abs(delta) <= epsilon:
        return
    plane_id = wp.int64(0)
    if delta > epsilon:
        plane_id = wp.int64(wp.floor((phi + epsilon) / spacing)) + wp.int64(1)
    else:
        plane_id = wp.int64(wp.ceil((phi - epsilon) / spacing)) - wp.int64(1)
    target = _plane_target(plane_id, spacing, single_precision)
    endpoint_phi = phi + delta
    if (delta > epsilon and endpoint_phi + epsilon >= target) or (delta < -epsilon and endpoint_phi - epsilon <= target):
        slot = wp.atomic_add(events.counters, 0, 1)
        if 0 <= slot and slot < events.xyz.shape[0]:
            alpha = wp.clamp((target - phi) / delta, wp.float64(0.0), wp.float64(1.0))
            events.xyz[slot] = start + alpha * (end - start)
            planes = wp.int64(n_planes)
            events.plane[slot] = int(((plane_id - wp.int64(1)) % planes + planes) % planes)
            events.row[slot] = row
        else:
            wp.atomic_add(events.counters, 2, 1)


@wp.kernel
def trace_chunk(
    grid: VectorGrid,
    positions: wp.array(dtype=wp.vec3d),
    phi: wp.array(dtype=wp.float64),
    signs: wp.array(dtype=wp.float64),
    lengths: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
    walls: wp.array(dtype=wp.vec3d),
    first_step: int,
    steps: int,
    max_steps: int,
    step_size: wp.float64,
    max_length: wp.float64,
    rk4: bool,
    minimum: wp.float64,
    bisections: int,
    n_planes: int,
    single_precision: bool,
    events: CrossingEvents,
):
    row = wp.tid()
    if status[row] != 0:
        return
    x = positions[row]
    unwrapped = phi[row]
    distance = lengths[row]
    state = int(0)  # Active, wall, length limit or invalid field.
    R0, a = grid.geometry.R0, grid.geometry.a
    for local_step in range(steps):
        step = first_step + local_step
        h = wp.min(step_size, max_length - wp.float64(step) * step_size)
        if h <= wp.float64(0.0):
            state = 2
            break
        candidate, valid = sol_step(grid, x, signs[row], h, rk4, minimum)
        if not valid:
            state = 3
            break

        fraction = wp.float64(1.0)
        if minor_radius(candidate, R0) >= a:
            segment = candidate - x
            fraction = _wall_fraction(x, segment, R0, a, bisections)
            candidate = x + fraction * segment
            walls[row] = candidate
            state = 1

        angle_change = -wp.atan2(candidate[1], candidate[0]) + wp.atan2(x[1], x[0])
        delta = wp.atan2(wp.sin(angle_change), wp.cos(angle_change))
        _capture_crossing(x, candidate, unwrapped, delta, row, n_planes, single_precision, events)
        distance = distance + h * fraction
        x = candidate
        unwrapped = unwrapped + delta
        if state == 1:
            break
        if step + 1 == max_steps:
            state = 2
            break

    positions[row] = x
    phi[row] = unwrapped
    lengths[row] = distance
    status[row] = state
    if state == 0:
        wp.atomic_add(events.counters, 1, 1)


def as_warp_grid(field):
    if isinstance(field, VectorGrid.cls):
        return field
    return torch_grid_view(field)


def _drain_events(events, crossing_store, ids, directions, first_step):
    captured, active, overflow = map(int, events.counters.numpy())
    if overflow or not 0 <= captured <= len(events.xyz):
        raise RuntimeError(
            f"Warp SOL crossing buffer overflow at step {first_step}: {captured} events for {len(events.xyz)} slots."
        )
    if captured:
        rows = events.row[:captured].numpy()
        crossing_store.append_host(events.xyz[:captured].numpy(), events.plane[:captured].numpy(),
                                   ids[rows], directions[rows])
    return active


def _trace_partition(xyz, phi, ids, signs, grid, max_length, step_size, max_steps,
                     crossing_store, log, show_progress, chunk_size, integrator,
                     minimum, bisections, progress_refresh_steps, progress_interval_steps):
    device = grid.values.device
    count = len(xyz)
    chunk_size = min(chunk_size, max_steps, crossing_store.capacity // count)
    positions = wp.array(xyz, dtype=wp.vec3d, device=device)
    unwrapped = wp.array(phi, dtype=wp.float64, device=device)
    direction = wp.array(signs, dtype=wp.float64, device=device)
    lengths = wp.zeros(count, dtype=wp.float64, device=device)
    status = wp.zeros(count, dtype=wp.int32, device=device)
    walls = wp.full(count, wp.vec3d(float("nan")), dtype=wp.vec3d, device=device)
    source_direction = signs.astype(np.int8)
    events = CrossingEvents()
    slots = count * chunk_size
    events.xyz = wp.empty(slots, dtype=wp.vec3d, device=device)
    events.plane = wp.empty(slots, dtype=wp.int32, device=device)
    events.row = wp.empty(slots, dtype=wp.int32, device=device)
    events.counters = wp.empty(3, dtype=wp.int32, device=device)
    single_precision = torch.get_default_dtype() == torch.float32
    log.info("Warp SOL: %d directions, %d steps per chunk, %d crossing slots.", count, chunk_size, slots)
    with tqdm(total=max_steps, desc="Warp SOL", unit="step", disable=not show_progress) as progress:
        for first in range(0, max_steps, chunk_size):
            steps = min(chunk_size, max_steps - first)
            events.counters.zero_()
            wp.launch(trace_chunk, count, [
                grid, positions, unwrapped, direction, lengths, status, walls, first, steps, max_steps,
                step_size, max_length, integrator == "rk4", minimum, bisections,
                crossing_store.n_planes, single_precision, events,
            ], device=device)
            active = _drain_events(events, crossing_store, ids, source_direction, first)
            completed = first + steps
            progress.update(steps)
            if show_progress and (completed % progress_refresh_steps < steps or active == 0):
                progress.set_postfix(active=active, crossings=crossing_store.count, refresh=False)
            if completed % progress_interval_steps < steps or active == 0:
                log.info("Warp SOL step %d/%d: %d active.", completed, max_steps, active)
            if active == 0:
                if completed < max_steps:
                    progress.total = progress.n
                break
    return lengths.numpy(), walls.numpy(), status.numpy()


def integrate_warp_batch(initial_xyz, initial_phi, fieldline_id, direction_column, direction_sign,
                         magnetic_field, max_length, step_size, crossing_store, log, batch_number, batch_count,
                         show_progress, chunk_size, compile_chunks, integrator, minimum_field_magnitude,
                         wall_bisection_steps, progress_refresh_steps, progress_interval_steps, chunk_runner=None):
    """Trace release directional batches with a bounded, device-side event buffer."""
    grid = as_warp_grid(magnetic_field)
    g = grid.geometry
    if not np.isfinite(step_size) or step_size <= 0 or not np.isfinite(max_length) or max_length <= 0:
        raise ValueError("SOL step size and maximum length must be positive and finite")
    if not 1 <= crossing_store.n_planes <= np.iinfo(np.int16).max:
        raise ValueError("N_PLANES must fit the release int16 crossing-index range")
    validate_crossing_step(step_size, g.R0, g.a, crossing_store.n_planes)
    steps = max_length / step_size
    capacity = crossing_store.capacity
    if steps > np.iinfo(np.int32).max or not 1 <= capacity <= np.iinfo(np.int32).max:
        raise ValueError("Warp SOL step count and crossing capacity must fit int32")
    if chunk_size <= 0 or integrator not in ("midpoint", "rk4"):
        raise ValueError("Warp SOL requires a positive chunk size and midpoint or rk4 integration")
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise ValueError("Warp SOL requires float32 or float64 default precision for release crossing targets")
    max_steps = int(np.ceil(steps))
    xyz = np.asarray(initial_xyz, dtype=np.float64)
    phi = np.asarray(initial_phi, dtype=np.float64)
    ids = np.asarray(fieldline_id, dtype=np.int64)
    columns = np.asarray(direction_column, dtype=np.int64)
    signs = np.asarray(direction_sign, dtype=np.float64)
    count = len(xyz)
    if xyz.shape != (count, 3) or any(a.shape != (count,) for a in (phi, ids, signs, columns)):
        raise ValueError("SOL directional batch arrays must have one entry per seed leg")
    if not np.isfinite(phi).all() or not np.isin(signs, [-1, 1]).all():
        raise ValueError("SOL seed angles must be finite and direction signs must be +/-1")

    length = np.empty(count, dtype=np.float64)
    wall_xyz = np.empty((count, 3), dtype=np.float64)
    status = np.empty(count, dtype=np.int32)
    device = grid.values.device
    stream = wp.ScopedStream(wp.stream_from_torch(wp.device_to_torch(device))) if device.is_cuda else nullcontext()
    started = perf_counter()
    with stream:
        # Each leg can emit at most one event per step. Tile batches that
        # exceed the capacity before choosing the number of steps per launch.
        for start in range(0, count, capacity):
            block = slice(start, min(start + capacity, count))
            length[block], wall_xyz[block], status[block] = _trace_partition(
                xyz[block], phi[block], ids[block], signs[block], grid, max_length, step_size, max_steps,
                crossing_store, log, show_progress, chunk_size, integrator,
                minimum_field_magnitude, wall_bisection_steps, progress_refresh_steps, progress_interval_steps,
            )
    log.info("Warp SOL batch %d/%d finished in %.3f sec.", batch_number, batch_count, perf_counter() - started)
    return {
        "fieldline_id": ids,
        "direction_column": columns,
        "path_length": length,
        "wall_xyz": wall_xyz,
        "hit_wall": status == 1,
        "reached_limit": status == 2,
        "valid_trace": (status == 1) | (status == 2),
    }
