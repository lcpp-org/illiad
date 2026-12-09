"""Batched scrape-off-layer field-line tracing analysis.

Sparse grids outside the last-closed flux surface are launched from one or
more toroidal planes. Each field line is traced in both directions, and its
wall-to-wall connection length is attached to every captured toroidal-plane
crossing. The retained raw output stores canonical RTP crossings plus
field-line IDs in append-only plane shards; per-crossing values are resolved
from compact field-line metadata.

Raw and paired tracing share seed preparation, output, and plots.
"""

import gc
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.path import Path as MplPath
import matplotlib.tri as mtri
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree
from tqdm import tqdm
import warp as wp

from ..mesh.warp_mesh import (
    VectorGrid,
    get_weights,
    interpolate_vector,
    load_magnetic_grid,
    minor_radius,
    xyz_to_rtp,
)

from illiad.poincare_io import load_plane, plane_index_at_angle, plane_path
from illiad.utilities.coordtrans import RTP_to_XYZ_many, XYZ_to_RTP_many
from .crossings import (
    TRACE_LCFS_INDEX_FILENAME,
    TRACE_LENGTH_LIMIT_FILENAME,
    TRACE_SPINS_FILENAME,
    TRACE_VESSEL_RADIUS_FILENAME,
    ShardedPlaneCrossingSource,
)


# Preserve the release radial cell selection near the wall and keep nested loops intact.
wp.set_module_options({"max_unroll": 0, "fuse_fp": False, "enable_backward": False})
_TAU = wp.constant(wp.float64(2.0 * np.pi))


LCFS_SPLINE_SMOOTHING = 1.0e-5
LCFS_BOUNDARY_POINTS = 1000
COLOR_RANGE_CHUNK_SIZE = 1_000_000


def load_lcfs_boundary(magnetic_data, phi_deg, lcfs_index, *,
                       spline_smoothing=LCFS_SPLINE_SMOOTHING, boundary_points=LCFS_BOUNDARY_POINTS):
    """Fit a closed poloidal curve to the selected surface on a saved magnetic plane."""
    plane_index = plane_index_at_angle(magnetic_data, phi_deg)
    poincare_path = plane_path(magnetic_data, plane_index)
    poincare_data = load_plane(magnetic_data, plane_index, mmap_mode="r")
    if not 0 <= lcfs_index < poincare_data.shape[0]:
        raise IndexError(f"LCFS index {lcfs_index} is outside the available surface range 0-{poincare_data.shape[0] - 1}.")

    theta, rho = poincare_data[lcfs_index]
    finite = np.isfinite(theta) & np.isfinite(rho)
    theta = np.asarray(theta[finite], dtype=np.float64)
    rho = np.asarray(rho[finite], dtype=np.float64)
    boundary = np.unique(np.column_stack((rho * np.cos(theta), rho * np.sin(theta))), axis=0)

    if boundary.shape[0] < 4:
        raise ValueError(f"LCFS surface {lcfs_index} in {poincare_path} has fewer than four unique finite points.")

    center = 0.5 * (boundary.min(axis=0) + boundary.max(axis=0))
    poloidal_angle = np.arctan2(boundary[:, 1] - center[1], boundary[:, 0] - center[0])

    boundary = boundary[np.argsort(poloidal_angle)]
    # Deduplication removed any saved closure point. Supply FITPACK's periodic
    # endpoint explicitly so the last measured point still enters the fit.
    boundary = np.vstack((boundary, boundary[0]))
    spline, _ = splprep(boundary.T, s=float(spline_smoothing), per=True)
    boundary = np.column_stack(splev(np.linspace(0.0, 1.0, int(boundary_points), endpoint=False), spline))

    return boundary, poincare_path


def minimum_boundary_distance(points, boundary):
    """Return each point's minimum Euclidean distance to LCFS segments."""
    minimum_squared = np.full(points.shape[0], np.inf)
    for start, stop in zip(boundary, np.roll(boundary, -1, axis=0)):
        segment = stop - start
        segment_length_squared = np.dot(segment, segment)
        if segment_length_squared == 0.0:
            continue

        projection = np.clip(
            ((points - start) @ segment) / segment_length_squared, 0.0, 1.0)
        closest = start + projection[:, None] * segment
        distance_squared = np.sum((points - closest) ** 2, axis=1)
        minimum_squared = np.minimum(minimum_squared, distance_squared)
    return np.sqrt(minimum_squared)


def seed_plane_degrees(n_seed_planes, seed_phi_deg, n_planes):
    """Return equally spaced seed planes selected from the output planes."""
    if (isinstance(n_seed_planes, bool) or not isinstance(n_seed_planes, int) or n_seed_planes <= 0):
        raise ValueError("N_SEED_PLANES must be a positive integer.")

    if n_seed_planes > n_planes or n_planes % n_seed_planes:
        raise ValueError(f"N_SEED_PLANES must be a positive divisor of N_PLANES={n_planes}.")

    plane_step_deg = 360.0 / n_planes
    normalized_seed_phi = seed_phi_deg % 360.0
    if np.isclose(normalized_seed_phi, 0.0):
        normalized_seed_phi = 360.0
    first_plane_number = int(np.rint(normalized_seed_phi / plane_step_deg))
    first_plane_phi = first_plane_number * plane_step_deg
    if not np.isclose(normalized_seed_phi, first_plane_phi):
        raise ValueError(f"SEED_PHI_DEG must lie on the {plane_step_deg:g}-degree output-plane grid.")

    plane_spacing = n_planes // n_seed_planes
    first_plane_index = (first_plane_number - 1) % n_planes
    plane_indices = (first_plane_index + np.arange(n_seed_planes, dtype=np.int32) * plane_spacing) % n_planes
    phi_degrees = (plane_indices + 1) * plane_step_deg
    return plane_indices, phi_degrees


def make_seed_initial_conditions(
    magnetic_data,
    lcfs_index,
    n_seed_planes,
    seed_phi_deg,
    n_rho,
    n_theta,
    rho_min,
    rho_max,
    lcfs_clearance,
    vessel_radius,
    n_planes,
    spline_smoothing=LCFS_SPLINE_SMOOTHING,
    boundary_points=LCFS_BOUNDARY_POINTS,
):
    """Build sparse polar seed grids outside the LCFS."""
    if n_rho < 2 or n_theta < 3:
        raise ValueError("The sparse grid requires N_RHO >= 2 and N_THETA >= 3.")
    if not 0.0 <= rho_min < rho_max <= vessel_radius:
        raise ValueError("Require 0 <= RHO_MIN < RHO_MAX <= VESSEL_RADIUS_M.")
    if lcfs_clearance < 0.0:
        raise ValueError("LCFS_CLEARANCE_M must be non-negative.")

    seed_plane_indices, seed_phi_degrees = seed_plane_degrees(n_seed_planes, seed_phi_deg, n_planes)
    rho_values = np.linspace(rho_min, rho_max, n_rho)
    theta_values = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    theta_grid, rho_grid = np.meshgrid(theta_values, rho_values)
    grid_xz = np.column_stack((rho_grid.ravel() * np.cos(theta_grid.ravel()), rho_grid.ravel() * np.sin(theta_grid.ravel()),))

    condition_blocks = []
    seed_id_blocks = []
    seed_counts = []
    poincare_paths = []
    for seed_id, phi_deg in enumerate(seed_phi_degrees):
        boundary, poincare_path = load_lcfs_boundary(
            magnetic_data,
            phi_deg,
            lcfs_index,
            spline_smoothing=spline_smoothing,
            boundary_points=boundary_points,
        )
        closed_boundary = np.vstack((boundary, boundary[0]))
        inside_lcfs = MplPath(closed_boundary).contains_points(grid_xz)
        if lcfs_clearance > 0.0:
            near_lcfs = (minimum_boundary_distance(grid_xz, boundary) <= lcfs_clearance)
        else:
            near_lcfs = np.zeros(grid_xz.shape[0], dtype=bool)
        trace_mask = ~(inside_lcfs | near_lcfs)

        count = int(np.count_nonzero(trace_mask))
        seed_counts.append(count)
        poincare_paths.append(poincare_path)
        if count == 0:
            continue

        condition_blocks.append(
            np.column_stack(
                (rho_grid.ravel()[trace_mask], theta_grid.ravel()[trace_mask], np.full(count, np.deg2rad(phi_deg)) )
            )
        )
        seed_id_blocks.append(np.full(count, seed_id, dtype=np.int16))

    if not condition_blocks:
        raise ValueError("The LCFS masks removed every sparse-grid seed point.")

    return {
        "initial_conditions_rtp": np.vstack(condition_blocks),
        "seed_id": np.concatenate(seed_id_blocks),
        "seed_plane_index": seed_plane_indices,
        "seed_phi_deg": seed_phi_degrees,
        "seed_counts": np.asarray(seed_counts, dtype=np.int64),
        "poincare_paths": poincare_paths,
    }


def resolve_device(requested):
    """Select a Warp device for SOL tracing."""
    if requested == "auto":
        return wp.get_preferred_device()
    if requested == "cuda" and not wp.is_cuda_available():
        raise RuntimeError("CUDA was requested, but Warp found no CUDA device.")
    if requested not in ("cuda", "cpu"):
        raise ValueError('DEVICE must be one of "auto", "cuda", or "cpu".')
    return wp.get_device(requested)


def build_sol_magnetic_field(magnetic, geometry, device):
    """Assemble calibrated magnetic bases and upload the native SOL field."""
    return load_magnetic_grid({"MAGNETIC": magnetic, "GEOMETRY": geometry}, device=device)


class PlaneCrossingStore:
    """Group bounded host blocks of plane crossings for a sink."""

    def __init__(self, n_planes, capacity, sink):
        if capacity <= 0:
            raise ValueError("CROSSING_BUFFER_SIZE must be positive.")
        self.n_planes = n_planes
        self.capacity = capacity
        self.sink = sink
        self.counts = np.zeros(n_planes, dtype=np.int64)

    @property
    def count(self):
        return int(self.counts.sum())

    def append_host(self, xyz, plane, fieldline_id, source_direction):
        """Group a bounded host block and pass it to the release crossing sink."""
        order = np.argsort(plane, kind="stable")
        xyz = xyz[order]
        plane = plane[order]
        fieldline_id = fieldline_id[order]
        source_direction = source_direction[order]
        unique_planes, starts, counts = np.unique(
            plane,
            return_index=True,
            return_counts=True,
        )
        for plane_index, start, count in zip(unique_planes, starts, counts):
            stop = start + count
            plane_index = int(plane_index)
            self.sink.append_xyz(
                plane_index,
                xyz[start:stop],
                fieldline_id[start:stop],
                source_direction[start:stop],
            )
            self.counts[plane_index] += count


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
def _plane_target(plane_id: wp.int64, spacing: wp.float64):
    # Preserve the float32 plane targets used by the release tracing method.
    return wp.float64(wp.float32(plane_id) * wp.float32(spacing))


@wp.struct
class CrossingEvents:
    xyz: wp.array(dtype=wp.vec3d)
    plane: wp.array(dtype=wp.int32)
    row: wp.array(dtype=wp.int32)
    counters: wp.array(dtype=wp.int32)  # Events, active legs and overflow.


@wp.func
def _capture_crossing(start: wp.vec3d, end: wp.vec3d, phi: wp.float64, delta: wp.float64,
                      row: int, n_planes: int, events: CrossingEvents):
    spacing = _TAU / wp.float64(n_planes)
    epsilon = wp.float64(1.0e-10)
    if wp.abs(delta) <= epsilon:
        return
    plane_id = wp.int64(0)
    if delta > epsilon:
        plane_id = wp.int64(wp.floor((phi + epsilon) / spacing)) + wp.int64(1)
    else:
        plane_id = wp.int64(wp.ceil((phi - epsilon) / spacing)) - wp.int64(1)
    target = _plane_target(plane_id, spacing)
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
        _capture_crossing(x, candidate, unwrapped, delta, row, n_planes, events)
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
    log.info("Warp SOL: %d directions, %d steps per chunk, %d crossing slots.", count, chunk_size, slots)
    with tqdm(total=max_steps, desc="Warp SOL", unit="step", disable=not show_progress) as progress:
        for first in range(0, max_steps, chunk_size):
            steps = min(chunk_size, max_steps - first)
            events.counters.zero_()
            wp.launch(trace_chunk, count, [
                grid, positions, unwrapped, direction, lengths, status, walls, first, steps, max_steps,
                step_size, max_length, integrator == "rk4", minimum, bisections,
                crossing_store.n_planes, events,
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


def integrate_directional_batch(initial_xyz, initial_phi, fieldline_id, direction_column, direction_sign,
                         magnetic_field, max_length, step_size, crossing_store, log, batch_number, batch_count,
                         show_progress, chunk_size, integrator, minimum_field_magnitude,
                         wall_bisection_steps, progress_refresh_steps, progress_interval_steps):
    """Trace release directional batches with a bounded, device-side event buffer."""
    grid = magnetic_field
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
    started = perf_counter()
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


def trace_connection_length_volume(
    seed_data,
    settings,
    magnetic_field,
    step_size,
    batch_size,
    crossing_store,
    log,
    show_progress,
    chunk_size,
    integrator,
    minimum_field_magnitude,
    wall_bisection_steps,
    progress_refresh_steps,
    progress_interval_steps,
):
    """Trace every seed in both directions and stream raw crossing records."""
    major_radius = magnetic_field.geometry.R0
    initial_conditions_rtp = seed_data["initial_conditions_rtp"]
    n_fieldlines = initial_conditions_rtp.shape[0]
    if n_fieldlines > np.iinfo(np.int32).max:
        raise ValueError("The fieldline count exceeds the int32 raw-ID range.")
    fieldline_id = np.concatenate( (np.arange(n_fieldlines, dtype=np.int64), np.arange(n_fieldlines, dtype=np.int64)) )
    direction_column = np.concatenate( (np.zeros(n_fieldlines, dtype=np.int64), np.ones(n_fieldlines, dtype=np.int64)) )
    direction_sign = np.concatenate( (np.ones(n_fieldlines, dtype=np.float64), -np.ones(n_fieldlines, dtype=np.float64)) )
    directional_rtp = initial_conditions_rtp[fieldline_id]
    directional_xyz = RTP_to_XYZ_many(directional_rtp, major_radius)
    directional_phi = directional_rtp[:, 2]
    max_length = 2.0 * np.pi * major_radius * settings["SPINS"]

    direction_length = np.full((n_fieldlines, 2), np.nan)
    wall_xyz = np.full((n_fieldlines, 2, 3), np.nan)
    hit_wall = np.zeros((n_fieldlines, 2), dtype=bool)
    reached_limit = np.zeros((n_fieldlines, 2), dtype=bool)
    valid_trace = np.zeros((n_fieldlines, 2), dtype=bool)

    directional_count = directional_xyz.shape[0]
    batch_count = int(np.ceil(directional_count / batch_size))

    trace_start = perf_counter()
    for batch_index, start in enumerate(range(0, directional_count, batch_size), start=1):
        stop = min(start + batch_size, directional_count)
        result = integrate_directional_batch(
            directional_xyz[start:stop],
            directional_phi[start:stop],
            fieldline_id[start:stop],
            direction_column[start:stop],
            direction_sign[start:stop],
            magnetic_field,
            max_length,
            step_size,
            crossing_store,
            log,
            batch_index,
            batch_count,
            show_progress,
            chunk_size,
            integrator,
            minimum_field_magnitude,
            wall_bisection_steps,
            progress_refresh_steps,
            progress_interval_steps,
        )
        result_index = (result["fieldline_id"], result["direction_column"])
        direction_length[result_index] = result["path_length"]
        wall_xyz[result_index] = result["wall_xyz"]
        hit_wall[result_index] = result["hit_wall"]
        reached_limit[result_index] = result["reached_limit"]
        valid_trace[result_index] = result["valid_trace"]

    connection_length = np.sum(direction_length, axis=1)
    connection_length[~np.all(valid_trace, axis=1)] = np.nan
    wall_rtp = np.full_like(wall_xyz, np.nan)
    finite_wall = np.all(np.isfinite(wall_xyz), axis=-1)
    wall_rtp[finite_wall] = XYZ_to_RTP_many(wall_xyz[finite_wall], major_radius)
    trace_elapsed = perf_counter() - trace_start
    log.info("SOL tracing finished in %.3f seconds; captured %d crossings.", trace_elapsed, crossing_store.counts.sum())
    return {
        "direction_length": direction_length,
        "connection_length": connection_length,
        "wall_xyz": wall_xyz,
        "wall_rtp": wall_rtp,
        "hit_wall": hit_wall,
        "reached_limit": reached_limit,
        "valid_trace": valid_trace,
        "trace_length_limit_m": float(max_length),
        "trace_spins": int(settings["SPINS"]),
        "trace_lcfs_index": int(settings["LCFS_INDEX"]),
        "trace_vessel_radius_m": float(settings["VESSEL_RADIUS_M"]),
        "plane_phi_deg": np.linspace(360.0 / crossing_store.n_planes, 360.0, crossing_store.n_planes),
    }


def trace_connection_length_volume_paired(
    seed_data,
    settings,
    magnetic_field,
    step_size,
    batch_size,
    crossing_buffer_size,
    sink_factory,
    accumulator,
    raw_chunk_size,
    log,
    show_progress,
    chunk_size,
    integrator,
    minimum_field_magnitude,
    wall_bisection_steps,
    progress_refresh_steps,
    progress_interval_steps,
):
    """Trace paired directions and resolve each bounded crossing spool."""
    major_radius = magnetic_field.geometry.R0
    initial_conditions_rtp = seed_data["initial_conditions_rtp"]
    n_fieldlines = initial_conditions_rtp.shape[0]
    if n_fieldlines > np.iinfo(np.int32).max:
        raise ValueError("The fieldline count exceeds the int32 spool-ID range.")
    max_length = 2.0 * np.pi * major_radius * settings["SPINS"]
    fieldlines_per_batch = max(1, batch_size // 2)
    batch_count = int(np.ceil(n_fieldlines / fieldlines_per_batch))

    direction_length = np.full((n_fieldlines, 2), np.nan)
    connection_length = np.full(n_fieldlines, np.nan)
    wall_xyz = np.full((n_fieldlines, 2, 3), np.nan)
    hit_wall = np.zeros((n_fieldlines, 2), dtype=bool)
    reached_limit = np.zeros((n_fieldlines, 2), dtype=bool)
    valid_trace = np.zeros((n_fieldlines, 2), dtype=bool)
    seed_plane_for_fieldline = seed_data["seed_plane_index"][
        seed_data["seed_id"]
    ]
    total_crossings = 0
    trace_start = perf_counter()

    for batch_number, start in enumerate(
        range(0, n_fieldlines, fieldlines_per_batch),
        start=1,
    ):
        stop = min(start + fieldlines_per_batch, n_fieldlines)
        batch_fieldline = np.arange(start, stop, dtype=np.int64)
        fieldline_id = np.concatenate((batch_fieldline, batch_fieldline))
        direction_column = np.concatenate(
            (
                np.zeros(batch_fieldline.size, dtype=np.int64),
                np.ones(batch_fieldline.size, dtype=np.int64),
            )
        )
        direction_sign = np.concatenate(
            (
                np.ones(batch_fieldline.size, dtype=np.float64),
                -np.ones(batch_fieldline.size, dtype=np.float64),
            )
        )
        directional_rtp = initial_conditions_rtp[fieldline_id]
        directional_xyz = RTP_to_XYZ_many(
            directional_rtp,
            major_radius,
        )
        sink = sink_factory(batch_number)
        crossing_store = PlaneCrossingStore(
            settings["N_PLANES"],
            crossing_buffer_size,
            sink,
        )
        try:
            result = integrate_directional_batch(
                directional_xyz,
                directional_rtp[:, 2],
                fieldline_id,
                direction_column,
                direction_sign,
                magnetic_field,
                max_length,
                step_size,
                crossing_store,
                log,
                batch_number,
                batch_count,
                show_progress,
                chunk_size,
                integrator,
                minimum_field_magnitude,
                wall_bisection_steps,
                progress_refresh_steps,
                progress_interval_steps,
            )
            result_index = (
                result["fieldline_id"],
                result["direction_column"],
            )
            direction_length[result_index] = result["path_length"]
            wall_xyz[result_index] = result["wall_xyz"]
            hit_wall[result_index] = result["hit_wall"]
            reached_limit[result_index] = result["reached_limit"]
            valid_trace[result_index] = result["valid_trace"]
            batch_length = np.sum(direction_length[batch_fieldline], axis=1)
            batch_valid = np.all(valid_trace[batch_fieldline], axis=1)
            batch_length[~batch_valid] = np.nan
            connection_length[batch_fieldline] = batch_length

            for plane_index in np.unique(
                seed_plane_for_fieldline[batch_fieldline]
            ):
                on_plane = (
                    seed_plane_for_fieldline[batch_fieldline] == plane_index
                )
                seed_fieldline = batch_fieldline[on_plane]
                sink.append_rtp(
                    int(plane_index),
                    initial_conditions_rtp[seed_fieldline],
                    seed_fieldline,
                    np.zeros(seed_fieldline.size, dtype=np.int8),
                )
            sink.consume(
                accumulator,
                connection_length,
                raw_chunk_size,
            )
            total_crossings += int(crossing_store.counts.sum())
        except Exception:
            sink.abort()
            raise

    wall_rtp = np.full_like(wall_xyz, np.nan)
    finite_wall = np.all(np.isfinite(wall_xyz), axis=-1)
    wall_rtp[finite_wall] = XYZ_to_RTP_many(
        wall_xyz[finite_wall],
        major_radius,
    )
    log.info(
        "Paired SOL tracing finished in %.3f seconds; processed %d "
        "crossings through bounded batch spools.",
        perf_counter() - trace_start,
        total_crossings,
    )
    return {
        "direction_length": direction_length,
        "connection_length": connection_length,
        "wall_xyz": wall_xyz,
        "wall_rtp": wall_rtp,
        "hit_wall": hit_wall,
        "reached_limit": reached_limit,
        "valid_trace": valid_trace,
        "trace_length_limit_m": float(max_length),
        "trace_spins": int(settings["SPINS"]),
        "trace_lcfs_index": int(settings["LCFS_INDEX"]),
        "trace_vessel_radius_m": float(settings["VESSEL_RADIUS_M"]),
        "plane_phi_deg": np.linspace(
            360.0 / settings["N_PLANES"],
            360.0,
            settings["N_PLANES"],
        ),
    }


def save_trace_metadata(
    data_dir,
    seed_data,
    trace_data,
    major_radius,
):
    """Save seed and per-field-line trace metadata."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    small_outputs = {
        "plane_phi_deg": trace_data["plane_phi_deg"],
        "seed_initial_conditions_rtp": seed_data["initial_conditions_rtp"],
        "seed_id": seed_data["seed_id"],
        "seed_plane_index": seed_data["seed_plane_index"],
        "seed_phi_deg": seed_data["seed_phi_deg"],
        "seed_counts": seed_data["seed_counts"],
        "major_radius_m": np.asarray(major_radius),
        TRACE_LENGTH_LIMIT_FILENAME.removesuffix(".npy"): np.asarray(
            trace_data["trace_length_limit_m"]
        ),
        TRACE_SPINS_FILENAME.removesuffix(".npy"): np.asarray(
            trace_data["trace_spins"], dtype=np.int64
        ),
        TRACE_LCFS_INDEX_FILENAME.removesuffix(".npy"): np.asarray(
            trace_data["trace_lcfs_index"], dtype=np.int64
        ),
        TRACE_VESSEL_RADIUS_FILENAME.removesuffix(".npy"): np.asarray(
            trace_data["trace_vessel_radius_m"]
        ),
        "fieldline_connection_length_m": trace_data["connection_length"],
        "direction_connection_length_m": trace_data["direction_length"],
        "wall_intersection_rtp": trace_data["wall_rtp"],
        "hit_wall": trace_data["hit_wall"],
        "reached_max_length": trace_data["reached_limit"],
        "valid_trace": trace_data["valid_trace"],
    }
    for name, values in small_outputs.items():
        np.save(data_dir / name, values)
    return data_dir


def save_trace_outputs(
    data_dir,
    seed_data,
    trace_data,
    crossing_writer,
    major_radius,
    log,
):
    """Finish append-only raw shards and save compact trace metadata."""
    data_dir = Path(data_dir)
    seed_plane_for_fieldline = seed_data["seed_plane_index"][
        seed_data["seed_id"]
    ]
    if trace_data["connection_length"].size > np.iinfo(np.int32).max:
        raise ValueError("The fieldline count exceeds the int32 raw-ID range.")

    for plane_index in range(crossing_writer.n_planes):
        seed_fieldlines = np.flatnonzero(seed_plane_for_fieldline == plane_index)
        if seed_fieldlines.size:
            crossing_writer.append_rtp(
                plane_index,
                seed_data["initial_conditions_rtp"][seed_fieldlines],
                seed_fieldlines.astype(np.int32, copy=False),
                np.zeros(seed_fieldlines.size, dtype=np.int8),
            )

    save_trace_metadata(
        data_dir,
        seed_data,
        trace_data,
        major_radius,
    )
    crossing_writer.finish(trace_data["connection_length"])
    trace_data["crossing_source"] = ShardedPlaneCrossingSource(data_dir)
    trace_data["fieldline_connection_length"] = trace_data[
        "connection_length"
    ]
    log.info(
        "Saved %d raw SOL samples across %d toroidal planes: %s",
        crossing_writer.counts.sum(),
        crossing_writer.n_planes,
        data_dir,
    )
    return data_dir


def make_color_scale(values, color_scale, n_levels, value_min, value_max):
    """Resolve a shared color scale from field-line connection lengths."""
    data_min = np.inf
    data_max = -np.inf
    for start in range(0, values.size, COLOR_RANGE_CHUNK_SIZE):
        chunk = np.asarray(values[start : start + COLOR_RANGE_CHUNK_SIZE])
        positive = chunk[np.isfinite(chunk) & (chunk > 0.0)]
        if positive.size:
            data_min = min(data_min, float(positive.min()))
            data_max = max(data_max, float(positive.max()))
    if not np.isfinite(data_min):
        raise ValueError("No positive finite connection lengths are available.")

    value_min = data_min if value_min is None else float(value_min)
    value_max = data_max if value_max is None else float(value_max)
    if np.isclose(value_min, value_max):
        delta = max(0.01 * value_min, np.finfo(float).eps)
        value_min -= delta
        value_max += delta
    if value_min >= value_max:
        raise ValueError("The resolved color limits require VMIN < VMAX.")

    if color_scale == "log":
        levels = np.geomspace(value_min, value_max, n_levels)
        norm = LogNorm(vmin=value_min, vmax=value_max)
    elif color_scale == "linear":
        levels = np.linspace(value_min, value_max, n_levels)
        norm = Normalize(vmin=value_min, vmax=value_max)
    else:
        raise ValueError('COLOR_SCALE must be either "log" or "linear".')

    clipped_below = data_min < value_min
    clipped_above = data_max > value_max
    if clipped_below and clipped_above:
        extend = "both"
    elif clipped_below:
        extend = "min"
    elif clipped_above:
        extend = "max"
    else:
        extend = "neither"
    return levels, norm, extend


def _unique_plane_samples(points_rtp, values, max_samples, sample_seed):
    finite = (
        np.all(np.isfinite(points_rtp), axis=1)
        & np.isfinite(values)
        & (values > 0.0)
    )
    points_rtp = points_rtp[finite]
    values = values[finite]
    if not points_rtp.size:
        return points_rtp, values

    if max_samples is not None and points_rtp.shape[0] > max_samples:
        sample_indices = np.sort(
            np.random.default_rng(sample_seed).choice(
                points_rtp.shape[0],
                max_samples,
                replace=False,
            )
        )
        points_rtp = points_rtp[sample_indices]
        values = values[sample_indices]

    x = points_rtp[:, 0] * np.cos(points_rtp[:, 1])
    z = points_rtp[:, 0] * np.sin(points_rtp[:, 1])
    _, unique_indices = np.unique(
        np.column_stack((x, z)),
        axis=0,
        return_index=True,
    )
    unique_indices.sort()
    return points_rtp[unique_indices], values[unique_indices]


def extend_plot_samples_to_wall(x, z, values, vessel_radius):
    """Append a plot-only wall ring using nearest-sample values in x-z space.

    Inputs must be finite, unique samples. Empty slices remain empty.
    The 720-point ring approximates the circular wall without tracing new lines.
    """
    if not len(values):
        return x, z, values
    angles = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    wall_points = vessel_radius * np.column_stack((np.cos(angles), np.sin(angles)))
    distances, indices = cKDTree(np.column_stack((x, z))).query(wall_points)
    # Avoid duplicate vertices when saved samples already lie on the ring.
    missing = distances > np.finfo(np.float64).eps * max(1.0, vessel_radius)
    return (
        np.concatenate((x, wall_points[missing, 0])),
        np.concatenate((z, wall_points[missing, 1])),
        np.concatenate((values, values[indices[missing]])),
    )


def plot_plane_samples(
    points_rtp,
    values,
    boundary,
    phi_deg,
    levels,
    norm,
    extend,
    plot_dir,
    log,
    params,
):
    """Plot one unstructured slice with LCFS-interior triangles masked."""
    points_rtp, values = _unique_plane_samples(
        points_rtp,
        values,
        params["PLOT_MAX_SAMPLES"],
        params["PLOT_SAMPLE_SEED"],
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    color_artist = None
    if points_rtp.shape[0] >= 3:
        x = points_rtp[:, 0] * np.cos(points_rtp[:, 1])
        z = points_rtp[:, 0] * np.sin(points_rtp[:, 1])
        try:
            plot_values = values
            if params.get("PLOT_EXTEND_TO_WALL", False):
                x, z, plot_values = extend_plot_samples_to_wall(
                    x, z, values, params["VESSEL_RADIUS_M"]
                )
            triangulation = mtri.Triangulation(x, z)
            triangle_x = x[triangulation.triangles]
            triangle_z = z[triangulation.triangles]
            triangle_probes = np.stack(
                (
                    np.column_stack(
                        (triangle_x.mean(axis=1), triangle_z.mean(axis=1))
                    ),
                    np.column_stack(
                        (
                            0.5 * (triangle_x[:, 0] + triangle_x[:, 1]),
                            0.5 * (triangle_z[:, 0] + triangle_z[:, 1]),
                        )
                    ),
                    np.column_stack(
                        (
                            0.5 * (triangle_x[:, 1] + triangle_x[:, 2]),
                            0.5 * (triangle_z[:, 1] + triangle_z[:, 2]),
                        )
                    ),
                    np.column_stack(
                        (
                            0.5 * (triangle_x[:, 2] + triangle_x[:, 0]),
                            0.5 * (triangle_z[:, 2] + triangle_z[:, 0]),
                        )
                    ),
                ),
                axis=1,
            )
            closed_boundary = np.vstack((boundary, boundary[0]))
            inside_lcfs = MplPath(closed_boundary).contains_points(
                triangle_probes.reshape(-1, 2)
            ).reshape(-1, triangle_probes.shape[1]).any(axis=1)
            triangulation.set_mask(inside_lcfs)
            if np.all(inside_lcfs):
                raise ValueError("Every triangulation element is inside the LCFS.")

            color_artist = ax.tricontourf(
                triangulation,
                plot_values,
                levels=levels,
                norm=norm,
                cmap=params["COLORMAP"],
                extend=extend,
            )
        except (RuntimeError, ValueError) as exc:
            log.warning(
                "Falling back to scatter at phi=%g deg: %s",
                phi_deg,
                exc,
            )

    if color_artist is None and points_rtp.size:
        x = points_rtp[:, 0] * np.cos(points_rtp[:, 1])
        z = points_rtp[:, 0] * np.sin(points_rtp[:, 1])
        color_artist = ax.scatter(
            x,
            z,
            c=values,
            s=4.0,
            linewidths=0.0,
            norm=norm,
            cmap=params["COLORMAP"],
        )
    elif color_artist is None:
        ax.text(
            0.5,
            0.5,
            "No connection-length samples",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    closed_boundary = np.vstack((boundary, boundary[0]))
    ax.plot(
        closed_boundary[:, 0],
        closed_boundary[:, 1],
        color="black",
        linewidth=1.0,
        label="LCFS",
    )
    vessel_radius = params["VESSEL_RADIUS_M"]
    vessel_angle = np.linspace(0.0, 2.0 * np.pi, 720)
    ax.plot(
        vessel_radius * np.cos(vessel_angle),
        vessel_radius * np.sin(vessel_angle),
        color="0.35",
        linewidth=1.0,
        label="Vessel wall",
    )

    phi_phys_deg = (phi_deg + params["PHYSICAL_PHI_OFFSET_DEG"]) % 360.0
    ax.set_title(
        "Connection length samples\n"
        f"$\\phi_{{phy}}={phi_phys_deg:03.0f}^\\circ$ CW from North split, "
        f"$\\phi_c={phi_deg:03.0f}^\\circ$"
    )
    ax.set_xlabel(r"$x=\rho\cos\theta$ [m]")
    ax.set_ylabel(r"$z=\rho\sin\theta$ [m]")
    ax.set_xlim(-vessel_radius, vessel_radius)
    ax.set_ylim(-vessel_radius, vessel_radius)
    ax.set_aspect("equal")
    ax.grid(linewidth=0.4, color="0.75")
    ax.legend(loc="upper right")
    if color_artist is not None:
        colorbar = fig.colorbar(color_artist, ax=ax, pad=0.03)
        colorbar.set_label("Connection length [m]")

    plot_name = f"connection_length_{phi_deg:03.0f}.png"
    fig.savefig(Path(plot_dir) / plot_name, dpi=params["DPI"])
    log.info(
        "Saved figure with %d samples: %s/%s",
        points_rtp.shape[0],
        plot_dir,
        plot_name,
    )
    plt.close(fig)
    gc.collect()


def plot_all_planes(magnetic_data, lcfs_index, trace_data, plot_dir, log, params, *, plane_indices=None):
    """Produce one unstructured filled-contour plot per toroidal plane."""
    fieldline_values = trace_data["fieldline_connection_length"]
    source = trace_data["crossing_source"]
    levels, norm, extend = make_color_scale(
        fieldline_values,
        params["COLOR_SCALE"],
        params["N_LEVELS"],
        params["VMIN"],
        params["VMAX"],
    )
    plane_angles = trace_data["plane_phi_deg"]
    if plane_indices is None:
        plane_indices = range(len(plane_angles))
    for plane_index in plane_indices:
        phi_deg = plane_angles[plane_index]
        point_blocks = []
        value_blocks = []
        for chunk in source.iter_plane_chunks(
            plane_index,
            COLOR_RANGE_CHUNK_SIZE,
        ):
            point_blocks.append(chunk.points_rtp)
            value_blocks.append(chunk.connection_length_m)
        if point_blocks:
            plane_points = np.concatenate(point_blocks)
            plane_values = np.concatenate(value_blocks)
        else:
            plane_points = np.empty((0, 3), dtype=np.float64)
            plane_values = np.empty(0, dtype=np.float64)
        boundary, _ = load_lcfs_boundary(
            magnetic_data,
            phi_deg,
            lcfs_index,
            spline_smoothing=params["LCFS_SPLINE_SMOOTHING"],
            boundary_points=params["LCFS_BOUNDARY_POINTS"],
        )
        plot_plane_samples(
            plane_points,
            plane_values,
            boundary,
            phi_deg,
            levels,
            norm,
            extend,
            plot_dir,
            log,
            params,
        )


def _require_positive_integer(params, key):
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer.")


def validate_runtime_settings(params):
    """Validate connection-length inputs before allocating tracing buffers."""
    if not isinstance(params.get("PLOT_EXTEND_TO_WALL", False), bool):
        raise ValueError("PLOT_EXTEND_TO_WALL must be a boolean.")
    for key in (
        "SPINS",
        "N_PLANES",
        "N_SEED_PLANES",
        "N_RHO",
        "N_THETA",
        "BATCH_SIZE",
        "CROSSING_BUFFER_SIZE",
        "STEP_CHUNK_SIZE",
        "WALL_BISECTION_STEPS",
        "PROGRESS_INTERVAL_STEPS",
        "PROGRESS_REFRESH_STEPS",
        "LCFS_BOUNDARY_POINTS",
        "N_LEVELS",
        "DPI",
    ):
        _require_positive_integer(params, key)
    if params["N_PLANES"] > np.iinfo(np.int16).max:
        raise ValueError("N_PLANES exceeds the int16 crossing-index capacity.")
    if params["N_RHO"] < 2 or params["N_THETA"] < 3:
        raise ValueError("The sparse grid requires N_RHO >= 2 and N_THETA >= 3.")
    if params["LCFS_BOUNDARY_POINTS"] < 4:
        raise ValueError("LCFS_BOUNDARY_POINTS must be at least four.")
    if params["N_LEVELS"] < 2:
        raise ValueError("N_LEVELS must be at least two.")
    if (
        isinstance(params["LCFS_INDEX"], bool)
        or not isinstance(params["LCFS_INDEX"], int)
        or params["LCFS_INDEX"] < 0
    ):
        raise ValueError("LCFS_INDEX must be a non-negative integer.")
    if (
        isinstance(params["PLOT_SAMPLE_SEED"], bool)
        or not isinstance(params["PLOT_SAMPLE_SEED"], int)
    ):
        raise ValueError("PLOT_SAMPLE_SEED must be an integer.")

    for key in (
        "SHOW_PROGRESS",
        "GENERATE_PLOTS",
        "ENABLE_ERRFIELD",
    ):
        if not isinstance(params[key], bool):
            raise ValueError(f"{key} must be a boolean.")
    if params["INTEGRATOR"] not in {"midpoint", "rk4"}:
        raise ValueError('INTEGRATOR must be either "midpoint" or "rk4".')
    if params["COLOR_SCALE"] not in {"log", "linear"}:
        raise ValueError('COLOR_SCALE must be either "log" or "linear".')

    step_size = float(params["STEP_SIZE_M"])
    major_radius = float(params["MAJOR_RADIUS_M"])
    vessel_radius = float(params["VESSEL_RADIUS_M"])
    if not np.isfinite(step_size) or step_size <= 0.0:
        raise ValueError("STEP_SIZE_M must be positive and finite.")
    if not major_radius > vessel_radius > 0.0:
        raise ValueError(
            "Require MAJOR_RADIUS_M > VESSEL_RADIUS_M > 0."
        )
    if float(params["MIN_FIELD_MAGNITUDE"]) <= 0.0:
        raise ValueError("MIN_FIELD_MAGNITUDE must be positive.")
    if float(params["LCFS_SPLINE_SMOOTHING"]) < 0.0:
        raise ValueError("LCFS_SPLINE_SMOOTHING must be non-negative.")
    if not np.isfinite(float(params["SEED_PHI_DEG"])):
        raise ValueError("SEED_PHI_DEG must be finite.")
    if not np.isfinite(float(params["PHYSICAL_PHI_OFFSET_DEG"])):
        raise ValueError("PHYSICAL_PHI_OFFSET_DEG must be finite.")
    if not 0.0 <= float(params["RHO_MIN"]) < float(params["RHO_MAX"]):
        raise ValueError("Require 0 <= RHO_MIN < RHO_MAX.")
    if float(params["RHO_MAX"]) > vessel_radius:
        raise ValueError("RHO_MAX must not exceed VESSEL_RADIUS_M.")
    if float(params["LCFS_CLEARANCE_M"]) < 0.0:
        raise ValueError("LCFS_CLEARANCE_M must be non-negative.")

    seed_plane_degrees(
        params["N_SEED_PLANES"],
        float(params["SEED_PHI_DEG"]),
        params["N_PLANES"],
    )

    plot_max_samples = params["PLOT_MAX_SAMPLES"]
    if plot_max_samples is not None and (
        isinstance(plot_max_samples, bool)
        or not isinstance(plot_max_samples, int)
        or plot_max_samples <= 0
    ):
        raise ValueError("PLOT_MAX_SAMPLES must be null or a positive integer.")

    validate_crossing_step(step_size, major_radius, vessel_radius, params["N_PLANES"])


def validate_crossing_step(step_size, major_radius, vessel_radius, n_planes):
    """Require short steps for the release single-plane crossing reconstruction."""
    plane_spacing = 2.0 * np.pi / n_planes
    conservative_limit = (
        0.5 * (major_radius - vessel_radius) * plane_spacing
    )
    if step_size > conservative_limit:
        raise ValueError(
            f"STEP_SIZE_M={step_size:g} is too large for single-crossing "
            f"reconstruction; use <= {conservative_limit:g} m."
        )
