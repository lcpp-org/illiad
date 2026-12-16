"""Experimental fixed-angle SOL tracing on selected structured launch planes."""

import json
import math
from time import perf_counter

import numpy as np
import warp as wp
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

from .._poincare_angle import AngleField
from ..mesh import load_field
from ..mesh.warp_mesh import (
    GridGeometry, ScalarGrid, _corner_indices, _geometry, get_weights,
    interpolate_scalar, xyz_to_rtp,
)
from ..poincare_io import load_plane_coordinates, plane_index_at_angle
from . import regularizer, tracer
from .direct_plots import plot


@wp.struct
class RatioGrid:
    geometry: GridGeometry
    fr: wp.array3d(dtype=wp.float64)
    fz: wp.array3d(dtype=wp.float64)


def upload_ratios(field, device):
    grid = RatioGrid()
    periods = round(math.tau / field.period)
    grid.geometry = _geometry(field.fr.shape, field.R0, field.a, periods)
    grid.fr = wp.array(field.fr, dtype=wp.float64, device=device)
    grid.fz = wp.array(field.fz, dtype=wp.float64, device=device)
    return grid


@wp.func
def _rtp(rz: wp.vec2d, phi: wp.float64, R0: wp.float64):
    x = rz[0] - R0
    return wp.vec3d(wp.sqrt(x*x + rz[1]*rz[1]), wp.atan2(rz[1], x), phi)


@wp.func
def _rhs(grid: RatioGrid, rz: wp.vec2d, phi: wp.float64):
    # get_weights wraps clockwise angles and applies AngleField's last-cell
    # rule for exterior RK trial stages. No exterior endpoint is advanced.
    rtp = _rtp(rz, phi, grid.geometry.R0)
    if not wp.isfinite(rtp):
        return wp.vec2d(wp.float64(wp.NAN))
    w = get_weights(grid.geometry, rtp)
    result = wp.vec2d()
    total = wp.float64(0.0)
    for c in range(8):
        idx = _corner_indices(w, c)
        i, j, k = idx[0], idx[1], idx[2]
        result += w.volumes[c] * wp.vec2d(grid.fr[i, j, k], grid.fz[i, j, k])
        total += w.volumes[c]
    return result / total


@wp.func
def _step(grid: RatioGrid, rz: wp.vec2d, phi: wp.float64, h: wp.float64, rk4: bool):
    half = wp.float64(0.5) * h
    k1 = _rhs(grid, rz, phi)
    k2 = _rhs(grid, rz + half*k1, phi + half)
    if not rk4:
        return rz + h*k2
    k3 = _rhs(grid, rz + half*k2, phi + half)
    k4 = _rhs(grid, rz + h*k3, phi + h)
    return rz + (h / wp.float64(6.0)) * (k1 + wp.float64(2.0)*(k2 + k3) + k4)


@wp.func
def _xyz(rz: wp.vec2d, phi: wp.float64):
    return wp.vec3d(rz[0]*wp.cos(phi), -rz[0]*wp.sin(phi), rz[1])


@wp.func
def _proximity(table: ScalarGrid, rtp: wp.vec3d):
    return wp.abs(interpolate_scalar(table, get_weights(table.geometry, rtp)))


def trace_kernel(metrics):
    # Eliminate all distance queries and diagnostic state in the default kernel.
    @wp.kernel(module="unique", enable_backward=False, module_options={"max_unroll": 8})
    def chunk(
        grid: RatioGrid, positions: wp.array(dtype=wp.vec2d),
        lengths: wp.array(dtype=wp.float64), status: wp.array(dtype=int),
        walls: wp.array(dtype=wp.vec3d), counts: wp.array(dtype=int),
        remaining: wp.array(dtype=int), table: ScalarGrid, closest: wp.array(dtype=wp.vec2d),
        forward_count: int, phi0: wp.float64, forward_h: wp.float64, chord: wp.float64,
        limit: wp.float64, rk4: bool, bisections: int, first: int, steps: int,
    ):
        row = wp.tid()
        if status[row] != 0:
            return
        h = forward_h if row < forward_count else -forward_h
        R0, a = grid.geometry.R0, grid.geometry.a
        rz = positions[row]
        s = lengths[row]
        state = int(0)
        if wp.static(metrics):
            if first == 0:
                best = wp.vec2d(_proximity(table, _rtp(rz, phi0, R0)), s)
            else:
                best = closest[row]

        for step in range(first, first + steps):
            phi = phi0 + wp.float64(step)*h
            end = _step(grid, rz, phi, h, rk4)
            delta = end - rz
            ds = wp.sqrt(wp.dot(delta, delta) + chord*rz[0]*end[0])
            if (not wp.isfinite(end) or not wp.isfinite(ds)
                    or ds <= wp.float64(0.0) or end[0] <= wp.float64(0.0)):
                state = 3
                counts[row] = step + 1
                break

            # Only terminal chords need Cartesian endpoints. Compare the wall
            # and length limit on the very same straight segment.
            x = end[0] - R0
            if x*x + end[1]*end[1] >= a*a:
                start = _xyz(rz, phi)
                segment = _xyz(end, phi + h) - start
                fraction = tracer._wall_fraction(start, segment, R0, a, bisections)
                ds = fraction * ds
                if ds <= limit - s:
                    state = 1
                    walls[row] = start + fraction * segment
            if state == 0 and ds >= limit - s:
                state = 2
            if wp.static(metrics):
                rtp = _rtp(end, phi + h, R0)
                if state == 1:
                    rtp = xyz_to_rtp(walls[row], R0)
                elif state == 2:
                    start_xyz = _xyz(rz, phi)
                    segment_xyz = _xyz(end, phi + h) - start_xyz
                    terminal = start_xyz + ((limit - s) / wp.length(segment_xyz))*segment_xyz
                    rtp = xyz_to_rtp(terminal, R0)
                distance = _proximity(table, rtp)
                if distance < best[0]:
                    best = wp.vec2d(distance, wp.min(s + ds, limit))
            s = limit if state == 2 else s + ds
            rz = end
            if state != 0:
                counts[row] = step + 1
                break
        positions[row] = rz
        lengths[row] = s
        if wp.static(metrics):
            closest[row] = best
        if state != 0:
            status[row] = state
            wp.atomic_sub(remaining, 0, 1)

    return chunk


def trace_batch(kernel, grid, table, starts, forward_count, phi, h, limit, p):
    device = grid.fr.device
    n = len(starts)
    positions = wp.array(starts, dtype=wp.vec2d, device=device)
    lengths = wp.zeros(n, dtype=wp.float64, device=device)
    status = wp.zeros(n, dtype=wp.int32, device=device)
    walls = wp.full(n, wp.vec3d(float("nan")), dtype=wp.vec3d, device=device)
    counts = wp.zeros(n, dtype=wp.int32, device=device)
    remaining = wp.full(1, n, dtype=wp.int32, device=device)
    closest = wp.empty(n if p["LCFS_METRICS"] else 0, dtype=wp.vec2d, device=device)
    chord = p["CHORD_FACTOR"]
    max_steps = p["MAX_STEPS"]
    chunk_size = p["STEP_CHUNK_SIZE"]
    args = [grid, positions, lengths, status, walls, counts, remaining, table, closest,
            forward_count, phi, h, chord, limit, p["INTEGRATOR"] == "rk4", p["WALL_BISECTION_STEPS"]]
    wp.synchronize_device(device)
    start = perf_counter()
    for first in range(0, max_steps, chunk_size):
        wp.launch(kernel, n, args + [first, min(chunk_size, max_steps - first)], device=device)
        if not remaining.numpy()[0]:
            break
    elapsed = perf_counter() - start
    states = status.numpy()
    attempts = counts.numpy()
    attempts[states == 0] = max_steps
    states[states == 0] = 4
    return lengths.numpy(), states, walls.numpy(), closest.numpy(), int(attempts.sum()), elapsed


def configure(p, magnetic_data):
    p.setdefault("STEP_RAD", 0.001)
    p.setdefault("INTEGRATOR", "rk4")
    p["INTEGRATOR"] = p["INTEGRATOR"].lower()
    p.setdefault("LCFS_METRICS", False)
    p.setdefault("LCFS_CLEARANCE_M", 0.0)
    p.setdefault("LCFS_SPLINE_SMOOTHING", tracer.LCFS_SPLINE_SMOOTHING)
    p.setdefault("LCFS_BOUNDARY_POINTS", tracer.LCFS_BOUNDARY_POINTS)
    index = p["LCFS_INDEX"]
    if type(index) is not int or index < 0:
        raise ValueError("LCFS_INDEX must resolve to a non-negative integer.")
    for key in ("SPINS", "BATCH_SIZE", "STEP_CHUNK_SIZE", "WALL_BISECTION_STEPS",
                "N_RHO", "N_THETA", "LCFS_BOUNDARY_POINTS"):
        tracer._require_positive_integer(p, key)
    if (p["INTEGRATOR"] not in ("midpoint", "rk4") or isinstance(p["STEP_RAD"], bool)
            or not 0 < p["STEP_RAD"] < math.pi):
        raise ValueError("Use midpoint or rk4 and 0 < STEP_RAD < pi.")
    if p["N_RHO"] < 2 or p["N_THETA"] < 3 or p["LCFS_BOUNDARY_POINTS"] < 4:
        raise ValueError("Require N_RHO >= 2, N_THETA >= 3 and LCFS_BOUNDARY_POINTS >= 4.")
    if not 0 <= p["RHO_MIN"] < p["RHO_MAX"] < math.inf:
        raise ValueError("Require finite 0 <= RHO_MIN < RHO_MAX.")
    for key in ("LCFS_CLEARANCE_M", "LCFS_SPLINE_SMOOTHING"):
        if not 0 <= p[key] < math.inf:
            raise ValueError(f"{key} must be finite and nonnegative.")
    for key in ("LCFS_METRICS", "GENERATE_PLOTS"):
        if not isinstance(p[key], bool):
            raise ValueError(f"{key} must be a boolean.")
    if p["GENERATE_PLOTS"]:
        for key in ("N_LEVELS", "DPI"):
            tracer._require_positive_integer(p, key)
        if p["N_LEVELS"] < 2 or p["COLOR_SCALE"] not in ("log", "linear"):
            raise ValueError("Use at least two levels and log or linear color scale.")

    saved = load_plane_coordinates(magnetic_data)
    angles = p["SEED_PHI_DEG"]
    if isinstance(angles, list):
        if not angles or p.get("N_SEED_PLANES", len(angles)) != len(angles):
            raise ValueError("SEED_PHI_DEG must list one angle per selected plane.")
        p["N_SEED_PLANES"] = len(angles)
    else:
        _, angles = tracer.seed_plane_degrees(p.setdefault("N_SEED_PLANES", 1), angles,
                                              p.setdefault("N_PLANES", len(saved)))
    indices = [plane_index_at_angle(magnetic_data, angle) for angle in angles]
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate magnetic launch planes.")
    p["PLANE_INDICES"] = indices
    p["PLANE_PHI_DEG"] = saved[indices].tolist()
    p["TRACE_LENGTH_LIMIT_M"] = math.tau * p["MAJOR_RADIUS_M"] * p["SPINS"]
    p["CHORD_FACTOR"] = 4.0 * math.sin(p["STEP_RAD"] / 2.0)**2
    # Every continuing chord is at least this long at the inboard wall.
    min_step = (p["MAJOR_RADIUS_M"] - p["VESSEL_RADIUS_M"]) * math.sqrt(p["CHORD_FACTOR"])
    if min_step <= 0 or p["TRACE_LENGTH_LIMIT_M"] / min_step > np.iinfo(np.int32).max - 1:
        raise ValueError("STEP_RAD and SPINS exceed the int32 directional step range.")
    p["MAX_STEPS"] = math.ceil(p["TRACE_LENGTH_LIMIT_M"] / min_step) + 1
    p["DIRECTIONS"] = ["+B", "-B"]
    p["STATUS_CODES"] = {"inactive": -1, "wall": 1, "length_limit": 2, "invalid": 3, "step_limit": 4}


def boundary_at(data, phi, p):
    return tracer.load_lcfs_boundary(
        data, phi, p["LCFS_INDEX"], spline_smoothing=p["LCFS_SPLINE_SMOOTHING"],
        boundary_points=p["LCFS_BOUNDARY_POINTS"])[0]


def proximity_table(data, p, geometry, device):
    """Approximate same-plane signed distance on magnetic nodes, never 3-D distance."""
    angles = load_plane_coordinates(data)
    if not np.allclose(angles, np.linspace(360/len(angles), 360, len(angles)), rtol=0, atol=1e-10):
        raise ValueError("LCFS_METRICS requires uniformly spaced full-torus magnetic planes.")
    nr, nt = geometry.nr, geometry.ntheta
    _, _, _, _, x, z = regularizer.make_regular_grid(nr, nt, 0, geometry.a)
    points = np.column_stack((x.ravel(), z.ravel()))
    values = np.empty((nr, nt, len(angles)))
    for k, angle in enumerate(angles):
        boundary = boundary_at(data, angle, p)
        distance = cKDTree(boundary).query(points)[0].reshape(nt, nr)
        # Interpolate signed values before taking abs to avoid smearing the zero.
        distance[~regularizer.exterior_mask(boundary, x, z)] *= -1
        values[..., k] = distance.T
    table = ScalarGrid()
    table.geometry = _geometry(values.shape, geometry.R0, geometry.a, 1)
    table.values = wp.array(values, dtype=wp.float64, device=device)
    return table


def launch_masks(x, z, rho, boundary, p):
    points = np.column_stack((x.ravel(), z.ravel()))
    # The spline is ordered counterclockwise. Expand by roundoff to include its edge.
    path = MplPath(np.vstack((boundary, boundary[0])))
    inside = path.contains_points(points, radius=32*np.finfo(float).eps*p["MAJOR_RADIUS_M"])
    inside = inside.reshape(x.shape)
    vessel = rho < p["VESSEL_RADIUS_M"]
    active = vessel & ~inside
    if p["LCFS_CLEARANCE_M"]:
        distance = tracer.minimum_boundary_distance(points[active.ravel()], boundary)
        active[active] = distance > p["LCFS_CLEARANCE_M"]
    return inside, vessel, active


def trace_plane(p, plane, phi, boundary, nodes, kernel, grid, table, h, stats):
    rho, theta, radius, _, x, z = nodes
    inside, vessel, active = launch_masks(x, z, radius, boundary, p)
    ids = np.flatnonzero(active)
    n = len(ids)
    stats["active_points"] += n
    shape = active.shape + (2,)  # Last dimension follows +B, -B.
    length = np.full(shape, np.nan)
    status = np.full(shape, -1, dtype=np.int8)
    wall = np.full(shape + (3,), np.nan)
    if p["LCFS_METRICS"]:
        minimum = np.full(shape, np.nan)
        at_minimum = np.full(shape, np.nan)

    for first in range(0, 2*n, p["BATCH_SIZE"]):
        rows = np.arange(first, min(first + p["BATCH_SIZE"], 2*n))
        ij = np.unravel_index(ids[rows % n], active.shape)
        starts = np.column_stack((x[ij] + grid.geometry.R0, z[ij]))
        target = (*ij, rows // n)
        lengths, states, walls, closest, steps, elapsed = trace_batch(
            kernel, grid, table, starts, int(np.count_nonzero(rows < n)),
            math.radians(phi), h, p["TRACE_LENGTH_LIMIT_M"], p)
        length[target], status[target], wall[target] = lengths, states, walls
        if p["LCFS_METRICS"]:
            minimum[target], at_minimum[target] = closest.T
        stats["integration_s"] += elapsed
        stats["steps"] += steps
        stats["wall"] += int(np.count_nonzero(states == 1))
        stats["length_limit"] += int(np.count_nonzero(states == 2))
        stats["unsuccessful"] += int(np.count_nonzero(states > 2))

    total = length.sum(axis=-1)
    total[np.any(status > 2, axis=-1)] = np.nan
    result = dict(plane_index=plane, phi_deg=phi, rho_m=rho, theta_rad=theta,
                  inside_lcfs=inside, inside_vessel=vessel, active=active,
                  direction_length_m=length, connection_length_m=total,
                  status=status, wall_xyz_m=wall, wall_to_wall=np.all(status == 1, axis=-1),
                  lcfs_xz_m=boundary)
    if p["LCFS_METRICS"]:
        result.update(lcfs_distance_m=minimum, lcfs_path_m=at_minimum,
                      lcfs_min_m=minimum.min(axis=-1))
    return result


def run(p, configuration, data, output, log, started, **plot_options):
    configure(p, data)
    if output.exists():
        raise FileExistsError(output)
    device = tracer.resolve_device(p["DEVICE"])
    log.info("direct_grid %s on %s, step %g rad, %d planes, %.6g m per direction",
             p["INTEGRATOR"], device, p["STEP_RAD"], len(p["PLANE_INDICES"]), p["TRACE_LENGTH_LIMIT_M"])
    mesh = load_field(configuration)
    start = perf_counter()
    field = AngleField(mesh)
    del mesh
    prepared = perf_counter()
    grid = upload_ratios(field, device)
    h = field.sign * p["STEP_RAD"]
    p["FORWARD_STEP_RAD"] = h
    del field
    wp.synchronize_device(device)
    stats = dict(method="direct_grid", device=str(device), integrator=p["INTEGRATOR"],
                 step_rad=p["STEP_RAD"], planes=len(p["PLANE_INDICES"]), active_points=0,
                 steps=0, wall=0, length_limit=0, unsuccessful=0, integration_s=0.,
                 ratio_preprocessing_s=prepared-start, ratio_transfer_s=perf_counter()-prepared)
    table = ScalarGrid()
    if p["LCFS_METRICS"]:
        log.info("Building approximate same-plane LCFS distance table on all magnetic planes.")
        p["LCFS_DISTANCE_METHOD"] = "same-plane signed vertex distance interpolated at step endpoints"
        start = perf_counter()
        table = proximity_table(data, p, grid.geometry, device)
        wp.synchronize_device(device)
        stats["lcfs_table_s"] = perf_counter() - start
    kernel = trace_kernel(p["LCFS_METRICS"])
    wp.load_module(module=kernel.module, device=device)
    nodes = regularizer.make_regular_grid(p["N_RHO"], p["N_THETA"], p["RHO_MIN"], p["RHO_MAX"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "data").mkdir()
    (output / "settings.json").write_text(json.dumps(p, indent=4))
    for i, phi in zip(p["PLANE_INDICES"], p["PLANE_PHI_DEG"]):
        boundary = boundary_at(data, phi, p)
        result = trace_plane(p, i, phi, boundary, nodes, kernel, grid, table, h, stats)
        np.savez(output / "data" / f"direct_grid_{i:04d}.npz", **result)
        log.info("Plane %d (%g deg), %d active launches", i, phi, result["active"].sum())
        del result
    if p["GENERATE_PLOTS"]:
        plot(output, p, log, **plot_options)
    stats["directional_traces"] = 2 * stats["active_points"]
    stats["rhs_evaluations"] = stats["steps"] * (4 if p["INTEGRATOR"] == "rk4" else 2)
    if stats["integration_s"]:
        stats["traces_per_s"] = stats["directional_traces"] / stats["integration_s"]
        stats["steps_per_s"] = stats["steps"] / stats["integration_s"]
    if device.is_cuda and wp.is_mempool_enabled(device):
        stats["warp_pool_peak_bytes"] = wp.get_mempool_used_mem_high(device)
    stats["workflow_s"] = perf_counter() - started
    (output / "performance.json").write_text(json.dumps(stats, indent=4))
    log.info("SOL results %s\n%s", output, json.dumps(stats, indent=2))
