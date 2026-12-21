"""Numerical field-line tracing, toroidal crossings and inner-LCFS detection."""

import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from copy import copy
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ._config_schema import DEFAULT_TRACE_BLOCK_SPINS
from ._poincare_angle import AngleField, first_wall
from .mesh import Mesh
from .particle import FieldLine
from .utilities.coordtrans import RTP_to_XYZ_many, XYZ_to_RTP_many, vessel_boundary_event


_worker_solve = None


def _init_trace_worker(tracer, component_paths, nplanes, events):
    global _worker_solve
    for component, path in component_paths.items():
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        # A read-only ndarray view avoids memmap dispatch at each scalar corner read.
        setattr(tracer.field, component, np.asarray(array) if isinstance(tracer.field, AngleField) else array)
    _worker_solve = partial(tracer.trace_line, nplanes=nplanes, events=events)


def _trace_in_worker(line):
    return _worker_solve(line)


def _phi_from_xyz(points_xyz):
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    phi = -np.arctan2(points_xyz[..., 1], points_xyz[..., 0])
    return np.where(phi < 0.0, phi + 2.0 * np.pi, phi)


def launch_seeds(sampling):
    radii = np.linspace(sampling["START_RADIUS"], sampling["END_RADIUS"], sampling["NLINES"])
    return np.column_stack((radii, np.full_like(radii, np.deg2rad(sampling["IC_THETA_DEG"])),
                            np.full_like(radii, np.deg2rad(sampling["IC_PHI_DEG"]))))


def _angular_grid(phi, nplanes):
    """Snap only roundoff from the XYZ round trip and grid division."""
    grid = phi / (2*np.pi / nplanes)
    nearest = np.rint(grid)
    return np.where(np.abs(grid - nearest) <= 4*np.finfo(float).eps*nplanes, nearest, grid)


def launch_grid_positions(seeds_rtp, major_radius, nplanes, *, angular=False):
    """Toroidal launch positions in units of the Poincaré grid spacing."""
    # Use the same XYZ round trip and grid arithmetic as the crossing detector.
    # Even on a nominal launch plane, roundoff can put the seed to one side.
    phi = _phi_from_xyz(RTP_to_XYZ_many(seeds_rtp, major_radius))
    return _angular_grid(phi, nplanes) if angular else phi / (2*np.pi / nplanes)


def omitted_seed_planes(seeds_rtp, major_radius, nplanes, *, angular=False):
    """Plane whose t=0 crossing is excluded, or -1 for an off-plane seed."""
    position = launch_grid_positions(seeds_rtp, major_radius, nplanes, angular=angular)
    index = position.astype(int)
    return np.where(position == index, (index - 1) % nplanes, -1)


def _unwrap_phi_local(phi_wrapped, phi_ref_wrapped, phi_ref_unwrapped):
    delta = np.arctan2(
        np.sin(phi_wrapped - phi_ref_wrapped),
        np.cos(phi_wrapped - phi_ref_wrapped),
    )
    return phi_ref_unwrapped + delta


def _crossing_ids(phi0, phi1, plane_spacing):
    if phi1 > phi0:
        first_cross = int(np.floor(phi0 / plane_spacing)) + 1
        last_cross = int(np.floor(phi1 / plane_spacing))
        if last_cross < first_cross:
            return ()
        return range(first_cross, last_cross + 1)

    first_cross = int(np.ceil(phi0 / plane_spacing)) - 1
    last_cross = int(np.ceil(phi1 / plane_spacing))
    if first_cross < last_cross:
        return ()
    return range(first_cross, last_cross - 1, -1)


def _extract_plane_crossings(solution, t_values, xyz_values, nplanes):
    if solution is None or nplanes == 0 or t_values.size < 2:
        return [np.empty((0, 3), dtype=np.float64) for _ in range(nplanes)]

    plane_spacing = (2.0 * np.pi) / nplanes
    plane_hits = [[] for _ in range(nplanes)]
    wrapped_phi = _phi_from_xyz(xyz_values)
    unwrapped_phi = np.unwrap(wrapped_phi)

    def solve_segment_crossings(t0, t1, xyz0, xyz1, phi0_wrapped, phi1_wrapped, phi0_unwrapped, phi1_unwrapped):
        delta_phi = phi1_unwrapped - phi0_unwrapped
        if delta_phi == 0.0:
            return

        if abs(delta_phi) > (np.pi / 2.0):
            tm = 0.5 * (t0 + t1)
            xyz_mid = np.asarray(solution(tm), dtype=np.float64)
            phi_mid_wrapped = float(_phi_from_xyz(xyz_mid))
            phi_mid_unwrapped = _unwrap_phi_local(phi_mid_wrapped, phi0_wrapped, phi0_unwrapped)
            solve_segment_crossings(t0, tm, xyz0, xyz_mid, phi0_wrapped, phi_mid_wrapped, phi0_unwrapped, phi_mid_unwrapped)
            solve_segment_crossings(tm, t1, xyz_mid, xyz1, phi_mid_wrapped, phi1_wrapped, phi_mid_unwrapped, phi1_unwrapped)
            return

        for cross_id in _crossing_ids(phi0_unwrapped, phi1_unwrapped, plane_spacing):
            target_phi = cross_id * plane_spacing
            plane_index = (cross_id - 1) % nplanes

            def phi_residual(t, target=target_phi, phi_ref_wrapped=phi0_wrapped, phi_ref_unwrapped=phi0_unwrapped):
                xyz = np.asarray(solution(t), dtype=np.float64)
                phi_wrapped = float(_phi_from_xyz(xyz))
                phi_unwrapped = _unwrap_phi_local(phi_wrapped, phi_ref_wrapped, phi_ref_unwrapped)
                return phi_unwrapped - target

            try:
                t_cross = brentq(phi_residual, t0, t1, xtol=1e-10, rtol=1e-10, maxiter=50)
                xyz_cross = np.asarray(solution(t_cross), dtype=np.float64)
            except ValueError:
                alpha = (target_phi - phi0_unwrapped) / delta_phi
                xyz_cross = xyz0 + alpha * (xyz1 - xyz0)

            plane_hits[plane_index].append(xyz_cross)

    for seg_idx in range(t_values.size - 1):
        solve_segment_crossings(
            t_values[seg_idx],
            t_values[seg_idx + 1],
            xyz_values[seg_idx],
            xyz_values[seg_idx + 1],
            wrapped_phi[seg_idx],
            wrapped_phi[seg_idx + 1],
            unwrapped_phi[seg_idx],
            unwrapped_phi[seg_idx + 1],
        )

    return [
        np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if points else np.empty((0, 3), dtype=np.float64)
        for points in plane_hits
    ]


@dataclass
class LineTrace:
    length: float | None
    reached_endpoint: bool
    crossings: list[np.ndarray]
    wall_xyz: np.ndarray
    turns: float | None = None


@dataclass
class PoincareResult:
    """Crossings in launch-surface, then plane order. Extents sum both directions."""

    crossings: list[list[np.ndarray]]
    connection_lengths: np.ndarray | None
    available_surface_indices: list[int]
    detected_lcfs_index: int
    forward_counts: np.ndarray | None = None
    toroidal_turns: np.ndarray | None = None


def _reached_endpoint(solution, length):
    """Classify the wall event before comparing the final path length."""
    if solution.status == 1 and len(solution.t_events[0]):
        return False
    if solution.status != 0:
        raise RuntimeError(f"Field-line integration failed: {solution.message}")
    if len(solution.t_events[0]) or not np.isclose(solution.t[-1], length, rtol=1e-12, atol=1e-12):
        raise RuntimeError(f"Inconsistent integration endpoint {solution.t[-1]} (expected {length} m)")
    return True


def identify_inner_lcfs(completed):
    """First seed inside all open seeds, or index 1 when every seed completes."""
    if not any(completed):
        raise ValueError("No launch surface completed the prescribed integration")
    open_indices = [i for i, reached in enumerate(completed) if not reached]
    index = open_indices[-1] + 1 if open_indices else 1
    if index >= len(completed):
        raise ValueError("Inner LCFS is unresolved within the launched surfaces")
    return index


def pack_plane(crossings, major_radius):
    """Convert one plane of XYZ crossings to NaN-padded (surface, theta/r, hit)."""
    counts = [len(points) for points in crossings]
    plane = np.full((len(counts), 2, max(counts)), np.nan)
    for i, points in enumerate(crossings):
        if counts[i]:
            rtp = XYZ_to_RTP_many(points, major_radius)
            if not np.isfinite(rtp).all():
                raise ValueError(f"Nonfinite Poincaré crossing on launch surface {i}")
            plane[i, 0, :counts[i]] = rtp[:, 1]
            plane[i, 1, :counts[i]] = rtp[:, 0]
    return plane


class Poincare:
    """Trace field lines in Cartesian arc length or clockwise toroidal angle."""

    def __init__(self, field, *, solver="LSODA", rtol=1e-6, atol=1e-16, workers=-1,
                 trace_method="cartesian", trace_block_spins=None, max_step_rad=None):
        if trace_method not in ("cartesian", "toroidal_angle"):
            raise ValueError(f"Unknown trace method {trace_method!r}")
        self.angular = trace_method == "toroidal_angle"
        if not self.angular and (trace_block_spins is not None or max_step_rad is not None):
            raise ValueError("Angular step and block settings require toroidal_angle tracing")
        self.field = AngleField(field) if self.angular else field
        self.block_spins = DEFAULT_TRACE_BLOCK_SPINS if trace_block_spins is None else trace_block_spins
        self.max_step_rad = self.field.dphi if self.angular and max_step_rad is None else max_step_rad
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.workers = workers if workers > 0 else max(1, (os.cpu_count() or 1) + workers)

    def _trace_angle(self, particle, nplanes):
        field = self.field
        x, y, z = particle.pos0_XYZ
        rz = (np.hypot(x, y), z)
        launch = float(_phi_from_xyz(particle.pos0_XYZ))
        direction = particle.direction * field.sign
        if direction not in (-1, 1):
            raise ValueError("Field-line direction must be +1 or -1")
        direction = int(direction)
        spins = int(particle.maxLife)
        if spins != particle.maxLife or spins < 1 or self.block_spins < 0:
            raise ValueError("Angular traces require positive whole turns and a nonnegative block size")
        block = self.block_spins or spins
        # Exclude t=0 using the same launch position as the flux readers.
        spacing = 2 * np.pi / nplanes
        grid = float(_angular_grid(launch, nplanes))
        first = direction * (int(np.floor(direction * grid)) + 1)

        def vessel(phi, state):
            gap = field.a - np.hypot(state[0] - field.R0, state[1])
            # A launch or endpoint at the wall can round to either side.
            return 0. if abs(gap) <= 4*np.finfo(float).eps*field.R0 else gap

        vessel.direction = -1
        vessel.terminal = True
        hits = []
        wall = np.empty((0, 3))
        turns = float(spins)
        steps = 0
        # Norm of the two componentwise error scales inside the vessel.
        step_error = np.sqrt(2)*self.atol + self.rtol*(field.R0 + field.a)
        for start in range(0, spins, block):
            # Every block starts at the same physical phi, even with a lab
            # error field. Reset the angle to avoid accumulating grid roundoff.
            size = min(block, spins - start)
            end = launch + direction * (2 * np.pi * size)
            angles = (first + direction * np.arange(size * nplanes)) * spacing
            if grid.is_integer() or direction * (end - angles[-1]) <= 0:
                angles[-1] = end

            solution = solve_ivp(
                field.rhs, (launch, end), rz, dense_output=True, events=vessel,
                method=self.solver, rtol=self.rtol, atol=self.atol, max_step=self.max_step_rad,
            )
            if solution.status < 0:
                raise RuntimeError(f"Field-line integration failed: {solution.message}")
            # Budget one machine-scale rounding per accepted state update plus
            # the launch and coordinate conversions, including earlier blocks.
            previous_steps = steps
            steps += len(solution.t) - 1
            tolerance = (8 + steps) * np.finfo(float).eps * field.R0
            event = first_wall(solution, field, tolerance, previous_steps=previous_steps, step_error=step_error)
            terminal_plane = False
            if event is not None:
                radius, height = solution.sol(event)
                # Convert radial roundoff to angular uncertainty at the root.
                # Bound the linearization near tangencies and never span two planes.
                dr, dz = field.rhs(event, (radius, height))
                normal = abs((radius - field.R0)*dr + height*dz) / field.a
                coincidence = min(spacing/2, np.sqrt(np.finfo(float).eps),
                                  tolerance/normal if normal else 0.)
                count = np.searchsorted(direction * angles, direction * event, side="right")
                terminal_plane = (event != launch and count < len(angles)
                                  and abs(angles[count] - event) <= coincidence)
                if terminal_plane:
                    event = angles[count]
                angles = angles[:count]
                wall = np.array([[radius * np.cos(event), -radius * np.sin(event), height]])
                turns = start + (size if abs(end - event) <= coincidence else abs(event - launch) / (2 * np.pi))
            if len(angles):
                radius, height = solution.sol(angles)
                if np.any(np.hypot(radius - field.R0, height) > field.a + tolerance):
                    raise RuntimeError("Unresolved wall interception before exterior Poincaré crossing")
                hits.append(np.column_stack((radius * np.cos(angles), -radius * np.sin(angles), height)))
            if event is not None:
                if terminal_plane:
                    hits.append(wall)
                break
            rz = solution.y[:, -1].copy()

        points = np.concatenate(hits) if hits else np.empty((0, 3))
        crossings = [points[((i + 1 - first) * direction) % nplanes::nplanes] for i in range(nplanes)]
        return LineTrace(None, not len(wall), crossings, wall, turns)

    def trace_line(self, particle, *, nplanes, events=None):
        """Integrate one direction. Discard the dense trajectory after extracting hits.

        FieldLine.maxLife specifies turns for angular traces and metres for Cartesian traces.
        An explicit event sequence uses the original event-based solver, with
        the terminal vessel event first. Cartesian traces reconstruct planes
        from the dense solution. Angular traces sample them directly.
        """
        if events is None:
            if nplanes < 1:
                raise ValueError("nplanes must be positive for plane reconstruction")
            if self.angular:
                return self._trace_angle(particle, nplanes)
            solver_events = [vessel_boundary_event]
        else:
            if self.angular:
                raise ValueError("Custom XYZ events require Cartesian tracing")
            solver_events = []
            for event in events:
                if event is vessel_boundary_event:
                    solver_events.append(event)
                    continue
                wrapped = partial(event)
                wrapped.terminal = getattr(event, "terminal", False)
                wrapped.direction = particle.direction
                solver_events.append(wrapped)

        # A null or nonfinite normalized field cannot advance a field line.
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                solution = solve_ivp(
                    particle.pushXYZ, (0.0, particle.maxLife), particle.pos0_XYZ,
                    args=(self.field,), dense_output=events is None, events=solver_events,
                    method=self.solver, rtol=self.rtol, atol=self.atol,
                )
        except FloatingPointError as exc:
            raise RuntimeError(f"Field-line integration failed from {particle.pos0_XYZ} "
                               f"in direction {particle.direction:+}: {exc}") from exc
        completed = _reached_endpoint(solution, particle.maxLife)
        if events is None:
            crossings = _extract_plane_crossings(solution.sol, solution.t, solution.y.T, nplanes)
        else:
            crossings = solution.y_events[1:]
        return LineTrace(float(solution.t[-1]), completed, crossings, solution.y_events[0])

    def trace_lines(self, seeds_rtp, spins, nplanes, *, double_line=False, events=None):
        """Yield forward traces in seed order, followed by reverse traces if requested."""
        xyz = RTP_to_XYZ_many(np.atleast_2d(seeds_rtp), self.field.R0)
        limit = spins if self.angular else 2 * np.pi * self.field.R0 * spins
        directions = (1, -1) if double_line else (1,)
        lines = [FieldLine(seed, limit, direction) for direction in directions for seed in xyz]
        solve = partial(self.trace_line, nplanes=nplanes, events=events)
        workers = min(self.workers, len(lines))
        if workers == 1:
            yield from map(solve, lines)
        else:
            with ExitStack() as stack:
                tracer = self
                component_paths = {}
                # Map only the arrays used by this tracing method.
                # Custom fields retain their own serialization and interpolation.
                if type(self.field) in (Mesh, AngleField):
                    tracer = copy(self)
                    tracer.field = copy(self.field)
                    directory = Path(stack.enter_context(TemporaryDirectory(prefix="illiad-poincare-")))
                    for component in (("fr", "fz") if self.angular else ("Bx", "By", "Bz")):
                        path = directory / f"{component}.npy"
                        np.save(path, getattr(tracer.field, component), allow_pickle=False)
                        delattr(tracer.field, component)
                        component_paths[component] = path
                # Shut down the pool before deleting files still mapped by workers.
                pool = stack.enter_context(ProcessPoolExecutor(
                    max_workers=workers, mp_context=get_context("spawn"), initializer=_init_trace_worker,
                    initargs=(tracer, component_paths, nplanes, events),
                ))
                yield from pool.map(_trace_in_worker, lines, chunksize=max(1, len(lines) // (4 * workers)))

    def run(self, seeds_rtp, spins, nplanes, *, double_line=False, on_trace=None):
        """Combine directions per launch surface and apply the inner-LCFS procedure.

        If supplied, on_trace(trace) runs in the caller after each LineTrace is consumed.
        """
        seeds_rtp = np.atleast_2d(seeds_rtp)
        nlines = len(seeds_rtp)
        if nlines < 2:
            raise ValueError("Inner-LCFS detection requires at least two launch surfaces")
        extents = np.zeros(nlines)
        completed = np.ones(nlines, dtype=bool)
        forward_counts = np.empty((nlines, nplanes), dtype=np.int64) if double_line else None
        crossings = []
        traces = self.trace_lines(seeds_rtp, spins, nplanes, double_line=double_line)
        ntraces = nlines * (2 if double_line else 1)
        with closing(traces):
            for i, trace in zip(range(ntraces), traces, strict=True):
                surface = i % nlines
                extents[surface] += trace.turns if self.angular else trace.length
                completed[surface] &= trace.reached_endpoint
                if i < nlines:
                    crossings.append(trace.crossings)
                    if forward_counts is not None:
                        forward_counts[surface] = [len(hits) for hits in trace.crossings]
                else:
                    for plane, reverse in enumerate(trace.crossings):
                        if len(reverse):
                            forward = crossings[surface][plane]
                            crossings[surface][plane] = np.concatenate((forward, reverse))
                if on_trace is not None:
                    on_trace(trace)

        return PoincareResult(crossings, None if self.angular else extents, np.flatnonzero(completed).tolist(),
                              identify_inner_lcfs(completed), forward_counts, extents if self.angular else None)
