"""Numerical field-line tracing, toroidal crossings and inner-LCFS detection."""

import math
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import copy
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ._poincare_angle import AngleField
from .utilities.coordtrans import RTP_to_XYZ_many, XYZ_to_RTP_many


_BLOCK_TURNS = 8
_worker_solve = None


def _init_trace_worker(tracer, component_paths, spins, nplanes):
    global _worker_solve
    for component, path in component_paths.items():
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        # A read-only ndarray view avoids memmap dispatch at each scalar corner read.
        setattr(tracer.field, component, np.asarray(array))
    _worker_solve = partial(tracer.trace_line, spins=spins, nplanes=nplanes)


def _trace_in_worker(line):
    return _worker_solve(*line)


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


def launch_grid_positions(seeds_rtp, major_radius, nplanes):
    """Toroidal launch positions in units of the Poincaré grid spacing."""
    # Match trace_line even when the XYZ round trip lands just beside a plane.
    phi = _phi_from_xyz(RTP_to_XYZ_many(seeds_rtp, major_radius))
    return _angular_grid(phi, nplanes)


def omitted_seed_planes(seeds_rtp, major_radius, nplanes):
    """Plane whose t=0 crossing is excluded, or -1 for an off-plane seed."""
    position = launch_grid_positions(seeds_rtp, major_radius, nplanes)
    index = position.astype(int)
    return np.where(position == index, (index - 1) % nplanes, -1)


@dataclass
class LineTrace:
    toroidal_turns: float
    reached_endpoint: bool
    crossings: list[np.ndarray]
    wall_xyz: np.ndarray


@dataclass
class PoincareResult:
    """Crossings in launch-surface, then plane order. Turns sum both directions."""

    crossings: list[list[np.ndarray]]
    toroidal_turns: np.ndarray
    available_surface_indices: list[int]
    detected_lcfs_index: int
    forward_counts: np.ndarray | None = None


def _first_wall(solution, field, tolerance, *, previous_steps, step_error):
    """Find the earliest exit, including excursions hidden inside an accepted step."""
    phi = solution.t
    radius, height = solution.y
    gaps = field.a - np.hypot(radius - field.R0, height)
    # An exit and return must cover at least the sum of the endpoint gaps.
    # Use the mesh speed bound to skip steps safely away from the wall.
    reach = field.max_speed * np.abs(np.diff(phi))
    candidates = np.flatnonzero(gaps[:-1] + gaps[1:] <= reach + 2*tolerance)

    def gap(angle):
        r, z = solution.sol(angle)
        return field.a - np.hypot(r - field.R0, z)

    for i in candidates:
        start, stop = phi[i:i+2]
        if start == stop:  # Terminal event at launch.
            return start
        # At a turning point the sign of a tiny clearance can be dominated
        # by truncation error. Use root-sum-square local error scales as a
        # warning threshold, never as a wall displacement or an error bound.
        grazing = max(tolerance, step_error * math.sqrt(previous_steps + i + 1))

        # On a single step the supported solve_ivp dense outputs are polynomials
        # of degree <= 12 (LSODA). Squared minor radius therefore has degree
        # <= 24. Partition at its extrema, in trace order even for decreasing phi.
        def squared_distance(x):
            r, z = solution.sol(start + (x + 1) * (stop - start) / 2)
            return (r - field.R0)**2 + z**2 - field.a**2

        polynomial = np.polynomial.Chebyshev.interpolate(squared_distance, 24)
        if polynomial.coef[0] + np.abs(polynomial.coef[1:]).sum() < -2*field.a*grazing:
            continue  # |T_k(x)| <= 1 on [-1, 1].
        roots = polynomial.deriv().roots()
        extrema = np.sort(roots.real[np.isreal(roots) & (np.abs(roots.real) < 1)])
        left = start
        for right in np.r_[start + (extrema + 1) * (stop - start) / 2, stop]:
            clearance = gap(right)
            # A peak may also fall on the join between two dense polynomials.
            at_peak = (right != stop or
                       (i+2 < len(phi) and gaps[i] > gaps[i+1] <= gaps[i+2]))
            if at_peak and abs(clearance) <= grazing:
                raise RuntimeError(f"Unresolved grazing wall contact at phi={right:g} rad "
                                   f"(gap {clearance:g} m, uncertainty scale {grazing:g} m). "
                                   "Refine the integration tolerances and maximum step.")
            if clearance < 0:
                if gap(left) <= 0:  # Launch on the wall.
                    return left
                return brentq(gap, left, right, xtol=np.finfo(float).eps)
            left = right

    if solution.status == 1:
        return solution.t_events[0][0]
    if gaps[-1] <= tolerance and gaps[-1] < gaps[-2]:
        return phi[-1]  # Outward arrival at a block or prescribed endpoint.
    return None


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
    """Integrate (R, Z) with clockwise geometric toroidal angle as the independent variable."""

    def __init__(self, field, *, solver="LSODA", rtol=1e-6, atol=1e-16, workers=-1, max_step_rad=None):
        self.field = AngleField(field)
        self.max_step_rad = self.field.dphi if max_step_rad is None else max_step_rad
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.workers = workers if workers > 0 else max(1, (os.cpu_count() or 1) + workers)

    def trace_line(self, xyz, direction, *, spins, nplanes):
        """Follow +B or -B for the requested turns, stopping at the first wall hit."""
        if nplanes < 1:
            raise ValueError("nplanes must be positive")
        if direction not in (-1, 1):
            raise ValueError("Field-line direction must be +1 or -1")
        if spins < 1 or int(spins) != spins:
            raise ValueError("Field-line tracing requires positive whole turns")
        spins = int(spins)
        field = self.field
        x, y, z = xyz
        rz = (np.hypot(x, y), z)
        launch = float(_phi_from_xyz(xyz))
        direction = int(direction) * field.sign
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
        for start in range(0, spins, _BLOCK_TURNS):
            # Every block starts at the same physical phi, even with a lab
            # error field. Reset the angle to avoid accumulating grid roundoff.
            size = min(_BLOCK_TURNS, spins - start)
            end = launch + direction * (2 * np.pi * size)
            angles = (first + direction * np.arange(size * nplanes)) * spacing
            if grid.is_integer() or direction * (end - angles[-1]) <= 0:
                angles[-1] = end

            # Keep the accepted step grid for wall screening. Sample prescribed
            # angles directly from the dense solution after locating the first exit.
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
            event = _first_wall(solution, field, tolerance, previous_steps=previous_steps, step_error=step_error)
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
        return LineTrace(turns, not len(wall), crossings, wall)

    def trace_lines(self, seeds_rtp, spins, nplanes, *, double_line=False):
        """Yield forward traces in seed order, followed by reverse traces if requested."""
        xyz = RTP_to_XYZ_many(np.atleast_2d(seeds_rtp), self.field.R0)
        directions = (1, -1) if double_line else (1,)
        lines = [(seed, direction) for direction in directions for seed in xyz]
        workers = min(self.workers, len(lines))
        if workers == 1:
            for seed, direction in lines:
                yield self.trace_line(seed, direction, spins=spins, nplanes=nplanes)
            return

        # Only the derivative arrays are large. Send the remaining metadata
        # once per worker and close the pool before removing the mapped files.
        tracer = copy(self)
        tracer.field = copy(self.field)
        with TemporaryDirectory(prefix="illiad-poincare-") as directory:
            component_paths = {}
            for component in ("fr", "fz"):
                path = Path(directory) / f"{component}.npy"
                np.save(path, getattr(tracer.field, component), allow_pickle=False)
                delattr(tracer.field, component)
                component_paths[component] = path
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("spawn"), initializer=_init_trace_worker,
                initargs=(tracer, component_paths, spins, nplanes),
            ) as pool:
                yield from pool.map(_trace_in_worker, lines, chunksize=max(1, len(lines) // (4 * workers)))

    def run(self, seeds_rtp, spins, nplanes, *, double_line=False, on_trace=None):
        """Combine directions per launch surface and apply the inner-LCFS procedure.

        If supplied, on_trace(trace) runs in the caller after each LineTrace is consumed.
        """
        seeds_rtp = np.atleast_2d(seeds_rtp)
        nlines = len(seeds_rtp)
        if nlines < 2:
            raise ValueError("Inner-LCFS detection requires at least two launch surfaces")
        turns = np.zeros(nlines)
        completed = np.ones(nlines, dtype=bool)
        forward_counts = np.empty((nlines, nplanes), dtype=np.int64) if double_line else None
        crossings = []
        traces = self.trace_lines(seeds_rtp, spins, nplanes, double_line=double_line)
        ntraces = nlines * (2 if double_line else 1)
        with closing(traces):
            for i, trace in zip(range(ntraces), traces, strict=True):
                surface = i % nlines
                turns[surface] += trace.toroidal_turns
                completed[surface] &= trace.reached_endpoint
                if i < nlines:
                    # Keep forward callbacks directional when reverse hits are appended.
                    crossings.append(trace.crossings.copy())
                    if forward_counts is not None:
                        forward_counts[surface] = [len(hits) for hits in trace.crossings]
                else:
                    for plane, reverse in enumerate(trace.crossings):
                        if len(reverse):
                            forward = crossings[surface][plane]
                            crossings[surface][plane] = np.concatenate((forward, reverse))
                if on_trace is not None:
                    on_trace(trace)

        return PoincareResult(crossings, turns, np.flatnonzero(completed).tolist(),
                              identify_inner_lcfs(completed), forward_counts)
