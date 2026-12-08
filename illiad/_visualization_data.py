"""Completed transport products and frame preparation for the ion viewer."""

from dataclasses import dataclass
from math import isclose
from numbers import Integral
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ._wall_display import PORT_CSV_TO_REPO_ZERO_DEG, HidraPort, port_csv_phi_to_repo_phi
from .boris_diagnostics import tracked_impact_steps, trajectory_history_lengths
from .manifest import read_manifest
from .stages import StagePaths, StageType
from .utilities.coordtrans import RTP_to_XYZ_many
from .utilities.physical_constants import JOULES_PER_EV, KG_PER_AMU

DEFAULT_PARTICLES = 64
SCALAR_UNITS = {"speed": "km/s", "energy": "eV"}


def _product(paths, results, key):
    name = results.get(key)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{paths.manifest} is missing the {key} result reference")
    path = (paths.data / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(paths.data.resolve()):
        raise ValueError(f"{key} must reference a file under {paths.data}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {key} product: {path}")
    return path


def _read_product(path, *keys):
    try:
        if keys:
            with np.load(path, allow_pickle=False) as archive:
                return tuple(archive[key] for key in keys)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if isinstance(array, np.memmap):
            return array
        if isinstance(array, np.lib.npyio.NpzFile):
            array.close()
        raise ValueError("expected a memory-mappable NPY array")
    except (ValueError, KeyError, TypeError, EOFError, OSError, BadZipFile) as exc:
        raise ValueError(f"Invalid transport product {path}: {exc}") from exc


def _ids_valid(ids, population):
    return (ids.ndim == 1 and ids.dtype.kind in "iu"
            and np.all((ids >= 0) & (ids < population))
            and len(np.unique(ids)) == len(ids))


def _times_valid(times, levels):
    return (times.shape == (levels,) and times.dtype.kind == "f"
            and np.isfinite(times).all() and times[0] == 0
            and np.all(times[1:] > times[:-1]))


def _select_columns(tracked_ids, particle_ids, max_particles):
    if particle_ids is None:
        # Even coverage of the tracked columns, independent of the render mode.
        count = min(DEFAULT_PARTICLES if max_particles is None else max_particles, len(tracked_ids))
        return np.linspace(0, len(tracked_ids) - 1, count, dtype=np.intp)
    try:
        requested = list(particle_ids)
    except TypeError as exc:
        raise ValueError("particle_ids must be a sequence of original integer particle IDs") from exc
    if not requested:
        raise ValueError("particle_ids must contain at least one original particle ID")
    if any(not isinstance(i, Integral) or isinstance(i, (bool, np.bool_)) for i in requested):
        raise ValueError("particle_ids must contain original integer particle IDs")
    if len(set(requested)) != len(requested):
        raise ValueError("particle_ids must be unique")
    index = {particle_id: column for column, particle_id in enumerate(tracked_ids)}
    try:
        columns = np.array([index[i] for i in requested], dtype=np.intp)
    except KeyError as exc:
        raise ValueError(f"Original particle ID {exc.args[0]} was not tracked in this run") from exc
    if max_particles is not None and len(columns) > max_particles:
        raise ValueError(f"Selected {len(columns)} original particle IDs. Increase max_particles "
                         f"from {max_particles} to at least {len(columns)}.")
    return columns


def _frame_indices(levels, stride):
    frames = np.arange(0, levels, min(stride, levels), dtype=np.intp)
    if frames[-1] != levels - 1:
        frames = np.append(frames, levels - 1)
    return frames


@dataclass
class _TraceData:
    positions: np.memmap
    velocities: np.memmap | None
    columns: np.ndarray
    particle_ids: np.ndarray
    steps: np.ndarray
    time_s: np.ndarray
    velocity_time_s: np.ndarray
    stop_steps: np.ndarray
    history_lengths: np.ndarray
    population: int
    major_radius: float
    minor_radius: float
    mass_amu: float
    color: str

    def active(self, frame):
        return self.steps[frame] < self.stop_steps

    def points(self, frame):
        return self.positions[frame][self.columns]

    def history(self, frame, length):
        """Gather a bounded window ending at each particle's last visible sample."""
        end = np.minimum(frame + 1, self.history_lengths)
        rows = end - length + np.arange(length)[:, None]
        valid = rows >= 0
        rows = np.maximum(rows, 0)
        return self.positions[rows, self.columns], rows, valid

    def scalars(self, rows):
        velocities = self.velocities[rows, self.columns]
        speed_squared = np.einsum("...i,...i->...", velocities, velocities, dtype=np.float64)
        if self.color == "energy":
            return speed_squared * (0.5 * self.mass_amu * KG_PER_AMU / JOULES_PER_EV)
        return np.sqrt(speed_squared) / 1000.0

    def scalar_range(self):
        lower, upper = np.inf, -np.inf
        stop = int(self.history_lengths.max())
        # Keep both the row count and the number of gathered velocities bounded
        # (a single saved level is the minimum even for very large selections).
        chunk = max(1, min(256, (256 * 1024) // len(self.columns)))
        for start in range(0, stop, chunk):
            rows = np.arange(start, min(start + chunk, stop))[:, None]
            values = self.scalars(rows)[rows < self.history_lengths]
            if not np.isfinite(values).all():
                raise ValueError("Selected saved velocities yield nonfinite speed or kinetic energy")
            lower, upper = min(lower, values.min()), max(upper, values.max())
        return float(lower), float(upper)


def _load_trace_data(paths, particle_ids, color, max_particles):
    if not isinstance(paths, StagePaths) or paths.stage != StageType.ION_TRANSPORT:
        raise ValueError("animate_ions requires StagePaths for a completed ion transport run")
    manifest = read_manifest(paths)
    results = manifest["results"]
    configuration = manifest["configuration"]
    try:
        population, tracked, levels, updates, impact_count = (
            results[key] for key in ("N_PARTICLES", "N_TRACKED", "N_SAVED_LEVELS",
                                     "INTEGRATION_UPDATES", "N_WALL_IMPACTS")
        )
        dt = configuration["INTEGRATION"]["DT"]
        integrated_time = results["INTEGRATED_TIME_S"]
        geometry = configuration["GEOMETRY"]
        major, minor = geometry["RMAJOR_M"], geometry["RMINOR_M"]
        mass = configuration["ION"]["MASS_AMU"]
        if (any(type(n) is not int or n < 0 for n in (population, tracked, levels, updates, impact_count))
                or not (0 < population and 0 < levels and tracked <= population and impact_count <= population)
                or any(type(v) not in (float, int) or v <= 0 for v in (major, minor, mass, dt))
                or type(integrated_time) not in (float, int)):
            raise ValueError("invalid transport counts, geometry or ion mass")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid transport metadata in {paths.manifest}: {exc}") from exc

    sampling = _product(paths, results, "TRACE_SAMPLING_FILE")
    ids, steps, time_s, velocity_time_s = _read_product(
        sampling, "particle_ids", "steps", "time_s", "velocity_time_s"
    )
    if (not _ids_valid(ids, population) or len(ids) != tracked
            or steps.shape != (levels,) or steps.dtype.kind not in "iu"
            or steps[0] != 0 or steps[-1] != updates or np.any(steps[1:] <= steps[:-1])
            or not _times_valid(time_s, levels) or not _times_valid(velocity_time_s, levels)
            or not isclose(time_s[-1], integrated_time, rel_tol=1e-12)
            or not np.allclose(time_s, steps * dt, rtol=1e-12, atol=0)
            or not np.allclose(velocity_time_s, np.maximum(steps - 0.5, 0) * dt, rtol=1e-12, atol=0)):
        raise ValueError(f"Inconsistent saved steps, timestamps or tracked particle IDs in {sampling}")

    positions_path = _product(paths, results, "TRACE_POSITION_FILE")
    positions = _read_product(positions_path)
    shape = (levels, tracked, 3)
    if positions.shape != shape or positions.dtype.kind != "f":
        raise ValueError(f"{positions_path} must contain a floating-point array with shape {shape}")
    if not tracked:
        raise ValueError(f"No tracked particles are available in {paths.directory}")
    columns = _select_columns(ids, particle_ids, max_particles)

    impacts = _product(paths, results, "IMPACTS_FILE")
    hit_ids, hit_steps = _read_product(impacts, "particle_ids", "impact_step")
    wall_path = _product(paths, results, "WALL_FILE")
    wall = _read_product(wall_path)
    if (not _ids_valid(hit_ids, population) or hit_ids.shape != (impact_count,)
            or hit_steps.shape != hit_ids.shape or hit_steps.dtype.kind not in "iu"
            or np.any((hit_steps < 0) | (hit_steps > updates))):
        raise ValueError(f"Inconsistent particle IDs or impact steps in {impacts}")
    if (wall.shape != (7, impact_count) or wall.dtype.kind != "f"
            or not np.array_equal(np.minimum(wall[6] + 1, updates), hit_steps)):
        raise ValueError(f"{wall_path} disagrees with the impact count or steps in {impacts}")

    selected = ids[columns]
    relevant = np.isin(hit_ids, selected)
    stop_steps = tracked_impact_steps(selected, hit_ids[relevant], hit_steps[relevant])
    lengths = trajectory_history_lengths(steps, stop_steps)
    velocities = None
    if color in SCALAR_UNITS:
        velocity_path = _product(paths, results, "TRACE_VELOCITY_FILE")
        velocities = _read_product(velocity_path)
        if velocities.shape != shape or velocities.dtype.kind != "f":
            raise ValueError(f"{velocity_path} must contain a floating-point array with shape {shape}")

    return _TraceData(positions, velocities, columns, selected, steps, time_s, velocity_time_s,
                      stop_steps, lengths, population, major, minor, mass, color)


def _torus_points(phi, theta, major, minor):
    """Map the prototype wireframe and port outlines to laboratory XYZ."""
    phi, theta = np.broadcast_arrays(phi, theta)
    return RTP_to_XYZ_many(np.stack([np.full(phi.shape, minor), theta, phi], axis=-1), major)


def _vessel_lines(major, minor):
    """Sparse poloidal rings and toroidal parallels from the scatter-slider."""
    angles = np.linspace(0, 2 * np.pi, 97)
    rings = [_torus_points(phi, angles, major, minor) for phi in angles[:-1:6]]
    parallels = [_torus_points(angles, theta, major, minor) for theta in angles[:-1:12]]
    return rings + parallels


def _port_outline(port: HidraPort, major, minor):
    """Wrap the prototype's angular ellipse onto the computational torus."""
    angle = np.linspace(0, 2 * np.pi, 65)
    phi = port_csv_phi_to_repo_phi(port.phi_csv_deg + 0.5 * port.width_deg * np.cos(angle))
    theta = port.theta_deg + 0.5 * port.height_deg * np.sin(angle)
    return _torus_points(np.radians(phi.astype(np.float64)), np.radians(theta), major, minor)


def _port_label_positions(ports, major, minor):
    """Place a label for the first CSV record matching each landmark."""
    for label in ("RLP", "HIDRA-MAT"):
        port = next((p for p in ports if label.lower() in p.component.lower()), None)
        if port is not None:
            phi = np.radians(float(port_csv_phi_to_repo_phi(port.phi_csv_deg)))
            theta = np.radians(port.theta_deg)
            yield label, _torus_points(phi, theta, major, minor + 0.045)


def _compass_rose_lines(minor):
    """Recover the floor-plane rose with north at the CSV zero meridian."""
    size = 0.18
    center = np.array([0.0, 0.0, -minor - 0.015])
    north_phi = np.radians(PORT_CSV_TO_REPO_ZERO_DEG)
    north = _torus_points(north_phi, 0.0, 1.0, 0.0)
    east = _torus_points(north_phi + np.pi / 2, 0.0, 1.0, 0.0)
    angle = np.linspace(0, 2 * np.pi, 96)[:, None]
    tip = center + size * north
    wings = tip - 0.23 * size * north
    lines = (
        center + size * (np.cos(angle) * north + np.sin(angle) * east),
        np.stack((center - 0.78 * size * north, tip)),
        np.stack((center - 0.70 * size * east, center + 0.70 * size * east)),
        np.stack((wings + 0.13 * size * east, tip, wings - 0.13 * size * east)),
    )
    return [line.astype(np.float32) for line in lines], center + 1.22 * size * north
