"""Generate reusable magnetic reference fields from a coil geometry file."""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import warp as wp

from .. import __version__, _config_schema as schema, fieldsolver
from .._magnetic_basis import BASIS_LAYOUT
from ..config import _read_input, _resolve_path
from ..stages import _validate_name


_GEOMETRY_FIELDS = {
    "RMAJOR_M": (schema.positive, schema.REQUIRED),
    "RMINOR_M": (schema.positive, schema.REQUIRED),
    "MAGNETIC_PERIODICITY": (schema.triple(schema.index), schema.REQUIRED),
}
_COIL_SET_FIELDS = {
    "LABEL": (schema.string, schema.REQUIRED),
    "REFERENCE_CURRENT_A": (schema.reference_current, schema.REQUIRED),
    "PHI_OFFSET_DEG": (schema.number, 0.0),
    "OUTPUT_FILE": (schema.string, schema.REQUIRED),
}
_INPUT_FIELDS = {
    "GEOMETRY": (lambda value, key: schema.section(value, _GEOMETRY_FIELDS, key), schema.REQUIRED),
    "MESH_SIZE": (schema.triple(schema.count), schema.REQUIRED),
    "COIL_FILE": (schema.string, schema.REQUIRED),
    "OUTPUT_DIR": (schema.string, schema.REQUIRED),
    "COIL_SETS": (schema.array(lambda value, key: schema.section(value, _COIL_SET_FIELDS, key)),
                  schema.REQUIRED),
}


def _stored_counts(geometry, mesh_size):
    if geometry["RMAJOR_M"] <= geometry["RMINOR_M"]:
        raise schema.ConfigError("GEOMETRY requires RMAJOR_M > RMINOR_M")
    radial, poloidal, toroidal = geometry["MAGNETIC_PERIODICITY"]
    if radial != 0 or poloidal < 1 or toroidal < 1:
        raise schema.ConfigError("MAGNETIC_PERIODICITY requires zero radially and positive angular periods")
    nr, ntheta, nphi = mesh_size
    if nr < 2 or ntheta % poloidal or nphi % toroidal:
        raise schema.ConfigError("MESH_SIZE requires at least two radial nodes and angular counts divisible by their periods")
    return [nr, ntheta // poloidal, nphi // toroidal]


def _preflight_outputs(output_dir, coil_sets, labels):
    if not coil_sets:
        raise schema.ConfigError("COIL_SETS requires at least one entry")
    outputs = []
    seen = set()
    for coil in coil_sets:
        label = coil["LABEL"]
        if label not in labels:
            raise schema.ConfigError(f"Unknown coil set {label!r}. Available labels: {', '.join(sorted(labels))}")
        name = coil["OUTPUT_FILE"]
        try:
            _validate_name(name)
        except ValueError as exc:
            raise schema.ConfigError(f"OUTPUT_FILE must be a safe filename within OUTPUT_DIR: {name!r}") from exc
        if Path(name).suffix != ".npy":
            raise schema.ConfigError(f"OUTPUT_FILE must be a .npy filename within OUTPUT_DIR: {name!r}")
        basis = output_dir / name
        sidecar = basis.with_suffix(".json")
        for path in (basis, sidecar):
            if path.name.casefold() in seen:
                raise schema.ConfigError(f"Duplicate output filename: {path.name}")
            seen.add(path.name.casefold())
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            raise schema.ConfigError(f"Refusing to overwrite existing output: {path}")
        outputs.append((basis, sidecar))
    return outputs


def _effective_offset(degrees):
    # Use a signed representative while preserving small negative rotations.
    offset = math.remainder(degrees, 360.0)
    if offset == 180.0:
        return -180.0
    return offset or 0.0


def _publish_basis(basis, sidecar, field, metadata, temporary_dir):
    temporary_basis = temporary_dir / basis.name
    temporary_sidecar = temporary_dir / sidecar.name
    np.save(temporary_basis, field, allow_pickle=False)
    with temporary_basis.open("rb") as stream:
        metadata["NPY_SHA256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    temporary_sidecar.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Publish metadata first so an array is never visible without its sidecar.
    # Hard links publish complete files atomically and cannot replace a competitor's files.
    os.link(temporary_sidecar, sidecar)
    try:
        os.link(temporary_basis, basis)
    except BaseException:
        sidecar.unlink()
        raise


def run_fieldsolver(input_file: str | Path) -> None:
    """Solve and publish one NPY and JSON pair per configured coil set."""
    started = perf_counter()
    config = schema.section(_read_input(Path(input_file)), _INPUT_FIELDS, "fieldsolver")
    geometry, full_counts = config["GEOMETRY"], config["MESH_SIZE"]
    stored_counts = _stored_counts(geometry, full_counts)
    coil_path = _resolve_path(Path(config["COIL_FILE"]), "COIL_FILE")
    output_dir = _resolve_path(Path(config["OUTPUT_DIR"]), "OUTPUT_DIR")
    try:
        if not coil_path.is_file():
            raise ValueError("expected a readable geometry file")
        source = coil_path.read_bytes()
        filaments = fieldsolver._parse_coils(source.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise schema.ConfigError(f"COIL_FILE {coil_path}: {exc}") from exc

    coil_sets = config["COIL_SETS"]
    outputs = _preflight_outputs(output_dir, coil_sets, {label for label, _, _ in filaments})
    output_dir.mkdir(parents=True, exist_ok=True)
    major, minor = geometry["RMAJOR_M"], geometry["RMINOR_M"]
    print(f"Rmajor {major:g} m, Rminor {minor:g} m, periodicity {geometry['MAGNETIC_PERIODICITY']}, "
          f"full mesh {full_counts}, stored mesh {stored_counts}, device {wp.get_device()}", flush=True)
    mesh = fieldsolver._coil_mesh(full_counts, geometry["MAGNETIC_PERIODICITY"], major, minor)
    common_metadata = {
        **geometry, **BASIS_LAYOUT,
        "FULL_MESH_COUNTS": full_counts,
        "STORED_MESH_COUNTS": stored_counts,
        "COIL_FILE": str(coil_path),
        "COIL_FILE_SHA256": hashlib.sha256(source).hexdigest(),
        "TURN_WEIGHT_CONVENTION": "signed_file_turns_times_reference_current_along_vertex_order",
        "ILLIAD_VERSION": __version__,
        "SOLVER_METHOD": "closed_filament_midpoint_biot_savart",
        "MESH_COORDINATE_DTYPE": mesh.dtype.name,
    }
    for coil, (basis, sidecar) in zip(coil_sets, outputs):
        label, current = coil["LABEL"], coil["REFERENCE_CURRENT_A"]
        offset = _effective_offset(coil["PHI_OFFSET_DEG"])
        selected = [(name, turns, fieldsolver._offset_vertices(xyz, offset))
                    for name, turns, xyz in filaments if name == label]
        print(f"Starting {label}: {current:g} A, {offset:g} degrees, {len(selected)} filaments", flush=True)
        coil_started = perf_counter()
        try:
            with TemporaryDirectory(dir=output_dir, prefix=".fieldsolver-") as temporary:
                field = fieldsolver._field_on_mesh(mesh, selected, {label: current})
                if field.shape != (3, *stored_counts) or not np.isfinite(field).all():
                    raise ValueError("solver produced an incorrect shape or a nonfinite field")
                metadata = {
                    **common_metadata,
                    "LABEL": label,
                    "REFERENCE_CURRENT_A": current,
                    "PHI_OFFSET_DEG": offset,
                    "FILAMENT_COUNT": len(selected),
                    "RETAINED_VERTEX_COUNT": sum(len(xyz) for _, _, xyz in selected),
                    "ARRAY_DTYPE": field.dtype.name,
                }
                _publish_basis(basis, sidecar, field, metadata, Path(temporary))
                del field
        except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
            raise RuntimeError(f"{label} ({basis}): {exc}") from exc
        print(f"Completed {label} in {perf_counter() - coil_started:.2f} s\n  {basis}\n  {sidecar}", flush=True)
    print(f"Finished {len(outputs)} basis fields in {perf_counter() - started:.2f} s", flush=True)
