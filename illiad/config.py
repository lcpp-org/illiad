"""Read-only configuration resolution for the v2 scientific workflows."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path, PureWindowsPath

from . import _config_schema as schema
from ._config_schema import ConfigError
from ._hidra_calibration import DEFAULT_COIL_SIGNS, FITTED_COIL_GAINS, FITTED_ERROR_XYZ_T
from ._magnetic_basis import BASIS_LAYOUT, read_basis
from .manifest import ManifestError, manifest_revision, read_manifest
from .stages import StagePaths, StageType, _validate_name
from .utilities import physical_constants as constants

__all__ = ["ConfigError", "ResolvedConfig", "resolve_config"]


@dataclass(frozen=True)
class ResolvedConfig:
    """Immutable snapshot. Each configuration access returns a fresh JSON object."""

    paths: StagePaths
    input_file: Path
    _json: str = field(repr=False)
    ancestor_revisions: tuple = field(default=(), repr=False)

    @property
    def configuration(self) -> dict:
        return json.loads(self._json)


class _Pairs(list):
    """Keep JSON object pairs until their full key paths are known."""


def _unpack(value, key=""):
    if isinstance(value, _Pairs):
        obj = {}
        for name, item in value:
            path = f"{key}.{name}" if key else name
            if name in obj:
                raise ConfigError(f"Duplicate key {path}")
            obj[name] = _unpack(item, path)
        return obj
    if isinstance(value, list):
        return [_unpack(item, f"{key}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(f"{key} requires a finite number")
    return value


def _read_input(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return _unpack(json.load(stream, object_pairs_hook=_Pairs))
    except (OSError, ValueError, RecursionError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _identity(stage):
    names = ["NAME"]
    if stage != StageType.MAGNETIC:
        names.append("PROFILE")
    if stage == StageType.ION_TRANSPORT:
        names.append("RUN")
    return {name: (schema.string, schema.REQUIRED) for name in names}


def _resolve_path(path, key):
    try:
        return path.resolve()
    except (RuntimeError, ValueError, OSError) as exc:
        raise ConfigError(f"{key}: {exc}") from exc


def _stage_paths(analysis, base):
    root = _resolve_path(base / analysis.pop("OUTPUT_ROOT"), "ANALYSIS.OUTPUT_ROOT")
    for key, value in analysis.items():
        try:
            _validate_name(value)
        except ValueError as exc:
            raise ConfigError(f"ANALYSIS.{key}: {exc}") from exc
    try:
        return StagePaths(analysis["NAME"], analysis.get("PROFILE"), analysis.get("RUN"),
                          output_root=root)
    except ValueError as exc:
        raise ConfigError(f"ANALYSIS.NAME: {exc}") from exc


def _readable_file(path, key):
    try:
        if not path.is_file():
            raise ConfigError(f"{key}: expected a readable file at {path}")
        with path.open("rb"):
            pass
    except OSError as exc:
        raise ConfigError(f"{key}: {exc}") from exc


def _external_file(value, base, key):
    path = Path(value)
    if base is None and not path.is_absolute():
        raise ConfigError(f"{key} must record the resolved absolute external path")
    path = _resolve_path(base / path if base is not None else path, key)
    _readable_file(path, key)
    return str(path)


def _magnetic_files(magnetic, base):
    if "FIELD_FILE_VERT" not in magnetic and magnetic["CURRENT_VERT"] != 0.0:
        raise ConfigError("MAGNETIC.FIELD_FILE_VERT is required when MAGNETIC.CURRENT_VERT is nonzero")
    for coil in DEFAULT_COIL_SIGNS:
        key = f"FIELD_FILE_{coil}"
        if key in magnetic:
            magnetic[key] = _external_file(magnetic[key], base, f"MAGNETIC.{key}")


def _basis_reference_current(path, geometry, counts):
    sidecar = path.with_suffix(".json")
    try:
        sidecar.lstat()
    except FileNotFoundError:
        return 1000.0
    except OSError as exc:
        raise ConfigError(f"{sidecar}: {exc}") from exc
    metadata = _read_input(sidecar)
    try:
        reference = schema.reference_current(_member(metadata, "REFERENCE_CURRENT_A", "basis"),
                                             "REFERENCE_CURRENT_A")
        expected = {
            **geometry, **BASIS_LAYOUT, "STORED_MESH_COUNTS": counts,
            "FULL_MESH_COUNTS": [count * max(1, period) for count, period in
                                 zip(counts, geometry["MAGNETIC_PERIODICITY"])],
        }
        for key, value in expected.items():
            actual = _member(metadata, key, "basis")
            if key.endswith("MESH_COUNTS"):
                actual = schema.triple(schema.count)(actual, key)
            elif key == "MAGNETIC_PERIODICITY":
                actual = schema.triple(schema.index)(actual, key)
            elif key in ("RMAJOR_M", "RMINOR_M"):
                actual = schema.positive(actual, key)
            if actual != value:
                raise ConfigError(f"{key} must match {value!r}")
    except ConfigError as exc:
        raise ConfigError(f"{sidecar}: {exc}") from exc
    return reference


def _basis_multiplier(magnetic, coil):
    current = magnetic[f"CURRENT_{coil}"]
    gain = magnetic[f"CONFIG_{coil}"]
    if current == 0.0 or gain == 0.0:
        return 0.0
    reference = magnetic[f"REFERENCE_CURRENT_A_{coil}"]
    normalized_current = current if reference == 1000.0 else 1000.0 * current / reference
    sign = DEFAULT_COIL_SIGNS[coil]
    if magnetic[f"POLARITY_{coil}"] == "reversed":
        sign = -sign
    return schema.number(sign * gain * normalized_current, f"MAGNETIC.MULTIPLIER_{coil}")


def _geometry():
    return {"RMAJOR_M": 0.72, "RMINOR_M": 0.19, "MAGNETIC_PERIODICITY": [0, 1, 5]}


def _phi_grid(count):
    return [360.0 * i / count for i in range(1, count + 1)]


def _magnetic(config, base):
    sampling = config["SAMPLING"]
    geometry = _geometry()
    if not sampling["END_RADIUS"] < sampling["START_RADIUS"] <= geometry["RMINOR_M"]:
        raise ConfigError("SAMPLING.START_RADIUS must exceed SAMPLING.END_RADIUS and fit inside the vessel")
    magnetic = config["MAGNETIC"]
    enabled = magnetic["ENABLE_ERRFIELD"]
    if enabled:
        magnetic.setdefault("ERROR_FIELD_XYZ_T", list(FITTED_ERROR_XYZ_T))
    else:
        if "ERROR_FIELD_XYZ_T" in magnetic:
            raise ConfigError("MAGNETIC.ERROR_FIELD_XYZ_T is unused when ENABLE_ERRFIELD is false")
        magnetic["ERROR_FIELD_XYZ_T"] = [0.0, 0.0, 0.0]
    _magnetic_files(magnetic, base)
    for coil, fitted in FITTED_COIL_GAINS.items():
        gain = magnetic.get(f"CONFIG_{coil}", fitted if enabled else 1.0)
        polarity = "default"
        if isinstance(gain, str):
            polarity = "reversed" if gain.startswith("reverse_") else "default"
            gain = fitted
        magnetic[f"CONFIG_{coil}"] = gain
        magnetic.setdefault(f"POLARITY_{coil}", polarity)
        key = f"FIELD_FILE_{coil}"
        if key in magnetic:
            path = Path(magnetic[key])
            try:
                counts = list(read_basis(path, key).shape[1:])
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
            toroidal_counts = magnetic.setdefault("STORED_MESH_COUNTS", counts)
            if toroidal_counts != counts:
                raise ConfigError(f"MAGNETIC.{key}: basis shape {counts} differs from toroidal basis {toroidal_counts}")
            magnetic[f"REFERENCE_CURRENT_A_{coil}"] = _basis_reference_current(path, geometry, counts)
        magnetic[f"MULTIPLIER_{coil}"] = _basis_multiplier(magnetic, coil)
    config["GEOMETRY"] = geometry
    sampling["PHI_DEG"] = _phi_grid(sampling["NPLANES"])


def _ancestor(paths):
    try:
        document = read_manifest(paths)
        identity = schema.section(document["configuration"].get("ANALYSIS"),
                                  _identity(paths.stage), "configuration.ANALYSIS")
        for name, identifier in identity.items():
            if identifier != getattr(paths, name.lower()):
                raise ConfigError(f"configuration.ANALYSIS.{name} conflicts with the stage directory")
        return document["configuration"], document["results"]
    except (ManifestError, OSError, ConfigError) as exc:
        raise ConfigError(f"Ancestor {paths.directory}: {exc}") from exc


def _member(obj, name, key):
    if not isinstance(obj, dict) or name not in obj:
        raise ConfigError(f"{key}.{name} is required")
    return obj[name]


def _read_geometry(parent):
    geometry = parent.get("GEOMETRY")
    expected = _geometry()
    if not isinstance(geometry, dict) or geometry.keys() != expected.keys():
        raise ConfigError("configuration.GEOMETRY requires RMAJOR_M, RMINOR_M and MAGNETIC_PERIODICITY")
    for key in ("RMAJOR_M", "RMINOR_M"):
        schema.positive(geometry[key], f"GEOMETRY.{key}")
    schema.array(schema.index)(geometry["MAGNETIC_PERIODICITY"], "GEOMETRY.MAGNETIC_PERIODICITY")
    if geometry != expected:
        raise ConfigError("configuration.GEOMETRY differs from the supported HIDRA geometry")
    return geometry


def _saved_grid(section, name, count_key, validate_count):
    count = validate_count(_member(section, count_key, name), f"{name}.{count_key}")
    angles = schema.array(schema.number)(_member(section, "PHI_DEG", name), f"{name}.PHI_DEG")
    if len(angles) != count or angles != _phi_grid(count):
        raise ConfigError(f"Ancestor {name}.PHI_DEG conflicts with {name}.{count_key}")
    return count


def _read_magnetic_metadata(config, paths, selection_key):
    parent, results = _ancestor(paths)
    try:
        magnetic = schema.section(parent.get("MAGNETIC"), schema.EFFECTIVE_MAGNETIC, "MAGNETIC", effective=True)
        _magnetic_files(magnetic, None)
        if not magnetic["ENABLE_ERRFIELD"] and any(magnetic["ERROR_FIELD_XYZ_T"]):
            raise ConfigError("MAGNETIC.ERROR_FIELD_XYZ_T must be zero when ENABLE_ERRFIELD is false")
        if ("FIELD_FILE_VERT" in magnetic) != ("REFERENCE_CURRENT_A_VERT" in magnetic):
            raise ConfigError("MAGNETIC.REFERENCE_CURRENT_A_VERT is required exactly when FIELD_FILE_VERT is supplied")
        for coil in DEFAULT_COIL_SIGNS:
            if magnetic[f"MULTIPLIER_{coil}"] != _basis_multiplier(magnetic, coil):
                raise ConfigError(f"MAGNETIC.MULTIPLIER_{coil} conflicts with the recorded coil settings")
    except ConfigError as exc:
        raise ConfigError(f"Regenerate the upstream magnetic analysis at {paths.directory}: {exc}") from exc
    config["MAGNETIC"] = magnetic
    config["GEOMETRY"] = _read_geometry(parent)
    sampling = parent.get("SAMPLING")
    nlines = schema.seed_lines(_member(sampling, "NLINES", "SAMPLING"), "SAMPLING.NLINES")
    nplanes = _saved_grid(sampling, "SAMPLING", "NPLANES", schema.count)
    available_key = f"{selection_key}: results.AVAILABLE_SURFACE_INDICES"
    available = schema.array(schema.index)(results.get("AVAILABLE_SURFACE_INDICES"), available_key)
    if len(set(available)) != len(available) or any(i >= nlines for i in available):
        raise ConfigError(f"{available_key} requires distinct indices below SAMPLING.NLINES")
    detected = schema.index(results.get("DETECTED_LCFS_INDEX"), "results.DETECTED_LCFS_INDEX")
    if detected not in available:
        raise ConfigError(f"{available_key} must contain results.DETECTED_LCFS_INDEX")
    return available, detected, nplanes


def _use_source_planes(section, name, nplanes):
    count = section["NPHI"]
    if nplanes % count:
        raise ConfigError(f"{name}.NPHI requests angles absent from the magnetic SAMPLING.NPLANES grid")
    section["PHI_DEG"] = _phi_grid(count)


def _inactive(section, supplied, keys, name, reason):
    for key in keys:
        if key in supplied:
            raise ConfigError(f"{name}.{key} is unused {reason}")
        section.pop(key, None)


def _flux(config, raw, base, available, detected, nplanes):
    flux = config["FLUX"]
    flux["SURFACE_FIT"] = "fourier"
    if flux["LCFS_INDEX"] is None:
        flux["LCFS_INDEX"] = detected
    selected = flux["LCFS_INDEX"]
    if selected not in available:
        raise ConfigError("FLUX.LCFS_INDEX is absent from results.AVAILABLE_SURFACE_INDICES")
    _use_source_planes(flux, "FLUX", nplanes)
    flux["STRAIGHT_ANGLE"] = flux["STRAIGHT_ANGLE"] or flux["PLOT_STRAIGHT_ANGLE"]
    if not flux["STRAIGHT_ANGLE"]:
        _inactive(flux, raw.get("FLUX", {}), ("SL_NTHETA", "SL_MODES", "SL_REGULARIZATION", "SL_MAX_REL_ERROR"),
                  "FLUX", "when straight-angle reconstruction is disabled")
    if flux["PRODUCT"] == "reconstruction":
        for name in ("INTERPOLATION", "GRADIENT"):
            if name in raw:
                raise ConfigError(f"{name} requires FLUX.PRODUCT set to fields")
            del config[name]
        return

    interp = config["INTERPOLATION"]
    options = raw.get("INTERPOLATION", {})
    grad = config["GRADIENT"]
    if not grad["FILTER_OUTSIDE_LCFS"]:
        _inactive(grad, raw.get("GRADIENT", {}), ("FILTER_BUFFER_M",), "GRADIENT",
                  "when GRADIENT.FILTER_OUTSIDE_LCFS is false")

    if "INPUT_FIELD_FILE" in grad:
        grad.setdefault("INPUT_FIELD_UNITS", "normalized")
        grad["INPUT_FIELD_FILE"] = _external_file(grad["INPUT_FIELD_FILE"], base, "GRADIENT.INPUT_FIELD_FILE")
        _inactive(interp, options, (*schema.FIT, *schema.FIT_3D), "INTERPOLATION",
                  "with GRADIENT.INPUT_FIELD_FILE")
    else:
        if "INPUT_FIELD_UNITS" in grad:
            raise ConfigError("GRADIENT.INPUT_FIELD_UNITS requires GRADIENT.INPUT_FIELD_FILE")
        if interp["MODE"] == "2d":
            _inactive(interp, options, schema.FIT_3D, "INTERPOLATION", "in 2d mode")
        elif 2 * interp["RBF_PHI_HALF_WINDOW"] + 1 > nplanes:
            raise ConfigError("INTERPOLATION.RBF_PHI_HALF_WINDOW exceeds the available magnetic source planes")
        if not -flux["NPHI"] <= interp["GUESS_PHI_INDEX"] < flux["NPHI"]:
            raise ConfigError("INTERPOLATION.GUESS_PHI_INDEX is outside the sorted FLUX.NPHI profiles")
        excluded = interp["INV_SURF_INDICES"]
        if selected in excluded or any(i not in available for i in excluded):
            raise ConfigError("INTERPOLATION.INV_SURF_INDICES must identify available surfaces other than the LCFS")
    interp["PHI_DEG"] = _phi_grid(interp["NPHI"])


def _profile_field(results, key, paths):
    label = f"results.{key}"
    value = schema.string(results.get(key), label)
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or PureWindowsPath(value).drive or '\\' in value:
        raise ConfigError(f"{label} must be relative to the profile data directory")
    source = paths.data / path
    if not _resolve_path(source, label).is_relative_to(_resolve_path(paths.directory, label) / "data"):
        raise ConfigError(f"{label} escapes the profile data directory")
    _readable_file(source, label)
    return path.as_posix()


def _transport_parent(config, paths, base, available):
    parent, results = _ancestor(paths)
    try:
        magnetic = schema.section(parent.get("MAGNETIC"), schema.EFFECTIVE_MAGNETIC, "MAGNETIC", effective=True)
    except ConfigError as exc:
        raise ConfigError(f"Regenerate the upstream flux profile at {paths.directory}: {exc}") from exc
    if magnetic != config["MAGNETIC"] or _read_geometry(parent) != config["GEOMETRY"]:
        raise ConfigError(f"{paths.manifest}: profile MAGNETIC or GEOMETRY conflicts with magnetic ancestor")
    product = schema.flux_product(
        _member(parent.get("FLUX"), "PRODUCT", "configuration.FLUX"), "configuration.FLUX.PRODUCT"
    )
    if product == "fields":
        count = _saved_grid(parent.get("INTERPOLATION"), "INTERPOLATION", "NPHI", schema.interpolation_planes)
        config["INTERPOLATION"] = {"NPHI": count, "PHI_DEG": _phi_grid(count)}
    key = "SAMPLING.LAUNCH_SURFACE_INDEX"
    selected = schema.index(results.get("SELECTED_LCFS_INDEX"), f"{key}: profile results.SELECTED_LCFS_INDEX")
    profile_index = _member(parent.get("FLUX"), "LCFS_INDEX", f"{key}: configuration.FLUX")
    if selected != schema.index(profile_index, f"{key}: configuration.FLUX.LCFS_INDEX") or selected not in available:
        raise ConfigError(f"{key}: profile results.SELECTED_LCFS_INDEX conflicts with FLUX.LCFS_INDEX or available surfaces")
    config["FLUX"] = {"LCFS_INDEX": selected}
    for setting in ("FOURIER_MODES", "FOURIER_REGULARIZATION", "FOURIER_MAX_GAP_DEG"):
        config["FLUX"][setting] = parent["FLUX"].get(setting, schema.PROFILE["FLUX"][setting][1])
    sampling = config["SAMPLING"]
    if sampling["LAUNCH_SURFACE_INDEX"] is None:
        sampling["LAUNCH_SURFACE_INDEX"] = selected
    elif sampling["LAUNCH_SURFACE_INDEX"] not in available:
        raise ConfigError(f"{key} {sampling['LAUNCH_SURFACE_INDEX']} is absent from results.AVAILABLE_SURFACE_INDICES")
    plasma = config["PLASMA"]
    for key in ("FIELD_FILE_ELECTRIC", "FIELD_FILE_DENSITY"):
        if key == "FIELD_FILE_DENSITY" and config["COLLISIONS"]["ION_ION"] is None:
            if key in plasma:
                raise ConfigError(f"PLASMA.{key} requires COLLISIONS.ION_ION")
        elif key in plasma:
            source = Path(_external_file(plasma[key], base, f"PLASMA.{key}"))
            data = _resolve_path(paths.data, f"PLASMA.{key}")
            plasma[key] = source.relative_to(data).as_posix() if source.is_relative_to(data) else str(source)
        elif product == "fields":
            plasma[key] = _profile_field(results, key, paths)
        else:
            raise ConfigError(f"PLASMA.{key} is required with a reconstruction-only profile")

    if "FIELD_FILE_DENSITY" in plasma:
        electric = paths.data / plasma["FIELD_FILE_ELECTRIC"]
        density = paths.data / plasma["FIELD_FILE_DENSITY"]
        if electric.samefile(density):
            raise ConfigError("PLASMA.FIELD_FILE_DENSITY and PLASMA.FIELD_FILE_ELECTRIC require distinct arrays")


def _plasma(config, supplied):
    plasma = config["PLASMA"]
    models = config["COLLISIONS"]
    if models["ION_ION"] is None:
        _inactive(plasma, supplied, ("ELECTRON_DENSITY", "BACKGROUND_ION_TEMP_EV"),
                  "PLASMA", "without ion-ion collisions")
    if models["ION_NEUTRAL"] is None:
        _inactive(plasma, supplied, ("NEUTRAL_GAS_DENSITY", "NEUTRAL_GAS_TEMP_EV"),
                  "PLASMA", "without ion-neutral collisions")
    mass = plasma.setdefault("BACKGROUND_MASS_AMU",
                             constants.get_species_mass_amu(plasma["BACKGROUND_GAS_SPECIES"]))
    if "PLASMA_POTENTIAL" in plasma:
        _inactive(plasma, supplied, ("ELECTRON_TEMP_EV", "ION_ELECTRON_SAT_CURRENT_RATIO"),
                  "PLASMA", "with explicit PLASMA.PLASMA_POTENTIAL")
        plasma["POTENTIAL_SOURCE"] = "input"
    else:
        if plasma["BACKGROUND_ION_CHARGE_NUM"] > 1:
            raise ConfigError("PLASMA.PLASMA_POTENTIAL must be supplied explicitly for "
                              "PLASMA.BACKGROUND_ION_CHARGE_NUM greater than one")
        ratio = plasma["ION_ELECTRON_SAT_CURRENT_RATIO"]
        mass_ratio = mass * constants.KG_PER_AMU / (2 * math.pi * constants.ELECTRON_MASS_KG)
        potential = plasma["ELECTRON_TEMP_EV"] * 0.5 * (math.log(mass_ratio) - math.log(ratio))
        plasma["PLASMA_POTENTIAL"] = schema.number(potential, "PLASMA.PLASMA_POTENTIAL")
        plasma["POTENTIAL_SOURCE"] = "calculated"


def _transport(config, raw, nplanes):
    _plasma(config, raw.get("PLASMA", {}))
    planes = config["PLANE_CROSSINGS"]
    angles = [angle % 360.0 for angle in planes["PHI_DEG"]]
    if len(set(angles)) != len(angles):
        raise ConfigError("PLANE_CROSSINGS.PHI_DEG requires unique angles modulo 360")
    if 2 * len(angles) * planes["NR"] * planes["NTHETA"] * planes["TIME_BINS"] >= 2**31:
        raise ConfigError("PLANE_CROSSINGS histogram dimensions exceed Warp indexing limits")
    planes["PHI_DEG"] = angles
    ion = config["ION"]
    ion.setdefault("MASS_AMU", constants.get_species_mass_amu(ion["SPECIES"]))
    sampling = config["SAMPLING"]
    _use_source_planes(sampling, "SAMPLING", nplanes)
    if not sampling["DELTRS"]:
        raise ConfigError("SAMPLING.DELTRS requires at least one offset in metres")
    sampling["N_EMITTERS"] = len(sampling["DELTRS"]) * sampling["NPHI"] * sampling["NTHETA"]
    sampling["N_PARTICLES"] = sampling["N_EMITTERS"] * sampling["NPARTICLES_PER_EMITTER"]
    tracking = config["TRACKING"]
    for key in ("NPHI", "NTHETA", "NPARTICLES_PER_EMITTER"):
        if tracking[key] > sampling[key]:
            raise ConfigError(f"TRACKING.{key} exceeds SAMPLING.{key} and would repeat particle IDs")
    n = tracking["NPHI"]
    step = (sampling["NPHI"] - 1) / max(1, n - 1)
    indices = [round(i * step) for i in range(n)]
    tracking["PHI_DEG"] = [sampling["PHI_DEG"][i] for i in indices]
    tracking["N_TRACKED"] = tracking["NPHI"] * tracking["NTHETA"] * tracking["NPARTICLES_PER_EMITTER"]
    integration = config["INTEGRATION"]
    quotient = integration["TMAX"] // integration["DT"]
    if not math.isfinite(quotient):
        raise ConfigError("INTEGRATION.TMAX and INTEGRATION.DT produce a non-finite update count")
    updates = int(quotient)
    integration["MAX_UPDATES"] = updates
    integration["MAX_TIME_LEVELS"] = updates + 1
    stride = tracking["STRIDE"]
    tracking["MAX_SAVED_LEVELS"] = 1 + (updates + stride - 1) // stride


def resolve_config(
    input_file: str | Path, stage: StageType | str, invocation_dir: str | Path | None = None
) -> ResolvedConfig:
    """Resolve nested JSON against the invocation directory and completed ancestors.

    No stage is created or claimed. The caller can pass the returned
    `configuration` dictionary directly to `manifest.start_stage`.
    """
    try:
        stage = StageType(stage)
    except ValueError as exc:
        raise ConfigError(f"Unknown stage {stage!r}") from exc
    base = Path.cwd() if invocation_dir is None else _resolve_path(Path(invocation_dir), "invocation_dir")
    path = _resolve_path(base / input_file, "input_file")
    raw = _read_input(path)
    if not isinstance(raw, dict):
        raise ConfigError("Configuration must be a JSON object")
    fields = {"ANALYSIS": {**_identity(stage), "OUTPUT_ROOT": (schema.string, "output")},
              **schema.STAGES[stage]}
    for name in raw:
        if name not in fields:
            keys = list(raw[name]) if isinstance(raw[name], dict) else []
            label = f"{name}.{keys[0]}" if keys else name
            raise ConfigError(f"{label} is not a writable section or key for {stage.value}")
    config = {name: schema.section(raw.get(name, {}), spec, name) for name, spec in fields.items()}
    paths = _stage_paths(config["ANALYSIS"], base)
    if path.is_relative_to(paths.output_root):
        raise ConfigError("Input JSON must be outside ANALYSIS.OUTPUT_ROOT")
    revisions = ()
    if stage == StageType.ION_TRANSPORT:
        try:
            revisions = tuple(map(manifest_revision, paths.ancestors))
        except OSError as exc:
            raise ConfigError(f"Ancestor manifest: {exc}") from exc
    if stage == StageType.MAGNETIC:
        _magnetic(config, base)
    else:
        selection_key = "FLUX.LCFS_INDEX" if stage == StageType.FLUX_PROFILE else "SAMPLING.LAUNCH_SURFACE_INDEX"
        available, detected, nplanes = _read_magnetic_metadata(config, paths.ancestors[0], selection_key)
        if stage == StageType.FLUX_PROFILE:
            _flux(config, raw, base, available, detected, nplanes)
        else:
            _transport_parent(config, paths.ancestors[1], base, available)
            _transport(config, raw, nplanes)
    return ResolvedConfig(paths, path, json.dumps(config, allow_nan=False, separators=(",", ":")), revisions)
