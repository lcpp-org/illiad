"""User-writable v2 fields. Each section maps a key to (validator, default)."""

import math

from .stages import StageType
from .utilities.physical_constants import SPECIES_MASS_AMU


class ConfigError(ValueError):
    """Invalid stage input or ancestor metadata."""

# Basic data type validators for configuration fields
def string(value, key):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ConfigError(f"{key} requires a nonempty string")
    return value


def integer(value, key):
    if type(value) is not int:
        raise ConfigError(f"{key} requires an integer")
    return value


def number(value, key):
    if type(value) not in (int, float):
        raise ConfigError(f"{key} requires a finite number")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ConfigError(f"{key} requires a finite number")


def boolean(value, key):
    if type(value) is not bool:
        raise ConfigError(f"{key} requires a boolean")
    return value


def bounded(check, *, minimum=None, maximum=None, positive=False):
    def validate(value, key):
        value = check(value, key)
        if positive and value <= 0:
            raise ConfigError(f"{key} must be positive")
        if minimum is not None and value < minimum:
            raise ConfigError(f"{key} must be at least {minimum}")
        if maximum is not None and value > maximum:
            raise ConfigError(f"{key} must be at most {maximum}")
        return value
    return validate


def choices(*options):
    def validate(value, key):
        if value not in options:
            raise ConfigError(f"{key} expects one of {options}")
        return value
    return validate


def nullable(check):
    def validate(value, key):
        return None if value is None else check(value, key)
    return validate


def array(check):
    def validate(value, key):
        if not isinstance(value, list):
            raise ConfigError(f"{key} requires an array")
        return [check(item, f"{key}[{index}]") for index, item in enumerate(value)]
    return validate


count = bounded(integer, positive=True)
index = bounded(integer, minimum=0)
positive = bounded(number, positive=True)
nonnegative = bounded(number, minimum=0)
seed_lines = bounded(integer, minimum=2)
planes = bounded(integer, minimum=1, maximum=360)  # existing flux and transport sampling limits
interpolation_planes = bounded(integer, minimum=3)
REQUIRED = object()
OMIT = object()


def triple(check):
    def validate(value, key):
        if not isinstance(value, list) or len(value) != 3:
            raise ConfigError(f"{key} requires exactly three components")
        return array(check)(value, key)
    return validate


def reference_current(value, key):
    value = number(value, key)
    if value == 0.0:
        raise ConfigError(f"{key} must be nonzero")
    return value


def gain_or_preset(coil):
    preset = choices(f"default_{coil}", f"reverse_{coil}")

    def validate(value, key):
        return preset(value, key) if isinstance(value, str) else nonnegative(value, key)
    return validate


coil_polarity = choices("default", "reversed")

# Names follow the consumer's physical quantity. Geometry is fixed by the
# current HIDRA workflow and recorded separately as read-only metadata.
MAGNETIC = {
    "CURRENT_TOR": (number, 0.486),
    "CURRENT_HEL": (number, 0.900),
    "CURRENT_VERT": (number, 0.0),
    "CONFIG_TOR": (gain_or_preset("toroidal"), OMIT),
    "CONFIG_HEL": (gain_or_preset("helical"), OMIT),
    "CONFIG_VERT": (nonnegative, OMIT),
    "POLARITY_TOR": (coil_polarity, OMIT),
    "POLARITY_HEL": (coil_polarity, OMIT),
    "POLARITY_VERT": (coil_polarity, OMIT),
    "ENABLE_ERRFIELD": (boolean, True),
    "ERROR_FIELD_XYZ_T": (triple(number), OMIT),
}

COIL_SET = {
    "LABEL": (string, REQUIRED),
    "REFERENCE_CURRENT_A": (reference_current, REQUIRED),
    "PHI_OFFSET_DEG": (number, 0.0),
}
FIELDSOLVER = {
    "MESH_SIZE": (triple(count), REQUIRED),
    "COIL_FILE": (string, REQUIRED),
    "COIL_SETS": (array(lambda value, key: section(value, COIL_SET, key)), REQUIRED),
}

EFFECTIVE_MAGNETIC = {
    **MAGNETIC,
    "FIELD_FILE_TOR": (string, REQUIRED),
    "FIELD_FILE_HEL": (string, REQUIRED),
    "FIELD_FILE_VERT": (string, OMIT),
    "ERROR_FIELD_XYZ_T": (triple(number), REQUIRED),
    "STORED_MESH_COUNTS": (triple(count), REQUIRED),
    **{f"CONFIG_{coil}": (nonnegative, REQUIRED) for coil in ("TOR", "HEL", "VERT")},
    **{f"POLARITY_{coil}": (coil_polarity, REQUIRED) for coil in ("TOR", "HEL", "VERT")},
    "REFERENCE_CURRENT_A_TOR": (reference_current, REQUIRED),
    "REFERENCE_CURRENT_A_HEL": (reference_current, REQUIRED),
    "REFERENCE_CURRENT_A_VERT": (reference_current, OMIT),
    "MULTIPLIER_TOR": (number, REQUIRED),
    "MULTIPLIER_HEL": (number, REQUIRED),
    "MULTIPLIER_VERT": (number, REQUIRED),
}

DEFAULT_TRACE_BLOCK_SPINS = 8
POINCARE = {
    "MAGNETIC": MAGNETIC,
    "INTEGRATION": {
        "TRACE_METHOD": (choices("cartesian", "toroidal_angle"), "cartesian"),
        "TRACE_BLOCK_SPINS": (index, OMIT),
        "MAX_STEP_RAD": (positive, OMIT),
        "SOLVER": (choices("LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF"), "LSODA"),
        "RTOL": (positive, 2.49e-12), "ATOL": (positive, 1e-8),
        "SPINS": (count, 600), "NTHREADS": (integer, -1), "DOUBLE_LINE": (boolean, False),
    },
    "SAMPLING": {
        "IC_PHI_DEG": (number, 306.0), "IC_THETA_DEG": (number, 180.0),
        "START_RADIUS": (nonnegative, 0.150), "END_RADIUS": (nonnegative, 0.020),
        "NLINES": (seed_lines, 53), "NPLANES": (count, 360),
    },
}

FIT = {
    "MODE": (choices("2d", "3d"), "3d"), "ALPHA": (positive, 1.0),
    "GUESS_PHI_INDEX": (integer, -1), "INV_SURF_INDICES": (array(index), []),
    "RBF_KERNEL": (choices("linear", "thin_plate_spline", "cubic", "quintic", "multiquadric",
                           "inverse_multiquadric", "inverse_quadratic", "gaussian"), "multiquadric"),
    "RBF_NEIGHBORS": (nullable(count), 48), "RBF_SMOOTHING": (nonnegative, 0.001),
    "RBF_EPSILON": (positive, 100.0), "RBF_QUERY_BATCH_SIZE": (count, 512),
    "DEBUG": (boolean, False),
}

FIT_3D = {
    "RBF_PHI_HALF_WINDOW": (count, 2), "RBF_PHI_SCALE": (positive, 0.72),
    "RBF_POINTS_PER_SURFACE_PER_PHI": (count, 180),
}

flux_product = choices("fields", "reconstruction")

PROFILE = {
    "FLUX": {
        "PRODUCT": (flux_product, "fields"),
        "LCFS_INDEX": (nullable(index), None), "NPHI": (planes, 20), "NTHETA": (count, 180),
        "MAX_SUBSETS": (count, 4), "FOURIER_MODES": (count, 24),
        "FOURIER_REGULARIZATION": (nonnegative, 1e-6),
        "FOURIER_MAX_GAP_DEG": (bounded(number, positive=True, maximum=360), 90.0),
        "INTEGRATE_EPSABS": (positive, 0.005), "INTEGRATE_EPSREL": (positive, 0.005),
        "PLOT_ALL": (boolean, True), "BIG_MESH": (boolean, True),
        "STRAIGHT_ANGLE": (boolean, True), "PLOT_STRAIGHT_ANGLE": (boolean, True), "SL_NTHETA": (count, 64),
        "SL_MODES": (count, 8), "SL_REGULARIZATION": (nonnegative, 1e-8),
        "SL_MAX_REL_ERROR": (positive, 0.03),
    },
    "INTERPOLATION": {"NPHI": (interpolation_planes, 360), **FIT, **FIT_3D},
    "GRADIENT": {
        "FILTER_OUTSIDE_LCFS": (boolean, True), "FILTER_BUFFER_M": (nonnegative, 0.005),
        "INPUT_FIELD_FILE": (string, OMIT),
        "INPUT_FIELD_UNITS": (choices("normalized", "volts"), OMIT),
    },
}

TRANSPORT = {
    "ION": {
        "SPECIES": (choices(*SPECIES_MASS_AMU), "Li"), "CHARGE_NUM": (count, 1),
        "INITIAL_TEMP_EV": (positive, 2.0), "MASS_AMU": (positive, OMIT),
    },
    "PLASMA": {
        "BACKGROUND_GAS_SPECIES": (choices(*SPECIES_MASS_AMU), "He"),
        "BACKGROUND_MASS_AMU": (positive, OMIT), "BACKGROUND_ION_CHARGE_NUM": (count, 1),
        "BACKGROUND_ION_TEMP_EV": (positive, 2.0),
        "ELECTRON_TEMP_EV": (positive, 50.0), "ION_ELECTRON_SAT_CURRENT_RATIO": (positive, 0.5),
        "PLASMA_POTENTIAL": (number, 25.0), "NEUTRAL_GAS_TEMP_EV": (nonnegative, 0.025),
        "NEUTRAL_GAS_DENSITY": (nonnegative, 3e17), "ELECTRON_DENSITY": (nonnegative, 3e18),
        "FIELD_FILE_ELECTRIC": (string, OMIT), "FIELD_FILE_DENSITY": (string, OMIT),
    },
    "COLLISIONS": {
        "ION_NEUTRAL": (nullable(choices("langevin")), None),
        "ION_ION": (nullable(choices("fokker_planck")), None),
    },
    "INTEGRATION": {"DT": (positive, 1e-8), "TMAX": (positive, 0.001)},
    "PLANE_CROSSINGS": {
        "PHI_DEG": (array(number), []),
        "NR": (count, 191), "NTHETA": (count, 180), "TIME_BINS": (count, 100),
    },
    "SAMPLING": {
        "NPHI": (planes, 120), "NTHETA": (count, 60), "NPARTICLES_PER_EMITTER": (count, 10),
        "LAUNCH_SURFACE_INDEX": (nullable(index), None), "DELTRS": (array(number), [0.0]),
        "POLOIDAL_ANGLE": (choices("geometric", "straight"), "geometric"),
    },
    "TRACKING": {
        "NPHI": (planes, 60), "NTHETA": (count, 30), "NPARTICLES_PER_EMITTER": (count, 1),
        "STRIDE": (count, 15),
    },
}

STAGES = {
    StageType.FIELDSOLVER: {"FIELDSOLVER": FIELDSOLVER},
    StageType.MAGNETIC: POINCARE,
    StageType.FLUX_PROFILE: PROFILE,
    StageType.ION_TRANSPORT: TRANSPORT,
}


def section(values, fields, name, *, effective=False):
    """Validate exactly these fields. Saved metadata must already be resolved."""
    if not isinstance(values, dict):
        raise ConfigError(f"{name} requires a JSON object")
    for key in values:
        if key not in fields:
            raise ConfigError(f"Unknown key {name}.{key}")
    result = {}
    for key, (check, default) in fields.items():
        if key not in values and default is OMIT:
            continue
        if key not in values and (effective or default is REQUIRED):
            raise ConfigError(f"{name}.{key} is required")
        result[key] = check(values.get(key, default), f"{name}.{key}")
    return result
