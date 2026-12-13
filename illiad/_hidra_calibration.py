"""Current HIDRA defaults from magnetic-field measurements."""

from math import cos, pi, sin


# Update the fit here when new B-field measurements are adopted. The gains
# correct the basis amplitudes. The direction is clockwise from laboratory +X.
FITTED_COIL_GAINS = {"TOR": 0.9448, "HEL": 0.955 * 0.9448, "VERT": 1.0}
FITTED_ERROR_MAGNITUDE_T = 1.5654e-4
FITTED_ERROR_DIRECTION_DEG = 271.5

# Default winding signs relative to the original coil-file convention.
DEFAULT_COIL_SIGNS = {"TOR": 1, "HEL": -1, "VERT": 1}


def horizontal_error_xyz(magnitude_t, direction_rad):
    return magnitude_t * cos(direction_rad), -magnitude_t * sin(direction_rad), 0.0


FITTED_ERROR_XYZ_T = horizontal_error_xyz(FITTED_ERROR_MAGNITUDE_T, FITTED_ERROR_DIRECTION_DEG * pi / 180)
