"""Fixed geometry and winding labels of the supported HIDRA machine."""

RMAJOR_M = 0.72
RMINOR_M = 0.19
MAGNETIC_PERIODICITY = (0, 1, 5)
COIL_ROLES = {"toroidal_field": "TOR", "Helix": "HEL", "Vertical_Field_Coil": "VERT"}
BASIS_FILENAMES = {role: f"{role.lower()}.npy" for role in COIL_ROLES.values()}


def geometry():
    return {"RMAJOR_M": RMAJOR_M, "RMINOR_M": RMINOR_M,
            "MAGNETIC_PERIODICITY": list(MAGNETIC_PERIODICITY)}
