"""Publish small analytic Cartesian fields under the managed basis contract."""

import numpy as np

from illiad._hidra import BASIS_FILENAMES, COIL_ROLES, geometry
from illiad._magnetic_basis import BASIS_LAYOUT
from illiad.manifest import start_stage
from illiad.poincare_io import FORWARD_COUNTS_FILENAME, PHI_FILENAME, plane_path
from illiad.stages import StagePaths


def publish_basis(root, tor, hel, vert=None, *, references=(1000., 1000., 1000.), name="standard"):
    paths = StagePaths("HIDRA", name, output_root=root)
    counts = list(tor.shape[1:])
    settings = {"MESH_SIZE": [counts[0], counts[1], counts[2] * 5],
                "COIL_FILE": "synthetic", "COIL_SETS": []}
    config = {"ANALYSIS": {"MACHINE": paths.machine, "BASIS": paths.basis},
              "GEOMETRY": geometry(), "FIELDSOLVER": settings}
    results = {"LAYOUT": BASIS_LAYOUT, "STORED_MESH_COUNTS": counts}
    arrays = {}
    for (label, role), field, reference in zip(COIL_ROLES.items(), (tor, hel, vert), references, strict=True):
        if field is not None:
            settings["COIL_SETS"].append({"LABEL": label, "REFERENCE_CURRENT_A": reference, "PHI_OFFSET_DEG": 0.})
            filename = BASIS_FILENAMES[role]
            arrays[filename] = field
            results[f"FIELD_FILE_{role}"] = filename
    with start_stage(paths, config) as run:
        for filename, field in arrays.items():
            np.save(paths.data / filename, field)
        run.mark_complete(results)
    return paths


def publish_circles(magnetic, double=False):
    """Fixed displaced circular surfaces for comparing physical flux on identical contours."""
    phi = np.array(magnetic.configuration["SAMPLING"]["PHI_DEG"])
    with start_stage(magnetic.paths, magnetic._snapshot) as run:
        np.save(magnetic.paths.data / PHI_FILENAME, phi)
        theta = np.arange(32)*2*np.pi/32
        counts = np.empty((4, len(phi)), dtype=np.int64)
        for i, angle in enumerate(phi):
            # Concentric circles about a slightly displaced magnetic axis.
            radii = np.array([0.16, 0.12 + i*0.002, 0.05 + i*0.002, 0.0])
            xy = 0.015 + radii[:, None] * np.exp(1j*theta)
            plane = np.stack((np.angle(xy) % (2*np.pi), np.abs(xy)), axis=1)
            if double:
                split = 10 + i
                counts[:, i] = len(theta) - split
                plane = np.concatenate((plane[:, :, split:], plane[:, :, :split][:, :, ::-1]), axis=2)
            np.save(plane_path(magnetic.paths.data, i), plane)
        results = {"TOROIDAL_DIRECTION": 1, "DETECTED_LCFS_INDEX": 0, "AVAILABLE_SURFACE_INDICES": [0, 1, 2, 3],
                   "NPLANES": len(phi), "PHI_DEG_FILE": PHI_FILENAME}
        if double:
            np.save(magnetic.paths.data / FORWARD_COUNTS_FILENAME, counts)
            results["FORWARD_COUNTS_FILE"] = FORWARD_COUNTS_FILENAME
        run.mark_complete(results)
