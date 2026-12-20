"""Indexed v2 magnetic-stage products. Pass the magnetic stage's data directory."""

from operator import index
from pathlib import Path

import numpy as np


CONNECTION_LENGTHS_FILENAME = "connection_lengths.npy"
TOROIDAL_TURNS_FILENAME = "toroidal_turns.npy"
PHI_FILENAME = "poincare_phi_deg.npy"
FORWARD_COUNTS_FILENAME = "poincare_forward_counts.npy"


def plane_path(data_dir, plane_index):
    """Zero-based position in the saved toroidal coordinate array."""
    i = index(plane_index)
    if i < 0:
        raise ValueError("Plane index must be nonnegative")
    return Path(data_dir) / f"poincare_{i:04d}.npy"


def load_plane(data_dir, plane_index, *, mmap_mode=None):
    """Read (launch surface, theta in radians / minor radius in metres, hit)."""
    return np.load(plane_path(data_dir, plane_index), mmap_mode=mmap_mode, allow_pickle=False)


def load_plane_coordinates(data_dir, *, mmap_mode=None):
    """Read the computational toroidal angles in degrees, including the 360° endpoint."""
    return np.load(Path(data_dir) / PHI_FILENAME, mmap_mode=mmap_mode, allow_pickle=False)


def plane_index_at_angle(data_dir, phi_deg):
    """Find an existing magnetic plane at a computational angle in degrees."""
    angles = load_plane_coordinates(data_dir)
    delta = (angles - phi_deg + 180.0) % 360.0 - 180.0
    matches = np.flatnonzero(np.abs(delta) <= 1e-10)
    if len(matches) != 1:
        raise ValueError(f"Expected one magnetic plane at {phi_deg} degrees in {data_dir}")
    return int(matches[0])
