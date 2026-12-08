"""Historical HIDRA display conventions and shared port geometry."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


HIDRA_SPLIT_OFFSET_DEG = 18.0
HIDRA_OPPOSITE_SPLIT_OFFSET_DEG = 180.0 + HIDRA_SPLIT_OFFSET_DEG
PORT_CSV_TO_REPO_ZERO_DEG = 180.0 - HIDRA_SPLIT_OFFSET_DEG


def histogram_phi_deg(computational_phi_deg):
    """Toroidal bin coordinate for the historical wall histogram."""
    return (HIDRA_OPPOSITE_SPLIT_OFFSET_DEG - np.asarray(computational_phi_deg)) % 360.0


def histogram_theta_deg(theta_rad):
    """Preserve +180° in the histogram's final poloidal bin."""
    return np.degrees(np.where(theta_rad > np.pi, theta_rad - 2*np.pi, theta_rad))


def scatter_wall_angles_deg(phi_rad, theta_rad):
    """Coordinates for the historical per-impact maps, with a seam at −180°."""
    phi = (HIDRA_SPLIT_OFFSET_DEG - np.degrees(phi_rad)) % 360.0
    theta = (np.degrees(theta_rad) + 180.0) % 360.0 - 180.0
    return phi, theta


def poincare_device_phi_deg(computational_phi_deg):
    """Historical HIDRA angle used to annotate computational Poincaré planes."""
    return (np.asarray(computational_phi_deg) + HIDRA_OPPOSITE_SPLIT_OFFSET_DEG) % 360.0


def port_csv_phi_to_repo_phi(phi_csv_deg, phi_zero_offset_deg=PORT_CSV_TO_REPO_ZERO_DEG):
    """Legacy 3D viewer mapping from CSV phi to computational clockwise phi."""
    return (float(phi_zero_offset_deg) - np.asarray(phi_csv_deg, dtype=np.float32)) % 360.0


@dataclass(frozen=True)
class HidraPort:
    phi_csv_deg: float
    theta_deg: float
    width_deg: float
    height_deg: float
    component: str
    port_id: str


def load_hidra_port_records(path: str | Path) -> list[HidraPort]:
    """Read CSV centers and historical full angular extents in degrees."""
    ports = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            major = float(row["Major radius [m]"])
            minor = float(row["Minor radius [m]"])
            diameter = float(row["Port Dia. [mm]"]) / 1000.0
            ports.append(HidraPort(
                phi_csv_deg=float(row["Phi (toroidal) [deg.]"]),
                theta_deg=float(row["Theta (poloidal)[deg.]"]),
                width_deg=float(np.degrees(np.arcsin(diameter / major))),
                height_deg=float(np.degrees(np.arcsin(diameter / minor))),
                component=row.get("Component Installed", "").strip(),
                port_id=row.get("Port ID", "").strip(),
            ))
    return ports
