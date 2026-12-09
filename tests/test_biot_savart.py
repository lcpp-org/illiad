"""Verify the field at the center of a single circular current loop in vacuum."""

import math

import numpy as np
import warp as wp

from illiad import fieldsolver


def test_circular_loop_center():
    radius_m = 0.25
    current_a = 5.0
    mu_0 = 4e-7 * math.pi  # T m/A, consistent with the solver's SI prefactor
    expected_bz = mu_0 * current_a / (2 * radius_m)
    center = np.zeros((3, 1, 1, 1))

    def center_field(segments):
        # Counterclockwise from +z. The solver closes the last-to-first chord.
        angle = (2 * math.pi / segments) * np.arange(segments)
        filament = radius_m * np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        with wp.ScopedDevice("cpu"):
            field = fieldsolver.biotsavart_mesh(center, filament, current_a, segments)
        return field[:, 0, 0, 0]

    coarse = center_field(16)
    fine = center_field(128)
    expected = [0.0, 0.0, expected_bz]
    # Chord midpoint quadrature gives ~5.0e-4 relative axial error at 128 segments.
    np.testing.assert_allclose(fine, expected, rtol=6e-4, atol=1e-12)
    assert abs(fine[2] - expected_bz) < abs(coarse[2] - expected_bz)
