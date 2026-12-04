"""Verify the field at the center of a single circular current loop in vacuum."""

import math

import torch

from illiad.cli import fieldsolver


def test_circular_loop_center(monkeypatch):
    monkeypatch.setattr(fieldsolver, "device", torch.device("cpu"))  # force cpu run
    radius_m = 0.25
    current_a = 5.0
    mu_0 = 4e-7 * math.pi  # T m/A, consistent with the solver's SI prefactor
    expected_bz = mu_0 * current_a / (2 * radius_m)
    center = torch.zeros((3, 1, 1, 1), dtype=torch.float64)

    def center_field(segments):
        # Counterclockwise from +z. The solver closes the last-to-first chord.
        angle = (2 * math.pi / segments) * torch.arange(segments, dtype=torch.float64)
        filament = radius_m * torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)))
        field = fieldsolver.biotsavart_mesh(center, filament, current_a, segments)
        return field[:, 0, 0, 0]

    coarse = center_field(16)
    fine = center_field(128)
    expected = torch.tensor([0.0, 0.0, expected_bz], dtype=torch.float64)
    # Chord midpoint quadrature gives ~5.0e-4 relative axial error at 128 segments.
    torch.testing.assert_close(fine, expected, rtol=6e-4, atol=1e-12)
    assert abs(fine[2] - expected_bz) < abs(coarse[2] - expected_bz)
