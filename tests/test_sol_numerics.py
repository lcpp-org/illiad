"""Exercise SOL profiles and saved-run plotting on circular LCFS fixtures."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from basis_fixture import publish_basis

from illiad.config import resolve_config
from illiad.manifest import start_stage
from illiad.poincare_io import PHI_FILENAME, plane_path
from illiad.sol import crossings, density, potential, stitching, tracer


@pytest.mark.parametrize(
    ("construct", "levels"),
    [
        (density.construct_density_plane, (1.0, 0.2, 0.0)),
        (potential.construct_plane, (0.0, 1.0, 0.2)),
    ],
)
def test_radial_profile_plane(construct, levels):
    rho = np.linspace(0.0, 0.18, 19)
    theta = np.arange(1, 33) * (2 * np.pi / 32)
    _, _, _, points = stitching.make_grid(rho, theta)
    boundary = 0.1 * np.column_stack((np.cos(theta), np.sin(theta)))
    core = np.broadcast_to(np.maximum(1 - rho / 0.1, 0), (theta.size, rho.size))
    connection = np.full_like(core, 5.0)

    field, diagnostics = construct(
        connection, core, theta, rho, points, boundary, rho[-1], 5.0,
        *levels, 1.0, 0.5,
    )

    assert field.shape == core.shape
    assert field.dtype == np.float64
    np.testing.assert_allclose(field[:, :10], 0.2 + 0.8 * core[:, :10])
    np.testing.assert_allclose(field[:, -1], 0.0, atol=1e-12)
    assert np.all(np.isfinite(field))
    assert np.all(diagnostics["chi_wall"] > 0)


def test_replot_keeps_saved_lcfs_after_basis_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    replot = runpy.run_path(str(Path(__file__).resolve().parents[1] / "misc_scripts/run_sol.py"))["replot"]
    magnetic_input = tmp_path / "magnetic.json"
    field = np.zeros((3, 3, 3, 3))
    theta = np.arange(32) * (2 * np.pi / 32)

    def save_magnetic(basis, radius):
        publish_basis(tmp_path / "output", field, field, name=basis)
        magnetic_input.write_text(json.dumps({
            "ANALYSIS": {"MACHINE": "HIDRA", "BASIS": basis, "BFIELD": "same"},
            "SAMPLING": {"NPLANES": 1, "NLINES": 2},
        }))
        resolved = resolve_config(magnetic_input, "magnetic")
        with start_stage(resolved.paths, resolved._snapshot) as stage:
            np.save(resolved.paths.data / PHI_FILENAME, [360.])
            plane = np.array([[theta, np.full_like(theta, r)] for r in (0.15, radius)])
            np.save(plane_path(resolved.paths.data, 0), plane)
            stage.mark_complete({"TOROIDAL_DIRECTION": 1, "DETECTED_LCFS_INDEX": 1, "AVAILABLE_SURFACE_INDICES": [1]})
        return resolved.paths

    original = save_magnetic("standard", 0.1)
    run = original.directory / "sol" / "trace"
    run.mkdir(parents=True)
    settings = {"MAGNETIC_INPUT": str(magnetic_input), "LCFS_INDEX": 1,
                "LCFS_SPLINE_SMOOTHING": 0., "LCFS_BOUNDARY_POINTS": 32,
                "COLOR_SCALE": "linear", "N_LEVELS": 5, "VMIN": None, "VMAX": None}
    (run / "settings.json").write_text(json.dumps(settings))
    writer = crossings.PlaneShardWriter(run / "data", [360.], 0.72)
    writer.append_rtp(0, [[0.16, 0., 0.]], [0], [1])
    lengths = np.array([5.])
    np.save(run / "data/fieldline_connection_length_m.npy", lengths)
    writer.finish(lengths)

    # Exercise the real shard reader and LCFS fit, capturing only the final plot inputs.
    boundaries = []

    def capture(points, values, boundary, *args):
        np.testing.assert_array_equal(values, lengths)
        boundaries.append(boundary)

    monkeypatch.setattr(tracer, "plot_plane_samples", capture)
    replot(run, None, [360.])
    save_magnetic("shifted", 0.102)
    replot(run, None, [360.])
    np.testing.assert_allclose(np.linalg.norm(boundaries[0], axis=1), 0.1, atol=1e-12)
    np.testing.assert_array_equal(boundaries[1], boundaries[0])
    magnetic_input.unlink()
    replot(run, None, [360.])
    np.testing.assert_array_equal(boundaries[2], boundaries[0])
