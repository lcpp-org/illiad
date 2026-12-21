"""Scientific artist data and Matplotlib resource contracts."""

import logging
import subprocess
import sys
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.quiver import Quiver
import numpy as np
import pytest

from illiad import plotting
from illiad._plot_style import save_figure
from illiad._wall_display import (
    histogram_phi_deg, load_hidra_port_records, poincare_device_phi_deg,
    port_csv_phi_to_repo_phi, scatter_wall_angles_deg,
)
from illiad.boris_diagnostics import deposition_histogram, tracked_impact_steps
from illiad.utilities import point_generators
from illiad.workflows import transport


@pytest.fixture(autouse=True)
def close_test_figures():
    yield
    plt.close("all")


def test_scoped_style_and_blocked_optional_imports(tmp_path):
    subprocess.run([sys.executable, "-c", """
import importlib.abc
import sys
import matplotlib as mpl

mpl.use('Agg')

class BlockGraphics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'fastplotlib', 'pygfx', 'wgpu', 'rendercanvas', 'PySide6',
                                       'PyQt6', 'PyQt5', 'imageio', 'imageio_ffmpeg'}:
            raise AssertionError(f'unexpected optional graphics import: {fullname}')

sys.meta_path.insert(0, BlockGraphics())
before = dict(mpl.rcParams)
import illiad
from illiad import plotting
from illiad.flux import FluxCalculator
from illiad.utilities import point_generators
from illiad.workflows import flux, poincare, transport
assert dict(mpl.rcParams) == before
"""], check=True, cwd=tmp_path)

    with mpl.rc_context({"axes.labelsize": 34, "axes.facecolor": "black", "font.family": ["monospace"]}):
        before = dict(mpl.rcParams)
        fig = plotting.toroidal_turns_figure(np.array([0.15, 0.1]), np.array([5.0, 8.0]), 1, 0)
        assert fig.axes[0].yaxis.label.get_size() == 10
        assert fig.axes[0].get_yscale() == "linear"
        assert fig.axes[0].get_ylabel() == "Toroidal turns"
        assert dict(mpl.rcParams) == before
        for suffix in ("png", "pdf", "svg"):
            path = tmp_path / f"turns.{suffix}"
            fig.savefig(path)
            assert path.stat().st_size > 0
        assert plt.fignum_exists(fig.number)


def test_physical_connection_length_profile():
    fig = plotting.connection_length_figure(np.array([0.15, 0.1]), np.array([5., 8.]), 1, 0)
    assert fig.axes[0].get_yscale() == "log"
    assert fig.axes[0].get_ylabel() == "Connection length [m]"


def test_save_closes_only_owned_figure_even_on_error(tmp_path):
    caller, owned = plt.figure(), plt.figure()
    save_figure(owned, tmp_path / "workflow.png")
    assert not plt.fignum_exists(owned.number)
    owned = plt.figure()
    with pytest.raises(FileNotFoundError):
        save_figure(owned, tmp_path / "missing" / "workflow.png")
    assert not plt.fignum_exists(owned.number)
    assert plt.fignum_exists(caller.number)


def test_wall_seams_and_histogram_orientation():
    phi = np.array([0, 20, -20, 360, -360])
    np.testing.assert_array_equal(histogram_phi_deg(phi), [198, 178, 218, 198, 198])
    np.testing.assert_array_equal(poincare_device_phi_deg(phi), [198, 218, 178, 198, 198])
    scatter_phi, scatter_theta = scatter_wall_angles_deg(
        np.radians(phi), np.radians([180, 90, 270, 360, -180]))
    np.testing.assert_allclose(scatter_phi, [18, 358, 38, 18, 18], atol=1e-12)
    np.testing.assert_array_equal(scatter_theta, [-180, 90, -90, 0, -180])

    wall = np.vstack((np.ones(3), np.radians([180, 181, 0]), np.radians([0, 20, -20])))
    histogram = deposition_histogram(wall)
    counts, phi_edges, theta_edges = histogram
    assert counts.dtype == np.int64
    assert counts[179, 198] == counts[0, 178] == counts[90, 218] == 1
    assert counts.sum() == 3
    fig = plotting.boris_plotWallHist(histogram=histogram)
    displayed = fig.axes[0].collections[0].get_array()
    np.testing.assert_array_equal(displayed, counts / 6)
    area = np.diff(theta_edges)[:, None] * np.diff(phi_edges)
    np.testing.assert_allclose(np.sum(displayed * area), 1)
    assert "deg$^{-2}$" in fig.axes[1].get_ylabel()


def test_empty_histogram_and_per_hit_marginal():
    empty = plotting.boris_plotWallHist(histogram=deposition_histogram(np.empty((3, 0))))
    assert empty.axes[0].collections[0].get_array().sum() == 0
    assert [t.get_text() for t in empty.axes[0].texts] == ["No wall impacts"]

    phi, theta = scatter_wall_angles_deg(np.radians([0, 20, -20]), np.radians([180, 80, -45]))
    values = np.array([20.0, 89.0, 140.0])
    originals = [x.copy() for x in (phi, theta, values)]
    fig = plotting.boris_plotCombined(phi, theta, values, (0, 90), "Impact kinetic energy [eV]")
    scatter = fig.axes[0].collections[0]
    np.testing.assert_array_equal(scatter.get_offsets(), np.column_stack((phi, theta)))
    np.testing.assert_array_equal(scatter.get_array(), values)
    assert sum(bar.get_height() for bar in fig.axes[1].patches) == 2
    assert len(fig.axes[1].patches) == 90
    assert fig.axes[1].get_xlim() == (0, 90)
    assert "0–90" in fig.axes[1].get_title()
    for array, expected in zip((phi, theta, values), originals, strict=True):
        np.testing.assert_array_equal(array, expected)

    fig = plotting.boris_plotCombined(phi, theta, values, (0, 180), "Toroidal incidence [deg]",
                                      "coolwarm", midpoint=90)
    assert fig.axes[0].collections[0].norm(90) == 0.5


def test_port_landmark_and_seam(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "input_files" / "HIDRA_ports.csv"
    file.parent.mkdir()
    file.write_text("Port ID,Phi (toroidal) [deg.],Theta (poloidal)[deg.],Major radius [m],"
                    "Minor radius [m],Port Dia. [mm],Component Installed\n"
                    "4-5,216,0,0.91,0.19,94,RLP\n"
                    "28-29,72,0,0.91,0.19,94,HIDRA-MAT\n"
                    "0,323,179,0.91,0.19,94,Histogram seam\n"
                    "1,143,-179,0.91,0.19,94,Scatter seam\n")
    rlp, hidra_mat, _, _ = load_hidra_port_records(file)
    assert rlp.component == "RLP" and rlp.port_id == "4-5"
    comp = port_csv_phi_to_repo_phi(rlp.phi_csv_deg)
    assert comp == 306
    # The published south-split angles are 36° and 252° at the outboard midplane.
    assert (-18 - comp) % 360 == 36
    assert (-18 - port_csv_phi_to_repo_phi(hidra_mat.phi_csv_deg)) % 360 == 252
    assert rlp.theta_deg == hidra_mat.theta_deg == 0

    phi_rad = np.radians([float(comp)])
    theta_rad = np.array([0.0])
    histogram = deposition_histogram(np.vstack(([0.19], theta_rad, phi_rad)))
    counts, _, _ = histogram
    assert counts.dtype == np.int64 and counts.sum() == counts[90, 252] == 1

    hist_fig = plotting.boris_plotWallHist(histogram=histogram)
    hist_patches = hist_fig.axes[0].patches
    assert hist_patches[0].center == (252, 0)
    assert hist_patches[1].center == (108, 0)
    np.testing.assert_array_equal(hist_fig.axes[0].collections[0].get_array(), counts / 2)

    phi, theta = scatter_wall_angles_deg(phi_rad, theta_rad)
    scatter_fig = plotting.boris_plotCombined(phi, theta, [45.0], (0, 90))
    scatter_ax = scatter_fig.axes[0]
    scatter_patches = scatter_ax.patches
    np.testing.assert_allclose(scatter_patches[0].center, [72, 0], atol=1e-12)
    np.testing.assert_allclose(scatter_patches[1].center, [288, 0], atol=1e-12)
    np.testing.assert_allclose(scatter_ax.collections[0].get_offsets()[0],
                               scatter_patches[0].center, atol=1e-12)

    width = np.degrees(np.arcsin(0.094 / 0.91))
    height = np.degrees(np.arcsin(0.094 / 0.19))
    for patches, seam_theta in ((hist_patches, 179), (scatter_patches, -179)):
        seam = [patch for patch in patches if np.isclose(patch.center[0] % 360, 359)]
        opposite_theta = seam_theta - np.sign(seam_theta) * 360
        np.testing.assert_allclose(sorted(patch.center for patch in seam),
                                   sorted([(359, seam_theta), (-1, seam_theta),
                                           (359, opposite_theta), (-1, opposite_theta)]),
                                   atol=1e-12)
        for patch in seam:
            assert patch.width == pytest.approx(width)
            assert patch.height == pytest.approx(height)

    # Research plots that still use the CSV convention keep their existing API.
    _, ax = plt.subplots()
    plotting.global_plotPorts(ax, file)
    assert ax.patches[0].center == (216, 0)


@pytest.mark.parametrize(("units", "potential_unit", "field_unit"),
                         [("volts", "V", "V/m"), ("normalized", "dimensionless", "m⁻¹")])
def test_field_orientation_valid_zero_and_mask(units, potential_unit, field_unit):
    radial = np.array([[0, -2, 3], [0, 1, np.nan], [0, 4, -5], [0, 2, -1.]])
    zero = np.zeros_like(radial)
    gradient = SimpleNamespace(thetas=np.arange(1, 5) * np.pi/2, rads=np.array([0, 0.1, 0.2]),
                               flux_grad_magnitude=np.abs(radial)[None], flux_grad_radial=radial[None],
                               flux_grad_poloidal=zero[None], flux_grad_toroidal=zero[None])
    fig = plotting.profile_field_figure(gradient, zero, 0, 90, units)
    fields = [ax.collections[0] for ax in fig.axes[:5]]
    assert [ax.get_xlabel() for ax in fig.axes[5:]] == [potential_unit] + [field_unit] * 4
    shown = fields[2].get_array().reshape((3, 5))
    np.testing.assert_array_equal(shown.filled(np.nan), np.vstack((radial[-1], radial)).T)
    assert shown.mask[2, 2] and not shown.mask[0, 2]
    np.testing.assert_array_equal(fields[3].get_array(), 0)
    assert fields[2].norm(-5) == 0 and fields[2].norm(0) == 0.5 and fields[2].norm(5) == 1
    assert not np.array_equal(fields[2].cmap(fields[2].norm(0)), fields[2].cmap.get_bad())
    np.testing.assert_array_equal(fig.axes[8].get_xticks(), [0])


def test_launch_normal_illustration_uses_the_final_shell_and_correct_coordinates(tmp_path, monkeypatch):
    class ZeroField:
        def interpField(self, points, **kwargs):
            return np.zeros_like(points).T

    theta = np.arange(16) * 2*np.pi/16
    points = (theta, np.full(16, 0.10))
    figures = []
    monkeypatch.setattr(point_generators, "save_figure", lambda fig, path: figures.append(fig))
    xyz, normals = point_generators.generateSeedShells(
        [0.0, 0.02], 8, [75.0], 2, SimpleNamespace(R0=0.72, a=0.19),
        genNormals=True, Efield=ZeroField(), surfaces=[points], plot_dir=tmp_path,
    )
    glyphs, = [artist for artist in figures[0].axes[0].collections if isinstance(artist, Quiver)]
    directions = np.arange(8) * 2*np.pi/8
    np.testing.assert_allclose(glyphs.X, 12 * np.cos(directions), atol=1e-10)
    np.testing.assert_allclose(glyphs.Y, 12 * np.sin(directions), atol=1e-10)
    np.testing.assert_allclose(glyphs.U, np.cos(directions), atol=1e-10)
    np.testing.assert_allclose(glyphs.V, np.sin(directions), atol=1e-10)
    assert len(xyz) == len(normals) == 16
    np.testing.assert_allclose(np.asarray(normals)[:8], np.asarray(normals)[8:])


def test_trace_termination_uses_ids_and_steps_and_keeps_stationary_samples():
    # Column 0 impacts between strides, column 1 survives at the origin, and
    # column 2 impacts exactly on a stored step. ID 5 was never tracked.
    steps = np.array([0, 3, 6, 9])
    ids = np.array([9, 0, 4])
    hit_ids, hit_steps = np.array([4, 5, 9]), np.array([6, 2, 2])
    stops = tracked_impact_steps(ids, hit_ids, hit_steps)
    np.testing.assert_array_equal(steps[-1] < stops, [False, True, False])
    traces = np.zeros((4, 3, 3))
    traces[:, 0, 0] = [0.7, 0.8, 0.8, 0.8]
    traces[:, 2, 2] = [0.0, 0.1, 0.2, 0.2]
    original = traces.copy()
    field = SimpleNamespace(R0=0.72, a=0.19)
    fig = plotting.boris_plotTraces(traces, field, saved_steps=steps, particle_ids=ids,
                                  impact_ids=hit_ids, impact_steps=hit_steps)
    for line, column, length in zip(fig.axes[0].lines[::2], range(3), [2, 4, 3], strict=True):
        np.testing.assert_array_equal(line.get_data_3d(), traces[:length, column].T)
    single = plotting.boris_plotTraces(traces[:1, 1:2], field)
    assert single.axes[0].lines[1].get_marker() == "."
    np.testing.assert_array_equal(single.axes[0].lines[1].get_data_3d(), np.zeros((3, 1)))
    np.testing.assert_array_equal(traces, original)


def test_untracked_transport_still_writes_mandatory_figures(tmp_path):
    data, plots = tmp_path / "data", tmp_path / "plots"
    data.mkdir()
    plots.mkdir()
    history = SimpleNamespace(
        positions=np.zeros((1, 0, 3)), velocities=np.zeros((1, 0, 3)),
        wall_xyz=np.zeros((0, 3)), wall_velocity=np.zeros((0, 3)),
        impact_ids=np.empty(0, dtype=np.int64), last_inside_step=np.zeros(2, dtype=np.int64),
        updates=0, saved_steps=[0],
    )
    fig = plt.figure()
    result = transport._write_products(SimpleNamespace(data=data, plots=plots), history,
                                       np.array([], dtype=int), 1e-9, 1e-26,
                                       SimpleNamespace(R0=0.72, a=0.19), logging.getLogger(__name__), 5)
    assert result["N_SURVIVORS"] == 2
    assert {p.relative_to(plots).as_posix() for p in plots.rglob("*.png")} == {
        "IonsVtime.png", "deposition/Wall_Histogram.png",
    }
    assert plt.get_fignums() == [fig.number]


def test_cross_section_and_prepared_flux_data():
    plane = np.array([[[0, np.pi/2], [0.10, 0.12]]])
    fig = plotting.poincare_figure(plane, 0, 0.2)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[10, 0], [0, 12]], atol=1e-13)
    assert ax.patches[0].radius == 20 and ax.get_aspect() == 1.0
    assert "computational φ 0°" in ax.get_title() and "198°" in ax.get_title()

    values = np.array([1.0, 1.0, 0.4, np.nan])
    fig = plotting.selected_flux_profile_figure(values, np.array([False, True, True, False]), 17.25, 2)
    assert "17.25°" in fig.axes[0].get_title()
    assert fig.axes[0].get_legend_handles_labels()[1] == ["Undefined", "Displayed only", "Eligible for profile fit"]
