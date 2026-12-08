"""Recover the retired slider's numerical colormap in ordinary static plots."""

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from illiad.colors import UIUC, UIUC_CMAP


def test_historical_uiuc_palette_and_lut():
    assert UIUC == {
        "il_blue": "#13294B",
        "il_lightblue": "#4A90E2",
        "il_orange": "#FF5F05",
        "il_storm": "#707372",
        "il_stormdark1": "#4A4C4B",
        "il_stormdark2": "#252525",
    }
    points = [0.0, 0.01, 0.05, 0.50, 0.75, 1.00]
    rgb = np.array([to_rgb(color) for color in
                    ("#707372", "#252525", "#13294B", "#13294B", "#FF5F05", "#FF5F05")])
    grid = np.linspace(0, 1, 256)
    expected = np.array([np.interp(grid, points, channel) for channel in rgb.T]).T
    assert UIUC_CMAP.N == 256
    np.testing.assert_allclose(UIUC_CMAP(np.arange(256))[:, :3], expected, atol=1e-15, rtol=0)


def test_uiuc_in_matplotlib(tmp_path):
    fig = Figure()
    ax = fig.subplots()
    line, = ax.plot([1, 2], [2, 1], color=UIUC["il_blue"])
    scatter = ax.scatter([1, 2], [1, 2], c=[0, 20], cmap=UIUC_CMAP, vmin=0, vmax=20)
    bar = fig.colorbar(scatter, label="Energy (eV)")
    fig.savefig(tmp_path / "palette.png")
    assert line.get_color() == "#13294B"
    assert bar.mappable.get_clim() == (0, 20)
    np.testing.assert_array_equal(scatter.get_facecolors(), UIUC_CMAP([0.0, 1.0]))
