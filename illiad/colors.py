"""Historical UIUC colors for Matplotlib figures and trajectory animations."""

from matplotlib.colors import LinearSegmentedColormap

__all__ = ["UIUC", "UIUC_CMAP"]

UIUC = {
    "il_blue": "#13294B",
    "il_lightblue": "#4A90E2",
    "il_orange": "#FF5F05",
    "il_storm": "#707372",
    "il_stormdark1": "#4A4C4B",
    "il_stormdark2": "#252525",
}

UIUC_CMAP = LinearSegmentedColormap.from_list(
    "UIUC",
    [
        (0.00, UIUC["il_storm"]),
        (0.01, UIUC["il_stormdark2"]),
        (0.05, UIUC["il_blue"]),
        (0.50, UIUC["il_blue"]),
        (0.75, UIUC["il_orange"]),
        (1.00, UIUC["il_orange"]),
    ],
    N=256,
)
