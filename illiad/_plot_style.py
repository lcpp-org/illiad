"""Scoped Matplotlib defaults for static scientific figures."""

from pathlib import Path

import matplotlib.pyplot as plt


SCIENTIFIC_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "text.usetex": False,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 1.25,
    "lines.markersize": 4,
    "grid.color": "0.82",
    "grid.linewidth": 0.55,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "savefig.dpi": 300,
}


def save_figure(figure, destination, *, logger=None):
    """Save and close a workflow-owned figure, including on write failure."""
    path = Path(destination)
    try:
        figure.savefig(path, dpi=SCIENTIFIC_STYLE["savefig.dpi"], facecolor="white", transparent=False)
        if path.stat().st_size == 0:
            raise OSError(f"Empty figure: {path}")
    finally:
        plt.close(figure)
    if logger is not None:
        logger.info("OUTPUT PLOT: %s", path.name)
