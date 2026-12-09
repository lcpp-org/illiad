"""Winding estimates for time-ordered magnetic surface crossings."""

import numpy as np
from scipy.stats import rankdata


def winding_phase(theta):
    """Unwrap empirical angular ranks for a resolved loop about the axis.

    Angular ranks approximate a uniform winding phase when geometric angle
    steps can exceed half a turn. Localized crossings retain geometric angles.
    """
    theta = np.asarray(theta, dtype=float)
    ordered = np.sort(theta % (2*np.pi))
    if len(theta) < 4 or np.max(np.diff(np.r_[ordered, ordered[0] + 2*np.pi])) >= np.pi:
        return np.unwrap(theta)
    return np.unwrap(2*np.pi * (rankdata(theta, method="average") - 0.5) / len(theta))
