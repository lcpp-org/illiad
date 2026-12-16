"""Structured SOL plots from saved direct-grid planes."""

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize

from . import regularizer


LABELS = {
    "connection_length": "Total traced length [m]",
    "forward_length": "Forward traced length [m]",
    "backward_length": "Backward traced length [m]",
    "shortest_length": "Shortest directional traced length [m]",
    "longest_length": "Longest directional traced length [m]",
    "asymmetry": "Traced length asymmetry [1]",
    "normalized_position": "Wall-to-wall launch position [1]",
    "wall_to_wall": "Confirmed wall-to-wall connection",
    "status_forward": "Forward termination",
    "status_backward": "Backward termination",
    "lcfs_distance": "Closest LCFS distance [m]",
    "lcfs_distance_forward": "Forward closest LCFS distance [m]",
    "lcfs_distance_backward": "Backward closest LCFS distance [m]",
    "lcfs_path_forward": "Forward path to closest approach [m]",
    "lcfs_path_backward": "Backward path to closest approach [m]",
    "lcfs_path": "Path to closest approach [m]",
    "lcfs_direction": "Direction of closest approach",
}
_STATUS = (["Wall", "Length cap", "Invalid", "Step limit"],
           ["#009988", "#eeaa33", "#cc3311", "#7755aa"])
CATEGORIES = {
    "status_forward": _STATUS, "status_backward": _STATUS,
    "wall_to_wall": (["Unconfirmed", "Confirmed"], ["#cccccc", "#117766"]),
    "lcfs_direction": (["Backward", "Tie", "Forward"], ["#4477aa", "#bbbbbb", "#cc6677"]),
}
FIXED = {"asymmetry": (-1, 1, "coolwarm"), "normalized_position": (0, 1, "viridis")}


def metric_values(data, name):
    """Return values and caps for the contributing direction(s), or None if unavailable."""
    status = data["status"]
    active = data["active"]
    valid = (status == 1) | (status == 2)
    both = active & valid.all(axis=-1)
    caps = status == 2
    capped = caps.any(axis=-1)
    mask = both
    direction = None
    if name.startswith("forward") or name.endswith("_forward"):
        direction = 0
    elif name.startswith("backward") or name.endswith("_backward"):
        direction = 1
    if direction is not None:
        mask = active & valid[..., direction]
        capped = caps[..., direction]

    if name.startswith("status_"):
        values = status[..., direction] - 1
        mask = active
        capped = False
    elif name == "wall_to_wall":
        values = data["wall_to_wall"]
        mask = active
        capped = False
    elif name == "connection_length":
        values = data["connection_length_m"]
    elif name.startswith("lcfs_"):
        if name == "lcfs_distance":
            values = data.get("lcfs_min_m")
            if values is None:
                return None
        elif direction is not None:
            key = "lcfs_distance_m" if name.startswith("lcfs_distance") else "lcfs_path_m"
            if key not in data:
                return None
            values = data[key][..., direction]
        else:
            if "lcfs_distance_m" not in data:
                return None
            plus, minus = np.moveaxis(data["lcfs_distance_m"], -1, 0)
            mask = both & np.isfinite(plus) & np.isfinite(minus)
            if name == "lcfs_direction":
                values = np.sign(minus - plus) + 1
            else:
                if "lcfs_path_m" not in data:
                    return None
                paths = data["lcfs_path_m"]
                values = np.where(plus <= minus, paths[..., 0], paths[..., 1])
    else:
        lengths = data["direction_length_m"]
        if direction is not None:
            values = lengths[..., direction]
        elif name == "shortest_length":
            values = lengths.min(axis=-1)
        elif name == "longest_length":
            values = lengths.max(axis=-1)
        else:
            plus, minus = np.moveaxis(lengths, -1, 0)
            total = plus + minus
            mask = both & np.isfinite(total) & (total > 0)
            if name == "normalized_position":
                mask &= data["wall_to_wall"]
            numerator = minus if name == "normalized_position" else plus - minus
            values = np.divide(numerator, total, out=np.full_like(total, np.nan), where=mask)
    mask = mask & np.isfinite(values)
    return np.where(mask, values, np.nan), mask & capped


def style(name, p, limits, mode, vmin, vmax):
    if name in CATEGORIES:
        ticks, colors = CATEGORIES[name]
        return BoundaryNorm(np.arange(len(colors)+1)-0.5, len(colors)), ListedColormap(colors), ticks
    if name in FIXED:
        low, high, cmap = FIXED[name]
        return Normalize(low, high), cmap, None
    lcfs = name.startswith("lcfs_")
    logarithmic = mode == "log"
    low = vmin if vmin is not None or lcfs else p["VMIN"]
    high = vmax if vmax is not None or lcfs else p["VMAX"]
    if logarithmic and vmin is None and low == 0:
        low = None
    if logarithmic and low is not None and low <= 0:
        raise ValueError("Logarithmic limits require a positive minimum.")
    if low is None:
        low = limits[0] if logarithmic else 0.
    if high is None:
        high = limits[1]
    if high <= low and vmax is None and (lcfs or p["VMAX"] is None):
        high += max(abs(low)*0.01, 1e-12)
    if not high > low:
        raise ValueError(f"Require VMIN < VMAX for {name}.")
    norm = LogNorm if logarithmic else Normalize
    return norm(low, high), "viridis" if lcfs else p["COLORMAP"], None


def plot(run, p, log, selection=None, *, metric=None, scale=None, vmin=None, vmax=None):
    folder = run / ("plots" if selection is None else "plots_replot")
    folder.mkdir(exist_ok=True)
    paths = [run / "data" / f"direct_grid_{i:04d}.npz" for i in p["PLANE_INDICES"]]
    indices = list(range(len(paths)) if selection is None else selection)
    names = list(LABELS) if metric and "all" in metric else list(dict.fromkeys(metric or ["connection_length"]))
    # Share limits across planes without retaining an entire volume in memory.
    ranges = {name: [np.inf, -np.inf] for name in names}
    for i in (range(len(paths)) if names == ["connection_length"] else indices):
        with np.load(paths[i]) as data:
            for name in names:
                if name in FIXED or name in CATEGORIES:
                    continue
                result = metric_values(data, name)
                if result is None:
                    continue
                values = result[0]
                positive = values[values > 0]
                low, high = ranges[name]
                if positive.size:
                    low = min(low, positive.min())
                if np.isfinite(values).any():
                    high = max(high, np.nanmax(values))
                ranges[name] = low, high

    for i in indices:
        with np.load(paths[i]) as data:
            for name in names:
                result = metric_values(data, name)
                if result is None:
                    if "all" not in (metric or []):
                        log.warning("Skipping %s, required LCFS arrays missing in %s", name, paths[i])
                    continue
                values, capped = result
                mode = scale or ("linear" if name.startswith("lcfs_") else p["COLOR_SCALE"])
                if name not in CATEGORIES and name not in FIXED:
                    if mode == "log":
                        values[values <= 0] = np.nan
                    if not np.isfinite(values).any():
                        log.warning("Skipping %s at %g deg, no plottable values", name, data["phi_deg"])
                        continue
                norm, cmap, ticks = style(name, p, ranges[name], mode, vmin, vmax)
                regularizer.plot_plane(
                    values, data["rho_m"], data["theta_rad"], float(data["phi_deg"]),
                    data["lcfs_xz_m"], None, norm, None, folder, log, p,
                    capped=capped & np.isfinite(values), metric=name, metric_label=LABELS[name],
                    metric_cmap=cmap, categories=ticks)
