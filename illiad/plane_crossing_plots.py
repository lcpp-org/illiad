"""Read and plot plane histograms without loading fields or particle histories."""

import numpy as np

MODES = ("count", "per-launch", "flux", "net-flux", "energy")
DIRECTIONS = ("both", "positive", "negative")
LABELS = {
    "count": "Simulated crossings per bin",
    "per-launch": "Crossings per bin per launched particle",
    "flux": "Simulated crossing flux per launch [m⁻² s⁻¹]",
    "net-flux": "Net simulated flux per launch toward increasing ϕ [m⁻² s⁻¹]",
    "energy": "Mean crossing energy [eV]",
}


def load_histogram(path, *, include_energy=True):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files
                if include_energy or not key.startswith("energy_sum_eV")}
    # Convert the post_ISLA single-plane archive to a plane/time/direction array.
    if data["counts"].ndim == 2:
        for key in ("counts", "energy_sum_eV"):
            if key in data:
                data[key] = np.stack([data[key + "_" + direction] for direction in
                                      ("increasing_phi", "decreasing_phi")])[None, None]
        data["phi_deg"] = np.atleast_1d(data["phi_deg"])
        data["observation_intervals_s"] = np.array([[0.0, data.get("observation_duration_s", 0.0)]])
    rho, theta = data["rho_edges_m"], data["theta_edges_rad"]
    for edges in (rho, theta):
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError("Invalid histogram edges")
    shape = (len(rho) - 1, len(theta) - 1)
    intervals = data["observation_intervals_s"]
    if (intervals.ndim != 2 or intervals.shape[1] != 2 or not np.isfinite(intervals).all()
            or np.any(intervals[:, 1] < intervals[:, 0])):
        raise ValueError("Invalid observation intervals")
    angles = data["phi_deg"]
    if angles.ndim != 1 or not len(angles) or not np.isfinite(angles).all():
        raise ValueError("Invalid plane angles")
    expected = (len(angles), len(intervals), 2, *shape)
    if data["counts"].shape != expected or data["cell_area_m2"].shape != shape:
        raise ValueError("Histogram shape disagrees with the saved axes")
    if not np.isfinite(data["cell_area_m2"]).all() or np.any(data["cell_area_m2"] <= 0):
        raise ValueError("Cell areas must be finite and positive")
    for key in ("counts", "energy_sum_eV"):
        if key not in data:
            continue
        values = data[key]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Invalid crossing statistic: {key}")
        if key == "energy_sum_eV" and values.shape != expected:
            raise ValueError("Energy sums must match the crossing counts")
    return data


def plane_index_at_phi(data, phi):
    if phi is None:
        return 0
    delta = (data["phi_deg"] - phi + 180) % 360 - 180
    matches = np.flatnonzero(np.abs(delta) <= 1e-10)
    if len(matches) != 1:
        raise ValueError(f"Expected one saved plane at {phi:g} degrees")
    return int(matches[0])


def _validate_selection(data, mode, direction, plane_index):
    if mode not in MODES or direction not in DIRECTIONS:
        raise ValueError("Invalid histogram mode or crossing direction")
    if not 0 <= plane_index < len(data["phi_deg"]):
        raise ValueError("Plane index is out of range")
    if mode == "net-flux" and direction != "both":
        raise ValueError("Net flux requires both directions")
    if mode == "energy" and "energy_sum_eV" not in data:
        raise ValueError("No saved energy sums")


def _combine_directions(values, mode, direction):
    positive, negative = values[..., 0, :, :], values[..., 1, :, :]
    if mode == "net-flux":
        return np.subtract(positive, negative, dtype=float)
    if direction == "both":
        return np.add(positive, negative, dtype=float)
    return (positive if direction == "positive" else negative).astype(float, copy=True)


def _normalize_values(data, mode, counts, energy, duration):
    if mode == "energy":
        return np.divide(energy, counts, out=np.full_like(counts, np.nan), where=counts > 0)
    if mode != "count":
        n = float(data["n_particles"])
        if not np.isfinite(n) or n <= 0:
            raise ValueError("Normalization requires a positive launched particle count")
        counts /= n
    if mode in ("flux", "net-flux"):
        counts /= data["cell_area_m2"] * np.where(duration > 0, duration, np.nan)
    return counts


def histogram_values(data, mode="count", direction="both", *, plane_index=0, time_bin=None):
    _validate_selection(data, mode, direction, plane_index)
    intervals = data["observation_intervals_s"]
    if time_bin is not None and not 0 <= time_bin < len(intervals):
        raise ValueError("Time-bin index is out of range")
    selection = slice(None) if time_bin is None else slice(time_bin, time_bin + 1)

    def collapse(key):
        raw = data[key][plane_index, selection].sum(axis=0, dtype=float)
        return _combine_directions(raw, mode, direction)

    duration = np.diff(intervals[selection], axis=1).sum()
    if mode in ("flux", "net-flux") and duration <= 0:
        raise ValueError("Flux requires a positive observation duration")
    energy = collapse("energy_sum_eV") if mode == "energy" else None
    return _normalize_values(data, mode, collapse("counts"), energy, duration), LABELS[mode]


def histogram_series(data, mode, direction, *, plane_index, bins, cumulative=False):
    """Evaluate selected frames from raw tallies. Cumulative frames start at bin zero."""
    _validate_selection(data, mode, direction, plane_index)

    def selected(key):
        raw = data[key][plane_index]
        if cumulative:
            values = _combine_directions(raw[:bins[-1] + 1], mode, direction)
            np.cumsum(values, axis=0, out=values)
            return values[bins]
        return _combine_directions(raw[bins], mode, direction)

    intervals = data["observation_intervals_s"]
    duration = intervals[:, 1] - intervals[:, 0]
    if cumulative:
        duration = duration.cumsum()
    energy = selected("energy_sum_eV") if mode == "energy" else None
    values = _normalize_values(data, mode, selected("counts"), energy, duration[bins, None, None])
    return values, LABELS[mode]


def histogram_norm(values, mode, log, vmin, vmax, *, symmetric_net=False):
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
    if ((vmin is not None and not np.isfinite(vmin))
            or (vmax is not None and not np.isfinite(vmax))):
        raise ValueError('Color limits must be finite')
    finite = values[np.isfinite(values)]
    if mode == 'net-flux':
        if log:
            raise ValueError('Signed net flux cannot use a logarithmic scale')
        bound = max(float(np.max(np.abs(finite))) if finite.size else 0., 1e-30)
        if symmetric_net:
            bound = vmax if vmax is not None else (-vmin if vmin is not None else bound)
            if bound <= 0 or (vmin is not None and vmin != -bound):
                raise ValueError("Net flux requires symmetric limits about zero")
            vmin, vmax = -bound, bound
        low = -bound if vmin is None else vmin
        high = bound if vmax is None else vmax
        if not low < 0 < high:
            raise ValueError('Net flux color limits must straddle zero: vmin < 0 < vmax')
        norm = TwoSlopeNorm(vmin=low, vcenter=0., vmax=high)
    elif log:
        positive = finite[finite > 0]
        low = float(positive.min()) if positive.size else 1.
        low = low if vmin is None else vmin
        high = float(positive.max()) if positive.size else 10.
        if vmax is not None:
            high = vmax
        elif high <= low:
            high = low * 10
        if low <= 0 or high <= low:
            raise ValueError('Log color limits require 0 < vmin < vmax')
        norm = LogNorm(low, high)
    else:
        low = 0. if vmin is None else vmin
        high = float(finite.max()) if finite.size else low
        if vmax is not None:
            high = vmax
        elif high <= low:
            high = low + 1
        if high <= low:
            raise ValueError('Color limits require vmin < vmax')
        norm = Normalize(low, high)
    return norm


def plot_histogram(data, mode='count', direction='both', *, plane_index=0, time_bin=None,
                   cmap=None, log=False, vmin=None, vmax=None, figsize=(6, 6),
                   r_range=None, z_range=None, overlays=()):
    import matplotlib.pyplot as plt

    values, label = histogram_values(data, mode, direction, plane_index=plane_index, time_bin=time_bin)
    norm = histogram_norm(values, mode, log, vmin, vmax)
    if cmap is None:
        cmap = 'RdBu_r' if mode == 'net-flux' else 'viridis'
    display = np.maximum(values, norm.vmin)
    cmap = plt.get_cmap(cmap).with_extremes(bad="0.88")
    theta = data['theta_edges_rad']
    subdivisions = max(1, int(np.ceil(720/(len(theta)-1))))
    theta = np.concatenate([np.linspace(a, b, subdivisions, endpoint=False)
                            for a, b in zip(theta[:-1], theta[1:])] + [theta[-1:]])
    rho, theta = np.meshgrid(data['rho_edges_m'], theta, indexing='ij')
    fig, ax = plt.subplots(figsize=figsize)
    R0, a = float(data['R0_m']), float(data['vessel_radius_m'])
    artist = ax.pcolormesh(R0+rho*np.cos(theta), rho*np.sin(theta),
                           np.repeat(display, subdivisions, axis=1),
                           shading='flat', cmap=cmap, norm=norm, rasterized=True)
    angle = np.linspace(0, 2*np.pi, 721)
    ax.plot(R0+a*np.cos(angle), a*np.sin(angle), color='black', lw=.8)
    for r, z, label_overlay, color in overlays:
        ax.scatter(r, z, s=1, alpha=.75, c=color, linewidths=0, label=label_overlay)
    if overlays:
        ax.legend(loc='best', markerscale=3)
    ax.set(aspect='equal', xlabel='R (m)', ylabel='Z (m)',
           title=rf'$\phi_{{comp}}={data["phi_deg"][plane_index]:g}^\circ$ — {mode}, {direction}')
    if time_bin is not None:
        start, stop = data['observation_intervals_s'][time_bin]
        ax.set_title(ax.get_title() + f'\n{start:.4g}–{stop:.4g} s')
    if r_range is not None:
        ax.set_xlim(r_range)
    if z_range is not None:
        ax.set_ylim(z_range)
    fig.colorbar(artist, ax=ax, label=label)
    fig.tight_layout()
    return fig
