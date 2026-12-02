"""Region controls and shared, estimated axis references for flux diagnostics."""
import numpy as np

REGIONS = ('inner', 'island', 'outer')


def classify_regions(counts):
    counts = np.asarray(counts)
    labels = np.full(len(counts), 'inner', dtype='<U6')
    islands = np.flatnonzero(counts > 1)
    if len(islands):
        labels[:islands[-1]+1] = 'outer'
        labels[islands] = 'island'
    return labels


def region_value(params, name, region):
    value = params.get(f'{name}_{region.upper()}')
    if value is None:
        value = params.get(name, 24 if name == 'FOURIER_MODES' else None)
        if name == 'FOURIER_MODES' and region == 'island':
            value = params.get('FOURIER_MODES_ISLAND', 48)
            if value is None:
                value = 48
    return value


def validate_regions(params):
    for region in REGIONS:
        for name in ('FOURIER_MODES', 'SL_MAX_POINTS'):
            value = region_value(params, name, region)
            if name == 'SL_MAX_POINTS' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name}_{region.upper()} must be a positive integer'
                                 + (' or null (inherit base cap)' if name == 'SL_MAX_POINTS' else ''))


def plot_axes(ax, metadata, polar=False):
    for label, xy, marker, color in [('Magnetic axis', metadata['magnetic_axis_xy'], '+', 'red')]+[
            ('Island axis' if j == 0 else None, entry['xy'], 'x', 'cyan')
            for j, entry in enumerate(metadata['island_axes'])]:
        x, y = xy
        if polar:
            x, y = np.arctan2(y, x), np.hypot(x, y)
        ax.scatter(x, y, marker=marker, c=color, s=55, linewidths=1.5, zorder=10, label=label)


def announce(logger, message):
    """Log once and supply console output for file-only/nonstandard loggers."""
    import logging
    logger.info(message)
    current = logger
    while isinstance(current, logging.Logger):
        if any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in current.handlers):
            return
        current = current.parent if current.propagate else None
    print(message)


def winding_phase(theta):
    """Estimate return-map winding from angular order, avoiding geometric-step aliasing.

    For a resolved loop surrounding the reference axis, empirical angular ranks
    approximate a uniform phase. They only seed frequency estimation; the
    straight-angle reconstruction must still predict held-out Cartesian points.
    A contour not surrounding the axis retains its ordinary bounded angle.
    """
    from scipy.stats import rankdata
    theta = np.asarray(theta, dtype=float)
    ordered = np.sort(theta % (2*np.pi))
    if len(theta) < 4 or np.max(np.diff(np.r_[ordered, ordered[0]+2*np.pi])) >= np.pi:
        return np.unwrap(theta)
    return np.unwrap(2*np.pi*(rankdata(theta, method='average')-.5)/len(theta))
