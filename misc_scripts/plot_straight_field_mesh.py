"""Interactive height mesh of saved straight-field-line coordinates at one phi.

Run from the repository root with ``python -m misc_scripts.plot_straight_field_mesh
--inputs input_files/flux_calc/flux_calc_inputs.json --phi 180``.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


QUANTITIES = ('flux', 'iota', 'iota_normalized', 'blend')
LABELS = (r'Flux $\hat\psi$', r'Iota $\iota$', r'Normalized $\hat\iota$', 'Blend')
HEIGHT_LABELS = (r'$\hat\psi=1-\Psi_s/\Psi_{LCFS}$', r'$\iota$',
                 r'$\hat\iota$', r'$(1-w)\hat\psi+w\hat\iota$')


@dataclass
class MeshData:
    phi: float
    rings: np.ndarray
    spokes: np.ndarray
    links: np.ndarray
    flux: np.ndarray
    iota: np.ndarray
    normalized_iota: np.ndarray
    weight: float
    radius: float


def plane_index(planes, phi):
    """Require the saved plane; never silently choose a nearby toroidal angle."""
    planes = np.asarray(planes, dtype=float)
    matches = np.flatnonzero(np.isclose(planes, phi, rtol=0, atol=1e-8))
    if len(matches) != 1:
        raise ValueError(f'Expected one saved phi={phi:g}; available planes: {planes.tolist()}')
    return int(matches[0])


def load_mesh(data_dir, phi, n_theta=16, samples=128):
    """Join saved coefficients and profiles by surface ID and explicit phi metadata.

    Connection tests reproduce the straight-angle diagnostic: adjacent surfaces,
    equal q/lobe/chronological offset, and nested Fourier contours. No coordinate
    reconstruction or flux integration is performed here.
    """
    from matplotlib.path import Path as PolygonPath
    from illiad.flux.straight_angle import basis

    if n_theta < 3 or samples < 16:
        raise ValueError('n-theta must be >= 3 and samples must be >= 16')
    data_dir = Path(data_dir)
    diagnostics = json.loads((data_dir/'straight_angle/diagnostics.json').read_text())
    planes = diagnostics['planes']
    plane = planes[plane_index([p['phi_deg'] for p in planes], phi)]
    accepted = {(r['surface'], r['subsets'], r['lobe']): r
                for r in plane['surfaces'] if r['status'] == 'accepted'}
    with np.load(data_dir/f'straight_angle/Coordinates_{phi:03.0f}.npz') as archive:
        ids = archive['surface_lobe']
        coefficients = archive['coefficients']
    if not len(ids):
        raise ValueError(f'No accepted straight-angle coordinates at phi={phi:g}')
    if (ids.shape != (len(ids), 3) or coefficients.ndim != 3
            or coefficients.shape[0] != len(ids) or coefficients.shape[2] != 2
            or coefficients.shape[1] < 3 or coefficients.shape[1] % 2 != 1
            or not np.isfinite(coefficients).all()):
        raise ValueError('Invalid saved straight-angle coefficients or surface/lobe IDs')
    keys = [tuple(row) for row in ids]
    if len(set(keys)) != len(keys) or set(keys) != set(accepted):
        raise ValueError('Coordinates and diagnostics disagree; regenerate them together')
    profiles_path = data_dir/'surface_parameter/profiles.npz'
    if not profiles_path.exists():
        raise FileNotFoundError(f'{profiles_path} missing. Generate surface-parameter profiles '
                                'with PLOT_PARAMETER_PROFILES=true and plot_surface_parameters.')
    with np.load(profiles_path) as profiles:
        column = plane_index(profiles['phi_deg'], phi)
        surface_ids = profiles['surface_index']
        if surface_ids.ndim != 1 or len(np.unique(surface_ids)) != len(surface_ids):
            raise ValueError('Profile surface_index must contain unique surface IDs')
        row_by_id = {int(s): i for i, s in enumerate(surface_ids)}
        if any(int(s) not in row_by_id for s in ids[:, 0]):
            raise ValueError('Coordinate surface IDs are absent from the saved profiles')
        rows = [row_by_id[int(s)] for s in ids[:, 0]]
        values = []
        for name in ('flux', 'iota', 'iota_normalized'):
            array = profiles[name]
            if array.shape != (len(surface_ids), len(profiles['phi_deg'])):
                raise ValueError(f'Unexpected {name} profile shape: {array.shape}')
            values.append(array[rows, column])
        weight = float(profiles['iota_weight'])
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('Saved iota_weight must be finite and in [0, 1]')
    modes = (coefficients.shape[1]-1)//2
    rings = basis(np.linspace(0, 2*np.pi, samples+1), modes) @ coefficients
    spokes = basis(np.linspace(0, 2*np.pi, n_theta, endpoint=False), modes) @ coefficients
    # Use the same dense contour sampling as the original acceptance plot.
    dense = basis(np.linspace(0, 2*np.pi, max(512, 32*modes)), modes) @ coefficients
    by_key = {key: index for index, key in enumerate(keys)}
    links = []
    for b, (surface, q, lobe) in enumerate(keys):
        previous = (surface-1, q, lobe)
        if previous not in by_key:
            continue
        a = by_key[previous]
        if accepted[previous]['crossing_offset'] != accepted[keys[b]]['crossing_offset']:
            continue
        nested = (PolygonPath(dense[a]).contains_points(dense[b, :-1], radius=1e-8).all()
                  or PolygonPath(dense[b]).contains_points(dense[a, :-1], radius=1e-8).all())
        if nested:
            links.append((a, b))
    return MeshData(float(phi), rings, spokes, np.asarray(links, dtype=int).reshape(-1, 2),
                    *values, weight, float(plane.get('vessel_radius_m', .19)))


class MeshViewer:
    """Update artists in place so sliders retain the current viewing angle."""

    def __init__(self, data, quantity='blend', weight=None, cmap='viridis', opacity=.2):
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from matplotlib.lines import Line2D
        from matplotlib.widgets import RadioButtons, Slider
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

        weight = data.weight if weight is None else weight
        if quantity not in QUANTITIES or not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError('Choose a supported height and a finite weight in [0, 1]')
        if not np.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError('opacity must be in [0, 1]')
        self.data, self.quantity, self.opacity = data, quantity, opacity
        self.cmap = plt.get_cmap(cmap)
        self.norm = Normalize(0, 1)
        self.fig = plt.figure(figsize=(12, 9))
        self.ax = self.fig.add_axes([.04, .19, .75, .74], projection='3d')
        self.ax.set(xlabel=r'$R-R_0$ [m]', ylabel=r'$Z$ [m]',
                    xlim=(-data.radius, data.radius), ylim=(-data.radius, data.radius))
        self.ax.set_box_aspect((1, 1, .85))
        self.ax.view_init(elev=28, azim=-55)
        self.ax.set_title(fr'Straight-angle surface mesh, $\phi={data.phi:g}^\circ$')
        self.faces = Poly3DCollection([], linewidths=0, alpha=opacity)
        self.contours = Line3DCollection([], colors='0.18', linewidths=.6)
        self.radials = Line3DCollection([], linewidths=1.)
        for artist in (self.faces, self.contours, self.radials):
            self.ax.add_collection3d(artist, autolim=False)
        self.ax.legend(handles=[Line2D([], [], color='0.18', lw=1, label=r'Constant $\hat\psi$ (saved surface)'),
                                Line2D([], [], color='tab:blue', lw=1, label=r'Constant $\theta_{sl}$')],
                       loc='upper left', fontsize=9)
        self.scalar = plt.cm.ScalarMappable(norm=self.norm, cmap=self.cmap)
        self.colorbar = self.fig.colorbar(self.scalar, cax=self.fig.add_axes([.82, .39, .025, .44]))
        self.radio = RadioButtons(self.fig.add_axes([.79, .19, .20, .16]), LABELS,
                                  active=QUANTITIES.index(quantity))
        self.slider = Slider(self.fig.add_axes([.24, .10, .46, .03]), r'Iota weight $w$',
                             0, 1, valinit=weight, valfmt='%.3f')
        self.fig.text(.24, .065, '0 = normalized flux          1 = normalized iota', fontsize=10)
        self.status = self.fig.text(.07, .025, '', fontsize=9)
        self.slider.on_changed(self.update)
        self.radio.on_clicked(self.select_quantity)
        self.update(weight)

    def select_quantity(self, label):
        self.quantity = QUANTITIES[LABELS.index(label)]
        self.update(self.slider.val)

    def update(self, weight):
        from illiad.flux.surface_parameter_plots import blend_profiles
        from matplotlib.colors import Normalize
        import matplotlib.pyplot as plt

        data = self.data
        heights = {'flux': data.flux, 'iota': data.iota,
                   'iota_normalized': data.normalized_iota}
        heights['blend'] = blend_profiles(data.flux, data.normalized_iota, weight)
        z = heights[self.quantity]
        finite = np.isfinite(z)
        rings = np.concatenate((data.rings, np.broadcast_to(z[:, None, None],
                                data.rings.shape[:2]+(1,))), axis=2)
        spokes = np.concatenate((data.spokes, np.broadcast_to(z[:, None, None],
                                 data.spokes.shape[:2]+(1,))), axis=2)
        self.contours.set_segments(rings[finite])
        pairs = data.links[finite[data.links].all(axis=1)]
        radial = np.stack((spokes[pairs[:, 0]], spokes[pairs[:, 1]]), axis=2)
        self.radials.set_segments(radial.reshape(-1, 2, 3))
        colors = plt.get_cmap('hsv')(np.linspace(0, 1, data.spokes.shape[1], endpoint=False))
        self.radials.set_color(np.tile(colors, (len(pairs), 1)))
        outer, inner = rings[pairs[:, 0]], rings[pairs[:, 1]]
        faces = np.stack((outer[:, :-1], outer[:, 1:], inner[:, 1:], inner[:, :-1]), axis=2)
        self.faces.set_verts(faces.reshape(-1, 4, 3))
        low, high = 0., 1.
        if self.quantity == 'iota' and finite.any():
            low, high = float(z[finite].min()), float(z[finite].max())
            if low == high:
                low, high = low-1e-6, high+1e-6
        self.norm = Normalize(low, high)
        self.scalar.set_norm(self.norm)
        values = np.repeat(z[pairs].mean(axis=1), data.rings.shape[1]-1)
        self.faces.set_facecolor(self.cmap(self.norm(values)))
        self.colorbar.update_normal(self.scalar)
        label = HEIGHT_LABELS[QUANTITIES.index(self.quantity)]
        self.colorbar.set_label(label)
        self.ax.set_zlabel(label, labelpad=12)
        margin = .03*(high-low)
        self.ax.set_zlim(low-margin, high+margin)
        self.slider.set_active(self.quantity == 'blend')
        self.slider.ax.set_alpha(1. if self.quantity == 'blend' else .35)
        self.status.set_text(f'{finite.sum()}/{len(z)} surface lobes; {len(pairs)} connected bands. '
                             + ('No finite heights for this selection.' if not finite.any() else
                                'Gaps remain open. Drag the mesh to rotate; use the toolbar to save.'))
        self.fig.canvas.draw_idle()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--inputs', type=Path, help='Flux JSON locating ANLYS_DIR/ANLYS_SUBDIR')
    source.add_argument('--data-dir', type=Path, help='Existing output/<run>/data/<subanalysis>')
    parser.add_argument('--phi', type=float, required=True, help='Exact saved computational phi in degrees')
    parser.add_argument('--height', choices=QUANTITIES, default='blend')
    parser.add_argument('--weight', type=float, help='Initial iota weight, default: saved profile weight')
    parser.add_argument('--n-theta', type=int, default=16, help='Constant-angle lines (default: 16)')
    parser.add_argument('--samples', type=int, default=128, help='Samples per Fourier contour (default: 128)')
    parser.add_argument('--cmap', default='viridis')
    parser.add_argument('--opacity', type=float, default=.2, help='Mesh face opacity; 0 for wireframe')
    parser.add_argument('--backend', help='Matplotlib GUI backend, e.g. TkAgg or QtAgg')
    parser.add_argument('--save', type=Path, help='Save the initial view as PNG/PDF/SVG')
    parser.add_argument('--no-show', action='store_true', help='Save without opening a GUI (requires --save)')
    args = parser.parse_args(argv)
    if args.no_show and not args.save:
        parser.error('--no-show requires --save')
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    elif args.backend:
        matplotlib.use(args.backend)
    import matplotlib.pyplot as plt
    try:
        data_dir = args.data_dir
        if args.inputs:
            params = json.loads(args.inputs.read_text())
            root = Path(__file__).resolve().parents[1]
            data_dir = root/'output'/params['ANLYS_DIR']/'data'/params['ANLYS_SUBDIR']
        data = load_mesh(data_dir, args.phi, args.n_theta, args.samples)
        viewer = MeshViewer(data, args.height, args.weight, args.cmap, args.opacity)
        print(f'Loaded phi={data.phi:g}: {len(data.rings)} surface lobes, {len(data.links)} nested bands')
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            viewer.fig.savefig(args.save, dpi=180)
            print(f'Saved {args.save}')
        if not args.no_show:
            # Fail visibly instead of claiming an interactive window opened under Agg.
            if viewer.fig.canvas.required_interactive_framework is None:
                raise ValueError('No GUI backend is active. Use --backend TkAgg/QtAgg on a desktop, '
                                 'or --no-show --save path.png for a static plot.')
            plt.show()
        else:
            plt.close(viewer.fig)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
