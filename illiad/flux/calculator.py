"""Toroidal-flux calculation over reconstructed magnetic surfaces."""

import logging
import gc
import os
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.integrate import dblquad
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from illiad.mesh import Mesh
from illiad.utilities.coordtrans import axisShift
from .fourier import fit_fourier_contour

np.set_printoptions(threshold=np.inf)
mpl.rcParams.update({
    # --- fonts & text (simIOP-friendly, ~8–12 pt at final size) ---
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

class FluxCalculator:
    """Class to handle toroidal flux calculation."""
    def __init__(self, IO_handler, b_hidra, input_params, *, logger=None):
        """
        Initialize the flux calculator.

        Args:
            IO_handler: An object responsible for handling output operations, such as logging and directory creation.
            b_hidra: Magnetic field mesh/object.
            input_params (dict): Dictionary of flux calculation input parameters.
        """

        self.simIO = IO_handler
        self.log = IO_handler.log if IO_handler is not None else logger or logging.getLogger(__name__)
        self.field = b_hidra

        # Input parameters
        self.anlys_subdir = input_params.get('ANLYS_SUBDIR', '')
        self.plot_subdir = os.path.join(self.anlys_subdir, 'flux_calculator')
        self.lcfs_index = input_params['LCFS_INDEX']
        self.ntheta = input_params['NTHETA']
        self.phi_gens = input_params['PHI_GENs']
        self.max_subsets = input_params['MAX_SUBSETS']
        self.fourier_modes = input_params.get('FOURIER_MODES', 8)
        self.fourier_regularization = input_params.get('FOURIER_REGULARIZATION', 1e-6)
        self.fourier_max_gap = np.deg2rad(input_params.get('FOURIER_MAX_GAP_DEG', 90.0))
        if 'SMOOTH_FCTR' in input_params:
            self.log.warning("Legacy SMOOTH_FCTR has no Fourier equivalent and is ignored")
        self.integrate_epsabs = input_params['INTEGRATE_EPSABS']
        self.integrate_epsrel = input_params['INTEGRATE_EPSREL']
        # Retained attributes for callers of the legacy constructor.
        self.island_algorithm = input_params.get('ISLAND_ALGORITHM')
        self.hist_bins = input_params.get('HIST_BINS')
        self.plot_all = input_params['PLOT_ALL']
        self.big_mesh = input_params['BIG_MESH']

        # Calculation state
        self.nsurfaces = None
        self.smallest_island_index = None

        # Main output arrays
        self.tot_flux_array = None
        self.psi_norm = None
        self.total_flux_norm = None
        self.centers_array = None
        self.valid_surfs = None

        # Optional mesh output arrays
        self.lcfs_flat_point = None
        self.flat_point_meshes = None


    def process_all_phi_angles(self, planes=None, *, plot_dir=None):
        """Reconstruct each plane independently, in source launch order."""
        if planes is None:
            planes = (self.load_poincare_data(phi) for phi in self.phi_gens)
        self.island_indices = []
        for phi_index, (phi_deg, flux_surfaces) in enumerate(zip(self.phi_gens, planes, strict=True)):
            self.log.info("Reconstructing plane %d at %g deg", phi_index, phi_deg)
            self.nsurfaces = len(flux_surfaces)
            if phi_index == 0:
                self.init_output_arrays()
            mag_axis = self.find_axis(*flux_surfaces[-1], self.field)
            subsets, centers, iota_values, rational_iotas = self.identify_surface_subsets(flux_surfaces, mag_axis)
            self.island_indices.append(self.smallest_island_index)
            fig, *axes = self.init_plotting() if self.plot_all else (None, None, None, None)
            try:
                self.process_surfaces_for_phi(phi_index, phi_deg, flux_surfaces, mag_axis, subsets, centers,
                                              iota_values, rational_iotas, *axes)
                if self.plot_all:
                    self.finalize_plotting(fig, *axes, phi_deg,
                                           plot_dir / f"splines_{phi_index:04d}.png" if plot_dir else None)
            finally:
                if fig is not None:
                    plt.close(fig)

            del flux_surfaces
            if phi_index % 5 == 0:
                gc.collect()


    def normalize_fluxes(self):
        """Normalize toroidal flux values relative to the LCFS flux.

        Notes:
            Fluxes outside the LCFS are set equal to the LCFS flux before normalization.
            psi_norm is the outward flux ratio (one at and outside the LCFS).
            total_flux_norm retains the legacy inward complement.
        """

        edge = self.tot_flux_array[self.lcfs_index]
        if not np.all(self.valid_surfs[self.lcfs_index]):
            raise ValueError(f"Selected LCFS {self.lcfs_index} has an incomplete Fourier fit")
        if not np.all(np.isfinite(edge) & (edge > 0)):
            raise ValueError(f"Selected LCFS {self.lcfs_index} requires positive finite toroidal flux on each plane")
        self.tot_flux_array[:self.lcfs_index] = edge
        self.tot_flux_array = np.clip(self.tot_flux_array, 0.0, edge)
        self.psi_norm = self.tot_flux_array / edge
        self.total_flux_norm = 1.0 - self.psi_norm  # Legacy inward profile.


    def save_output(self):
        # save the core flux arrays
        filename_fluxes = self.anlys_subdir + '/CalculatedFLuxes.npy'
        filename_fluxNorms = self.anlys_subdir + '/CalculatedFLuxes-normalized.npy'
        filename_validSurfaces = self.anlys_subdir + '/ValidSurfaces.npy'
        self.simIO.saveNumpyData(self.tot_flux_array, filename_fluxes)
        self.simIO.saveNumpyData(self.total_flux_norm, filename_fluxNorms)
        self.simIO.saveNumpyData(self.valid_surfs, filename_validSurfaces)

        fig_post = self.flux_figure()
        self.simIO.saveFig(self.plot_subdir + '/Flux_v_Surface.png', dpi=250)
        plt.close(fig_post)
        self.log.info('Finished, LCFS=#{}, ISLAND AXIS=#{}'.format(self.lcfs_index, self.smallest_island_index))

        # save the numpy arrays to individual files using simIO method
        for surf_index in range(self.lcfs_index, self.nsurfaces):
            filename_center = self.anlys_subdir + '/fSurf_{:03d}_center.npy'.format(surf_index)
            self.simIO.saveNumpyData(self.centers_array[surf_index], filename_center)

            if self.big_mesh:
                filename_pt_mesh = self.anlys_subdir + '/fSurf_{:03d}_POINTmesh.npy'.format(surf_index)
                self.simIO.saveNumpyData(self.flat_point_meshes[surf_index], filename_pt_mesh)
            elif surf_index == self.lcfs_index:
                filename_pt_mesh = self.anlys_subdir + '/fSurf_{:03d}_POINTmesh.npy'.format(surf_index)
                self.simIO.saveNumpyData(self.lcfs_flat_point, filename_pt_mesh)


    def flux_figure(self, *, outward=False):
        """Plot plane-by-plane flux and the requested normalization against launch index."""
        fig_post = plt.figure()
        ax_psi = fig_post.add_subplot(211, ylabel="Toroidal flux [Wb]")
        ax_norm = fig_post.add_subplot(212, xlabel="Surface index",
                                       ylabel="Normalized toroidal flux" if outward else "Inward profile")
        normalized = self.psi_norm if outward else self.total_flux_norm
        for i, phi in enumerate(self.phi_gens):
            ax_psi.plot(self.tot_flux_array[:, i], label=f"{phi:g}", linewidth=1)
            ax_norm.plot(normalized[:, i], linewidth=1)
        ax_psi.set_title("Toroidal angles [deg]", loc="right", fontsize=8)
        ax_psi.set_ylim(0, 1.1*np.nanmax(self.tot_flux_array))
        ax_psi.grid(which='both', linestyle=':', linewidth=0.5)
        ax_psi.legend(loc='upper right', fontsize=5,ncols=3)
        ax_norm.set_ylim(0, 1.1)
        ax_norm.grid(which='both', linestyle=':', linewidth=0.5)

        return fig_post


    def load_poincare_data(self, phi_deg):
        """Loads Poincare data for a specific toroidal angle."""
        filename = 'Poincare_{:03.0f}.npy'.format(phi_deg)
        flux_surfaces = self.simIO.loadNumpyData(filename, subdir="Poincare")
        return flux_surfaces


    def init_output_arrays(self):
        """Initializes the output arrays."""
        self.tot_flux_array = np.zeros([self.nsurfaces, len(self.phi_gens)])
        self.centers_array = np.zeros([self.nsurfaces, len(self.phi_gens), self.max_subsets, 2])
        if self.big_mesh:
            self.flat_point_meshes = np.full([self.nsurfaces, len(self.phi_gens), self.ntheta*self.max_subsets, 2], np.nan)
        else:
            self.lcfs_flat_point = np.full([len(self.phi_gens), self.ntheta*self.max_subsets, 2], np.nan)

        self.valid_surfs = np.zeros([self.nsurfaces, len(self.phi_gens)], dtype=bool)


    def process_surfaces_for_phi(self, phi_index, phi_deg, flux_surfaces, mag_axis, subsets, centers,
                                 iota_values, rational_iotas, ax_rect, ax_hist, ax_polar):
        """Fit each lobe once and reuse its contour for flux, geometry and LCFS checks."""
        theta_grid = np.arange(1, self.ntheta + 1) * (2*np.pi/self.ntheta)
        phi = np.deg2rad(phi_deg)
        num_subsets = [len(groups) for groups in subsets]
        for surface in range(self.lcfs_index, self.nsurfaces):
            groups = subsets[surface]
            count = len(groups)
            local_centers = centers[surface]
            if count > 1:
                reference = centers[self.smallest_island_indices[count]]
                local_centers = self.match_island_centers(local_centers, reference)
                geo_centers = axisShift(*local_centers.T, mag_axis[0] + np.pi, mag_axis[1]).T
            else:
                geo_centers = mag_axis[None, :]
            self.centers_array[surface, phi_index, :count] = geo_centers

            contours = self._fit_contours(surface, groups, local_centers)
            geometry = np.full((count, self.ntheta, 2), np.nan)
            enclosed = 0.0
            for lobe, contour in enumerate(contours):
                center = local_centers[lobe]
                enclosed += self.integrate_flux(contour, geo_centers[lobe], phi, self.field,
                                                self.integrate_epsabs, self.integrate_epsrel)
                phase = center[0] if count > 1 else mag_axis[0]
                theta = (theta_grid + phase) % (2*np.pi)
                radius = contour(theta)
                if count > 1:
                    geometry[lobe] = axisShift(theta, radius, center[0] + np.pi, center[1]).T
                else:
                    geometry[lobe] = np.column_stack((theta, radius))

            complete = bool(contours) and np.isfinite(enclosed)
            if surface == self.lcfs_index:
                if not complete:
                    raise ValueError(f"Selected LCFS {surface} has an incomplete Fourier fit at {phi_deg:g} deg")
                lcfs = list(zip(local_centers, contours, strict=True))
            valid = complete and (surface == self.lcfs_index or self.inside_lcfs(geometry, lcfs))
            self.valid_surfs[surface, phi_index] = valid
            if not complete:
                # Only a collapsed axis launch has known zero area after a failed fit.
                collapsed_axis = (surface == self.nsurfaces - 1 and count == 1 and len(groups[0]) > 0
                                  and np.all(groups[0][:, 1] <= np.finfo(float).eps*self.field.R0))
                enclosed = 0.0 if collapsed_axis else np.nan
            self.tot_flux_array[surface, phi_index] = enclosed

            if not (self.big_mesh or self.plot_all or surface == self.lcfs_index):
                continue
            flat = geometry.reshape(-1, 2)
            geo = axisShift(*flat.T, mag_axis[0] + np.pi, mag_axis[1]).T
            if self.big_mesh and valid:
                self.flat_point_meshes[surface, phi_index, :len(geo)] = geo
            elif not self.big_mesh and surface == self.lcfs_index:
                self.lcfs_flat_point[phi_index, :len(geo)] = geo
            if self.plot_all:
                self.plot_flux_surfaces_for_phi(surface, phi_index, flux_surfaces, mag_axis, geometry,
                                                num_subsets, ax_rect, ax_hist, ax_polar, iota_values,
                                                rational_iotas, *geo.T, valid)


    def _fit_contours(self, surface, groups, centers):
        """Return one Fourier contour per lobe, or an empty list for an incomplete surface."""
        contours = []
        for lobe, (points, center) in enumerate(zip(groups, centers, strict=True)):
            if len(groups) > 1:
                points = axisShift(*points.T, *center).T
            try:
                contour = fit_fourier_contour(*points.T, modes=self.fourier_modes,
                                              regularization=self.fourier_regularization,
                                              max_gap=self.fourier_max_gap)
            except ValueError as exc:
                self.log.info("Surface %d, lobe %d: %s", surface, lobe, exc)
                return []
            if contour.modes < self.fourier_modes:
                self.log.info("Surface %d, lobe %d: using %d of %d Fourier modes",
                              surface, lobe, contour.modes, self.fourier_modes)
            contours.append(contour)
        return contours


    @staticmethod
    def inside_lcfs(geometry, lcfs):
        """Check sampled loops against the selected boundary in its own local frame."""
        def inside(loop, center, contour):
            theta, radius = loop.T
            if center[1] != 0:
                theta, radius = axisShift(theta, radius, *center)
            return np.all(radius < contour(theta))

        return all(any(inside(loop, center, contour) for center, contour in lcfs) for loop in geometry)


    def plot_flux_surfaces_for_phi(self, surf_index, phi_index, flux_surfaces,
                                  mag_axis, points_mag, num_subsets,
                                  ax_rect, ax_hist, ax_polar, iota_values,
                                  rational_iotas, surface_thetas, surface_radii, surface_inside_lcfs):
        """Plot rectangular, iota-profile, and polar diagnostics for one flux surface."""
        th_in, r_in = flux_surfaces[surf_index]
        finite = np.isfinite(th_in) & np.isfinite(r_in)
        th_in, r_in = th_in[finite], r_in[finite]

        points_tr_magAxis = axisShift(th_in, r_in, *mag_axis).T

        unique_indices = np.unique(points_tr_magAxis[:, 0], return_index=True)[1]
        points_tr_magAxis = points_tr_magAxis[unique_indices]
        points_tr_magAxis = points_tr_magAxis[np.argsort(points_tr_magAxis[:, 0])]
        # Plot thera-r Poincare points
        ax_rect.scatter(points_tr_magAxis.T[0]*180.0/np.pi, points_tr_magAxis.T[1], color='k', s=0.25, linewidths=0.0)

        # Overlay the Fourier fit used for integration.
        if self.valid_surfs[surf_index][phi_index]:
            for i in range(0, num_subsets[surf_index]):
                ax_rect.scatter(points_mag[i].T[0]*180.0/np.pi, points_mag[i].T[1], s=0.5, linewidths=0.05)


        if np.isfinite(iota_values[surf_index]):
            if surf_index > self.lcfs_index and np.isfinite(iota_values[surf_index - 1]):
                ax_hist.plot(
                    [surf_index - 1, surf_index],
                    iota_values[surf_index - 1:surf_index + 1],
                    color='0.6',
                    linewidth=0.5,
                )
            point_color = 'tab:orange' if num_subsets[surf_index] > 1 else 'k'
            ax_hist.scatter(surf_index, iota_values[surf_index], color=point_color,
                            s=7, linewidths=0.0, zorder=2)
            if num_subsets[surf_index] > 1:
                ax_hist.plot(
                    [surf_index - 0.35, surf_index + 0.35],
                    [rational_iotas[surf_index]] * 2,
                    color='tab:orange',
                    linewidth=1.0,
                )

        if not surface_inside_lcfs:
            return

        if num_subsets[surf_index] > 1:
            surface_centers_geoAxis = self.centers_array[surf_index][phi_index][:num_subsets[surf_index]].T
        else:
            surface_centers_geoAxis = self.centers_array[surf_index][phi_index][0].T

        ax_polar.scatter(surface_thetas, surface_radii, s=0.3, linewidths=0.0)
        if surface_centers_geoAxis.shape[-1] > 1:
            ax_polar.scatter(surface_centers_geoAxis[0], surface_centers_geoAxis[1], s=15, color='k', marker='x',  linewidths=0.5)


    def finalize_plotting(self, fig, ax_rect, ax_hist, ax_polar, phi_deg, path=None):
        """Format and save the plot for one toroidal angle."""
        fig.suptitle(r'Toroidal Angle $\phi={}\degree$'.format(int(phi_deg)), fontsize=12, x=0.18, y=0.98)
        # rectangular plot
        ax_rect.set_ylim(0, 0.19)
        ax_rect.set_xlim(0, 360)
        ax_rect.tick_params(axis='both', which='major', labelsize=6)
        ax_rect.set_xticks(np.arange(0, 361, 90))
        ax_rect.set_xticklabels([])
        ax_rect.set_yticks(np.arange(0.0, 0.19, 0.025))
        ax_rect.set_yticklabels(['', '2.5', '5', '7.5', '10', '12.5', '15', '17.5'])
        ax_rect.grid(linewidth=0.5, linestyle=':', c='grey')
        ax_rect.set_ylabel('[cm]', fontsize=8)
        # iota profile
        ax_hist.set_xlim(self.lcfs_index - 1, self.nsurfaces)
        ax_hist.tick_params(axis='both', which='major', labelsize=6)
        ax_hist.grid(linewidth=0.5, linestyle=':', c='grey')
        ax_hist.set_xlabel('Surface index', fontsize=8)
        ax_hist.set_ylabel('Rotational transform $\\iota$', fontsize=8)
        ax_hist.set_title('Orange: matched low-order rational', color='tab:orange', fontsize=7)
        # polar plot
        ax_polar.set_rlim(0, 0.19)
        ax_polar.tick_params(axis='both', which='major', labelsize=8) #,pad=10)
        ax_polar.grid(linewidth=0.5, linestyle=':', c='grey')
        ax_polar.set_thetagrids([0, 45, 90, 135, 180, 225, 270, 315],
                            labels=['Low\nField', '', '', '', 'High\nField', '', '', ''], fontsize=8)
        ax_polar.set_rgrids([0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175],
                        labels=['', '5cm', '', '10cm', '', '15cm', ''], angle=0, fontsize=4)

        self.log.info('Plotting Flux Surfaces @ phi={}'.format(phi_deg))
        if path is None:
            self.simIO.saveFig(self.plot_subdir + '/Splines_{:03d}deg.png'.format(int(phi_deg)), dpi=300)
        else:
            fig.savefig(path, dpi=300)


    def find_axis(self, theta_vals: np.ndarray, r_vals: np.ndarray, field: Mesh) -> np.ndarray:
        """Return the poloidal Cartesian centroid as (theta, minor radius)."""
        finite = np.isfinite(r_vals) & np.isfinite(theta_vals)
        if not np.any(finite):
            raise ValueError("Cannot estimate an axis without finite Poincaré intersections")
        radius, theta = r_vals[finite], theta_vals[finite]
        x = np.mean(radius * np.cos(theta))
        z = np.mean(radius * np.sin(theta))
        return np.array([np.arctan2(z, x) % (2*np.pi), np.hypot(x, z)])


    def find_subsets(self, points):
        """Use time-ordered winding and stride q to identify localized p/q island lobes."""
        from fractions import Fraction

        transits = len(points) - 1
        origin = np.zeros((1, 2))  # Unsplit contours use the magnetic axis.
        if transits < 1:
            return [points], origin, np.nan, np.nan
        theta = np.unwrap(points[:, 0])
        iota = abs(theta[-1] - theta[0]) / (2*np.pi*transits)
        rational = Fraction(float(iota)).limit_denominator(self.max_subsets)
        q = rational.denominator
        if q == 1 or abs(iota - float(rational)) > 0.5/transits:
            return [points], origin, iota, np.nan

        groups = [points[offset::q] for offset in range(q)]
        for group in groups:
            # A near-rational regular loop can also give q subsequences. Each
            # island must occupy less than a half-turn about the magnetic axis.
            if len(group) <= 3:
                return [points], origin, iota, np.nan
            angles = np.sort(group[:, 0] % (2*np.pi))
            if np.diff(np.r_[angles, angles[0] + 2*np.pi]).max() <= np.pi:
                return [points], origin, iota, np.nan
        centers = np.array([self.find_axis(*group.T, self.field) for group in groups])
        return groups, centers, iota, float(rational)


    def identify_surface_subsets(self, flux_surfaces, mag_axis):
        """Choose the smallest mean lobe radius as each island chain's center reference."""
        subsets = [[] for _ in flux_surfaces]
        centers = [[] for _ in flux_surfaces]
        iota = np.full(self.nsurfaces, np.nan)
        rational = np.full(self.nsurfaces, np.nan)
        mean_radii = {}
        self.smallest_island_indices = {}
        for surface in range(self.lcfs_index, self.nsurfaces):
            theta, radius = flux_surfaces[surface]
            finite = np.isfinite(theta) & np.isfinite(radius)
            points = axisShift(theta[finite], radius[finite], *mag_axis).T
            groups, axes, iota[surface], rational[surface] = self.find_subsets(points)
            subsets[surface], centers[surface] = groups, axes
            q = len(groups)
            if q > 1:
                if surface == self.nsurfaces - 1:
                    raise ValueError("The innermost launch must supply one magnetic-axis reference, found an island chain")
                mean_radii[surface] = np.mean([axisShift(*group.T, *axis)[1].mean()
                                              for group, axis in zip(groups, axes, strict=True)])
                previous = self.smallest_island_indices.get(q)
                if previous is None or mean_radii[surface] < mean_radii[previous]:
                    self.smallest_island_indices[q] = surface
        self.smallest_island_index = min(mean_radii, key=mean_radii.get, default=self.nsurfaces - 1)
        return subsets, centers, iota, rational


    @staticmethod
    def match_island_centers(current, reference):
        """Match chronological lobe offsets one-to-one by distance in the poloidal plane."""
        def xy(centers):
            theta, radius = centers.T
            return np.column_stack((radius*np.cos(theta), radius*np.sin(theta)))

        delta = xy(current)[:, None] - xy(reference)[None, :]
        _, order = linear_sum_assignment(np.linalg.norm(delta, axis=2))
        return reference[order]


    def init_plotting(self):
        """Initialize the plotting for the flux calculations."""
        width_in = 15 / 2.54 # 15 cm in inches
        height_in = width_in * (9/16)  # Maintain 16:9 aspect ratio
        fig = plt.figure(figsize=(width_in, height_in))

        gs = gridspec.GridSpec(2, 2, width_ratios=[1.3, 1], wspace=0.35, hspace=0.0)
        ax_polar = fig.add_subplot(gs[:,0], polar=True)
        ax_rect = fig.add_subplot(gs[0,1], polar=False)
        ax_hist = fig.add_subplot(gs[1,1], polar=False)

        # Reduce margins around the entire figure
        plt.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.12)

        return fig, ax_rect, ax_hist, ax_polar


    @staticmethod
    def integrate_flux(contour, center, phi, field, err_abs=1e-5, err_rel=1e-3):
        """Integrate signed B_phi over a local polar contour, in webers.

        center is (theta radians, radius metres) relative to the geometric axis.
        phi increases clockwise. The area element uses the local radial variable.
        """
        sin_phi, cos_phi = np.sin(phi), np.cos(phi)

        def integrand(r, theta):
            geo_theta, geo_r = axisShift(theta, r, center[0] + np.pi, center[1])
            b = field.interpField(np.array([geo_r, geo_theta, phi]), Cart=False)[0]
            return -r * (b[0]*sin_phi + b[1]*cos_phi)

        flux, _ = dblquad(integrand, 0.0, 2*np.pi, 0.0, contour, epsabs=err_abs, epsrel=err_rel)
        return float(flux)


    def run(self):
        """
        Run the full flux calculation workflow.

        This method processes all requested toroidal angles to calculate fluxes, normalizes the calculated
        fluxes relative to the LCFS, and saves output files. Results are stored in
        'tot_flux_array', 'total_flux_norm', and 'valid_surfs' attributes.
        """
        self.process_all_phi_angles()
        self.normalize_fluxes()
        self.save_output()
