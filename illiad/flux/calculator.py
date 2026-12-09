"""Toroidal-flux calculation over reconstructed magnetic surfaces."""

import logging
import gc
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.integrate import dblquad
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator
from illiad.mesh import Mesh
from illiad.utilities.coordtrans import axisShift
from .._config_schema import PROFILE
from .._plot_style import SCIENTIFIC_STYLE, save_figure
from .fourier import fit_fourier_contour
from .regions import winding_phase

class FluxCalculator:
    """Calculate toroidal flux. Optional crossing_info(row, source_phi_deg) returns
    the forward hit count and the excluded (theta, radius) seed, if any.
    """
    def __init__(self, b_hidra, input_params, *, logger=None, crossing_info=None):
        self.log = logger or logging.getLogger(__name__)
        self.field = b_hidra
        self.crossing_info = crossing_info

        # Input parameters
        self.lcfs_index = input_params['LCFS_INDEX']
        self.ntheta = input_params['NTHETA']
        self.phi_gens = input_params['PHI_DEG']
        self.max_subsets = input_params['MAX_SUBSETS']
        self.fourier_modes = input_params.get('FOURIER_MODES', PROFILE["FLUX"]["FOURIER_MODES"][1])
        self.fourier_regularization = input_params.get('FOURIER_REGULARIZATION', 1e-6)
        self.fourier_max_gap = np.deg2rad(input_params.get('FOURIER_MAX_GAP_DEG', 90.0))
        self.integrate_epsabs = input_params['INTEGRATE_EPSABS']
        self.integrate_epsrel = input_params['INTEGRATE_EPSREL']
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


    def process_all_phi_angles(self, planes, *, plot_dir=None, on_plane=None, on_reconstruction=None):
        """Reconstruct planes in source launch order and notify after each completed plane."""
        if self.plot_all and plot_dir is None:
            raise ValueError("plot_dir is required when PLOT_ALL is enabled")
        self.island_indices = []
        for phi_index, (phi_deg, flux_surfaces) in enumerate(zip(self.phi_gens, planes, strict=True)):
            self.log.info("Reconstructing plane %d at %g deg", phi_index, phi_deg)
            self.nsurfaces = len(flux_surfaces)
            if phi_index == 0:
                self.init_output_arrays()
            mag_axis = self.find_axis(*flux_surfaces[-1], self.field)
            subsets, centers, iota_values, rational_iotas = self.identify_surface_subsets(
                flux_surfaces, mag_axis, phi_deg)
            self.island_indices.append(self.smallest_island_index)
            fig, *axes = self.init_plotting() if self.plot_all else (None, None, None, None)
            try:
                self.process_surfaces_for_phi(phi_index, phi_deg, flux_surfaces, mag_axis, subsets, centers,
                                              iota_values, rational_iotas, *axes)
                if on_reconstruction is not None:
                    on_reconstruction(phi_index, flux_surfaces, subsets, iota_values, rational_iotas)
                if self.plot_all:
                    plot_dir.mkdir(exist_ok=True)
                    self.finalize_plotting(fig, *axes, phi_deg,
                                           plot_dir / f"splines_{phi_index:04d}.png")
            except BaseException:
                if fig is not None:
                    plt.close(fig)
                raise

            del flux_surfaces
            if phi_index % 5 == 0:
                gc.collect()
            if on_plane is not None:
                on_plane()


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


    def flux_figure(self, *, outward=False):
        """Plot plane-by-plane flux and the requested normalization against launch index."""
        from ..plotting import flux_by_surface_figure

        normalized = self.psi_norm if outward else self.total_flux_norm
        return flux_by_surface_figure(self.tot_flux_array, normalized, self.phi_gens,
                                      outward=outward, lcfs_index=self.lcfs_index)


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
        has_fit = np.isfinite(points_mag).any()
        point_color = "0.4" if has_fit else "tab:red"
        ax_rect.scatter(np.degrees(points_tr_magAxis[:, 0]), 100 * points_tr_magAxis[:, 1],
                        color=point_color, s=2, linewidths=0, rasterized=True)

        # Overlay the contours used for integration, including fits excluded by LCFS containment.
        if has_fit:
            for theta, radius in points_mag.transpose(0, 2, 1):
                ax_rect.scatter(np.degrees(theta), 100 * radius, color="tab:blue",
                                s=1.5, linewidths=0, rasterized=True,
                                alpha=0.85 if surface_inside_lcfs else 0.35)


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

        ax_polar.scatter(surface_thetas, 100 * surface_radii, s=2, linewidths=0, rasterized=True)
        if surface_centers_geoAxis.shape[-1] > 1:
            ax_polar.scatter(surface_centers_geoAxis[0], 100 * surface_centers_geoAxis[1],
                             s=18, color="k", marker="x", linewidths=0.8)


    def finalize_plotting(self, fig, ax_rect, ax_hist, ax_polar, phi_deg, path):
        """Format and save the reconstruction evidence for one source angle."""
        fig.suptitle(f"Flux reconstruction · computational φ {phi_deg:g}° · selected LCFS {self.lcfs_index}")
        ax_rect.set(xlim=(0, 360), ylim=(0, max(100 * self.field.a, ax_rect.get_ylim()[1])),
                    xlabel="Magnetic-axis-relative θ [deg]", ylabel="Radius [cm]",
                    title="Crossings and Fourier fits")
        ax_rect.xaxis.set_major_locator(MultipleLocator(90))
        ax_rect.grid()
        ax_rect.scatter([], [], color="0.4", s=7, label="Crossings")
        ax_rect.scatter([], [], color="tab:blue", s=7, label="Fourier fit")
        ax_rect.scatter([], [], color="tab:red", s=7, label="No fit")
        ax_rect.legend(loc="lower center", ncols=3)
        ax_hist.set(xlim=(self.lcfs_index - 0.5, self.nsurfaces - 0.5),
                    xlabel="Launch surface index", ylabel=r"Rotational transform $\iota$",
                    title="Orange bars mark matched rationals")
        ax_hist.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax_hist.grid()
        ax_polar.set(rlim=(0, 100 * self.field.a), title="Geometrical-axis contours [cm]")
        ax_polar.set_thetagrids([0, 90, 180, 270])
        ax_polar.yaxis.set_major_locator(MaxNLocator(4))
        ax_polar.scatter([], [], s=18, color="k", marker="x", label="Island center")
        ax_polar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22))
        save_figure(fig, path)


    def find_axis(self, theta_vals: np.ndarray, r_vals: np.ndarray, field: Mesh) -> np.ndarray:
        """Return the poloidal Cartesian centroid as (theta, minor radius)."""
        finite = np.isfinite(r_vals) & np.isfinite(theta_vals)
        if not np.any(finite):
            raise ValueError("Cannot estimate an axis without finite Poincaré intersections")
        radius, theta = r_vals[finite], theta_vals[finite]
        x = np.mean(radius * np.cos(theta))
        z = np.mean(radius * np.sin(theta))
        return np.array([np.arctan2(z, x) % (2*np.pi), np.hypot(x, z)])


    def find_subsets(self, points, *, seed_transit=None):
        """Use time-ordered winding and stride q to identify localized p/q island lobes."""
        from fractions import Fraction

        angles = points[:, 0]
        if seed_transit is not None:
            join, seed_theta = seed_transit
            angles = np.insert(angles, join, seed_theta)
        transits = len(angles) - 1
        origin = np.zeros((1, 2))  # Unsplit contours use the magnetic axis.
        if transits < 1:
            return [points], origin, np.nan, np.nan
        if seed_transit is not None:
            # The unsaved t=0 crossing occupies a stride slot, but supplies no fit sample.
            slots = self.crossing_slots(len(points), join)

        # Ranks estimate winding on continuous loops. Across discrete island
        # lobes they can distort the jumps, so check geometric locking first.
        for unwrap in (np.unwrap, winding_phase):
            theta = unwrap(angles)
            iota = abs(theta[-1] - theta[0]) / (2*np.pi*transits)
            rational = Fraction(float(iota)).limit_denominator(self.max_subsets)
            q = rational.denominator
            if q == 1 or abs(iota - float(rational)) > 0.5/transits:
                continue
            if seed_transit is None:
                groups = [points[offset::q] for offset in range(q)]
            else:
                groups = [points[slots % q == offset] for offset in range(q)]
            # A near-rational regular loop can also give q subsequences. Each
            # island must occupy less than a half-turn about the magnetic axis.
            for group in groups:
                if len(group) <= 3:
                    break
                ordered = np.sort(group[:, 0] % (2*np.pi))
                if np.diff(np.r_[ordered, ordered[0] + 2*np.pi]).max() <= np.pi:
                    break
            else:
                centers = np.array([self.find_axis(*group.T, self.field) for group in groups])
                return groups, centers, iota, float(rational)
        return [points], origin, iota, np.nan


    @staticmethod
    def crossing_slots(size, omitted=None):
        slots = np.arange(size)
        if omitted is not None:
            slots[omitted:] += 1
        return slots


    def ordered_crossings(self, crossings, surface, phi_deg):
        """Return chronological polar crossings, forward count, and omitted seed."""
        theta, radius = crossings
        finite = np.isfinite(theta) & np.isfinite(radius)
        points = np.column_stack((theta[finite], radius[finite]))
        if self.crossing_info is None:
            return points, len(points), None
        count, seed = self.crossing_info(surface, phi_deg)
        if not 0 <= count <= len(points):
            raise ValueError(f"Invalid forward crossing count {count} on surface {surface} at {phi_deg:g} deg")
        return np.concatenate((points[count:][::-1], points[:count])), count, seed


    def _surface_subsets(self, crossings, mag_axis, surface, phi_deg):
        points, count, seed = self.ordered_crossings(crossings, surface, phi_deg)
        ordered = axisShift(*points.T, *mag_axis).T
        seed_transit = None
        if seed is not None and 0 < count < len(ordered):
            seed_theta, _ = axisShift(*seed, *mag_axis)
            seed_transit = (len(ordered) - count, seed_theta)
        return self.find_subsets(ordered, seed_transit=seed_transit)


    def filter_profile_exterior(self, flux_grid, grid_theta, grid_rad, plane, phi_deg):
        """Set boundary and exterior grid nodes to unit flux on one target plane."""
        axis = self.find_axis(*plane[-1], self.field)
        groups, centers, _, _ = self._surface_subsets(plane[self.lcfs_index], axis, self.lcfs_index, phi_deg)
        if len(groups) != 1:
            raise ValueError(f"Profile exterior filtering requires a single-lobe LCFS "
                             f"(surface {self.lcfs_index} at {phi_deg:g} deg)")
        contours = self._fit_contours(self.lcfs_index, groups, centers)
        if not contours:
            raise ValueError(f"Selected LCFS {self.lcfs_index} has an incomplete Fourier fit at {phi_deg:g} deg")
        theta, radius = axisShift(grid_theta, grid_rad, *axis)
        edge = contours[0](theta)
        if not np.all(np.isfinite(edge) & (edge > 0)):
            raise ValueError(f"Selected LCFS {self.lcfs_index} has a nonfinite or nonpositive "
                             f"fitted radius at {phi_deg:g} deg")
        # Allow for roundoff in the fit and the shift of coincident boundary nodes.
        tol = 8 * np.finfo(float).eps * np.maximum(edge, axis[1])
        flux_grid[radius >= edge - tol] = 1.0


    def identify_surface_subsets(self, flux_surfaces, mag_axis, phi_deg=None):
        """Choose the smallest mean lobe radius as each island chain's center reference."""
        subsets = [[] for _ in flux_surfaces]
        centers = [[] for _ in flux_surfaces]
        iota = np.full(self.nsurfaces, np.nan)
        rational = np.full(self.nsurfaces, np.nan)
        mean_radii = {}
        self.smallest_island_indices = {}
        for surface in range(self.lcfs_index, self.nsurfaces):
            groups, axes, iota[surface], rational[surface] = self._surface_subsets(
                flux_surfaces[surface], mag_axis, surface, phi_deg)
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


    @mpl.rc_context(SCIENTIFIC_STYLE)
    def init_plotting(self):
        """Create the three axes for producer-time flux reconstruction diagnostics."""
        fig = plt.figure(figsize=(9, 5.5), layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.3))
        ax_polar = fig.add_subplot(grid[:, 0], projection="polar")
        ax_rect = fig.add_subplot(grid[0, 1])
        ax_hist = fig.add_subplot(grid[1, 1])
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
