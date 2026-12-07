"""Normalized-flux interpolation onto the field mesh."""

from functools import lru_cache, partial
import logging
import gc
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchrbf import RBFInterpolator

from .._config_schema import FIT, FIT_3D

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _polar_interp_points_to_xy(thetas, rads):
    """Convert polar interpolation points from (theta, r) to Cartesian-like (x, y)."""
    return np.array([rads * np.cos(thetas), rads * np.sin(thetas)]).T


def _surface_indices(indices):
    if indices is None:
        return np.array([], dtype=int)
    return np.atleast_1d(np.asarray(indices, dtype=int))


def _wrap_to_pi(angle):
    """Wrap an angle in radians to [-pi, pi)."""
    return (angle + np.pi) % (2*np.pi) - np.pi


def nearest_plane(source_phi, target_deg):
    """Index of the nearest magnetic plane in periodic computational degrees."""
    return int(np.argmin(np.abs((source_phi - target_deg + 180) % 360 - 180)))


def source_plane_indices(source_phi, target_deg, mode, half_window=1):
    """Magnetic plane indices contributing to one target on a periodic grid."""
    if mode == "2d":
        right = int(np.searchsorted(source_phi, target_deg)) % len(source_phi)
        if source_phi[right] == target_deg or len(source_phi) == 1:
            return (right,)
        return ((right - 1) % len(source_phi), right)
    center = nearest_plane(source_phi, target_deg)
    return (center + np.arange(-half_window, half_window + 1)) % len(source_phi)


def _surface_points(thetas, rads, max_points=None):
    """Return finite, unique, poloidally ordered points from one surface."""
    thetas = np.asarray(thetas)
    rads = np.asarray(rads)
    finite = np.isfinite(thetas) & np.isfinite(rads)
    pairs = np.column_stack((thetas[finite], rads[finite]))
    if not pairs.size:
        return pairs

    _, first_indices = np.unique(pairs, axis=0, return_index=True)
    pairs = pairs[np.sort(first_indices)]
    pairs = pairs[np.argsort(np.mod(pairs[:, 0], 2*np.pi), kind="stable")]
    if max_points is not None and len(pairs) > max_points:
        keep = np.linspace(0, len(pairs) - 1, max_points, dtype=int)
        pairs = pairs[keep]
    return pairs


def _axis_point_at_phi(axis_array, phi_deg, axis_phi_gens=None):
    """Periodically interpolate the magnetic axis to one toroidal plane."""
    axis_points = []
    for phi_index, plane in enumerate(np.asarray(axis_array)):
        candidates = plane.reshape(-1, 2)
        finite = np.all(np.isfinite(candidates), axis=1)
        if not np.any(finite):
            raise ValueError(
                f"No finite magnetic-axis point for upstream phi index {phi_index}"
            )
        axis_points.append(candidates[finite][0])

    axis_points = np.asarray(axis_points)
    if axis_phi_gens is None:
        axis_phi_gens = np.linspace(
            360.0 / len(axis_points), 360.0, len(axis_points)
        )
    source_phi = np.radians(axis_phi_gens)
    axis_u = axis_points[:, 1] * np.cos(axis_points[:, 0])
    axis_v = axis_points[:, 1] * np.sin(axis_points[:, 0])
    target_phi = np.radians(phi_deg)
    u = np.interp(target_phi, source_phi, axis_u, period=2*np.pi)
    v = np.interp(target_phi, source_phi, axis_v, period=2*np.pi)
    return np.array([np.mod(np.arctan2(v, u), 2*np.pi), np.hypot(u, v)])


def shape_profile(psi_norm, alpha=1.0):
    """Evaluate 1 - Psi_norm**alpha on a saved or in-memory flux grid."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("ALPHA must be positive and finite")
    psi_norm = np.asarray(psi_norm)
    if not float(alpha).is_integer() and np.any(psi_norm < 0):
        raise ValueError("Fractional ALPHA is undefined for negative interpolated normalized flux")
    if not np.isfinite(psi_norm).all():
        raise ValueError("Interpolated normalized flux contains nonfinite values")
    with np.errstate(over="raise", invalid="raise"):
        return 1.0 - psi_norm**alpha


class FluxInterpolator:
    """Class to handle interpolation of the normalized flux profiles onto the field mesh."""
    def __init__(self, b_hidra, input_params, *, source_phi, plane_reader, logger=None):
        self.log = logger or logging.getLogger(__name__)
        self.field = b_hidra

        # Input parameters
        self.lcfs_index = input_params["LCFS_INDEX"]
        self.phi_gens = input_params["PHI_DEG"]
        self.source_phi = np.asarray(source_phi)
        self.plane_reader = plane_reader
        self.guess_phi_index = input_params.get("GUESS_PHI_INDEX", FIT["GUESS_PHI_INDEX"][1])
        self.inv_surf_indices = _surface_indices(input_params.get("INV_SURF_INDICES", []))
        self.debug = input_params.get("DEBUG", FIT["DEBUG"][1])

        self.rbf_kernel = input_params.get("RBF_KERNEL", FIT["RBF_KERNEL"][1])
        self.rbf_neighbors = input_params.get("RBF_NEIGHBORS", FIT["RBF_NEIGHBORS"][1])
        self.rbf_smoothing = input_params.get("RBF_SMOOTHING", FIT["RBF_SMOOTHING"][1])
        self.rbf_epsilon = input_params.get("RBF_EPSILON", FIT["RBF_EPSILON"][1])
        
        self.interpolation_mode = str(
            input_params.get("MODE", "3d")
        )
        if self.interpolation_mode not in {"2d", "3d"}:
            raise ValueError("MODE must be '2d' or '3d'")

        self.rbf_phi_half_window = int(input_params.get("RBF_PHI_HALF_WINDOW", 2))
        self.rbf_phi_scale = float(input_params.get("RBF_PHI_SCALE", self.field.R0))
        self.rbf_points_per_surface_per_phi = int(
            input_params.get("RBF_POINTS_PER_SURFACE_PER_PHI", FIT_3D["RBF_POINTS_PER_SURFACE_PER_PHI"][1])
        )
        self.rbf_query_batch_size = input_params.get(
            "RBF_QUERY_BATCH_SIZE", 512
        )
        if self.rbf_phi_half_window < 0:
            raise ValueError("RBF_PHI_HALF_WINDOW must be nonnegative")
        if self.interpolation_mode == "3d" and self.rbf_phi_half_window < 1:
            raise ValueError("3d interpolation requires RBF_PHI_HALF_WINDOW >= 1")
        if self.rbf_phi_scale <= 0:
            raise ValueError("RBF_PHI_SCALE must be positive")
        if self.rbf_points_per_surface_per_phi < 1:
            raise ValueError("RBF_POINTS_PER_SURFACE_PER_PHI must be positive")
        if (
            isinstance(self.rbf_query_batch_size, (bool, np.bool_))
            or not isinstance(self.rbf_query_batch_size, (int, np.integer))
            or self.rbf_query_batch_size < 1
        ):
            raise ValueError("RBF_QUERY_BATCH_SIZE must be a positive integer")
        self.rbf_query_batch_size = int(self.rbf_query_batch_size)
        if self.rbf_neighbors is not None:
            self.rbf_neighbors = int(self.rbf_neighbors)
            if self.rbf_neighbors < 1:
                raise ValueError("RBF_NEIGHBORS must be positive or null")

        self.plane_sample_cache = {}

        # Loaded data
        self.n_surfaces = None
        self.valid_surface = None
        self.axis_array = None
        self.axis_phi_gens = None
        self.profile_phi_gens = None

        # Selected profile
        self.best_phi_index = None
        self.linear_flux_array = None
        self.profile_select_str = None

        # Interpolation output
        self.grid_theta = None
        self.grid_rad = None
        self.interpolated_surface_parm = None


    def _select_mask(self):
        # if valid_surface has shape (surface, phi), select the chosen phi profile
        # if it already has shape (surface,), leave it alone
        if self.valid_surface.ndim == 2:
            self.valid_surface = self.valid_surface[:, self.best_phi_index]
        self.valid_surface = np.asarray(self.valid_surface, dtype=bool).copy()
        self.valid_surface[self.lcfs_index] = True
        self.valid_surface[:self.lcfs_index] = False
        self.valid_surface[self.inv_surf_indices] = False

        self.profile_select_str = '"Best" flux profile, at phi={:03d} deg'.format(
            int(self.profile_phi_gens[self.best_phi_index])
        )
        self.log.info(self.profile_select_str)

        self.log.info(f'Valid Surfaces: {self.valid_surface}')


    def interpolate_normalized(self, psi_norm, valid, centers, reconstruction_phi, *, on_plane=None):
        """Fit outward normalized flux labels on indexed magnetic crossing planes."""
        self.n_surfaces = len(psi_norm)
        self.profile_phi_gens = self.axis_phi_gens = reconstruction_phi
        self.axis_array = centers[-1]
        self.valid_surface = valid
        # Preserve the historical rank by summed inward profile.
        rank = self.guess_phi_index if self.guess_phi_index is not None else -min(5, psi_norm.shape[1])
        self.best_phi_index = np.argsort(np.nansum(1.0 - psi_norm, axis=0))[rank]
        self.linear_flux_array = psi_norm[:, self.best_phi_index]
        self._select_mask()
        self.plane_sample_cache.clear()
        self.perform_interpolation(on_plane=on_plane)
        return self.interpolated_surface_parm.detach().cpu().numpy()


    def selected_profile_figure(self):
        """Plot the selected plane's surface labels in launch order."""
        fig, ax = plt.subplots()
        ax.bar(range(len(self.linear_flux_array)), self.linear_flux_array)
        ax.set(xlabel="Launch surface index", ylabel="Normalized flux",
               title=self.profile_select_str)
        ax.grid(True)
        return fig


    def perform_interpolation(self, *, on_plane=None):
        """Interpolate onto the mesh and notify after each completed target plane."""

        grid_shape, self.grid_theta, self.grid_rad, query_points_2d = (
            self.create_meshgrid()
        )
        query_points_3d = torch.column_stack((
            query_points_2d,
            torch.zeros(
                query_points_2d.shape[0],
                device=query_points_2d.device,
                dtype=query_points_2d.dtype,
            ),
        ))
        fit_2d = lru_cache(maxsize=2)(partial(self._fit_plane_2d, query_points=query_points_2d,
                                          grid_shape=grid_shape))
        for phi_index in range(len(self.phi_gens)):
            interpolated_angle = self.interpolate_one_phi(
                phi_index, grid_shape, query_points_2d, query_points_3d, fit_2d=fit_2d
            )
            # Skip theta=0 row because it was only added for interpolation periodicity.
            self.interpolated_surface_parm[phi_index] = interpolated_angle[1:]

            if phi_index % 10 == 0:
                gc.collect()
            if on_plane is not None:
                on_plane()


    def _fit_plane_2d(self, index, query_points, grid_shape):
        points, values = self._interpolation_sources_2d(index)
        return self._fit_rbf(points, values, query_points, grid_shape)


    def interpolate_one_phi(self, phi_index, grid_shape, query_points_2d, query_points_3d, *, fit_2d=None):
        """Evaluate one target angle, reusing bracketing 2-D fits in a sweep."""
        phi_deg = self.phi_gens[phi_index]
        if self.interpolation_mode == "2d":
            if fit_2d is None:
                fit_2d = partial(self._fit_plane_2d, query_points=query_points_2d, grid_shape=grid_shape)
            indices = source_plane_indices(self.source_phi, phi_deg, "2d")
            if len(indices) == 1:
                angle = fit_2d(indices[0]).clone()
            else:
                left, right = indices
                span = (self.source_phi[right] - self.source_phi[left]) % 360
                weight = ((phi_deg - self.source_phi[left]) % 360) / span
                angle = torch.lerp(fit_2d(left), fit_2d(right), float(weight))
        else:
            points, values = self._interpolation_sources_3d(phi_index)
            angle = self._fit_rbf(points, values, query_points_3d, grid_shape)
        return self._regularize_axis(angle, phi_deg)


    def _fit_rbf(self, source_points, source_values, query_points, grid_shape):
        """Fit one local RBF and evaluate its queries in bounded batches."""
        points_torch = torch.as_tensor(source_points, device=device, dtype=torch.float64)
        values_torch = torch.as_tensor(source_values, device=device, dtype=torch.float64)
        query_torch = torch.as_tensor(query_points, device=device, dtype=torch.float64)
        neighbors = self.rbf_neighbors
        if neighbors is not None:
            neighbors = min(neighbors, len(source_points))

        interpolation = RBFInterpolator(
            points_torch,
            values_torch,
            kernel=self.rbf_kernel,
            neighbors=neighbors,
            smoothing=self.rbf_smoothing,
            epsilon=self.rbf_epsilon,
            device=device,
        )

        output_shape = (query_torch.shape[0], *values_torch.shape[1:])
        interpolated = torch.empty(
            output_shape,
            device=query_torch.device,
            dtype=query_torch.dtype,
        )
        with torch.inference_mode():
            batch_size = self.rbf_query_batch_size
            for start in range(0, query_torch.shape[0], batch_size):
                stop = min(start + batch_size, query_torch.shape[0])
                interpolated[start:stop] = interpolation(query_torch[start:stop])

        return interpolated.reshape((*grid_shape, *values_torch.shape[1:]))

    def _regularize_axis(self, interpolated_angle, phi_deg):
        """Apply the existing near-axis repair and poloidal axis average."""
        # Repair exterior-label values on the innermost finite-radius shell from the next
        # radial shell, then enforce a single poloidally averaged value at
        # rho=0. This removes unphysical angular variation at the coordinate
        # singularity while retaining the nearby interpolated radial profile.
        inner_shell = interpolated_angle[:, 1].clone()
        next_shell = interpolated_angle[:, 2]
        invalid_inner = (~torch.isfinite(inner_shell)) | (inner_shell == 1.0)
        inner_shell[invalid_inner] = next_shell[invalid_inner]
        if not torch.all(torch.isfinite(inner_shell)):
            raise ValueError(
                f"Flux interpolation produced nonfinite values near rho=0 at phi={phi_deg}"
            )
        interpolated_angle[:, 1] = inner_shell
        interpolated_angle[:, 0] = torch.mean(inner_shell)
        return interpolated_angle

    def _interpolation_sources_2d(self, phi_index):
        """Build source coordinates and labels for one 2-D interpolation."""
        source_points, source_values, _ = self.load_plane_samples(phi_index)
        source_points = _polar_interp_points_to_xy(
            source_points[:, 0], source_points[:, 1]
        )
        return source_points, source_values

    def _interpolation_sources_3d(self, phi_index):
        """Build periodic local source coordinates and labels for 3-D mode."""
        nphi = len(self.source_phi)
        window_size = 2*self.rbf_phi_half_window + 1
        if window_size > nphi:
            raise ValueError(
                "The 3d interpolation phi window cannot contain more planes "
                "than PHI_DEG"
            )

        target_phi = np.radians(self.phi_gens[phi_index])
        source_indices = source_plane_indices(
            self.source_phi, self.phi_gens[phi_index], "3d", self.rbf_phi_half_window
        )
        source_points = []
        source_values = []

        for source_index in source_indices:
            points, values, source_phi = self.load_plane_samples(
                source_index,
                max_points=self.rbf_points_per_surface_per_phi,
            )
            delta_phi = _wrap_to_pi(source_phi - target_phi)
            w = self.rbf_phi_scale * delta_phi
            theta = points[:, 0]
            rho = points[:, 1]
            source_points.append(np.column_stack((
                rho*np.cos(theta),
                rho*np.sin(theta),
                np.full(len(points), w),
            )))
            source_values.append(values)

        return np.vstack(source_points), np.concatenate(source_values)

    def create_meshgrid(self):
        """Create the target mesh used by the RBF interpolator.

        Method builds a (theta, r) mesh from the field mesh limits, converts the
        mesh points to Cartesian (x, y) points, and initializes
        self.interpolated_surface_parm to store the final interpolated output.
        """

        # Create a meshgrid for the interpolation
        rads = np.linspace(self.field.r_min, self.field.r_max, self.field.nr)
        thetas = np.linspace(0, self.field.theta_max, self.field.ntheta+1) #add theta=0 for proper interpolation
        grid_theta, grid_rad = np.meshgrid(thetas, rads, indexing='ij')
        grid_shape = grid_theta.shape
        interpol_pts = _polar_interp_points_to_xy(grid_theta.ravel(), grid_rad.ravel())
        interpol_pts = torch.as_tensor(interpol_pts, device=device, dtype=torch.float64)

        self.interpolated_surface_parm = torch.zeros(
            [len(self.phi_gens), len(thetas)-1, len(rads)],
            device=device,
            dtype=torch.float64,
        )

        return grid_shape, grid_theta, grid_rad, interpol_pts


    def load_plane_samples(self, phi_index, max_points=None):
        """Load and cache labeled Poincare samples for one toroidal plane."""
        phi_index = int(phi_index) % len(self.source_phi)
        cache_key = (phi_index, max_points)
        if cache_key in self.plane_sample_cache:
            return self.plane_sample_cache[cache_key]

        phi_deg = self.source_phi[phi_index]
        flux_surfaces = self.plane_reader(phi_index)
        axis_point = _axis_point_at_phi(
            self.axis_array, phi_deg, self.axis_phi_gens
        )
        point_blocks = [axis_point[None, :]]
        value_blocks = [np.array([0.0])]
        for surface_index in range(self.lcfs_index, self.n_surfaces):
            if not self.valid_surface[surface_index]:
                continue

            points = _surface_points(
                flux_surfaces[surface_index][0],
                flux_surfaces[surface_index][1],
                max_points=max_points,
            )
            if not points.size:
                continue
            point_blocks.append(points)
            value_blocks.append(np.full(
                len(points), self.linear_flux_array[surface_index]
            ))

        if len(point_blocks) == 1:
            raise ValueError(f"No valid Poincare samples found on plane {phi_index} at {phi_deg} degrees")

        samples = (
            np.vstack(point_blocks),
            np.concatenate(value_blocks),
            np.radians(phi_deg),
        )
        self.plane_sample_cache[cache_key] = samples
        return samples
