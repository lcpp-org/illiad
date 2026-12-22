"""Electric-field generation from the interpolated flux gradient."""

import logging
import numpy as np
from illiad.utilities.coordtrans import RTP_XYZ_JAC


def _periodic_centered_difference(values, coordinates, axis, period=2*np.pi):
    """Return a second-order three-point derivative on a periodic coordinate."""
    values = np.asarray(values)
    coordinates = np.asarray(coordinates, dtype=np.float64)

    if coordinates.ndim != 1:
        raise ValueError("Periodic-difference coordinates must be one-dimensional")
    if values.shape[axis] != coordinates.size:
        raise ValueError(
            f"Axis {axis} has length {values.shape[axis]}, but "
            f"{coordinates.size} coordinates were provided"
        )
    if coordinates.size < 3:
        raise ValueError("Periodic centered differences require at least three grid points")

    coordinates = np.unwrap(coordinates, period=period)
    coordinate_steps = np.diff(coordinates)
    seam_step = coordinates[0] + period - coordinates[-1]
    if np.any(coordinate_steps <= 0) or seam_step <= 0:
        raise ValueError(
            "Periodic coordinates must be ordered around one cycle without a duplicated endpoint"
        )

    h_previous = np.concatenate(([seam_step], coordinate_steps))
    h_next = np.concatenate((coordinate_steps, [seam_step]))
    coefficient_shape = [1] * values.ndim
    coefficient_shape[axis] = coordinates.size
    h_previous = h_previous.reshape(coefficient_shape)
    h_next = h_next.reshape(coefficient_shape)

    previous_values = np.roll(values, 1, axis=axis)
    next_values = np.roll(values, -1, axis=axis)
    return (
        -h_next / (h_previous * (h_previous + h_next)) * previous_values
        + (h_next - h_previous) / (h_previous * h_next) * values
        + h_previous / (h_next * (h_previous + h_next)) * next_values
    )


class FluxGradientor:
    """Compute Cartesian negative gradients on the magnetic mesh."""

    def __init__(self, b_hidra, input_params, *, logger=None):
        self.log = logger or logging.getLogger(__name__)
        self.field = b_hidra

        # Input parameters
        self.phi_gens = input_params['PHI_DEG']
        self.filter_exterior = input_params.get(
            'FILTER_OUTSIDE_LCFS', False
        )
        if not isinstance(self.filter_exterior, (bool, np.bool_)):
            raise ValueError("FILTER_OUTSIDE_LCFS must be a boolean")
        self.gradient_filter_buffer = float(input_params.get('FILTER_BUFFER_M', 0.01))
        if self.gradient_filter_buffer < 0:
            raise ValueError("FILTER_BUFFER_M must be nonnegative")

        # Coordinate arrays
        self.rads = None
        self.thetas = None
        self.grid_rad = None
        self.grid_theta = None

        # Gradient arrays in RTP coordinates
        self.flux_grad_radial = None
        self.flux_grad_poloidal = None
        self.flux_grad_toroidal = None
        self.flux_grad_magnitude = None

        # Final output array in XYZ coordinates
        self.efield_xyz_array_linear = None


    def build_coordinate_grid(self):
        """Build the radial and poloidal coordinate grids used by the gradient."""
        rads = np.linspace(self.field.r_min, self.field.r_max, self.field.nr)
        thetas = np.linspace(self.field.theta_min, self.field.theta_max, self.field.ntheta)
        self.grid_theta, self.grid_rad = np.meshgrid(thetas, rads, indexing='ij')
        self.rads = rads
        self.thetas = thetas



    def calculate_gradients(self, scalar):
        """Calculate the physical RTP components of -grad(scalar).

        At the geometric axis the scalar should be single-valued for each
        phi. Project the second-order one-sided radial field onto cos(theta)
        and sin(theta) to recover E_R and E_Z.
        Resolve that vector in each local basis without dividing by rho.
        The clockwise toroidal component remains -d(scalar)/dphi / R0.

        Stores:
            self.flux_grad_radial: Radial component of -grad(scalar).
            self.flux_grad_poloidal: Poloidal component of -grad(scalar).
            self.flux_grad_toroidal: Toroidal component of -grad(scalar).
        """

        # GRADIENT CALCULATION: remember to divide by the coordinate scale factors:
        # gradF = [dF/dr] * R_HAT + [(1/r) * dF/dtheta] * THETA_HAT
        #       + [(1/(R0+r*cos(theta))) * dF/dphi] * PHI_HAT
        if scalar.shape != (len(self.phi_gens), len(self.thetas), len(self.rads)):
            raise ValueError("Gradient input must have shape (phi, theta, radius)")
        phi_radians = np.radians(np.asarray(self.phi_gens, dtype=np.float64))
        self.log.info(
            "Using radian angular coordinates and periodic centered differences "
            "on the angular axes"
        )
        flux_gradient_toroidal = _periodic_centered_difference(
            scalar, phi_radians, axis=0
        )
        flux_gradient_poloidal = _periodic_centered_difference(
            scalar, self.thetas, axis=1
        )
        flux_gradient_radial = np.gradient(
            scalar, self.rads, axis=2, edge_order=2
        )

        # Calculate RTP basis vectors and apply the Jacobian factors to get the physical gradient in each direction
        flux_grad_radial = -flux_gradient_radial  # E = -grad[V]

        flux_grad_poloidal = np.zeros_like(flux_gradient_poloidal)
        flux_grad_poloidal[:,:,1:] = -flux_gradient_poloidal[:,:,1:] / self.grid_rad[:,1:]

        flux_grad_toroidal = -flux_gradient_toroidal / (
            self.field.R0 + self.grid_rad * np.cos(self.grid_theta)
        )
        if self.rads[0] == 0:
            # On the uniform ring, cos and sin are orthogonal with mean square 1/2.
            c, s = np.cos(self.thetas), np.sin(self.thetas)
            radial = flux_grad_radial[:, :, 0]
            e_R = 2 * np.mean(radial * c, axis=1, keepdims=True)
            e_Z = 2 * np.mean(radial * s, axis=1, keepdims=True)
            flux_grad_radial[:, :, 0] = e_R * c + e_Z * s
            flux_grad_poloidal[:, :, 0] = -e_R * s + e_Z * c

        self.flux_grad_radial = flux_grad_radial
        self.flux_grad_poloidal = flux_grad_poloidal
        self.flux_grad_toroidal = flux_grad_toroidal


    def filter_gradients(self, lcfs_reader):
        """
        Apply the optional legacy exterior-gradient mask.

        For each phi plane, this method loads the LCFS Poincare points, finds
        the LCFS radius closest to each theta grid location, and zeros the
        gradient components beyond the configured LCFS buffer.

        Modifies:
            self.flux_grad_radial: Values outside the LCFS are set to zero.
            self.flux_grad_poloidal: Values outside the LCFS are set to zero.
            self.flux_grad_toroidal: Values outside the LCFS are set to zero.
        """
        # set all points outside the LCFS to zero
        for phi_index, phi_gen_deg in enumerate(self.phi_gens):
            th_in, r_in = lcfs_reader(phi_gen_deg)
            finite = np.isfinite(th_in) & np.isfinite(r_in)
            th_in, r_in = th_in[finite], r_in[finite]

            for theta_index, this_theta in enumerate(self.thetas):
                # find the index of the value in lcfs_points[0] closest to this_theta
                mintheta1 = np.abs(th_in - this_theta) #lcfs_points[0]
                mintheta2 = np.abs(th_in - this_theta + 2*np.pi) #lcfs_points[0]

                # calculate the minimum of the two
                mintheta3 = np.fmin(mintheta1, mintheta2)
                lcfs_theta_index = np.argmin(mintheta3)
                lcfs_rad = r_in[lcfs_theta_index] #lcfs_points[1]

                mask = self.rads > (lcfs_rad + self.gradient_filter_buffer)
                self.flux_grad_radial[phi_index][theta_index][mask] = 0.0
                self.flux_grad_poloidal[phi_index][theta_index][mask] = 0.0
                self.flux_grad_toroidal[phi_index][theta_index][mask] = 0.0


    def calculate_gradient_magnitude(self):
        """Calculate the magnitude of the flux gradient."""
        self.flux_grad_magnitude = np.sqrt(self.flux_grad_radial**2
                                           + self.flux_grad_poloidal**2
                                           + self.flux_grad_toroidal**2)


    def convert_gradient_to_xyz(self):
        """Convert the RTP gradient components to XYZ coordinates."""
        # reshape the arrays to match the dimensions of input B-fields
        reshaped_flux_grad_radial = np.transpose(self.flux_grad_radial, (2, 1, 0))
        reshaped_flux_grad_poloidal = np.transpose(self.flux_grad_poloidal, (2, 1, 0))
        reshaped_flux_grad_toroidal = np.transpose(self.flux_grad_toroidal, (2, 1, 0))
        Efield_rtpArray_linear = np.array([reshaped_flux_grad_radial, reshaped_flux_grad_poloidal, reshaped_flux_grad_toroidal])


        self.efield_xyz_array_linear = np.zeros_like(Efield_rtpArray_linear)
        xform_rad, xform_theta, xform_phi= np.meshgrid(self.rads, self.thetas, self.phi_gens, indexing='ij')

        flattened_shape = self.efield_xyz_array_linear[0].flatten().shape
        Ex_linear = np.zeros(flattened_shape)
        Ey_linear = np.zeros(flattened_shape)
        Ez_linear = np.zeros(flattened_shape)
        for i, (rad, theta, phi, E_rad_lin, E_theta_lin, E_phi_lin) in enumerate(zip(xform_rad.flatten(),
                                                                            xform_theta.flatten(),
                                                                            xform_phi.flatten(),
                                                                            reshaped_flux_grad_radial.flatten(),
                                                                            reshaped_flux_grad_poloidal.flatten(),
                                                                            reshaped_flux_grad_toroidal.flatten())):
            ErtpLin = np.array([E_rad_lin, E_theta_lin, E_phi_lin])
            p_RTP = np.array([rad, theta, np.radians(phi)])
            Ex_linear[i], Ey_linear[i], Ez_linear[i] = RTP_XYZ_JAC(p_RTP, ErtpLin, form='rtp2xyz')

        # reshape the arrays to match the dimensions of input Bfields
        self.efield_xyz_array_linear[0] = Ex_linear.reshape(self.efield_xyz_array_linear[0].shape)
        self.efield_xyz_array_linear[1] = Ey_linear.reshape(self.efield_xyz_array_linear[1].shape)
        self.efield_xyz_array_linear[2] = Ez_linear.reshape(self.efield_xyz_array_linear[2].shape)
        if self.rads[0] == 0:
            # Store one Cartesian value exactly, independent of basis rotation roundoff.
            axis = self.efield_xyz_array_linear[:, 0]
            axis[:] = axis[:, :1]


    def electric_field(self, scalar, *, lcfs_reader=None):
        """Return Cartesian -grad(scalar) on (component, r, theta, phi)."""
        self.build_coordinate_grid()
        self.calculate_gradients(scalar)
        if self.filter_exterior:
            if lcfs_reader is None:
                raise ValueError("lcfs_reader is required for exterior filtering")
            self.filter_gradients(lcfs_reader)
        self.convert_gradient_to_xyz()
        return self.efield_xyz_array_linear
