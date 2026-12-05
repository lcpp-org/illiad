"""Electric-field generation from the interpolated flux gradient."""

import logging
import os
import numpy as np
import matplotlib.pyplot as plt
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
    """Class to handle flux gradient calculations.

    This class loads the interpolated normalized flux field, computes
    E = -grad[flux] on the RTP grid, optionally applies the legacy exterior
    mask, converts the RTP vector components to XYZ coordinates, and saves
    the resulting field array.

    """


    def __init__(self, IO_handler, b_hidra, input_params, *, logger=None):
        """Initialize the FluxGradientor.

        Args:
            IO_handler: An object responsible for handling output operations, such as logging and directory creation.
            b_hidra: Magnetic field mesh/object.
            input_params (dict): Dictionary of flux calculation input parameters.
        """
        self.simIO = IO_handler
        self.log = IO_handler.log if IO_handler is not None else logger or logging.getLogger(__name__)
        self.field = b_hidra
        self.input_params = input_params

        # Input parameters
        self.anlys_subdir = input_params.get('ANLYS_SUBDIR', '')
        self.plot_subdir = os.path.join(self.anlys_subdir, 'Efield')
        self.output_file_name = input_params.get('OUTPUT_FILE_NAME', 'default')
        self.input_field_name = input_params.get('INPUT_FIELD_NAME')
        self.phi_gens = input_params['PHI_GENs']
        self.lcfs_index = input_params['LCFS_INDEX']
        self.legacy_filter_exterior = input_params.get(
            'LEGACY_FILTER_GRADIENTS_OUTSIDE_LCFS', False
        )
        if not isinstance(self.legacy_filter_exterior, (bool, np.bool_)):
            raise ValueError("LEGACY_FILTER_GRADIENTS_OUTSIDE_LCFS must be a boolean")
        self.gradient_filter_buffer = float(input_params.get('GRADIENT_FILTER_BUFFER', 0.01))
        if self.gradient_filter_buffer < 0:
            raise ValueError("GRADIENT_FILTER_BUFFER must be nonnegative")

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



    def calculate_gradients(self, scalar=None):
        """Calculate the RTP components of -grad(flux).

        Stores:
            self.flux_grad_radial: Radial component of -grad(flux).
            self.flux_grad_poloidal: Poloidal component of -grad(flux).
            self.flux_grad_toroidal: Toroidal component of -grad(flux).
        """

        # GRADIENT CALCULATION: remember to divide by the coordinate scale factors:
        # gradF = [dF/dr] * R_HAT + [(1/r) * dF/dtheta] * THETA_HAT
        #       + [(1/(R0+r*cos(theta))) * dF/dphi] * PHI_HAT
        if scalar is None:
            scalar = self.load_density_data()
        if scalar.shape != (len(self.phi_gens), len(self.thetas), len(self.rads)):
            raise ValueError("Gradient input must have shape (phi, theta, radius)")
        phi_radians = np.radians(np.asarray(self.phi_gens, dtype=np.float64))
        self.log.info(
            "## Starting flux gradient calculation with radian angular coordinates "
            "and periodic centered differences. ##"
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
        self.log.info("## Flux gradient calculation complete. ##")

        # Calculate RTP basis vectors and apply the Jacobian factors to get the physical gradient in each direction
        flux_grad_radial = -flux_gradient_radial  # E = -grad[V]

        flux_grad_poloidal = np.zeros_like(flux_gradient_poloidal)
        flux_grad_poloidal[:,:,1:] = -flux_gradient_poloidal[:,:,1:] / self.grid_rad[:,1:]

        flux_grad_toroidal = -flux_gradient_toroidal / (
            self.field.R0 + self.grid_rad * np.cos(self.grid_theta)
        )
        self.log.info(f'{flux_grad_radial.shape=}')
        self.flux_grad_radial = flux_grad_radial
        self.flux_grad_poloidal = flux_grad_poloidal
        self.flux_grad_toroidal = flux_grad_toroidal


    def load_density_data(self):
        """Load the configured scalar field used to generate ``-grad(field)``."""
        input_field_name = self.input_field_name
        if input_field_name is None:
            input_field_name = (self.anlys_subdir
                + '/nField_' + self.output_file_name + '.npy'
            )
        return self.simIO.loadNumpyData(input_field_name, mmap_mode='r')


    def filter_gradients(self, lcfs_reader=None):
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
            if lcfs_reader is None:
                th_in, r_in = self.load_poincare_data(phi_gen_deg)
            else:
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


    def load_poincare_data(self, phi_gen_deg):
        """Load LCFS Poincare data for one toroidal angle."""
        filename = 'Poincare_{:03.0f}.npy'.format(phi_gen_deg)
        lcfs_points = self.simIO.loadNumpyData(filename, subdir="Poincare")[self.lcfs_index]
        th_in, r_in = lcfs_points
        r_in = r_in[~np.isnan(r_in)]
        th_in = th_in[~np.isnan(th_in)]

        return th_in, r_in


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


    def electric_field(self, scalar, *, lcfs_reader=None):
        """Return Cartesian -grad(scalar) on (component, r, theta, phi)."""
        self.build_coordinate_grid()
        self.calculate_gradients(scalar)
        if self.legacy_filter_exterior:
            self.filter_gradients(lcfs_reader)
        self.convert_gradient_to_xyz()
        return self.efield_xyz_array_linear


    def save_and_plot_data(self):
        """Save the XYZ field array gradient plots."""
        self.simIO.saveNumpyData(self.efield_xyz_array_linear, self.anlys_subdir + '/Efield_' + self.output_file_name + '.npy')

        # loop through PHI ANGLES for plotting
        colortest = 'afmhot_r'
        for phi_index, phi_gen_deg in enumerate(self.phi_gens):
            self.output_phi_plots(phi_gen_deg, self.flux_grad_magnitude[phi_index], 'magnitude', self.plot_subdir, self.simIO, colortest, 0.0, 200.0)
            self.output_phi_plots(phi_gen_deg, self.flux_grad_radial[phi_index], 'radial', self.plot_subdir, self.simIO, colortest, -200., 200)
            self.output_phi_plots(phi_gen_deg, self.flux_grad_poloidal[phi_index], 'poloidal', self.plot_subdir, self.simIO, colortest, -100.0, 100.0)
            self.output_phi_plots(phi_gen_deg, self.flux_grad_toroidal[phi_index], 'toroidal', self.plot_subdir, self.simIO, colortest, -30.0, 30.0)

        self.log.info("## Flux gradienting complete. ##")


    def output_phi_plots(self, phi_deg, data, name, subdir, output_handler, colormap='inferno', plotmin=None, plotmax=None):
        fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
        data = np.vstack((data[-1], data))
        plot_grid_rad = np.vstack((self.grid_rad[-1], self.grid_rad))
        plot_grid_theta = np.vstack((self.grid_theta[-1], self.grid_theta))
        plot_grid_theta[0] = 0

        c = ax.pcolormesh(plot_grid_theta, plot_grid_rad, data, shading='gouraud', cmap=colormap, vmin=plotmin, vmax=plotmax)

        ax.set_title(name + '\n$\phi_{{phy}}$={:02.0f}$\degree$ CW from North Split\n$\phi_c$={:02.0f}$\degree$'.format((phi_deg+198.)%360., phi_deg), loc='left')
        ax.set_rmax(0.19)
        ax.set_rticks([])
        # set the r-labels to an empty list
        ax.set_yticklabels([])
        fig.colorbar(c, ax=ax, label='Flux')
        plt.grid(False)

        fig_path = subdir + '/' + name + '_{:03d}.png'.format(int(phi_deg))
        output_handler.saveFig(fig_path, dpi=250)
        output_handler.log.info('Saved figure: ' + fig_path)
        plt.close("all")


    def run(self):
        """Run the full flux gradient calculation workflow."""
        self.build_coordinate_grid()
        self.calculate_gradients()
        if self.legacy_filter_exterior:
            self.log.warning(
                "Applying legacy exterior-gradient mask beyond the LCFS plus "
                f"{self.gradient_filter_buffer:g} m"
            )
            self.filter_gradients()
        else:
            self.log.info(
                "Exterior-gradient masking disabled; retaining the interpolated "
                "field through the SOL and wall"
            )
        self.calculate_gradient_magnitude()
        self.convert_gradient_to_xyz()
        self.save_and_plot_data()
