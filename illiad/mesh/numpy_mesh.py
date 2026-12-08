"""NumPy/SciPy-backed field mesh."""

import numpy as np
import os as os
from illiad.utilities.coordtrans import XYZ_to_RTP, XYZ_to_RTP_many

from .._hidra_calibration import (
    FITTED_ERROR_DIRECTION_DEG, FITTED_ERROR_MAGNITUDE_T, FITTED_ERROR_XYZ_T, horizontal_error_xyz,
)
from .._magnetic_basis import mesh_multiplier


class Mesh:
    """
    Class to store the mesh data, properties, and interpolation methods

    r, theta, and phi are the 1D arrays with the grid points

    r: minor radius coordinate, measured from the geometrical center of the poloidal cross section
    theta: poloidal angle [0,2pi)
    phi: toroidal angle [0,2pi)

    Rmaj: major radius of the tokamak
    Rmin: minor radius of the tokamak

    dr: grid spacing in the r direction
    dtheta: grid spacing in the theta direction
    dphi: grid spacing in the phi direction
    """
    def __init__(self, R0=0.72, a=0.19):
        """Initializes the Mesh object.

        Args:
            R0 (float, optional): Major radius of the tokamak. Defaults to 0.0.
            a (float, optional): Minor radius of the tokamak. Defaults to 0.0.
        """
        self.R0 = R0
        self.a = a

        self.dr = 0.0
        self.dtheta = 0.0
        self.dphi = 0.0
        self.nr = 0
        self.ntheta = 0
        self.nphi = 0

        self.r_max = 0
        self.theta_max = 0
        self.phi_max = 0
        self.r_min = 0
        self.theta_min = 0
        self.phi_min = 0

        self.Bx: np.float64[:][:][:]
        self.By: np.float64[:][:][:]
        self.Bz: np.float64[:][:][:]
        self.value: np.float64[:][:][:]
        self.periodicity: np.int32[:]

        self.errField = False
        self.err_adder = np.zeros(3, dtype=np.float64)

        self.att_mult = 1.0

    def loadCartesianField(self, file_path='input_files/It1000_Ih000_Iv000_1p000_1p000_64bit.npy', period = np.array([0, 1, 5], dtype=np.int32), coilCurrent=1.0, errField=False, att_mult='default_toroidal'):
        """Loads a vector field from a file and sets mesh properties.

        The function loads a 3D vector field from a .npy file and initializes the mesh grid properties
        based on the input array dimensions. The field arrays are assumed to be in Cartesian coordinates.

        Args:
            file_path (str, optional): Path to the .npy file containing the field arrays. Defaults to 'input_files/It1000_Ih000_Iv000_1p000_1p000_64bit.npy'.
            period (np.ndarray, optional): Array specifying periodicity in [r, theta, phi] directions. Defaults to np.array([0, 1, 5], dtype=np.int32).
            coilCurrent (float, optional): Scaling factor for the coil current. Defaults to 1.0.
            errField (bool, optional): If True, enables error field addition. Defaults to False.
            att_mult (str or float, optional): Attenuation multiplier. Can be a float or one of ['default_toroidal', 'default_poloidal', 'default_poloidal_rev']. Defaults to 'default_toroidal'.

        Raises:
            ValueError: If the input array dimensions do not match.
        """
        Bx_, By_, Bz_ = file_path if isinstance(file_path, np.ndarray) else np.load(file_path)

        if Bx_.shape != By_.shape or Bx_.shape != Bz_.shape:
            print("INPUT ARRAY DIMENSIONS DO NOT MATCH!!")
        else:
            total_mult = mesh_multiplier(att_mult, coilCurrent)
            self.nr, self.ntheta, self.nphi = Bx_.shape
            self.periodicity = period
            #self.att_mult = att_mult
            self.Bx = np.multiply(Bx_, total_mult, dtype=np.float64)
            self.By = np.multiply(By_, total_mult, dtype=np.float64)
            self.Bz = np.multiply(Bz_, total_mult, dtype=np.float64)
            self.errField = errField

            # r periodicity
            if self.periodicity[0]:
                self.r_max = self.a / self.periodicity[0]
                self.dr = self.r_max / self.nr
                self.r_min = self.dr
            else:
                self.r_max = self.a
                self.dr = self.r_max / (self.nr-1)
                self.r_min = 0.

            # theta periodicity
            if self.periodicity[1]:
                self.theta_max = (2*np.pi) / self.periodicity[1]
                self.dtheta = self.theta_max / self.ntheta
                self.theta_min = self.dtheta
            else:
                self.theta_max = (2*np.pi)
                self.dtheta = self.theta_max / (self.ntheta-1)
                self.theta_min = 0.

            # phi periodicity
            if self.periodicity[2]:
                self.phi_max = (2*np.pi) / self.periodicity[2]
                self.dphi = self.phi_max / self.nphi
                self.phi_min = self.dphi
            else:
                self.phi_max = (2*np.pi)
                self.dphi = self.phi_max / (self.nphi-1)
                self.phi_min = 0.

    def addFieldPerturbation(self, file_path='input_files/It000_Ih1000_Iv000_1p000_1p000_64bit.npy', coilCurrent=1.0, att_mult='default_helical'):
        """Adds a vector field perturbation from a file to the existing mesh field.

        The perturbation field is loaded from a file and added to the current mesh field.
        Array sizes must match the existing mesh dimensions, and periodicity is assumed to be the same.

        Args:
            file_path (str, optional): Path to the .npy file containing the perturbation field arrays.
                Defaults to 'input_files/It000_Ih1000_Iv000_1p000_1p000_64bit.npy'.
            coilCurrent (float, optional): Scaling factor for the coil current. Defaults to 1.0.
            att_mult (str or float, optional): Attenuation multiplier. Can be a float or one of
                ['default_toroidal', 'default_helical', 'default_helical_rev']. Defaults to 'default_helical'.

        Raises:
            ValueError: If the input array dimensions do not match the mesh field dimensions.
        """
        Bx_, By_, Bz_ = file_path if isinstance(file_path, np.ndarray) else np.load(file_path)

        if Bx_.shape != self.Bx.shape or By_.shape != self.By.shape or Bz_.shape != self.Bz.shape:
            print("INPUT ARRAY DIMENSIONS DO NOT MATCH!!")
        else:
            total_mult = mesh_multiplier(att_mult, coilCurrent)

            self.Bx += np.multiply(Bx_, total_mult, dtype=np.float64)
            self.By += np.multiply(By_, total_mult, dtype=np.float64)
            self.Bz += np.multiply(Bz_, total_mult, dtype=np.float64)

    def setErrorField(self, xyz_t=FITTED_ERROR_XYZ_T):
        """Set a uniform laboratory-frame Cartesian error vector in tesla."""
        self.err_adder = np.array(xyz_t, dtype=np.float64)
        self.errField = bool(np.any(self.err_adder))

    def set_nonPer_errField(self, err_mag=FITTED_ERROR_MAGNITUDE_T, err_dir=FITTED_ERROR_DIRECTION_DEG*np.pi/180):
        """Set the horizontal error vector from tesla and clockwise radians."""
        self.err_adder[:] = horizontal_error_xyz(err_mag, err_dir)

    def rot_vecXYZ_byPHI(self, vec_XYZ, delta_phi):
        """
        Rotates a 3D Cartesian vector around the z-axis by a given angle phi.

        Args:
            vec_XYZ (np.ndarray): A 3-element array representing the Cartesian vector [x, y, z].
            delta_phi (np.ndarray or float): The rotation angle in radians. Positive values rotate clockwise when viewed from above.

        Returns:
            np.ndarray: The rotated 3D Cartesian vector as a array of shape (3,).

        Notes:
            - Rotation is performed around the z-axis.
            - The z-component remains unchanged.
            - When viewed from above, positive phi rotates the vector clockwise.
        Function takes in a cartesian vector and a phi angle
        Returns the cartesian values of the vector rotated by phi degrees
        convention: When looking at across-section to the right of the +z axis, theta is counterclockwise
        convention: +phi is clockwise when viewed from above
        """
        rotated_XYZ = np.zeros(vec_XYZ.shape)
        xFormMatrix = np.array([[ np.cos(delta_phi), -np.sin(delta_phi), 0.0],
                                [ np.sin(delta_phi),  np.cos(delta_phi), 0.0],
                                [               0.0,                0.0, 1.0]])

        rotated_XYZ = np.dot(vec_XYZ, xFormMatrix)

        # mismatch in sign between 'Mesh' and 'eshNew' inmplementations?
        return rotated_XYZ

    def evaluate(self, points, coordinates="xyz"):
        """Return float64 laboratory Cartesian (Bx, By, Bz) in tesla.

        Accept (3,) or (N, 3) points and return the same shape, including
        (0, 3). Coordinate orders are xyz (x, y, z), cylindrical (R, Z, phi),
        and geometrical toroidal (rho, theta, phi). Lengths are in metres and
        angles in radians. Phi increases clockwise from +X viewed from +Z.
        Theta increases from outboard toward +Z and is set to zero at rho = 0.
        The domain is 0 <= rho <= a, with roundoff allowed at the outer edge.
        """
        if not isinstance(coordinates, str) or coordinates not in ("xyz", "cylindrical", "toroidal"):
            raise ValueError(f"Unsupported coordinates {coordinates!r}. Use xyz, cylindrical, or toroidal.")
        if not hasattr(self, "Bx"):
            raise ValueError("Magnetic mesh is uninitialized. Load a Cartesian field first.")
        try:
            points = np.asarray(points)
            if np.iscomplexobj(points):
                raise ValueError("Complex coordinates")
            points = points.astype(np.float64, copy=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("points must be a real numeric array of shape (3,) or (N, 3)") from exc
        if points.ndim not in (1, 2) or points.shape[-1] != 3:
            raise ValueError("points must have shape (3,) or (N, 3)")
        if not np.isfinite(points).all():
            raise ValueError("points must contain only finite coordinates")

        positions = np.atleast_2d(points)
        if coordinates == "toroidal":
            if np.any(positions[:, 0] < 0.0):
                raise ValueError("Toroidal minor radius rho must be nonnegative")
            rtp = positions.copy()
            angles = rtp[:, 1:]
            # Reduce unwrapped angles with the same trigonometric argument
            # reduction used to construct equivalent Cartesian positions.
            wrap = (angles < 0.0) | (angles >= 2.0 * np.pi)
            unwrapped = angles[wrap]
            angles[wrap] = np.remainder(np.arctan2(np.sin(unwrapped), np.cos(unwrapped)), 2.0 * np.pi)
        else:
            if coordinates == "cylindrical":
                R, Z, phi = positions.T
                if np.any(R < 0.0):
                    raise ValueError("Cylindrical radius R must be nonnegative")
                positions = np.column_stack((R * np.cos(phi), -R * np.sin(phi), Z))
            with np.errstate(over="ignore"):  # An overflowed radius is outside the mesh.
                rtp = XYZ_to_RTP_many(positions, self.R0)

        rho = rtp[:, 0]
        tolerance = 4 * np.finfo(np.float64).eps * max(self.R0, self.r_max)
        if np.any(rho - self.r_max > tolerance):
            raise ValueError(f"points outside the magnetic mesh must satisfy 0 <= rho <= {self.r_max:g} m")
        np.minimum(rho, self.r_max, out=rho)
        # Coordinate conversion can round to either side of an interior grid
        # plane. Use the same floating-point node radius in all input systems.
        node_index = np.rint(rho / self.dr)
        node_radius = node_index * self.dr
        on_node = ((node_index > 0) & (node_index < self.nr - 1)
                   & (np.abs(rho - node_radius) <= tolerance))
        rho[on_node] = node_radius[on_node]
        rtp[rho == 0.0, 1] = 0.0

        result = np.empty_like(rtp)
        for i, point in enumerate(rtp):
            result[i] = self.interpField(point, Cart=False)[0]
        return result.reshape(points.shape)

    def interpField(self, point_XYZ, Cart=True):
        """
        Returns the interpolated field values at a point defined in Cartesian coordinates.

        Interpolation is performed using a weighted sum of field values at each node of the enclosing cell.
        The weights are calculated as the volume of the octant opposed to each node.

        The input point is converted to RTP coordinates and kept within the following domains:
            r: 0.0 to r_max (minor radius)
            theta: dtheta to theta_max (2pi / Nperiods)
            phi: dphi to phi_max (2pi / Nperiods)

        Args:
            point_XYZ (np.ndarray): Input point(s) in Cartesian coordinates.
            Cart (bool): If True, input is in Cartesian coordinates; otherwise, RTP coordinates.

        Returns:
            np.ndarray: Array of shape (3, Npts), where Npts is the number of input points.
            Each column corresponds to the interpolated field components [Bx, By, Bz] at the respective point.
        """
        ## Sanitize input (or make sure we are passing torch tensors!)
        Npts = 1 #Npts = point_XYZ.shape[0]

        if Cart: point_RTP = XYZ_to_RTP(point_XYZ, self.R0) #.to(device)
        else: point_RTP = point_XYZ #.to(device)

        # periodic boundarys
        r_local  = point_RTP[0]
        if r_local < 0.0:
            #print(f"WARNING: r_local < 0.0 : {r_local} !! Setting r_local = 0.0")
            #exit()
            r_local *= -1.0
            point_RTP[1] += np.pi

        th_local = np.remainder(point_RTP[1], self.theta_max) # keep theta within 0 and theta_max!
        ph_localN, ph_local = np.divmod(point_RTP[2], self.phi_max) # keep phi within 0 and phi_max!



        vecXYZ = np.zeros([3,Npts], dtype=np.float64)
        rindex : np.int16
        thindex : np.int16
        phindex : np.int16

        # indices and local (within cell) values
        thindex, th_el = np.divmod(th_local, self.dtheta)
        phindex, ph_el = np.divmod(ph_local, self.dphi)
        rindex, r_el = np.divmod(r_local, self.dr)
        if r_local > self.r_max:
            rindex = self.nr - 2
        elif r_local == self.r_max or rindex >= self.nr - 1:
            # At the wall use the upper node of the last radial cell. Keep
            # the legacy remainder for ODE trial positions beyond the wall.
            rindex = self.nr - 2
            r_el = self.dr

        r_low = rindex * self.dr
        th_low = (thindex+1) * self.dtheta

        invr_el = self.dr - r_el
        invth_el = self.dtheta - th_el
        invph_el = self.dphi - ph_el

        r_lowr_el = (r_low + r_el/2) * r_el
        r_localinvr_el = (r_local + invr_el/2) * invr_el

        cos_th_low = np.cos(th_low)
        cos_th_local = np.cos(th_local)

        cos_th_low_r_low = r_low * cos_th_low
        cos_th_low_r_local = r_local * cos_th_low
        cos_th_local_r_low = r_low * cos_th_local
        cos_th_local_r_local = r_local * cos_th_local

        # sub-element volumes
        A1 = (self.R0 + cos_th_low_r_low)     * r_lowr_el      * th_el    #* ph_el
        A2 = (self.R0 + cos_th_low_r_local)   * r_localinvr_el * th_el    #* ph_el
        A3 = (self.R0 + cos_th_local_r_low)   * r_lowr_el      * invth_el #* ph_el
        A4 = (self.R0 + cos_th_local_r_local) * r_localinvr_el * invth_el #* ph_el
        A5 = (self.R0 + cos_th_low_r_low)     * r_lowr_el      * th_el    #* invph_el
        A6 = (self.R0 + cos_th_low_r_local)   * r_localinvr_el * th_el    #* invph_el
        A7 = (self.R0 + cos_th_local_r_low)   * r_lowr_el      * invth_el #* invph_el
        A8 = (self.R0 + cos_th_local_r_local) * r_localinvr_el * invth_el #* invph_el

        Areas = np.array([A1, A2, A3, A4, A5, A6, A7, A8])
        Areas[:4] *= ph_el
        Areas[4:] *= invph_el

        # indices of the 8 corner nodes of the cell
        ir_hi = rindex + 1
        ir_lo = rindex
        ith_hi = thindex
        ith_lo = thindex - 1
        iph_hi = phindex
        iph_lo = phindex - 1

        # indices of the 8 corner nodes of the cell
        index_array = np.array([[ir_hi, ith_hi, iph_hi], [ir_lo, ith_hi, iph_hi],
                    [ir_hi, ith_lo, iph_hi], [ir_lo, ith_lo, iph_hi],
                    [ir_hi, ith_hi, iph_lo], [ir_lo, ith_hi, iph_lo],
                    [ir_hi, ith_lo, iph_lo], [ir_lo, ith_lo, iph_lo]], dtype=np.int16)

        # B field vectors at the 8 corner nodes
        Bvecs = np.zeros((8, 3))
        Bvecs[:, 0] = self.Bx[index_array[:, 0], index_array[:, 1], index_array[:, 2]]
        Bvecs[:, 1] = self.By[index_array[:, 0], index_array[:, 1], index_array[:, 2]]
        Bvecs[:, 2] = self.Bz[index_array[:, 0], index_array[:, 1], index_array[:, 2]]

        # have to perform vector rotation if wrapping around in phi direction
        #if iph_lo < 0: Bvecs[4:] = self.rot_vecXYZ_byPHI( Bvecs[4:], -self.phi_max )
        if iph_hi == 0: Bvecs[4:] = self.rot_vecXYZ_byPHI( Bvecs[4:], -self.phi_max )

        # result is sum of B field vectors weighted with sub-element volumes
        vecXYZ = np.dot(Areas, Bvecs) / np.sum(Areas)

        # if mesh is defined with periodic symmetry, we perform a rotational transform based
        # on which 'period' of the mesh the point is located
        phi_rotation = ph_localN * self.phi_max  # angle of transform
        vecXYZ = self.rot_vecXYZ_byPHI(vecXYZ, phi_rotation)

        if self.errField: # non-periodic perturbative error field applied
            #vecXYZ *= self.att_mult
            vecXYZ += self.err_adder

        return vecXYZ, ph_localN

    def loadScalarField(self, file_path, period = np.array([0, 1, 5], dtype=np.int32), errField=False, att_mult=1.0):
        """
        This function loads a vector field as a 3-dimensional scalar array for each cartesian vector.
        The grid properties are assumed from the dimensions of the input arrays
        """
        # self.value: np.float64[:][:][:]

        val_= np.load(file_path)
        # transpose val_
        val_ = np.transpose(val_, (2, 1, 0))


        self.nr, self.ntheta, self.nphi = val_.shape
        self.periodicity = period
        self.att_mult = att_mult
        self.value = val_ * att_mult
        self.errField = errField

        print(f"self.value.shape: {self.value.shape}")
        #print(f"self.value: {self.value}")
        # r periodicity
        if self.periodicity[0]:
            self.r_max = self.a / self.periodicity[0]
            self.dr = self.r_max / self.nr
            self.r_min = self.dr
        else:
            self.r_max = self.a
            self.dr = self.r_max / (self.nr-1)
            self.r_min = 0.

        # theta periodicity
        if self.periodicity[1]:
            self.theta_max = (2*np.pi) / self.periodicity[1]
            self.dtheta = self.theta_max / self.ntheta
            self.theta_min = self.dtheta
        else:
            self.theta_max = (2*np.pi)
            self.dtheta = self.theta_max / (self.ntheta-1)
            self.theta_min = 0.

        # phi periodicity
        if self.periodicity[2]:
            self.phi_max = (2*np.pi) / self.periodicity[2]
            self.dphi = self.phi_max / self.nphi
            self.phi_min = self.dphi
        else:
            self.phi_max = (2*np.pi)
            self.dphi = self.phi_max / (self.nphi-1)
            self.phi_min = 0.

    def interpScalarField(self, point_XYZ, Cart=True):
        """
        Method to return the interpolated field values at a point defined in Cartesian coordinates
        Interpolation done via a weighted sum of field values at each node of the enclosing cell
        The weight function is calculated as the volume of the octant opposed to the node
        Get the location of the point in RTP coordinates,
        keep in domains:
        r:        0.0 -> r_max     (minor Radius)
        theta: dtheta -> theta_max (2pi/Nperiods)
        phi:     dphi -> phi_max   (2pi/Nperiods)
        """
        ## Sanitize input (or make sure we are passing torch tensors!)
        Npts = 1 #Npts = point_XYZ.shape[0]

        if Cart: point_RTP = XYZ_to_RTP(point_XYZ, self.R0) #.to(device)
        else: point_RTP = point_XYZ #.to(device)

        # periodic boundarys
        r_local  = point_RTP[0]
        th_local = np.remainder(point_RTP[1], self.theta_max) # keep theta within 0 and theta_max!
        ph_localN, ph_local = np.divmod(point_RTP[2], self.phi_max) # keep phi within 0 and phi_max!

        scalarVal = np.zeros([1,Npts], dtype=np.float64)
        rindex : np.int16
        thindex : np.int16
        phindex : np.int16

        # indices and local (within cell) values
        thindex, th_el = np.divmod(th_local, self.dtheta)
        phindex, ph_el = np.divmod(ph_local, self.dphi)
        rindex, r_el = np.divmod(r_local, self.dr)
        if r_local >= self.r_max:
            rindex = self.nr - 2

        r_low = rindex * self.dr
        th_low = (thindex+1) * self.dtheta

        invr_el = self.dr - r_el
        invth_el = self.dtheta - th_el
        invph_el = self.dphi - ph_el

        r_lowr_el = (r_low + r_el/2) * r_el
        r_localinvr_el = (r_local + invr_el/2) * invr_el

        cos_th_low = np.cos(th_low)
        cos_th_local = np.cos(th_local)

        cos_th_low_r_low = r_low * cos_th_low
        cos_th_low_r_local = r_local * cos_th_low
        cos_th_local_r_low = r_low * cos_th_local
        cos_th_local_r_local = r_local * cos_th_local

        # sub-element volumes
        A1 = (self.R0 + cos_th_low_r_low)     * r_lowr_el      * th_el    #* ph_el
        A2 = (self.R0 + cos_th_low_r_local)   * r_localinvr_el * th_el    #* ph_el
        A3 = (self.R0 + cos_th_local_r_low)   * r_lowr_el      * invth_el #* ph_el
        A4 = (self.R0 + cos_th_local_r_local) * r_localinvr_el * invth_el #* ph_el
        A5 = (self.R0 + cos_th_low_r_low)     * r_lowr_el      * th_el    #* invph_el
        A6 = (self.R0 + cos_th_low_r_local)   * r_localinvr_el * th_el    #* invph_el
        A7 = (self.R0 + cos_th_local_r_low)   * r_lowr_el      * invth_el #* invph_el
        A8 = (self.R0 + cos_th_local_r_local) * r_localinvr_el * invth_el #* invph_el

        Areas = np.array([A1, A2, A3, A4, A5, A6, A7, A8])
        Areas[:4] *= ph_el
        Areas[4:] *= invph_el

        # indices of the 8 corner nodes of the cell
        ir_hi = rindex + 1
        ir_lo = rindex
        ith_hi = thindex
        ith_lo = thindex - 1
        iph_hi = phindex
        iph_lo = phindex - 1

        # indices of the 8 corner nodes of the cell
        index_array = np.array([[ir_hi, ith_hi, iph_hi], [ir_lo, ith_hi, iph_hi],
                    [ir_hi, ith_lo, iph_hi], [ir_lo, ith_lo, iph_hi],
                    [ir_hi, ith_hi, iph_lo], [ir_lo, ith_hi, iph_lo],
                    [ir_hi, ith_lo, iph_lo], [ir_lo, ith_lo, iph_lo]], dtype=np.int16)

        # B field vectors at the 8 corner nodes
        nodeVals = np.zeros((8, 1))
        nodeVals[:, 0] = self.value[index_array[:, 0], index_array[:, 1], index_array[:, 2]]

        # result is sum of B field vectors weighted with sub-element volumes
        scalarVal = np.dot(Areas, nodeVals) / np.sum(Areas)

        return scalarVal, ph_localN
