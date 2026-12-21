"""NumPy mesh with trilinear sampling in geometric (rho, theta, phi)."""

import os

import numpy as np

from .._hidra import MAGNETIC_PERIODICITY, RMAJOR_M, RMINOR_M
from .._hidra_calibration import (
    FITTED_ERROR_DIRECTION_DEG, FITTED_ERROR_MAGNITUDE_T, FITTED_ERROR_XYZ_T, horizontal_error_xyz,
)
from .._magnetic_basis import mesh_multiplier
from ..utilities.coordtrans import XYZ_to_RTP, XYZ_to_RTP_many


class Mesh:
    """
    Class to store the mesh data, properties, and interpolation methods

    The HIDRA grid includes both minor-radius endpoints. Poloidal nodes
    run from dtheta through 2*pi and clockwise toroidal nodes from dphi
    through the sector end. Vector components are stored in Cartesian form.
    """
    def __init__(self, R0=RMAJOR_M, a=RMINOR_M):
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

    def loadCartesianField(self, file_path, period = np.array(MAGNETIC_PERIODICITY, dtype=np.int32), coilCurrent=1.0, errField=False, att_mult='default_toroidal'):
        """Loads a vector field from a file and sets mesh properties.

        The function loads a 3D vector field from a .npy file and initializes the mesh grid properties
        based on the input array dimensions. The field arrays are assumed to be in Cartesian coordinates.

        Args:
            file_path: Cartesian field array or path to its .npy file.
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

    def addFieldPerturbation(self, file_path, coilCurrent=1.0, att_mult='default_helical'):
        """Adds a vector field perturbation from a file to the existing mesh field.

        The perturbation field is loaded from a file and added to the current mesh field.
        Array sizes must match the existing mesh dimensions, and periodicity is assumed to be the same.

        Args:
            file_path: Cartesian perturbation array or path to its .npy file.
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
        Cartesian components are interpolated trilinearly in (rho, theta, phi).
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

    def _cartesian_rtp(self, point):
        """Cap only exterior roundoff from XYZ conversion, as in evaluate."""
        rtp = XYZ_to_RTP(point, self.R0)
        if 0.0 < rtp[0] - self.r_max <= 4 * np.finfo(np.float64).eps * max(self.R0, self.r_max):
            rtp[0] = self.r_max
        return rtp

    def _cell_weights(self, rho, theta, phi):
        """Return corner indices, unnormalized trilinear weights and sector."""
        sector, local_phi = np.divmod(float(phi), self.phi_max)
        it, et = np.divmod(np.remainder(float(theta), self.theta_max), self.dtheta)
        ip, ep = np.divmod(local_phi, self.dphi)
        # A tiny negative angle can wrap to the period itself in FP64.
        if it >= self.ntheta:
            it, et = self.ntheta - 1, self.dtheta
        if ip >= self.nphi:
            ip, ep = self.nphi - 1, self.dphi

        rho = float(rho)
        ir, er = np.divmod(rho, self.dr)
        if rho > self.r_max:
            # Exterior trial points retain the remainder in the final cell.
            ir = self.nr - 2
        elif rho == self.r_max or ir >= self.nr - 1:
            ir, er = self.nr - 2, self.dr

        # Angular nodes start one step past zero, so -1 wraps to the end.
        # Order upper before lower, with radius changing fastest.
        indices = np.array([
            [ir + 1, ir, ir + 1, ir, ir + 1, ir, ir + 1, ir],
            [it, it, it - 1, it - 1, it, it, it - 1, it - 1],
            [ip, ip, ip, ip, ip - 1, ip - 1, ip - 1, ip - 1],
        ], dtype=np.intp)
        inv_er, inv_et, inv_ep = self.dr - er, self.dtheta - et, self.dphi - ep
        a1, a2, a3, a4 = er * et, inv_er * et, er * inv_et, inv_er * inv_et
        weights = np.array([a1 * ep, a2 * ep, a3 * ep, a4 * ep,
                            a1 * inv_ep, a2 * inv_ep, a3 * inv_ep, a4 * inv_ep])
        return tuple(indices), weights, sector

    def interpField(self, point_XYZ, Cart=True):
        """Sample a Cartesian vector at one XYZ or (Cart=False) RTP point.

        Return the laboratory vector and the toroidal sector index.
        """
        point_RTP = self._cartesian_rtp(point_XYZ) if Cart else point_XYZ
        rho = point_RTP[0]
        if rho < 0.0:
            rho = -rho
            point_RTP[1] += np.pi

        indices, weights, sector = self._cell_weights(rho, point_RTP[1], point_RTP[2])
        vectors = np.column_stack((self.Bx[indices], self.By[indices], self.Bz[indices]))
        if indices[2][0] == 0:
            # Bring the previous sector's last plane into the local frame.
            vectors[4:] = self.rot_vecXYZ_byPHI(vectors[4:], -self.phi_max)
        local = np.dot(weights, vectors) / weights.sum()
        vector = self.rot_vecXYZ_byPHI(local, sector * self.phi_max)
        if self.errField:
            vector += self.err_adder
        return vector, sector

    def loadScalarField(self, file_path, period = np.array(MAGNETIC_PERIODICITY, dtype=np.int32), errField=False, att_mult=1.0):
        """Load a scalar grid saved in (phi, theta, rho) order."""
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
        """Return a one-element scalar array and sector for one XYZ or RTP point."""
        point_RTP = self._cartesian_rtp(point_XYZ) if Cart else point_XYZ
        indices, weights, sector = self._cell_weights(*point_RTP[:3])
        return np.dot(weights, self.value[indices][:, None]) / weights.sum(), sector
