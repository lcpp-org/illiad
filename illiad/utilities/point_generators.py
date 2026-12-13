import logging
import numpy as np
from illiad._plot_style import save_figure
from illiad.plotting import launch_plane_figure
from illiad.flux.fourier import fit_fourier_contour
from illiad.flux.straight_angle import basis
from illiad.particle import Ion
from .coordtrans import RTP_to_XYZ, RTP_XYZ_JAC, axisShift, align_z_to_vector
from .physical_constants import JOULES_PER_EV, KG_PER_AMU

def _filter_unique_poincare_pairs(thetas, radii):
    """Jointly filter nonfinite values and remove exact duplicate pairs."""
    thetas = np.asarray(thetas)
    radii = np.asarray(radii)
    if thetas.shape != radii.shape:
        raise ValueError(
            f"Poincare theta and radius arrays must have matching shapes; "
            f"got {thetas.shape} and {radii.shape}"
        )

    finite = np.isfinite(thetas) & np.isfinite(radii)
    finite_thetas = thetas[finite]
    finite_radii = radii[finite]
    pairs = np.column_stack((finite_thetas, finite_radii))

    if pairs.size:
        _, first_indices = np.unique(pairs, axis=0, return_index=True)
        keep_indices = np.sort(first_indices)
        finite_thetas = finite_thetas[keep_indices]
        finite_radii = finite_radii[keep_indices]

    nonfinite_count = int(thetas.size - np.count_nonzero(finite))
    duplicate_count = int(np.count_nonzero(finite) - finite_thetas.size)
    return finite_thetas, finite_radii, nonfinite_count, duplicate_count


def _straight_launch_angles(phase, coefficients, center):
    """Map straight phase to rays of the existing geometric launch contour."""
    modes = (len(coefficients) - 1) // 2

    def local_xy(angle):
        return (basis(angle, modes) @ coefficients - center).T

    x, z = local_xy(np.linspace(0, 2*np.pi, max(512, 64*modes) + 1))
    winding = np.unwrap(np.arctan2(z, x))
    turns = winding[-1] - winding[0]
    if (np.any(np.hypot(x, z) <= 1e-12) or not np.isclose(abs(turns), 2*np.pi)
            or np.any(np.sign(turns)*np.diff(winding) <= 0)):
        raise ValueError("chart must traverse each geometric launch ray once")
    x, z = local_xy(phase)
    return np.arctan2(z, x)


def generateSeedShells(drList, Ntheta, phi_array, lcfs_index, Bfield, genNormals=False,
                       Efield=None, *, surfaces, plot_dir, logger=None, fourier_settings=None,
                       straight_angle_coefficients=None):
    """
    Generates seed points on shells around the selected magnetic launch surface.

    Args:
        drList (list or np.ndarray): List of radial displacements from the launch surface for generating seed shells.
        Ntheta (int): Number of theta points to sample along the launch surface.
        phi_array (array-like): Array of toroidal angles (in degrees) at which to generate seed points.
        lcfs_index (int): Index of the launch surface in the original Poincare data.
        Bfield (object): Magnetic field object containing geometry and parameters (e.g., R0, a).
        genNormals (bool, optional): If True, generate normal vectors at seed points using Efield. Defaults to False.
        Efield (optional): A Cartesian sampler taking (N, 3) NumPy points and
            returning (N, 3) vectors, or a field exposing interpField.
            Required if genNormals is True.
        surfaces: Selected (theta, radius) samples in phi_array order.
        plot_dir: Destination for indexed launch-plane figures.
        straight_angle_coefficients: Optional accepted XY charts in phi_array order.

    Returns:
        tuple: A tuple containing:
            - seed_list (list): List of generated seed point coordinates in Cartesian (XYZ) space.
            - normals_list (list): List of normal vectors at each seed point (if genNormals is True), otherwise empty.
    """
    seed_list = []
    normals_list = []
    log = logger or logging.getLogger(__name__)
    log.info('Generating seed points for launch surface index %d', lcfs_index)

    for index, phi_gen_deg in enumerate(phi_array):
        th_in, r_in, _, _ = _filter_unique_poincare_pairs(*surfaces[index])

        phi_deg = float(phi_gen_deg)
        phi_rad = np.deg2rad(phi_deg)
        if not th_in.size:
            raise ValueError(f"No finite crossings on launch surface {lcfs_index} at {phi_deg} degrees")

        # Preserve the launch center: midpoint of the selected row's poloidal extents.
        th_in, r_in = th_in.astype(float, copy=False), r_in.astype(float, copy=False)
        x, z = r_in * np.cos(th_in), r_in * np.sin(th_in)
        cx, cz = (x.max() + x.min()) / 2, (z.max() + z.min()) / 2
        center_theta, center_r = np.arctan2(cz, cx), np.hypot(cx, cz)
        local = axisShift(th_in, r_in, center_theta, center_r)
        try:
            contour = fit_fourier_contour(*local, reject_conflicting_rays=True, **(fourier_settings or {}))
        except ValueError as exc:
            raise ValueError(f"Fourier launch surface {lcfs_index} at {phi_deg} degrees: {exc}") from exc
        log.info("Fourier launch surface %d at %g degrees: %d fitted modes",
                               lcfs_index, phi_deg, contour.modes)
        theta_evals = np.linspace(0, 2*np.pi, Ntheta, endpoint=False)
        if straight_angle_coefficients is not None:
            try:
                theta_evals = _straight_launch_angles(theta_evals, straight_angle_coefficients[index], (cx, cz))
            except ValueError as exc:
                raise ValueError(f"Straight-angle launch surface {lcfs_index} at {phi_deg:g} degrees: {exc}") from exc
        seedPts_0 = contour(theta_evals)
        derivs = contour.derivative(theta_evals)

        # Rotate the local tangent (dx/dθ, dz/dθ) outward to (dz/dθ, -dx/dθ).
        # Its dot product with the local radial unit vector is the positive fitted radius.
        c, s = np.cos(theta_evals), np.sin(theta_evals)
        nx = derivs * s + seedPts_0 * c
        nz = seedPts_0 * s - derivs * c
        length = np.hypot(nx, nz)
        nxu = np.divide(nx, length, out=np.zeros_like(nx), where=length > 0)
        nzu = np.divide(nz, length, out=np.zeros_like(nz), where=length > 0)
        # Rotate cross-section normal into XYZ at this phi (note sign convention matches RTP_to_XYZ)
        geom_normals = np.stack([
            nxu * np.cos(phi_rad),
            (-1.0) * nxu * np.sin(phi_rad),
            nzu,
        ], axis=1)

        output_ind     = np.zeros((Ntheta, 3))
        output_ind_geo = np.zeros((Ntheta, 3))
        output_ind_XYZ = np.zeros((Ntheta, 3))
        output_ind_normal = np.zeros((Ntheta, 3))
        shells = []
        outData = []
        outNormals = []
        n_invalid_normals = 0
        n_geom_fallback = 0
        n_default_fallback = 0

        for dr in drList:
            for i, theta in enumerate(theta_evals):
                # Historical shell convention: slope-scaled displacement along the local ray.
                adj_dr = dr * np.sqrt(1 + derivs[i]**2)
                seedPt = seedPts_0[i] + adj_dr

                # shift back to geometric axis
                output_ind_geo[i][:2] = axisShift(theta, seedPt, center_theta + np.pi, center_r)
                output_ind_geo[i][1] = min(Bfield.a, output_ind_geo[i][1])
                output_ind_geo[i][2] = phi_rad # keep phi constant for all points in this shell

                # convert rtp vector to xyz
                output_ind[i] = np.array([output_ind_geo[i][1], output_ind_geo[i][0], output_ind_geo[i][2]])
                output_ind_XYZ[i] = RTP_to_XYZ(output_ind[i], Bfield.R0)
            if genNormals:
                # Round the E-field query coordinates to the established launch precision.
                points = output_ind_XYZ.astype(np.float32)
                if callable(Efield):
                    vectors = Efield(points)
                else:
                    vectors = np.asarray(Efield.interpField(points, Cart=True)).T
                lengths = np.linalg.norm(vectors, axis=1)
                valid = np.isfinite(lengths) & (lengths > 0)
                output_ind_normal[valid] = vectors[valid] / lengths[valid, None]
                # Zero E has no direction. Use the launch surface normal wherever defined.
                geom_lengths = np.linalg.norm(geom_normals, axis=1)
                use_geom = ~valid & np.isfinite(geom_lengths) & (geom_lengths > 0)
                output_ind_normal[use_geom] = geom_normals[use_geom] / geom_lengths[use_geom, None]
                output_ind_normal[~(valid | use_geom)] = [0.0, 0.0, 1.0]
                n_invalid_normals += np.count_nonzero(~valid)
                n_geom_fallback += np.count_nonzero(use_geom)
                n_default_fallback += np.count_nonzero(~(valid | use_geom))

            shells.append(output_ind_geo[:, :2].copy())
            outData.extend(np.copy(output_ind_XYZ))
            if genNormals:
                outNormals.extend(np.copy(output_ind_normal))

        if genNormals:
            if n_invalid_normals > 0:
                log.warning(
                    f"Launch surface {lcfs_index}: {n_invalid_normals}/{Ntheta*len(drList)} seed-point normals were zero/invalid at phi={phi_deg} deg; "
                    f"using geometry fallback for {n_geom_fallback} and default [0,0,1] for {n_default_fallback}"
                )
        normal_rtp = None
        if genNormals and shells:
            # output_ind and output_ind_normal both describe the final shell.
            # The Jacobian takes the already reordered (rho, theta, phi) points.
            normal_rtp = np.array([RTP_XYZ_JAC(point, normal, form="xyz2rtp")
                                   for point, normal in zip(output_ind, output_ind_normal, strict=True)])

        theta_plot = np.linspace(0, 2*np.pi, 5000)
        fitted = axisShift(theta_plot, contour(theta_plot), center_theta + np.pi, center_r)
        plot_dir.mkdir(exist_ok=True)
        figure = launch_plane_figure((th_in, r_in), fitted, shells, normal_rtp, Bfield.a,
                                     phi_deg, lcfs_index, dr if shells else None)
        save_figure(figure, plot_dir / f"launch_plane_{index:04d}.png")

        seed_list.extend(outData)
        normals_list.extend(outNormals)

    log.info('FINISHED LOADING NUMPY DATA & GENERATING INIT. POSITIONS\n')
    return seed_list, normals_list


def generate_MB_velocities(N_particles, normals_list, ion_temp, ion_mass, nparticles_per_emitter=1, *, logger=None):
    """
    Generates initial velocities for particles following a Maxwell-Boltzmann energy distribution.

    The function samples cosine-weighted directions over the outward hemisphere and scales the
    velocities according to the specified ion temperature. The resulting velocity vectors are
    rotated to align with the provided surface normals.

    Args:
        N_particles (int): Number of particles to generate velocities for.
        normals_list (array-like): List or array of normal vectors to align velocities with.
        ion_temp (float): Ion temperature in eV.
        ion_mass (float): Ion mass in atomic mass units (amu).
        nparticles_per_emitter (int, optional): Number of particles per emitter. Defaults to 1.

    Returns:
        np.ndarray: Array of shape (N_particles, 3) containing the generated velocity vectors.
    """
    log = logger or logging.getLogger(__name__)
    log.info(f'GENERATING INITIAL VELOCITIES (MAXWELLIAN DIST., T={ion_temp}eV):')

    # Cosine-weighted hemispherical emission: p(mu) = 2*mu for
    # mu = cos(angle from the outward normal), so mu = sqrt(U).
    mu = np.sqrt(np.random.uniform(0, 1, N_particles))
    sin_angle = np.sqrt(1 - mu**2)
    azimuth = np.random.uniform(0, 2*np.pi, N_particles)
    x = sin_angle * np.cos(azimuth)
    y = sin_angle * np.sin(azimuth)
    z = mu
    velocity_array = np.stack([x, y, z], axis=1) # shape (N, 3)

    # GENERATE NORMAL DISTRIBUTION OF SPEEDS
    # Calculate the root mean square velocities
    v_rms1d = np.sqrt(JOULES_PER_EV * ion_temp / (ion_mass * KG_PER_AMU))
    initSpeeds = v_rms1d * np.sqrt(np.random.chisquare(df=3, size=N_particles))

    # APPLY INIT SPEEDS TO THE RANDOM UNIT VECTORS
    velocity_array *= initSpeeds[:, None]

    # ROTATE TO ALIGN POLE WITH NORMAL VECTOR
    n_bad_normals = 0
    for i, normal in enumerate(normals_list):
        normal = np.asarray(normal, dtype=np.float64)
        if normal.shape != (3,) or (not np.all(np.isfinite(normal))) or np.linalg.norm(normal) < 1e-15:
            Rotater = np.eye(3)
            n_bad_normals += 1
        else:
            Rotater = align_z_to_vector(normal)
        start_idx = i * nparticles_per_emitter
        end_idx = start_idx + nparticles_per_emitter
        velocity_array[start_idx:end_idx] = velocity_array[start_idx:end_idx] @ Rotater.T

    if n_bad_normals > 0:
        log.warning(
            f"generate_MB_velocities: {n_bad_normals}/{len(normals_list)} normals were zero/invalid; "
            "skipped rotation (used identity) for those emitters"
        )

    return velocity_array


def ionInitializer(initial_conditions, ion_properties, bfield, efield, *,
                   phi_deg, surfaces, plot_dir, logger=None, fourier_settings=None, straight_angle_coefficients=None):
    """Prepare emitter-major ions, (velocity, position) rows, and launch normals.

    V2 supplies its resolved angles and matching selected (theta, radius) surfaces.
    """

    mass, charge, temperature = ion_properties
    launch_index, nphi, ntheta, deltrs, nparticles_per_emitter = initial_conditions

    n_emitters = len(deltrs) * ntheta * nphi
    n_particles = n_emitters * nparticles_per_emitter
    seed_list, normals_list = generateSeedShells(
        deltrs, ntheta, phi_deg, launch_index, bfield,
        Efield=efield, genNormals=True, logger=logger, surfaces=surfaces, plot_dir=plot_dir,
        fourier_settings=fourier_settings, straight_angle_coefficients=straight_angle_coefficients)
    ## GENERATE INITIAL VELOCITIES
    initVel_array = generate_MB_velocities(N_particles=n_particles, normals_list=normals_list,
                                           ion_temp=temperature, ion_mass=mass,
                                           nparticles_per_emitter=nparticles_per_emitter, logger=logger)

    # Keep every particle-related array emitter-major:
    # (emitter, particle copy, coordinate) -> flattened particle dimension.
    seed_array = np.asarray(seed_list, dtype=np.float64)
    normal_array = np.asarray(normals_list, dtype=np.float64)
    position_by_emitter = np.repeat(seed_array[:, None, :], nparticles_per_emitter, axis=1)
    normal_by_emitter = np.repeat(normal_array[:, None, :], nparticles_per_emitter, axis=1)
    velocity_by_emitter = initVel_array.reshape(n_emitters, nparticles_per_emitter, 3)

    initial_positions = position_by_emitter.reshape(n_particles, 3)
    initial_normals = normal_by_emitter.reshape(n_particles, 3)
    initial_velocities = velocity_by_emitter.reshape(n_particles, 3)

    ion_list = [Ion(seed_pt, mass, charge) for seed_pt in initial_positions]
    initVelPos = np.hstack((initial_velocities, initial_positions))

    ## SET INITIAL STATES AND OUTPUT(?necessary?)
    for ion, v_0 in zip(ion_list, initial_velocities):
        ion.initVelocity(v_0)
        #ion.initOutput(DT, TMAX)

    return ion_list, initVelPos, initial_normals
