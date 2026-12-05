import numpy as np
import logging
from scipy.interpolate import splev, splrep, interp1d
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 10})
#plt.rcParams.update({'figure.autolayout':True})

from illiad.particle import Ion
from .coordtrans import RTP_to_XYZ, XYZ_to_RTP, RTP_XYZ_JAC, axisShift, align_z_to_vector

import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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


def generateSeedShells(drList, Ntheta, phi_array, lcfs_index, filename, Bfield, genNormals=False, Efield=None, outputHandler='simIO', *, surfaces=None):
    """
    Generates seed points on shells around the selected magnetic launch surface.

    Args:
        drList (list or np.ndarray): List of radial displacements from the launch surface for generating seed shells.
        Ntheta (int): Number of theta points to sample along the launch surface.
        phi_array (array-like): Array of toroidal angles (in degrees) at which to generate seed points.
        lcfs_index (int): Index of the launch surface in the original Poincare data.
        filename (str): Directory name for saving output data and plots.
        Bfield (object): Magnetic field object containing geometry and parameters (e.g., R0, a).
        genNormals (bool, optional): If True, generate normal vectors at seed points using Efield. Defaults to False.
        Efield (object, optional): Electric field object with interpField method for normal calculation. Required if genNormals is True.
        outputHandler (object, optional): Handler for logging, saving data, and figures. Defaults to 'simIO'.

    Returns:
        tuple: A tuple containing:
            - seed_list (list): List of generated seed point coordinates in Cartesian (XYZ) space.
            - normals_list (list): List of normal vectors at each seed point (if genNormals is True), otherwise empty.
    """
    seed_list = []
    normals_list = []
    if surfaces is None:
        outputHandler.createSubDir(filename)
    outputHandler.log.info('Generating seed points for launch surface index %d', lcfs_index)

    for index, phi_gen_deg in enumerate(phi_array):
        if surfaces is None:
            input_filename = 'Poincare_{:03.0f}.npy'.format(phi_gen_deg)
            surface = outputHandler.loadNumpyData(input_filename, subdir="Poincare", mmap_mode='r')[lcfs_index]
        else:
            surface = surfaces[index]
        th_in, r_in, _, _ = _filter_unique_poincare_pairs(*surface)

        phi_deg = float(phi_gen_deg)
        phi_rad = phi_gen_deg * np.pi / 180.
        th_size = th_in.size

        # find the centroid(?) by average positions
        x_in = np.empty(th_size)
        z_in = np.empty(th_size)
        for i, theta, in enumerate(th_in):
            x_in[i], y_in, z_in[i] = RTP_to_XYZ(np.array([r_in[i], theta, 0.]), Bfield.R0)

        x_avg = (np.max(x_in) + np.min(x_in))/2
        z_avg = (np.max(z_in) + np.min(z_in))/2
        XYZ_delta = np.array([x_avg, 0.0, z_avg])

        # shift origin of r, theta coords from geo center to magnetic axis, sort pts on theta
        RTP_delta = XYZ_to_RTP(XYZ_delta, Bfield.R0)[1::-1]
        RTP_delta_rev = np.copy(RTP_delta)
        RTP_delta_rev[0] += np.pi
        magCenterCoords = np.empty((th_size, 2))
        for i, theta, in enumerate(th_in):
            magCenterCoords[i] = axisShift(theta, r_in[i], *RTP_delta)
        sortedMagCenter = magCenterCoords[np.argsort(magCenterCoords[:,0])]

        # Append data to either end for pseudo-periodicity (smooth spline endpoints)
        theta_pts = sortedMagCenter.T[0]
        rad_pts = sortedMagCenter.T[1]
        append_length = int(th_size/2)
        th_A = np.copy(theta_pts[append_length:-1]) - 2*np.pi
        rad_A = np.copy(rad_pts[append_length:-1])
        th_B = np.copy(theta_pts[1:append_length]) + 2*np.pi
        rad_B = np.copy(rad_pts[1:append_length])

        theta_spl = np.concatenate((th_A, theta_pts, th_B))
        rad_spl = np.concatenate((rad_A, rad_pts, rad_B))

        ## SPLINING
        #fSurface_splineParms = splrep(theta_spl, rad_spl, s=1e-4, k=3, per=False, quiet=1)
        fSurface_splineParms = splrep(theta_spl, rad_spl, s=8e-6, k=3, per=False, quiet=1) # 's' from fluxTest4.py
        theta_evals = np.linspace(0, 2*np.pi*(1 - 1/Ntheta), Ntheta)
        seedPts_0 = splev(theta_evals, fSurface_splineParms)
        derivs =  splev(theta_evals, fSurface_splineParms, der=1)

        if not (np.isfinite(seedPts_0).all() and np.isfinite(derivs).all()):
            raise ValueError(f"Nonfinite launch surface spline on plane {phi_deg} degrees")

        # Geometry-based surface normals (fallback when E-field normals are zero/invalid).
        # The launch surface in the poloidal plane is parameterized by r(θ). In the cross-section (x,z):
        #   x(θ) = r cosθ, z(θ) = r sinθ
        # tangent t = d/dθ[x,z], normal n = [dz/dθ, -dx/dθ]. Choose outward via dot(n, e_r)>0.
        r0 = np.asarray(seedPts_0, dtype=np.float64)
        drdth = np.asarray(derivs, dtype=np.float64)
        th = np.asarray(theta_evals, dtype=np.float64)
        dx_dth = drdth * np.cos(th) - r0 * np.sin(th)
        dz_dth = drdth * np.sin(th) + r0 * np.cos(th)
        nx = dz_dth
        nz = -dx_dth
        # Enforce outward direction
        erx = np.cos(th)
        erz = np.sin(th)
        outward = (nx * erx + nz * erz) >= 0
        nx = np.where(outward, nx, -nx)
        nz = np.where(outward, nz, -nz)
        n2_norm = np.sqrt(nx * nx + nz * nz)
        # Avoid divide-by-zero; will be handled at point-use if still degenerate
        n2_norm = np.where(n2_norm > 0, n2_norm, 1.0)
        nxu = nx / n2_norm
        nzu = nz / n2_norm
        # Rotate cross-section normal into XYZ at this phi (note sign convention matches RTP_to_XYZ)
        geom_normals = np.stack([
            nxu * np.cos(phi_rad),
            (-1.0) * nxu * np.sin(phi_rad),
            nzu,
        ], axis=1)

        ## START FIGURE FOR PLOTTING
        fig = plt.figure()
        ax = fig.add_subplot(111, polar=True)

        ## PLOTTING THE SPLINE FIT
        thetaPlot = np.linspace(0., 2*np.pi, 5000)
        rPlot = splev(thetaPlot, fSurface_splineParms)
        geoCenterCoords = axisShift(thetaPlot, rPlot, *RTP_delta_rev)
        ax.plot(*geoCenterCoords, '-k', linewidth=0.8) # fitted spline curve

        output_ind     = np.zeros((Ntheta, 3))
        output_ind_geo = np.zeros((Ntheta, 3))
        output_ind_XYZ = np.zeros((Ntheta, 3))
        output_ind_normal = np.zeros((Ntheta, 3))
        plot_norm_rtp = np.zeros((Ntheta, 3))
        plot_norm_rtp_REF = np.zeros((Ntheta, 3))
        outData = []
        outNormals = []
        n_invalid_normals = 0
        n_geom_fallback = 0
        n_default_fallback = 0

        for dr in drList:
            for i, theta in enumerate(theta_evals):
                # scale delta-r to achieve uniform expansion normal to surface
                adj_dr = dr * np.sqrt(1 + derivs[i]**2)
                seedPt = seedPts_0[i] + adj_dr

                # shift back to geometric axis
                output_ind_geo[i][:2] = axisShift(theta, seedPt, *RTP_delta_rev)
                output_ind_geo[i][1] = min(Bfield.a, output_ind_geo[i][1])
                output_ind_geo[i][2] = phi_rad # keep phi constant for all points in this shell

                # convert rtp vector to xyz
                output_ind[i] = np.array([output_ind_geo[i][1], output_ind_geo[i][0], output_ind_geo[i][2]])
                output_ind_XYZ[i] = RTP_to_XYZ(output_ind[i], Bfield.R0)
            if genNormals:
                points = torch.as_tensor(output_ind_XYZ, dtype=torch.float32, device=device)
                vectors = Efield.interpField(points, Cart=True).T.cpu().numpy()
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

            ## PLOTTING THE SEED POINTS
            ax.plot(*output_ind_geo.T[:2], '--ok', linewidth=0.25, markersize=2)
            outData.extend(np.copy(output_ind_XYZ))
            if genNormals:
                outNormals.extend(np.copy(output_ind_normal))

        if genNormals:
            if n_invalid_normals > 0:
                outputHandler.log.warning(
                    f"{filename}: {n_invalid_normals}/{Ntheta*len(drList)} seed-point normals were zero/invalid at phi={phi_deg} deg; "
                    f"using geometry fallback for {n_geom_fallback} and default [0,0,1] for {n_default_fallback}"
                )
            # CONVERT NORMAL VECTORS TO RTP FOR PLOTTING
            for i in range(len(output_ind_normal)):
                plot_norm_rtp[i] = RTP_XYZ_JAC(output_ind_geo[i], output_ind_normal[i], form='xyz2rtp')



            # Plot semicircles with normal as pole
            semicircle_radius = 0.009  # Adjust size as needed
            n_circle_points = 12       # Number of points for smooth semicircle

            for i in range(len(output_ind_geo)):
                center_theta, center_r = output_ind_geo[i][:2]
                normal_theta_component, normal_r_component = plot_norm_rtp[i][:2]

                # Calculate normal direction angle in polar coordinates
                normal_direction = np.arctan2(normal_r_component, normal_theta_component)

                # Create semicircle oriented ±90° to the normal
                perp_angle = normal_direction #+ np.pi/2
                start_angle = perp_angle - np.pi/2
                end_angle = perp_angle + np.pi/2
                angle_range = np.linspace(start_angle, end_angle, n_circle_points)

                # Calculate semicircle points in Cartesian coordinates, then convert back
                x_circle = center_r * np.cos(center_theta) + semicircle_radius * np.cos(angle_range)
                y_circle = center_r * np.sin(center_theta) + semicircle_radius * np.sin(angle_range)

                # Convert back to polar
                r_circle = np.sqrt(x_circle**2 + y_circle**2)
                theta_circle = np.arctan2(y_circle, x_circle)
                theta_circle = theta_circle % (2 * np.pi) # Ensure positive theta values

                lcfsfit = interp1d(geoCenterCoords[0], geoCenterCoords[1], fill_value="extrapolate")
                r_lower = lcfsfit(theta_circle)

                # Filter out points outside the domain
                valid_points = (r_circle <= Bfield.a) & (r_circle >= 0)

                if np.any(valid_points):
                    ax.plot(theta_circle[valid_points], r_circle[valid_points], ':',
                            color='blue', linewidth=0.8, alpha=0.8)
                    ax.fill_between(theta_circle[valid_points], r_circle[valid_points], r_lower[valid_points], color='lightblue', alpha=0.8)

            ## PLOT NORMAL VECTORS
            ax.quiver(*output_ind_geo.T[:2], *plot_norm_rtp.T[:2],  color='blue', scale=18, width=0.004, angles='uv')


        ax.set_rmax(Bfield.a)
        ax.grid(linewidth = 0.25, linestyle=':', c='k')
        ax.set_thetagrids([0, 45, 90, 135, 180, 225, 270, 315],
                            labels=['Low\nField', '', '', '', 'High\nField', '', '', ''], fontsize=14)
        ax.tick_params(pad=10)
        ax.set_rgrids([0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175],
                        labels=[], angle=0, fontsize=4)
        #plt.title(r'$\phi$={:02.0f}$\degree$'.format(phi_deg), loc='left')
        plt.tight_layout()
        plot_name = (f"launch_plane_{index:04d}.png" if surfaces is not None else
                     filename+'/'+'InitConds_phi={:03.0f}.png'.format(phi_deg))
        outputHandler.saveFig(plot_name)
        plt.close()

        outArray = np.asarray(outData)
        if surfaces is None:
            outputHandler.saveNumpyData(outArray, filename)

        seed_list.extend(outArray)
        normals_list.extend(outNormals)

    outputHandler.log.info('FINISHED LOADING NUMPY DATA & GENERATING INIT. POSITIONS\n')
    return seed_list, normals_list


def generate_MB_velocities(N_particles, normals_list, ion_temp, ion_mass, nparticles_per_emitter=1, outputHandler='simIO'):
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
    outputHandler.log.info(f'GENERATING INITIAL VELOCITIES (MAXWELLIAN DIST., T={ion_temp}eV):')
    kg_per_amu = 1.660_539_068E-27
    kboltz = 1.602_176_634E-19 # Joules/eV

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
    v_rms1d = np.sqrt( kboltz*ion_temp / (ion_mass*kg_per_amu) )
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
        outputHandler.log.warning(
            f"generate_MB_velocities: {n_bad_normals}/{len(normals_list)} normals were zero/invalid; "
            "skipped rotation (used identity) for those emitters"
        )

    return velocity_array


def ionInitializer(initial_conditions, ion_properties, bfield, efield, outputHandler='simIO', *,
                   phi_deg=None, surfaces=None):
    """Prepare emitter-major ions, (velocity, position) rows, and launch normals.

    V2 supplies its resolved angles and matching selected (theta, radius) surfaces.
    """

    mass, charge, temperature = ion_properties
    launch_index, nphi, ntheta, deltrs, nparticles_per_emitter = initial_conditions

    n_emitters = len(deltrs) * ntheta * nphi
    n_particles = n_emitters * nparticles_per_emitter
    delimiter = '-'
    dr_String = delimiter.join(str(int(dr*1000)) for dr in deltrs)

    ## GENERATE INITIAL POSITIONS
    phiGen_arr = np.linspace(360.0 / nphi, 360.0, nphi) if phi_deg is None else phi_deg
    seed_list, normals_list =  generateSeedShells(deltrs, ntheta, phiGen_arr, launch_index, 'IonSeedPts_{}mm'.format(dr_String),
                                                    bfield, Efield=efield, genNormals=True, outputHandler=outputHandler, surfaces=surfaces)
    ## GENERATE INITIAL VELOCITIES
    initVel_array = generate_MB_velocities(N_particles=n_particles, normals_list=normals_list,
                                           ion_temp=temperature, ion_mass=mass,
                                           nparticles_per_emitter=nparticles_per_emitter, outputHandler=outputHandler)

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
