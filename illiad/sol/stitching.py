"""Shared geometry and attenuation helpers for SOL profile stitching."""

from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .crossings import (
    TRACE_LCFS_INDEX_FILENAME,
    TRACE_SPINS_FILENAME,
    TRACE_VESSEL_RADIUS_FILENAME,
)

# Shared coordinate-file contract for the regular (phi, theta, rho) grid.
RHO_FILENAME = "rho_grid_m.npy"
THETA_FILENAME = "theta_grid_rad.npy"
PHI_FILENAME = "phi_grid_deg.npy"

__all__ = [
    "PHI_FILENAME",
    "RHO_FILENAME",
    "THETA_FILENAME",
    "bridge_connection_length_paths",
    "construct_path_attenuation",
    "evaluate_exterior_profile",
    "make_grid",
    "nearest_coordinate_index",
    "outward_normals",
    "resample_closed_curve",
    "smoothstep",
    "surface_profile_slope",
    "validate_regular_grid_contract",
    "validate_trace_metadata",
    "wall_distance",
    "xz_to_theta_rho",
]


def _load_scalar(path, description):
    values = np.asarray(np.load(path))
    if values.size != 1:
        raise ValueError(f"{description} must contain exactly one value: {path}")
    return values.reshape(()).item()


def validate_regular_grid_contract(rho, theta, phi_deg, vessel_radius):
    """Validate the flux-compatible regular coordinate convention."""
    for values, name in (
        (rho, RHO_FILENAME),
        (theta, THETA_FILENAME),
        (phi_deg, PHI_FILENAME),
    ):
        if (
            values.ndim != 1
            or not values.size
            or not np.all(np.isfinite(values))
        ):
            raise ValueError(f"{name} must be a nonempty finite vector.")
    if not np.isclose(rho[0], 0.0, rtol=0.0, atol=1.0e-12):
        raise ValueError("The stitched field requires rho_grid_m.npy to start at 0.")
    if not np.isclose(rho[-1], vessel_radius, rtol=0.0, atol=1.0e-12):
        raise ValueError(
            "The vessel radius must equal the outermost rho grid node."
        )
    expected_rho = np.linspace(rho[0], rho[-1], rho.size)
    expected_theta = np.linspace(
        2.0 * np.pi / theta.size,
        2.0 * np.pi,
        theta.size,
    )
    expected_phi = np.linspace(
        360.0 / phi_deg.size,
        360.0,
        phi_deg.size,
    )
    if not np.allclose(rho, expected_rho, rtol=0.0, atol=1.0e-12):
        raise ValueError("rho_grid_m.npy must be uniformly spaced.")
    if not np.allclose(theta, expected_theta, rtol=0.0, atol=1.0e-12):
        raise ValueError(
            "theta_grid_rad.npy does not follow the periodic ILLIAD node grid."
        )
    if not np.allclose(phi_deg, expected_phi, rtol=0.0, atol=1.0e-10):
        raise ValueError(
            "phi_grid_deg.npy does not follow the periodic ILLIAD plane grid."
        )


def validate_trace_metadata(
    sol_data_dir,
    *,
    lcfs_index,
    vessel_radius_m,
    major_radius_m,
):
    """Compare optional trace provenance with the selected stitcher inputs."""
    sol_data_dir = Path(sol_data_dir)
    checked = {}
    checks = (
        (
            TRACE_LCFS_INDEX_FILENAME,
            "LCFS index",
            int(lcfs_index),
            lambda actual, expected: (
                not isinstance(actual, bool)
                and np.isfinite(actual)
                and int(actual) == actual
                and int(actual) == expected
            ),
        ),
        (
            TRACE_VESSEL_RADIUS_FILENAME,
            "vessel radius",
            float(vessel_radius_m),
            lambda actual, expected: np.isclose(
                float(actual), expected, rtol=0.0, atol=1.0e-12
            ),
        ),
        (
            "major_radius_m.npy",
            "major radius",
            float(major_radius_m),
            lambda actual, expected: np.isclose(
                float(actual), expected, rtol=0.0, atol=1.0e-12
            ),
        ),
    )
    for filename, description, expected, matches in checks:
        path = sol_data_dir / filename
        if not path.is_file():
            continue
        actual = _load_scalar(path, description)
        if not matches(actual, expected):
            raise ValueError(
                f"Trace {description} {actual!r} does not match the selected "
                f"stitcher value {expected!r}: {path}"
            )
        checked[description] = actual

    spins_path = sol_data_dir / TRACE_SPINS_FILENAME
    if spins_path.is_file():
        spins = _load_scalar(spins_path, "trace spin count")
        if isinstance(spins, bool) or int(spins) != spins or int(spins) <= 0:
            raise ValueError(f"Invalid trace spin count in {spins_path}.")
        checked["trace spin count"] = int(spins)
    return checked


def make_grid(rho, theta):
    grid_theta, grid_rho = np.meshgrid(theta, rho, indexing="ij")
    grid_x = grid_rho * np.cos(grid_theta)
    grid_z = grid_rho * np.sin(grid_theta)
    grid_points = np.column_stack((grid_x.ravel(), grid_z.ravel()))
    return grid_rho, grid_x, grid_z, grid_points

def resample_closed_curve(vertices, point_count):
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError("An LCFS boundary requires at least three x-z points.")
    if np.allclose(vertices[0], vertices[-1]):
        vertices = vertices[:-1]

    closed = np.vstack((vertices, vertices[0]))
    segment_length = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    keep_segment = segment_length > 0.0
    if np.count_nonzero(keep_segment) < 3:
        raise ValueError("LCFS boundary has fewer than three unique points.")

    kept_vertices = closed[:-1][keep_segment]
    closed = np.vstack((kept_vertices, kept_vertices[0]))
    segment_length = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_length)))
    target = np.linspace(0.0, cumulative[-1], point_count, endpoint=False)
    return np.column_stack( (np.interp(target, cumulative, closed[:, 0]), np.interp(target, cumulative, closed[:, 1])) )

def outward_normals(boundary):
    tangent = np.roll(boundary, -1, axis=0) - np.roll(boundary, 1, axis=0)
    tangent_norm = np.linalg.norm(tangent, axis=1)
    if np.any(tangent_norm == 0.0):
        raise ValueError("Cannot construct normals from repeated LCFS points.")
    tangent = tangent / tangent_norm[:, None]

    signed_area = 0.5 * np.sum(boundary[:, 0] * np.roll(boundary[:, 1], -1) - boundary[:, 1] * np.roll(boundary[:, 0], -1))
    if signed_area > 0.0:
        normals = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    else:
        normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    return normals

def xz_to_theta_rho(points):
    return np.column_stack(( np.mod(np.arctan2(points[:, 1], points[:, 0]), 2.0 * np.pi), np.linalg.norm(points, axis=1)) )

def wall_distance(origins, directions, vessel_radius):
    origin_dot_direction = np.sum(origins * directions, axis=1)
    discriminant = ( origin_dot_direction**2 + vessel_radius**2 - np.sum(origins**2, axis=1))
    if np.any(discriminant < -1e-12):
        raise ValueError("An LCFS mapping ray does not intersect the vessel.")

    distance = -origin_dot_direction + np.sqrt(np.maximum(discriminant, 0.0))
    if np.any(distance <= 0.0):
        raise ValueError("An outward LCFS mapping ray misses the vessel wall.")

    return distance

def surface_profile_slope(profile_interpolator, boundary, normals, *, derivative_step, smoothing_sigma):

    step = derivative_step
    inward_one = boundary - step * normals
    #inward_two = boundary - 2.0 * step * normals
    inward_two = inward_one - step * normals
    profile_one = profile_interpolator(xz_to_theta_rho(inward_one))
    profile_two = profile_interpolator(xz_to_theta_rho(inward_two))
    if not np.all(np.isfinite(profile_one)) or not np.all(np.isfinite(profile_two)):
        raise ValueError("Could not evaluate the nField on both inward derivative shells.")

    # psi_in(LCFS) = 0 is imposed analytically.  This is the positive inward
    # slope -d(psi_in)/dn_out from a second-order one-sided derivative.
    slope = (4.0 * profile_one - profile_two) / (2.0 * step)
    if smoothing_sigma > 0.0:
        slope = gaussian_filter1d(slope, smoothing_sigma, mode="wrap")

    if not np.all(np.isfinite(slope)) or np.any(slope <= 0.0):
        bad_count = int(np.count_nonzero(~np.isfinite(slope) | (slope <= 0.0)))
        raise ValueError(f"Derived nonpositive LCFS nField slope at {bad_count} surface points. Verify that the selected LCFS matches the nField.")

    return slope, profile_one, profile_two

def smoothstep(values):
    values = np.clip(values, 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)

def bridge_connection_length_paths(raw_paths, path_distance, l_parallel_0):
    """Join L_parallel_0 to the first valid exterior sample on every path."""
    # sanitize the inputs, and set points on LCFS to False
    valid = np.isfinite(raw_paths) & (raw_paths > 0.0)
    valid[:, 0] = False
    if np.any(~np.any(valid, axis=1)):
        count = int(np.count_nonzero(~np.any(valid, axis=1)))
        raise ValueError(f"No positive exterior connection length was found on {count} LCFS-to-wall paths.")

    first_valid = np.argmax(valid, axis=1)
    row_index = np.arange(raw_paths.shape[0])
    first_value = np.minimum(raw_paths[row_index, first_valid], l_parallel_0)
    first_distance = path_distance[row_index, first_valid]

    fraction = np.divide(path_distance, first_distance[:, None], out=np.ones_like(path_distance), where=first_distance[:, None] > 0.0)

    bridged = l_parallel_0 + (first_value[:, None] - l_parallel_0) * smoothstep(fraction)
    after_bridge = np.arange(raw_paths.shape[1])[None, :] > first_valid[:, None]
    bridged[after_bridge] = raw_paths[after_bridge]
    bridged[:, 0] = l_parallel_0

    # The regular field should only be missing next to its own LCFS mask.  If
    # isolated invalid cells remain farther out, interpolate them along the
    # same physical mapping path rather than across neighboring paths.
    invalid_after = after_bridge & (~np.isfinite(bridged) | (bridged <= 0.0))
    for row in np.flatnonzero(np.any(invalid_after, axis=1)):
        good = np.isfinite(bridged[row]) & (bridged[row] > 0.0)
        bridged[row, ~good] = np.interp(path_distance[row, ~good], path_distance[row, good], bridged[row, good])

    bridged = np.minimum(bridged, l_parallel_0)
    if not np.all(np.isfinite(bridged)) or np.any(bridged <= 0.0):
        raise ValueError("Bridged connection-length paths are not positive.")

    return bridged, first_distance

def construct_path_attenuation(sol_plane, profile_plane, theta, rho, boundary, normals,
                               vessel_radius, l_parallel_0,
                               core_difference, exterior_difference, sol_beta, *,
                               path_samples, derivative_step, smoothing_sigma,
                               lambda_min, lambda_max):

    ## GET INTERIOR SLOPE, CALCULATE LAMBDA AT LCFS
    theta_extended = np.concatenate( ([theta[-1] - 2.0 * np.pi], theta, [theta[0] + 2.0 * np.pi]) )
    profile_extended = np.concatenate( (profile_plane[-1:, :], profile_plane, profile_plane[:1, :]), axis=0 )
    profile_interpolator = RegularGridInterpolator( (theta_extended, rho), profile_extended, bounds_error=False, fill_value=np.nan, )
    slope, profile_one, profile_two = surface_profile_slope( profile_interpolator, boundary, normals,
                                                            derivative_step=derivative_step, smoothing_sigma=smoothing_sigma)
    lambda_0 = exterior_difference / (core_difference * slope)

    ## CREATE GRID OF L_PARALLEL AT EVERY SAMPLE POINT FOR EVERY LCFS RAY
    path_wall_distance = wall_distance(boundary, normals, vessel_radius)
    path_fraction = np.linspace(0.0, 1.0, path_samples)
    path_distance = path_wall_distance[:, None] * path_fraction[None, :]
    path_points = boundary[:, None, :] + (path_distance[:, :, None] * normals[:, None, :])
    sol_array = np.asarray(sol_plane, dtype=np.float64)
    sol_extended = np.concatenate( (sol_array[-1:, :], sol_array, sol_array[:1, :]), axis=0 )
    sol_interpolator = RegularGridInterpolator( (theta_extended, rho), sol_extended, bounds_error=False, fill_value=np.nan, )
    raw_connection = sol_interpolator(xz_to_theta_rho(path_points.reshape(-1, 2))).reshape(path_distance.shape)


    connection, bridge_width = bridge_connection_length_paths(raw_connection, path_distance, l_parallel_0)
    scale_length = lambda_0[:, None] * (connection / l_parallel_0) ** sol_beta

    if lambda_min is not None:
        scale_length = np.maximum(scale_length, lambda_min)
    if lambda_max is not None:
        scale_length = np.minimum(scale_length, lambda_max)
    if not np.all(np.isfinite(scale_length)) or np.any(scale_length <= 0.0):
        raise ValueError("Profile scale lengths are not positive and finite.")

    inverse_lambda = 1.0 / scale_length
    increments = 0.5 * (inverse_lambda[:, 1:] + inverse_lambda[:, :-1]) * np.diff(path_distance, axis=1)

    chi = np.zeros_like(scale_length)
    chi[:, 1:] = np.cumsum(increments, axis=1)
    if not np.all(np.isfinite(chi)) or np.any(chi[:, -1] <= 0.0):
        raise ValueError("Attenuation integrals are not positive and finite.")

    diagnostics = {
        "slope": slope,
        "profile_one": profile_one,
        "profile_two": profile_two,
        "lambda_0": lambda_0,
        "lambda_min": np.min(scale_length, axis=1),
        "lambda_max": np.max(scale_length, axis=1),
        "path_wall_distance": path_wall_distance,
        "bridge_width": bridge_width,
        "chi_wall": chi[:, -1],
    }
    return chi, diagnostics

def evaluate_exterior_profile(exterior_points, lcfs_points, normals,
                              chi, vessel_radius,
                              outer_value, profile_difference, *, tree_workers):

    # find nearest lcfs point to each exterior point and calc distance
    tree = cKDTree(lcfs_points)
    _, surface_index = tree.query(exterior_points, workers=tree_workers)
    origins = lcfs_points[surface_index]
    displacement = exterior_points - origins
    distance = np.linalg.norm(displacement, axis=1)
    if np.any(distance == 0.0):
        directions = normals[surface_index].copy()
        directions[distance > 0.0] = (displacement[distance > 0.0] / distance[distance > 0.0, None])
    else:
        directions = displacement / distance[:, None]

    # A mesh point extremely close to the LCFS can select a neighboring
    # resampled vertex whose point-to-vertex vector has a tiny inward normal
    # projection.  Its physical mapping is the vertex normal; use that limit
    # instead of rejecting an otherwise valid plane.
    outward_projection = np.sum(directions * normals[surface_index], axis=1)
    nonoutward = outward_projection <= 0.0
    directions[nonoutward] = normals[surface_index[nonoutward]]

    # fractional distance to wall at each exterior point
    target_wall_distance = wall_distance(origins, directions, vessel_radius)
    target_fraction = np.clip(distance / target_wall_distance, 0.0, 1.0)

    # linearly interpolate chi from path sample points to exterior points
    path_samples = chi.shape[1]
    sample_position = target_fraction * (path_samples - 1)
    lower = np.floor(sample_position).astype(np.int64)
    upper = np.minimum(lower + 1, path_samples - 1)
    weight = sample_position - lower
    chi_target = ( (1.0 - weight) * chi[surface_index, lower] + weight * chi[surface_index, upper])
    chi_wall = chi[surface_index, -1]

    exp_target = np.exp(-np.minimum(chi_target, 745.0))
    exp_wall = np.exp(-np.minimum(chi_wall, 745.0))
    denominator = -np.expm1(-chi_wall)
    if np.any(denominator <= 0.0):
        raise ValueError("A wall attenuation denominator is nonpositive.")
    profile = outer_value + profile_difference * (exp_target - exp_wall) / denominator

    return profile


def nearest_coordinate_index(coordinates, target, name):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    index = int(np.argmin(np.abs(coordinates - target)))
    if coordinates.size > 1:
        tolerance = 0.5 * np.min(np.diff(coordinates)) + 1e-12
    else:
        tolerance = 1e-12
    if abs(coordinates[index] - target) > tolerance:
        raise ValueError(f"Requested {name}={target:g} is not represented by the grid.")
    return index
