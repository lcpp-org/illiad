"""Native Warp grids for the release's toroidal-volume interpolation.

Adapted from the post_ISLA Boris/SOL samplers. The device functions accept
finite queries and leave domain rejection and wall termination to callers.
"""

import numpy as np
import warp as wp

from . import load_field


_TAU = wp.constant(wp.float64(2.0 * np.pi))
_COORDINATE_ROUNDOFF = wp.constant(wp.float64(4.0 * np.finfo(np.float64).eps))
_Vec8d = wp.types.vector(length=8, dtype=wp.float64)


@wp.struct
class GridGeometry:
    nr: int
    ntheta: int
    nphi: int
    periods: int
    R0: wp.float64
    a: wp.float64
    dr: wp.float64
    dtheta: wp.float64
    dphi: wp.float64
    phi_max: wp.float64


@wp.struct
class VectorGrid:
    geometry: GridGeometry
    values: wp.array3d(dtype=wp.vec3d)
    addend: wp.vec3d


@wp.struct
class ScalarGrid:
    geometry: GridGeometry
    values: wp.array3d(dtype=wp.float64)


@wp.struct
class CornerWeights:
    upper: wp.vec3i
    lower: wp.vec3i
    sector: int
    volumes: _Vec8d


@wp.func
def minor_radius(x: wp.vec3d, R0: wp.float64):
    R = wp.length(wp.vec2d(x[0], x[1]))
    return wp.length(wp.vec2d(R - R0, x[2]))


@wp.func
def torus_contains(x: wp.vec3d, R0: wp.float64, a: wp.float64):
    """Strict interior of the circular vessel, as in the release wall check."""
    return minor_radius(x, R0) < a


@wp.func
def _wrap_angle(angle: wp.float64):
    if angle < wp.float64(0.0) or angle >= _TAU:
        angle = angle % _TAU
        if angle < wp.float64(0.0):
            angle = angle + _TAU
        if angle == _TAU:
            angle = wp.float64(0.0)
    return angle


@wp.func
def xyz_to_rtp(x: wp.vec3d, R0: wp.float64, expanded_radius: bool = False):
    """Return (minor radius, outboard-to-up theta, clockwise phi)."""
    R = wp.length(wp.vec2d(x[0], x[1]))
    dR = R - R0
    r = wp.length(wp.vec2d(dR, x[2]))
    if expanded_radius:
        # The fixed-step SOL sampler uses this form to select its radial cell.
        r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + R0 * R0 - wp.float64(2.0) * R0 * R
        r = wp.sqrt(wp.max(r2, wp.float64(0.0)))
    theta = wp.float64(0.0)
    if r > wp.float64(0.0):
        theta = _wrap_angle(wp.atan2(x[2], dR))
    phi = _wrap_angle(-wp.atan2(x[1], x[0]))
    return wp.vec3d(r, theta, phi)


@wp.func
def rtp_to_xyz(rtp: wp.vec3d, R0: wp.float64):
    r, theta, phi = rtp[0], rtp[1], rtp[2]
    R = R0 + r * wp.cos(theta)
    return wp.vec3d(R * wp.cos(phi), -R * wp.sin(phi), r * wp.sin(theta))


@wp.func
def rotate_z(v: wp.vec3d, angle: wp.float64):
    """Rotate a Cartesian vector counterclockwise about +Z."""
    c = wp.cos(angle)
    s = wp.sin(angle)
    return wp.vec3d(c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


@wp.func
def get_weights(g: GridGeometry, rtp: wp.vec3d, clamp_exterior: bool = False,
                remainder_at_wall: bool = False):
    """Eight opposing subcell volumes, with the radial index changing fastest.

    Pass a nonnegative minor radius. Theta is zero on the axis. At the wall
    the last radial cell has a full upper fraction. Beyond the wall, keep the
    radial remainder in that cell for NumPy/SOL trial steps, or select the
    TorchMesh outer-node rule with clamp_exterior=True. Fixed-step SOL retains
    the radial remainder at the wall itself.
    """
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    r = rtp[0]
    theta = zero
    if r > zero:
        theta = _wrap_angle(rtp[1])
    phi = _wrap_angle(rtp[2])
    sector = wp.min(int(wp.floor(phi / g.phi_max)), g.periods - 1)
    phi_local = phi - wp.float64(sector) * g.phi_max

    ir = g.nr - 2
    er = g.dr
    if r < g.a:
        ir = wp.min(int(wp.floor(r / g.dr)), g.nr - 2)
        er = wp.clamp(r - wp.float64(ir) * g.dr, zero, g.dr)
    elif not clamp_exterior and (r > g.a or remainder_at_wall):
        er = r % g.dr

    it = wp.min(int(wp.floor(theta / g.dtheta)), g.ntheta - 1)
    ip = wp.clamp(int(wp.floor(phi_local / g.dphi)), 0, g.nphi - 1)
    et = wp.clamp(theta - wp.float64(it) * g.dtheta, zero, g.dtheta)
    ep = wp.clamp(phi_local - wp.float64(ip) * g.dphi, zero, g.dphi)
    r_low = wp.float64(ir) * g.dr
    theta_high = wp.float64(it + 1) * g.dtheta

    # The prototype's opposing volumes, factored over the two phi widths.
    inv_er = g.dr - er
    inv_et = g.dtheta - et
    radial_high = (r_low + half * er) * er
    radial_low = (r + half * inv_er) * inv_er
    c_high = wp.cos(theta_high)
    c_local = wp.cos(theta)
    a1 = (g.R0 + r_low * c_high) * radial_high * et
    a2 = (g.R0 + r * c_high) * radial_low * et
    a3 = (g.R0 + r_low * c_local) * radial_high * inv_et
    a4 = (g.R0 + r * c_local) * radial_low * inv_et
    inv_ep = g.dphi - ep

    w = CornerWeights()
    w.upper = wp.vec3i(ir + 1, it, ip)
    w.lower = wp.vec3i(ir, (it - 1 + g.ntheta) % g.ntheta, (ip - 1 + g.nphi) % g.nphi)
    w.sector = sector
    w.volumes = _Vec8d(a1 * ep, a2 * ep, a3 * ep, a4 * ep,
                       a1 * inv_ep, a2 * inv_ep, a3 * inv_ep, a4 * inv_ep)
    return w


@wp.func
def _corner_indices(w: CornerWeights, corner: int):
    return wp.vec3i(w.upper[0] if corner % 2 == 0 else w.lower[0],
                    w.upper[1] if corner % 4 < 2 else w.lower[1],
                    w.upper[2] if corner < 4 else w.lower[2])


@wp.func
def interpolate_vector(grid: VectorGrid, w: CornerWeights):
    """Sample with weights computed for this grid's geometry."""
    value = wp.vec3d()
    total = wp.float64(0.0)
    periodic = grid.geometry.periods > 1
    for i in range(8):
        idx = _corner_indices(w, i)
        corner = grid.values[idx[0], idx[1], idx[2]]
        if i >= 4 and periodic and w.upper[2] == 0:
            corner = rotate_z(corner, grid.geometry.phi_max)
        value = value + corner * w.volumes[i]
        total = total + w.volumes[i]
    value = value / total
    if periodic:
        value = rotate_z(value, -wp.float64(w.sector) * grid.geometry.phi_max)
    return value + grid.addend


@wp.func
def full_torus_weights(g: GridGeometry, w: CornerWeights):
    """Remap sector-grid corners for aligned full-torus fields."""
    corners = CornerWeights()
    corners.upper = wp.vec3i(w.upper[0], w.upper[1], w.upper[2] + w.sector * g.nphi)
    nphi = g.nphi * g.periods
    lower_phi = (corners.upper[2] - 1 + nphi) % nphi
    corners.lower = wp.vec3i(w.lower[0], w.lower[1], lower_phi)
    corners.sector = 0
    corners.volumes = w.volumes
    return corners


@wp.func
def interpolate_scalar(grid: ScalarGrid, w: CornerWeights):
    """Sample with weights computed for this grid's geometry."""
    value = wp.float64(0.0)
    total = wp.float64(0.0)
    for i in range(8):
        idx = _corner_indices(w, i)
        value = value + grid.values[idx[0], idx[1], idx[2]] * w.volumes[i]
        total = total + w.volumes[i]
    return value / total


@wp.func
def _cartesian_weights(g: GridGeometry, x: wp.vec3d, clamp_exterior: bool):
    rtp = xyz_to_rtp(x, g.R0)
    tolerance = _COORDINATE_ROUNDOFF * g.R0
    # The coincident axis nodes use theta=0 even if XYZ roundoff perturbs R.
    if x[2] == wp.float64(0.0) and rtp[0] <= tolerance:
        rtp[0] = wp.float64(0.0)
    # Allow the same exterior wall roundoff as Mesh.evaluate.
    elif rtp[0] > g.a and rtp[0] - g.a <= tolerance:
        rtp[0] = g.a
    return get_weights(g, rtp, clamp_exterior)


@wp.func
def sample_vector(grid: VectorGrid, x: wp.vec3d, clamp_exterior: bool = False):
    """Sample at XYZ with axis/wall roundoff and get_weights' exterior rule."""
    return interpolate_vector(grid, _cartesian_weights(grid.geometry, x, clamp_exterior))


@wp.func
def sample_scalar(grid: ScalarGrid, x: wp.vec3d, clamp_exterior: bool = False):
    """Sample at XYZ with axis/wall roundoff and get_weights' exterior rule."""
    return interpolate_scalar(grid, _cartesian_weights(grid.geometry, x, clamp_exterior))


def _geometry(shape, R0, a, periods):
    nr, ntheta, nphi = shape
    if nr < 2 or min(ntheta, nphi) < 1:
        raise ValueError("grid requires nr >= 2, ntheta >= 1 and nphi >= 1")
    if not np.isfinite([R0, a]).all() or not R0 > a > 0:
        raise ValueError("geometry must satisfy R0 > a > 0")
    if isinstance(periods, (bool, np.bool_)) or not isinstance(periods, (int, np.integer)) or periods < 1:
        raise ValueError("periods must be a positive integer")
    g = GridGeometry()
    g.nr, g.ntheta, g.nphi = nr, ntheta, nphi
    g.periods = int(periods)
    g.R0, g.a = float(R0), float(a)
    g.dr = g.a / (nr - 1)
    g.dtheta = 2.0 * np.pi / ntheta
    g.phi_max = 2.0 * np.pi / periods
    g.dphi = g.phi_max / nphi
    return g


def _upload(values, dtype, device):
    if device is None:
        raise ValueError("select a Warp device explicitly")
    return wp.array(values, dtype=dtype, device=wp.get_device(device))


def make_grid(values, *, R0, a, periods, device, addend=(0.0, 0.0, 0.0)):
    """Upload scaled Cartesian (r, theta, phi, 3) vectors. Use periods=1 for E."""
    values = np.ascontiguousarray(values, dtype=np.float64)
    if values.ndim != 4 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("values must be finite with shape (nr, ntheta, nphi, 3)")
    addend = np.asarray(addend, dtype=np.float64)
    if addend.shape != (3,) or not np.isfinite(addend).all():
        raise ValueError("addend must be a finite Cartesian 3-vector")
    grid = VectorGrid()
    grid.geometry = _geometry(values.shape[:3], R0, a, periods)
    grid.values = _upload(values, wp.vec3d, device)
    grid.addend = wp.vec3d(*addend)
    return grid


@wp.kernel(enable_backward=False)
def _sample_xyz(grid: VectorGrid, points: wp.array(dtype=wp.vec3d), clamp_exterior: bool,
                vectors: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    rtp = xyz_to_rtp(points[i], grid.geometry.R0)
    vectors[i] = interpolate_vector(grid, get_weights(grid.geometry, rtp, clamp_exterior))


def sample_vectors(grid, points, *, clamp_exterior=False):
    """Evaluate a native vector grid at host Cartesian points shaped (N, 3)."""
    device = grid.values.device
    points = _upload(np.asarray(points, dtype=np.float64), wp.vec3d, device)
    vectors = wp.empty_like(points)
    wp.launch(_sample_xyz, len(points), inputs=[grid, points, clamp_exterior],
              outputs=[vectors], device=device)
    return vectors.numpy()


def make_density_grid(values, *, R0, a, device, scale=1.0):
    """Upload saved full-torus (phi, theta, r) density, scaled and floored at zero."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or not np.isfinite(values).all() or not np.isfinite(scale) or scale < 0:
        raise ValueError("density must be finite with shape (nphi, ntheta, nr) and a finite nonnegative scale")
    grid = ScalarGrid()
    grid.geometry = _geometry(values.shape[::-1], R0, a, 1)
    internal = np.multiply(values.transpose(2, 1, 0), scale, order="C")
    np.maximum(internal, 0.0, out=internal)
    if not np.isfinite(internal).all():
        raise ValueError("scaled density must be finite")
    grid.values = _upload(internal, wp.float64, device)
    return grid


def load_magnetic_grid(configuration, *, device):
    """Assemble calibrated bases with the release NumPy loader, then upload."""
    return upload_magnetic_grid(load_field(configuration), device=device)


def upload_magnetic_grid(mesh, *, device):
    """Upload an assembled NumPy mesh and its lab-frame error field."""
    period = mesh.periodicity
    if len(period) != 3 or tuple(period[:2]) != (0, 1) or period[2] < 1:
        raise ValueError("Warp magnetic grids require periodicity [0, 1, P] with P >= 1")
    return make_grid(np.stack((mesh.Bx, mesh.By, mesh.Bz), axis=-1),
                     R0=mesh.R0, a=mesh.a, periods=period[2], device=device,
                     addend=mesh.err_adder)
