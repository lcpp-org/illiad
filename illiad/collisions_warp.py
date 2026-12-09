"""Release Langevin and Fokker–Planck updates for the Warp Boris push."""

import math

import warp as wp

from .mesh.warp_mesh import ScalarGrid


_TWO_OVER_SQRT_PI = wp.constant(wp.float64(2.0 / math.sqrt(math.pi)))
_PSI_SERIES_AT_ZERO = wp.constant(wp.float64(4.0 / (3.0 * math.sqrt(math.pi))))
_PSI_LINEAR = wp.constant(wp.float64(-3.0 / 5.0))
_PSI_QUADRATIC = wp.constant(wp.float64(3.0 / 14.0))


@wp.struct
class CollisionConfig:
    neutral: bool
    ion: bool
    n_gas: wp.float64
    neutral_velocity_variance: wp.float64
    thermal_speed: wp.float64
    drag_per_density: wp.float64
    diffusion_per_density: wp.float64
    constant_density: wp.float64
    has_density_grid: bool
    density_grid: ScalarGrid


@wp.func
def langevin(v: wp.vec3d, eta: wp.vec3d, c: CollisionConfig, dt: wp.float64):
    nu = c.n_gas * wp.float64(1e-19) * wp.length(v)
    alpha = wp.exp(-nu * dt)
    sigma = wp.sqrt(c.neutral_velocity_variance * (wp.float64(1.0) - alpha * alpha))
    return v * alpha + sigma * eta


@wp.func
def coulomb_fp_coefficients(speed: wp.float64, n_b: wp.float64, c: CollisionConfig):
    """Return drag, parallel and per-component transverse variance rates."""
    speed_ratio = speed / c.thermal_speed
    x = speed_ratio * speed_ratio
    exp_term = _TWO_OVER_SQRT_PI * wp.exp(-x)
    regular_psi = wp.float64(0.0)
    if x < wp.float64(1e-3):
        # Series for psi(x) / x**1.5, including its finite value at x=0.
        regular_psi = _PSI_SERIES_AT_ZERO * (wp.float64(1.0) + x * (
            _PSI_LINEAR + x * (_PSI_QUADRATIC - x / wp.float64(18.0))))
    else:
        root = wp.sqrt(x)
        regular_psi = (wp.erf(root) - root * exp_term) / (x * root)
    drag = (n_b * c.drag_per_density) * regular_psi
    diffusion_scale = n_b * c.diffusion_per_density
    parallel = diffusion_scale * regular_psi
    transverse = diffusion_scale * ((x - wp.float64(0.5)) * regular_psi + exp_term)
    return drag, parallel, transverse


@wp.func
def fokker_planck(v: wp.vec3d, eta: wp.vec3d, n_b: wp.float64, c: CollisionConfig, dt: wp.float64):
    """Advance in the stationary Maxwellian bath with a prescribed Gaussian vector."""
    speed = wp.length(v)
    drag, parallel, transverse = coulomb_fp_coefficients(speed, n_b, c)
    direction = wp.vec3d()
    if speed > wp.float64(0.0):
        direction = v / speed
    parallel_noise = wp.dot(eta, direction) * direction
    parallel_std = wp.sqrt(parallel * dt)
    transverse_std = wp.sqrt(transverse * dt)
    return (v - (drag * dt) * v + transverse_std * eta
            + (parallel_std - transverse_std) * parallel_noise)


@wp.func
def _normal3(state: wp.uint32):
    # The native generator returns float32. Promote draws for float64 physics.
    x = wp.float64(wp.randn(state))
    y = wp.float64(wp.randn(state))
    z = wp.float64(wp.randn(state))
    return wp.vec3d(x, y, z), state


@wp.func
def collide(v: wp.vec3d, n_b: wp.float64, c: CollisionConfig, dt: wp.float64, state: wp.uint32):
    if c.neutral:
        eta_neutral, state = _normal3(state)
        v = langevin(v, eta_neutral, c, dt)
    if c.ion:
        eta_ion, state = _normal3(state)
        v = fokker_planck(v, eta_ion, n_b, c, dt)
    return v, state


@wp.kernel(enable_backward=False)
def initialize_random_states(states: wp.array(dtype=wp.uint32), seed: int):
    particle = wp.tid()
    states[particle] = wp.rand_init(seed, particle)
