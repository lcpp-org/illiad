"""Analytical and stochastic checks for the Maxwellian Coulomb operator."""

import math

import numpy as np
import pytest
import warp as wp
from scipy.special import gammainc

from illiad.collisions import CollisionConfig, collide, coulomb_factors, coulomb_fp_coefficients, fokker_planck
from illiad.utilities.physical_constants import (
    ELEMENTARY_CHARGE, JOULES_PER_EV, KG_PER_AMU, VACUUM_PERMITTIVITY,
)


LEGACY_LI_HE = dict(m_a_kg=6.941 * KG_PER_AMU, m_b_kg=4.002602 * KG_PER_AMU,
                   T_b_eV=2.0, Z_a=1, Z_b=1)
N_B = 1e18


def prefactor(n_b, m_a_kg, Z_a, Z_b):
    qa, qb = Z_a * ELEMENTARY_CHARGE, Z_b * ELEMENTARY_CHARGE
    return 4 * math.pi * n_b * 10 * (qa * qb / (4 * math.pi * VACUUM_PERMITTIVITY * m_a_kg))**2


def reference(speed, n_b, *, m_a_kg, m_b_kg, T_b_eV, Z_a, Z_b):
    """Original NRL rates converted to conditional variance rates."""
    x = m_b_kg * speed**2 / (2 * JOULES_PER_EV * T_b_eV)
    psi = gammainc(1.5, x)
    derivative = 2 * math.sqrt(x / math.pi) * math.exp(-x)
    nu0 = prefactor(n_b, m_a_kg, Z_a, Z_b) / speed**3
    return ((1 + m_a_kg / m_b_kg) * psi * nu0,
            (psi / x) * nu0 * speed**2,
            ((1 - 0.5 / x) * psi + derivative) * nu0 * speed**2)


def origin(n_b, *, m_a_kg, m_b_kg, T_b_eV, Z_a, Z_b):
    vb = math.sqrt(2 * JOULES_PER_EV * T_b_eV / m_b_kg)
    d0 = 4 * prefactor(n_b, m_a_kg, Z_a, Z_b) / (3 * math.sqrt(math.pi) * vb)
    return (1 + m_a_kg / m_b_kg) * d0 / vb**2, d0


def collision_config(**species):
    factors = coulomb_factors(**{**LEGACY_LI_HE, **species})
    config = CollisionConfig()
    config.ion = True
    config.thermal_speed, config.drag_per_density, config.diffusion_per_density = factors
    return config


@wp.kernel
def _coefficients(speeds: wp.array(dtype=wp.float64), density: wp.float64, config: CollisionConfig,
                  rates: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    drag, parallel, transverse = coulomb_fp_coefficients(speeds[i], density, config)
    rates[i] = wp.vec3d(drag, parallel, transverse)


def coefficients(speed, n_b=N_B, **species):
    samples = wp.array(np.atleast_1d(speed), dtype=wp.float64, device="cpu")
    rates = wp.empty(len(samples), dtype=wp.vec3d, device="cpu")
    wp.launch(_coefficients, len(samples), [samples, n_b, collision_config(**species), rates], device="cpu")
    return rates.numpy()[0] if np.ndim(speed) == 0 else rates.numpy().T


@pytest.mark.parametrize("species", [LEGACY_LI_HE, {
    "m_a_kg": 3.016029 * KG_PER_AMU, "m_b_kg": 39.948 * KG_PER_AMU,
    "Z_a": 2, "Z_b": 3, "T_b_eV": 5.0,
}])
def test_finite_speed_coefficients(species):
    vb = math.sqrt(2 * JOULES_PER_EV * species["T_b_eV"] / species["m_b_kg"])
    speeds = [0.1 * vb, vb, 3 * vb]
    expected = np.array([reference(r, N_B, **species) for r in speeds]).T
    np.testing.assert_allclose(coefficients(speeds, **species), expected, rtol=1e-12, atol=0)


def test_coulomb_species_scaling():
    r = 12_000
    base = coefficients(r)
    np.testing.assert_allclose(coefficients(r, n_b=2 * N_B), 2 * base)
    np.testing.assert_allclose(coefficients(r, Z_a=2), 4 * base)
    np.testing.assert_allclose(coefficients(r, Z_b=2), 4 * base)
    np.testing.assert_allclose(coefficients(r, n_b=N_B / 2, Z_b=2), 2 * base)
    mass_ratio = LEGACY_LI_HE["m_a_kg"] / LEGACY_LI_HE["m_b_kg"]
    doubled_mass = coefficients(r, m_a_kg=2 * LEGACY_LI_HE["m_a_kg"])
    np.testing.assert_allclose(doubled_mass[1:], base[1:] / 4)
    np.testing.assert_allclose(doubled_mass[0], base[0] / 4 * (1 + 2 * mass_ratio) / (1 + mass_ratio))
    species = {**LEGACY_LI_HE, "m_b_kg": 3.016029 * KG_PER_AMU}
    expected = np.asarray(reference(r, N_B, **species))
    np.testing.assert_allclose(coefficients(r, **species), expected, rtol=1e-12, atol=0)


def test_origin_and_small_x_transition():
    drag, d0 = origin(N_B, **LEGACY_LI_HE)
    vb = coulomb_factors(**LEGACY_LI_HE).thermal_speed
    speeds = vb * np.sqrt([0.0, 1e-18, 0.99e-3, 1e-3, 1.01e-3])
    expected = np.array([(drag, d0, d0)] + [reference(v, N_B, **LEGACY_LI_HE) for v in speeds[1:]])
    np.testing.assert_allclose(coefficients(speeds).T, expected, rtol=1e-12, atol=0)


@wp.kernel
def _fixed_draw(velocity: wp.array(dtype=wp.vec3d), draws: wp.array(dtype=wp.vec3d),
                densities: wp.array(dtype=wp.float64), config: CollisionConfig, dt: wp.float64,
                output: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    output[i] = fokker_planck(velocity[i], draws[i], densities[i], config, dt)


def test_coulomb_update_with_prescribed_draw():
    dt = 2e-8
    velocities = np.array([[0, 0, 0], [1e-8, 0, 0], [0, -8000, 0], [4000, 8000, 2000],
                           [4000, 7000, 1000], [0, 0, 0]])
    eta = np.array([[0.5, -1, 2], [0, 2, 1], [1, -0.5, 0.4], [-1, 0.5, 0.1], [1, 2, 3], [0, 0, 0]])
    velocity = wp.array(velocities, dtype=wp.vec3d, device="cpu")
    draws = wp.array(eta, dtype=wp.vec3d, device="cpu")
    densities = wp.array([N_B]*4 + [0, N_B], dtype=wp.float64, device="cpu")
    output = wp.empty_like(velocity)
    wp.launch(_fixed_draw, len(velocity), [velocity, draws, densities, collision_config(), dt, output], device="cpu")
    update = output.numpy()
    np.testing.assert_array_equal(update[4:], velocities[4:])
    _, d0 = origin(N_B, **LEGACY_LI_HE)
    np.testing.assert_allclose(update[0], math.sqrt(d0 * dt) * eta[0], rtol=1e-15, atol=0)
    for index in (2, 3):
        w = velocities[index]
        r = np.linalg.norm(w)
        nu_s, d_par, d_perp = reference(r, N_B, **LEGACY_LI_HE)
        h = w / r
        projection = np.outer(h, h)
        root = math.sqrt(dt * d_par) * projection + math.sqrt(dt * d_perp) * (np.eye(3) - projection)
        np.testing.assert_allclose(update[index], (1 - nu_s * dt) * w + root @ eta[index],
                                   rtol=1e-13, atol=1e-12)


@wp.kernel
def _relax(velocity: wp.array(dtype=wp.vec3d), density: wp.float64, config: CollisionConfig,
           dt: wp.float64, steps: int, seed: int):
    i = wp.tid()
    state = wp.uint32(wp.rand_init(seed, i))
    v = velocity[i]
    for _ in range(steps):
        v, state = collide(v, density, config, dt, state)
    velocity[i] = v


def test_comoving_ensemble_receives_diffusion():
    velocity = wp.zeros(32, dtype=wp.vec3d, device="cpu")
    wp.launch(_relax, 32, [velocity, N_B, collision_config(), 1e-8, 1, 177], device="cpu")
    result = velocity.numpy()
    assert np.isfinite(result).all()
    assert (np.linalg.norm(result, axis=-1) > 0).all()


@pytest.mark.parametrize("speed_ratio", [0.1, 0.9, 1.7, 3.0])
def test_maxwellian_zero_probability_current(speed_ratio):
    factors = coulomb_factors(**LEGACY_LI_HE)
    r = factors.thermal_speed * speed_ratio
    step = 1e-5 * r
    derivative = (reference(r + step, N_B, **LEGACY_LI_HE)[1]
                  - reference(r - step, N_B, **LEGACY_LI_HE)[1]) / (2 * step)
    nu_s, d_parallel, d_perp = coefficients(r)
    theta_b = JOULES_PER_EV * LEGACY_LI_HE["T_b_eV"]
    current = 0.5 * (derivative + 2 * (d_parallel - d_perp) / r
                     - LEGACY_LI_HE["m_a_kg"] * r * d_parallel / theta_b)
    np.testing.assert_allclose(-nu_s * r, current, rtol=1e-9, atol=0)


@pytest.mark.parametrize("step_ratio", [0.01, 0.02])
def test_coulomb_thermal_relaxation(step_ratio):
    particles = 4096
    nu_s0, _ = origin(N_B, **LEGACY_LI_HE)
    sigma = math.sqrt(JOULES_PER_EV * LEGACY_LI_HE["T_b_eV"] / LEGACY_LI_HE["m_a_kg"])
    initial = 0.5 * sigma * np.random.default_rng(737).standard_normal((particles, 3))
    velocity = wp.array(initial, dtype=wp.vec3d, device="cpu")
    wp.launch(_relax, particles, [velocity, N_B, collision_config(), step_ratio / nu_s0,
                                  round(20 / step_ratio), 737], device="cpu")
    squared_speed = ((velocity.numpy() / sigma)**2).sum(axis=-1)
    assert float(squared_speed.mean() / 3) == pytest.approx(1.0, abs=4 * math.sqrt(2 / (3 * particles)))
    median_fraction = (squared_speed <= 2.365973884).mean()
    assert float(median_fraction) == pytest.approx(0.5, abs=4 * 0.5 / math.sqrt(particles))
