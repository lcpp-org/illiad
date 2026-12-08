"""Analytical and stochastic checks for the Maxwellian Coulomb operator."""

import math

import pytest
import torch
from scipy.special import gammainc

from illiad.collisions import Collisions, coulomb_factors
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


def coefficients(speed, n_b=N_B, *, dtype=torch.float64, **species):
    factors = coulomb_factors(**{**LEGACY_LI_HE, **species})
    return torch.stack(Collisions().coulomb_fp_coefficients(
        torch.as_tensor(speed, dtype=dtype), n_b, factors=factors))


@pytest.mark.parametrize("species", [LEGACY_LI_HE, {
    "m_a_kg": 3.016029 * KG_PER_AMU, "m_b_kg": 39.948 * KG_PER_AMU,
    "Z_a": 2, "Z_b": 3, "T_b_eV": 5.0,
}])
def test_finite_speed_coefficients(species):
    vb = math.sqrt(2 * JOULES_PER_EV * species["T_b_eV"] / species["m_b_kg"])
    speeds = [0.1 * vb, vb, 3 * vb]
    expected = torch.tensor([reference(r, N_B, **species) for r in speeds], dtype=torch.float64).T
    torch.testing.assert_close(coefficients(speeds, **species), expected, rtol=1e-12, atol=0)


def test_coulomb_species_scaling():
    r = 12_000
    base = coefficients(r)
    torch.testing.assert_close(coefficients(r, n_b=2 * N_B), 2 * base)
    torch.testing.assert_close(coefficients(r, Z_a=2), 4 * base)
    torch.testing.assert_close(coefficients(r, Z_b=2), 4 * base)
    torch.testing.assert_close(coefficients(r, n_b=N_B / 2, Z_b=2), 2 * base)
    mass_ratio = LEGACY_LI_HE["m_a_kg"] / LEGACY_LI_HE["m_b_kg"]
    doubled_mass = coefficients(r, m_a_kg=2 * LEGACY_LI_HE["m_a_kg"])
    torch.testing.assert_close(doubled_mass[1:], base[1:] / 4)
    torch.testing.assert_close(doubled_mass[0], base[0] / 4 * (1 + 2 * mass_ratio) / (1 + mass_ratio))
    species = {**LEGACY_LI_HE, "m_b_kg": 3.016029 * KG_PER_AMU}
    expected = base.new_tensor(reference(r, N_B, **species))
    torch.testing.assert_close(coefficients(r, **species), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("dtype,cutoff,rtol", [
    (torch.float64, 1e-3, 1e-12), (torch.float32, 0.04, 1e-5),
])
def test_origin_and_small_x_transition(dtype, cutoff, rtol):
    vb = coulomb_factors(**LEGACY_LI_HE).thermal_speed
    speeds = [vb * math.sqrt(x) for x in (0, 1e-26, 1e-8, cutoff * (1 - 1e-4),
                                         cutoff * (1 + 1e-4), 1)]
    drag, d0 = origin(N_B, **LEGACY_LI_HE)
    expected = torch.tensor([(drag, d0, d0)] + [reference(r, N_B, **LEGACY_LI_HE)
                                               for r in speeds[1:]], dtype=dtype)
    torch.testing.assert_close(coefficients(speeds, dtype=dtype).T, expected, rtol=rtol, atol=0)


def test_coulomb_update_with_prescribed_draw_and_flow(monkeypatch):
    model = Collisions()
    factors = coulomb_factors(**LEGACY_LI_HE)
    dt = 1e-8
    velocities = torch.tensor([[0, 0, 0], [1e-8, 0, 0], [0, -8000, 0], [4000, 8000, 2000],
                               [4000, 7000, 1000], [0, 0, 0]], dtype=torch.float64)
    flow = velocities.new_tensor([37, -200, 35])
    eta = velocities.new_tensor([0.75, -1.0, 1.5]).expand_as(velocities)
    density = velocities.new_tensor([N_B, N_B, N_B, N_B, 0, 0])
    monkeypatch.setattr(torch, "randn_like", lambda _: eta)
    update = model.fokker_planck(velocities, density, dt=dt, factors=factors)
    shifted = model.fokker_planck(velocities + flow, density, dt=dt, factors=factors, u_b=flow)
    torch.testing.assert_close(shifted - flow, update, rtol=0, atol=2e-12)
    assert torch.equal(shifted[4:], (velocities + flow)[4:])

    _, d0 = origin(N_B, **LEGACY_LI_HE)
    torch.testing.assert_close(update[0], math.sqrt(d0 * dt) * eta[0], rtol=1e-15, atol=0)
    for index in (1, 2, 3):
        w = velocities[index]
        r = w.norm().item()
        nu_s, d_par, d_perp = reference(r, N_B, **LEGACY_LI_HE)
        h = w / r
        projection = torch.outer(h, h)
        identity = torch.eye(3, dtype=w.dtype)
        root = math.sqrt(dt * d_par) * projection + math.sqrt(dt * d_perp) * (identity - projection)
        torch.testing.assert_close(update[index], (1 - nu_s * dt) * w + root @ eta[index],
                                   rtol=1e-13, atol=1e-12)

    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    assert torch.equal(model.fokker_planck(flow[None], N_B, dt=dt, factors=factors, u_b=flow), flow[None])


def test_exactly_comoving_ensemble_receives_diffusion():
    factors = coulomb_factors(**LEGACY_LI_HE)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(177)
        flow = torch.tensor([2000.0, -350.0, 90.0], dtype=torch.float64)
        velocity = flow.expand(32, -1)
        result = Collisions().fokker_planck(velocity, N_B, dt=1e-8, factors=factors, u_b=flow)
    assert torch.isfinite(result).all()
    assert ((result - flow).norm(dim=-1) > 0).all()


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
    torch.testing.assert_close(-nu_s * r, current, rtol=1e-9, atol=0)


@pytest.mark.parametrize("step_ratio", [0.01, 0.02])
def test_coulomb_thermal_relaxation(step_ratio):
    particles = 4096
    factors = coulomb_factors(**LEGACY_LI_HE)
    nu_s0, _ = origin(N_B, **LEGACY_LI_HE)
    sigma = math.sqrt(JOULES_PER_EV * LEGACY_LI_HE["T_b_eV"] / LEGACY_LI_HE["m_a_kg"])
    flow = torch.tensor([2000.0, -350.0, 90.0], dtype=torch.float64)
    model = Collisions()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(737)
        v = flow + 0.5 * sigma * torch.randn(particles, 3, dtype=torch.float64)
        for _ in range(round(20 / step_ratio)):
            v = model.fokker_planck(v, N_B, dt=step_ratio / nu_s0, factors=factors, u_b=flow)
    squared_speed = ((v - flow) / sigma).square().sum(dim=-1)
    assert float(squared_speed.mean() / 3) == pytest.approx(1.0, abs=4 * math.sqrt(2 / (3 * particles)))
    median_fraction = (squared_speed <= 2.365973884).double().mean()  # Median of chi-square(3).
    assert float(median_fraction) == pytest.approx(0.5, abs=4 * 0.5 / math.sqrt(particles))
