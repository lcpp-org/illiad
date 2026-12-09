"""Transport stage lifecycle and field handoffs on small indexed circular surfaces."""

import json
import subprocess

import numpy as np
import pytest
import torch

from illiad.config import resolve_config
from illiad.manifest import read_manifest, start_stage
from illiad.mesh import TorchMesh
from illiad.poincare_io import PHI_FILENAME, plane_path
from illiad import boris
from illiad.workflows import flux, transport
from illiad.utilities.physical_constants import ELEMENTARY_CHARGE, JOULES_PER_EV, KG_PER_AMU, ELECTRON_MASS_KG


def resolve(root, stage, **config):
    path = root / f"{stage}.json"
    path.write_text(json.dumps(config))
    return resolve_config(path, stage, root)


@pytest.fixture
def magnetic(tmp_path):
    shape = (3, 4, 6, 2)
    tor = np.zeros(shape)
    phi = np.arange(1, 3)*2*np.pi/10
    tor[0], tor[1] = -np.sin(phi), -np.cos(phi)
    np.save(tmp_path / "tor.npy", tor)
    np.save(tmp_path / "hel.npy", tor * 0.25)
    cfg = resolve(tmp_path, "magnetic", ANALYSIS={"NAME": "torus"}, SAMPLING={"NLINES": 4, "NPLANES": 4},
                  MAGNETIC={"FIELD_FILE_TOR": "tor.npy", "FIELD_FILE_HEL": "hel.npy",
                            "CONFIG_HEL": "reverse_helical", "CURRENT_TOR": 1.2, "ENABLE_ERRFIELD": True})
    theta = np.arange(32)*2*np.pi/32
    angles = cfg.configuration["SAMPLING"]["PHI_DEG"]
    with start_stage(cfg.paths, cfg.configuration) as run:
        np.save(cfg.paths.data / PHI_FILENAME, angles)
        for i in range(4):
            radii = np.array([0.15, 0.10 + i*0.002, 0.045, 0.0])[:, None] * np.ones_like(theta)
            np.save(plane_path(cfg.paths.data, i), np.stack((np.broadcast_to(theta, radii.shape), radii), axis=1))
        run.mark_complete({"DETECTED_LCFS_INDEX": 0, "AVAILABLE_SURFACE_INDICES": [0, 1, 2, 3],
                           "NPLANES": 4, "PHI_DEG_FILE": PHI_FILENAME})
    return cfg.paths


def profile(root, *, units="1/m", count=10, with_density=True, product="fields", max_gap=90):
    settings = {"FLUX": {"PRODUCT": product, "LCFS_INDEX": 1, "NPHI": 2, "NTHETA": 12,
                         "MAX_SUBSETS": 1, "PLOT_ALL": False, "FOURIER_MAX_GAP_DEG": max_gap}}
    if product == "fields":
        settings["INTERPOLATION"] = {"NPHI": count, "MODE": "2d", "GUESS_PHI_INDEX": -1, "DEBUG": False}
    cfg = resolve(root, "flux_profile", ANALYSIS={"NAME": "torus", "PROFILE": "core"}, **settings)
    results = {"SELECTED_LCFS_INDEX": 1, "PRODUCT": product}
    with start_stage(cfg.paths, cfg.configuration) as run:
        if product == "fields":
            vector = np.zeros((3, 4, 6, count))
            vector[2] = 2
            np.save(cfg.paths.data / "E.npy", vector)
            results.update(FIELD_FILE_ELECTRIC="E.npy", ELECTRIC_FIELD_UNITS=units)
            if with_density:
                np.save(cfg.paths.data / "n.npy", np.full((count, 6, 4), 0.25))
                results["FIELD_FILE_DENSITY"] = "n.npy"
        run.mark_complete(results)
    return cfg.paths


def transport_input(root, **overrides):
    base = dict(ANALYSIS={"NAME": "torus", "PROFILE": "core", "RUN": "trace-001"},
                INTEGRATION={"DT": 1e-9, "TMAX": 3.25e-9}, PLASMA={"PLASMA_POTENTIAL": -3},
                SAMPLING={"DELTRS": [0, 0.004], "NPHI": 2, "NTHETA": 3, "NPARTICLES_PER_EMITTER": 2},
                TRACKING={"NPHI": 2, "NTHETA": 2, "NPARTICLES_PER_EMITTER": 1, "STRIDE": 2})
    return resolve(root, "ion_transport", **{**base, **overrides})


def test_installed_command_real_profile_and_rerun(magnetic, tmp_path):
    # Produce a genuine normalized profile electric field from a supplied scalar.
    np.save(tmp_path / "potential.npy", np.broadcast_to(np.linspace(1, 0, 4), (10, 6, 4)))
    parent = resolve(tmp_path, "flux_profile", ANALYSIS={"NAME": "torus", "PROFILE": "core"},
                     FLUX={"LCFS_INDEX": 1, "NPHI": 2, "NTHETA": 12, "MAX_SUBSETS": 1, "PLOT_ALL": False, "FOURIER_MODES": 5},
                     INTERPOLATION={"NPHI": 10}, GRADIENT={"INPUT_FIELD_FILE": "potential.npy", "FILTER_OUTSIDE_LCFS": False})
    flux.run_flux_profile(parent)
    cfg = transport_input(tmp_path)
    def cli(config, *extra):
        return subprocess.run(["illiad-boris", "--inputs", config.input_file, *extra], cwd=tmp_path,
                              capture_output=True, text=True, timeout=90)
    completed = cli(cfg)
    assert completed.returncode == 0, completed.stderr
    paths = cfg.paths
    doc = read_manifest(paths)
    result = doc["results"]
    assert doc["configuration"] == cfg.configuration
    assert paths.directory == parent.paths.directory / "transport/trace-001"
    assert result["N_EMITTERS"] == 12 and result["N_PARTICLES"] == 24 and result["N_TRACKED"] == 4
    assert result["SELECTED_LCFS_INDEX"] == 1 and result["INTEGRATION_UPDATES"] == 3
    assert result["LAUNCH_SURFACE_INDEX"] == 1
    log = (paths.logs / "boris.log").read_text()
    assert "Profile LCFS index: 1" in log and "Ion launch surface index: 1" in log
    assert "Fourier launch surface 1 at 180 degrees: 5 fitted modes" in log
    assert result["N_WALL_IMPACTS"] == 0 and result["N_SURVIVORS"] == 24
    assert result["POTENTIAL_SOURCE"] == "input" and result["ELECTRIC_FIELD_MULTIPLIER_V"] == -3
    assert result["ELECTRIC_FIELD_UNITS"] == "1/m"
    initial = np.load(paths.data / result["INITIAL_CONDITIONS_FILE"])
    np.testing.assert_allclose(initial[::2, 3:], initial[1::2, 3:])
    xyz = initial[:, 3:].reshape(2, 2, 3, 2, 3)
    radius = np.hypot(np.hypot(xyz[..., 0], xyz[..., 1])-0.72, xyz[..., 2])
    expected = np.array([[0.102, 0.106], [0.106, 0.110]])
    np.testing.assert_allclose(radius, np.broadcast_to(expected[:, :, None, None], radius.shape), atol=1e-10)
    np.testing.assert_allclose(xyz[..., 1], 0, atol=1e-14)
    assert np.all(xyz[0, ..., 0] < 0) and np.all(xyz[1, ..., 0] > 0)
    traces = np.load(paths.data / result["TRACE_POSITION_FILE"])
    assert traces.shape == (3, 4, 3)
    with np.load(paths.data / result["TRACE_SAMPLING_FILE"]) as saved:
        np.testing.assert_array_equal(saved["particle_ids"], [0, 4, 12, 16])
        np.testing.assert_allclose(saved["time_s"], [0, 2e-9, 3e-9], rtol=1e-14, atol=0)
        np.testing.assert_allclose(traces[0], initial[saved["particle_ids"], 3:])
    assert np.load(paths.data / result["WALL_FILE"]).shape == (7, 0)
    expected_figures = {
        "IonsVtime.png", "IonTraces.png", "deposition/Wall_Histogram.png",
        "launch/E0_Dist.png", "launch/V0_Dist.png", "launch/launch_plane_0000.png", "launch/launch_plane_0001.png",
    }
    assert {p.relative_to(paths.plots).as_posix() for p in paths.plots.rglob("*.png")} == expected_figures
    assert cli(cfg).returncode != 0
    assert read_manifest(paths) == doc
    replaced = cli(cfg, "--rerun")
    assert replaced.returncode == 0, replaced.stderr
    old, = paths.output_root.glob(".illiad/torus/archive-*/torus/profiles/core/transport/trace-001/manifest.json")
    assert json.loads(old.read_text()) == doc
    archived_plots = old.parent / "plots"
    assert {p.relative_to(archived_plots).as_posix() for p in archived_plots.rglob("*.png")} == expected_figures
    assert {p.relative_to(paths.plots).as_posix() for p in paths.plots.rglob("*.png")} == expected_figures

    # Surface 2 is a 0.045 m circle on every plane of the same magnetic stage.
    inputs = json.loads(cfg.input_file.read_text())
    inputs["ANALYSIS"]["RUN"] = "inner"
    inputs["SAMPLING"]["LAUNCH_SURFACE_INDEX"] = 2
    alternative = resolve(tmp_path, "ion_transport", **inputs)
    completed = cli(alternative)
    assert completed.returncode == 0, completed.stderr
    assert alternative.paths.directory == paths.directory.parent / "inner"
    inner = read_manifest(alternative.paths)
    for section in ("MAGNETIC", "FLUX", "INTERPOLATION", "PLASMA"):
        assert inner["configuration"][section] == doc["configuration"][section]
    for key in ("SELECTED_LCFS_INDEX", "N_EMITTERS", "N_PARTICLES", "N_TRACKED", "ELECTRIC_FIELD_MULTIPLIER_V"):
        assert inner["results"][key] == result[key]
    assert inner["results"]["LAUNCH_SURFACE_INDEX"] == 2
    log = (alternative.paths.logs / "boris.log").read_text()
    assert "Profile LCFS index: 1" in log and "Ion launch surface index: 2" in log

    expected_positions = []
    for x_sign in (-1, 1):  # Computational phi = 180°, 360°.
        for radius in (0.045, 0.049):  # Original circle, then +4 mm shell.
            for theta in np.deg2rad([0, 120, 240]):
                expected_positions.extend([[x_sign * (0.72 + radius*np.cos(theta)), 0, radius*np.sin(theta)]] * 2)
    inner_initial = np.load(alternative.paths.data / inner["results"]["INITIAL_CONDITIONS_FILE"])
    np.testing.assert_allclose(inner_initial[:, 3:], expected_positions, rtol=0, atol=1e-10)


@pytest.mark.parametrize("direct", [True, False])
def test_effective_fields_and_collision_parameters(magnetic, tmp_path, monkeypatch, direct):
    paths = profile(tmp_path)  # Constant 2/m along Z and normalized density 0.25.
    plasma = {"NEUTRAL_GAS_DENSITY": 4e17, "NEUTRAL_GAS_TEMP_EV": 0.04, "ELECTRON_DENSITY": 8e17,
              "BACKGROUND_GAS_SPECIES": "He-3", "BACKGROUND_MASS_AMU": 3.1,
              "BACKGROUND_ION_CHARGE_NUM": 2 if direct else 1, "BACKGROUND_ION_TEMP_EV": 4.0}
    plasma.update({"PLASMA_POTENTIAL": -2.5} if direct else {"ELECTRON_TEMP_EV": 3})
    cfg = transport_input(tmp_path, ION={"SPECIES": "D", "CHARGE_NUM": 1, "INITIAL_TEMP_EV": 0.5},
                          PLASMA=plasma, COLLISIONS={"ION_NEUTRAL": "langevin", "ION_ION": "fokker_planck"})
    expected_v = -2.5 if direct else 1.5*np.log(3.1 * KG_PER_AMU / (np.pi * ELECTRON_MASS_KG))
    settings = cfg.configuration
    field = transport.load_field(settings, cfg.paths.directory, mesh_type=TorchMesh)
    reference = transport.load_field(settings, cfg.paths.directory)
    xyz = np.array([0, 0.8, 0.02])
    np.testing.assert_allclose(field.interpField(torch.as_tensor(xyz)).cpu(), reference.interpField(xyz)[0])
    electric, _ = transport._plasma_fields(cfg.paths, settings, field)
    np.testing.assert_allclose(electric.interpField(torch.as_tensor(xyz)).cpu(), [0, 0, 2*expected_v], atol=1e-12)
    calls = []
    initialize = transport.ionInitializer
    def observe_launch(conditions, properties, *args, **kwargs):
        assert properties == [2.014101, 1, 0.5]
        ions, initial, normals = initialize(conditions, properties, *args, **kwargs)
        assert ions[0].mass == 2.014101 * KG_PER_AMU
        assert ions[0].charge_mass_ratio == ELEMENTARY_CHARGE / ions[0].mass
        return ions, initial, normals

    monkeypatch.setattr(transport, "ionInitializer", observe_launch)
    neutral = transport.Boris.langevin
    ion_ion = transport.Boris.fokker_planck

    def observe_neutral(self, v, *, dt, n_gas, neutral_velocity_variance):
        assert dt == settings["INTEGRATION"]["DT"] and n_gas == 4e17
        assert neutral_velocity_variance == pytest.approx(0.04 * JOULES_PER_EV / (3.1 * KG_PER_AMU))
        calls.append("langevin")
        return neutral(self, v, dt=dt, n_gas=n_gas, neutral_velocity_variance=neutral_velocity_variance)

    prepare = boris.coulomb_factors
    prepared = []

    def observe_species(**species):
        assert species == dict(T_b_eV=4.0, Z_a=1, Z_b=plasma["BACKGROUND_ION_CHARGE_NUM"],
                               m_a_kg=2.014101 * KG_PER_AMU, m_b_kg=3.1 * KG_PER_AMU)
        factors = prepare(**species)
        prepared.append(factors)
        return factors

    def observe_ion_ion(self, v, density, *, dt, factors):
        assert dt == settings["INTEGRATION"]["DT"]
        assert factors is prepared[0]
        np.testing.assert_allclose(density.cpu(), 2e17 / plasma["BACKGROUND_ION_CHARGE_NUM"])
        calls.append("fokker_planck")
        return ion_ion(self, v, density, dt=dt, factors=factors)

    monkeypatch.setattr(boris, "coulomb_factors", observe_species)
    monkeypatch.setattr(transport.Boris, "langevin", observe_neutral)
    monkeypatch.setattr(transport.Boris, "fokker_planck", observe_ion_ion)
    torch.manual_seed(37)
    np.random.seed(38)
    result = transport.run_ion_transport(cfg)
    assert calls == ["langevin", "fokker_planck"]*3
    assert len(prepared) == 1
    assert result["POTENTIAL_SOURCE"] == ("input" if direct else "calculated")
    assert result["ELECTRIC_FIELD_MULTIPLIER_V"] == pytest.approx(expected_v)
    assert result["COLLISIONS"] == settings["COLLISIONS"] and result["N_SURVIVORS"] == 24
    effective = read_manifest(cfg.paths)["configuration"]
    assert effective["ION"] == settings["ION"]
    assert effective["PLASMA"] == settings["PLASMA"]
    assert paths.manifest.is_file()


@pytest.mark.parametrize("problem", ["units", "shape", "angles", "count", "density", "missing_plane",
                                    "stage_local", "stale_parent"])
def test_preflight_preserves_stage(magnetic, tmp_path, problem):
    paths = profile(tmp_path, units="V/m" if problem == "units" else "1/m",
                    count=11 if problem == "count" else 10, with_density=problem != "density")
    if problem == "density":
        with pytest.raises(ValueError, match="FIELD_FILE_DENSITY"):
            transport_input(tmp_path, COLLISIONS={"ION_ION": "fokker_planck"})
        assert not (paths.directory / "transport").exists()
        return
    cfg = transport_input(tmp_path)
    if problem == "shape":
        np.save(paths.data / "E.npy", np.zeros((3, 6, 4, 10)))
    elif problem == "angles":
        np.save(magnetic.data / PHI_FILENAME, np.arange(4)*90)
    elif problem == "missing_plane":
        plane_path(magnetic.data, 1).unlink()
    elif problem == "stage_local":
        with start_stage(cfg.paths, cfg.configuration) as run:
            np.save(cfg.paths.data / "old.npy", np.zeros((3, 4, 6, 10)))
            run.mark_complete({"old": True})
        cfg = transport_input(tmp_path, PLASMA={"FIELD_FILE_ELECTRIC": str(cfg.paths.data/"old.npy")})
    elif problem == "stale_parent":
        document = read_manifest(paths)
        document["results"]["SELECTED_LCFS_INDEX"] = 0
        paths.manifest.write_text(json.dumps(document))
    with pytest.raises((ValueError, FileNotFoundError)):
        transport.run_ion_transport(cfg, rerun=True)
    if problem == "stage_local":
        assert read_manifest(cfg.paths)["results"] == {"old": True}
    else:
        assert not cfg.paths.directory.parent.exists()
    assert not list(cfg.paths.output_root.glob(".illiad/torus/archive-*"))


@pytest.mark.parametrize("failure", ["integration", "output"])
def test_failed_attempt_logged_and_incomplete(magnetic, tmp_path, monkeypatch, failure):
    profile(tmp_path)
    cfg = transport_input(tmp_path)
    def fail(*args, **kwargs):
        raise OSError("injected transport failure")
    if failure == "integration":
        monkeypatch.setattr(transport.Boris, "integrate", fail)
    else:
        monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="injected"):
        transport.run_ion_transport(cfg)
    doc = read_manifest(cfg.paths, require_complete=False)
    assert not doc["complete"] and doc["results"] == {}
    assert "Traceback" in (cfg.paths.logs / "boris.log").read_text()
    assert not (cfg.paths.directory / ".writer").exists()


def test_external_fields_wall_products_and_no_density_io(magnetic, tmp_path, monkeypatch):
    profile(tmp_path, product="reconstruction")
    np.save(tmp_path/"external.npy", np.zeros((3, 4, 6, 10)))
    cfg = transport_input(tmp_path, PLASMA={"FIELD_FILE_ELECTRIC": "external.npy"},
                          SAMPLING={"NPHI": 2, "NTHETA": 2, "NPARTICLES_PER_EMITTER": 1, "DELTRS": [0.12]})
    def forbidden(*args, **kwargs):
        pytest.fail("collisionless workflow loaded a density field")
    monkeypatch.setattr(TorchMesh, "loadScalarField", forbidden)
    np.random.seed(13)
    result = transport.run_ion_transport(cfg)
    assert result["N_WALL_IMPACTS"] == 4 and result["N_SURVIVORS"] == 0
    assert result["INTEGRATION_UPDATES"] == 1
    data = cfg.paths.data
    with np.load(data / result["IMPACTS_FILE"]) as hits:
        np.testing.assert_array_equal(hits["impact_step"], np.ones(4))
        assert np.all(hits["energy_eV"] > 0) and np.all(hits["normal_angle_deg"] <= 90)
    with np.load(data / result["RESIDENCE_FILE"]) as residence:
        np.testing.assert_array_equal(residence["active_count"], [4, 0])
        np.testing.assert_allclose(residence["end_time_s"], 1e-9, atol=0)
    with np.load(data / result["DEPOSITION_FILE"]) as hist:
        assert hist["counts"].shape == (180, 360) and hist["counts"].sum() == 4
    plots = cfg.paths.plots
    assert {p.name for p in plots.iterdir()} == {"IonsVtime.png", "IonTraces.png", "deposition", "launch"}
    assert {p.name for p in (plots / "deposition").iterdir()} == {
        "Wall_Histogram.png", "WallPts_AngleCombined.png", "WallPts_EnergyCombined.png", "WallPts_PHIAngleCombined.png",
    }


@pytest.mark.parametrize("models", [{"ION_NEUTRAL": "langevin"}, {"ION_ION": "fokker_planck"}])
def test_independent_collisions_and_external_overrides(magnetic, tmp_path, monkeypatch, models):
    # A volt-based profile supplies an LCFS but no usable plasma fields.
    parent = profile(tmp_path, units="V/m", count=6, with_density=False)
    alias = tmp_path / "alias.npy"
    alias.hardlink_to(parent.data / "E.npy")
    with pytest.raises(ValueError, match="normalized 1/m"):
        transport.run_ion_transport(transport_input(tmp_path, PLASMA={"FIELD_FILE_ELECTRIC": "alias.npy"}))
    assert not (parent.directory / "transport").exists()
    np.save(tmp_path / "normalized.npy", np.zeros((3, 4, 6, 10)))
    plasma = {"FIELD_FILE_ELECTRIC": "normalized.npy"}
    if "ION_ION" in models:
        np.save(tmp_path / "shape.npy", np.full((10, 6, 4), 0.125))
        plasma.update(FIELD_FILE_DENSITY="shape.npy", ELECTRON_DENSITY=2e16)
    else:
        plasma.update(NEUTRAL_GAS_DENSITY=2e16)
    observed = []
    neutral = transport.Boris.langevin
    ion_ion = transport.Boris.fokker_planck

    def observe_neutral(self, v, *, n_gas, **kwargs):
        assert n_gas == 2e16
        observed.append("langevin")
        return neutral(self, v, n_gas=n_gas, **kwargs)

    def observe_ion_ion(self, v, density, **kwargs):
        np.testing.assert_allclose(density.cpu(), 2.5e15)
        observed.append("fokker_planck")
        return ion_ion(self, v, density, **kwargs)

    monkeypatch.setattr(transport.Boris, "langevin", observe_neutral)
    monkeypatch.setattr(transport.Boris, "fokker_planck", observe_ion_ion)
    np.random.seed(4)
    torch.manual_seed(5)
    cfg = transport_input(tmp_path, PLASMA=plasma, COLLISIONS=models)
    result = transport.run_ion_transport(cfg)
    assert result["N_SURVIVORS"] == result["N_PARTICLES"]
    assert observed == list(models.values()) * 3


@pytest.mark.parametrize("index,gap,reason", [(3, 90, "distinct angles"), (2, 10, "angular gap")])
def test_unfit_launch_row_leaves_stage_incomplete(magnetic, tmp_path, index, gap, reason):
    profile(tmp_path, max_gap=gap)
    cfg = transport_input(tmp_path, SAMPLING={"LAUNCH_SURFACE_INDEX": index, "NPHI": 2,
                                              "NTHETA": 3, "NPARTICLES_PER_EMITTER": 2})
    with pytest.raises(ValueError, match=rf"Fourier launch surface {index} at 180.*{reason}"):
        transport.run_ion_transport(cfg)
    doc = read_manifest(cfg.paths, require_complete=False)
    assert not doc["complete"] and doc["results"] == {}
    assert not (cfg.paths.data / "initVelPos.npy").exists()
    assert not list(cfg.paths.plots.iterdir())
