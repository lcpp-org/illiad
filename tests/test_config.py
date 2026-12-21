"""Configuration handoffs use small synthetic manifests and files."""

import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from basis_fixture import publish_basis

from illiad.cli import main
from illiad.config import ConfigError, resolve_config
from illiad.manifest import start_stage
from illiad.stages import StagePaths


IDENTITY = {
    "magnetic": {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "IOTA3"},
    "flux_profile": {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "IOTA3", "PROFILE": "LCFS20"},
    "ion_transport": {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "IOTA3", "PROFILE": "LCFS20", "RUN": "trace-001"},
}
EXAMPLES = Path(__file__).resolve().parents[1] / "input_files"


def write_input(base, stage, **sections):
    path = base / "inputs" / f"{stage}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"ANALYSIS": IDENTITY[stage], **sections}))
    return path.relative_to(base)


def resolve(base, stage, **sections):
    return resolve_config(write_input(base, stage, **sections), stage, base)


@pytest.fixture
def workspace(tmp_path):
    directory = tmp_path / "input_files"
    directory.mkdir()
    arr = np.zeros((3, 3, 3, 3))
    publish_basis(tmp_path / "output", arr, arr)
    return tmp_path


def publish(resolved, results, files=()):
    with start_stage(resolved.paths, resolved._snapshot) as run:
        for filename in files:
            (resolved.paths.data / filename).touch()
        run.mark_complete(results)


@pytest.fixture
def magnetic(workspace):
    result = resolve(workspace, "magnetic", MAGNETIC={"CURRENT_TOR": -0.712, "CONFIG_HEL": "reverse_helical"},
                     SAMPLING={"NPLANES": 360, "NLINES": 31},
                     INTEGRATION={"ATOL": 3e-9})
    publish(result, {"TOROIDAL_DIRECTION": -1, "DETECTED_LCFS_INDEX": 17, "AVAILABLE_SURFACE_INDICES": [0, 11, 17, 20, 30]})
    return result


@pytest.fixture
def profile(magnetic, workspace):
    result = resolve(workspace, "flux_profile", FLUX={"NPHI": 12, "LCFS_INDEX": 20, "STRAIGHT_ANGLE": False},
                     INTERPOLATION={"NPHI": 90})
    publish(result, {"SELECTED_LCFS_INDEX": 20, "FIELD_FILE_DENSITY": "scalar.npy",
                     "FIELD_FILE_ELECTRIC": "electric.npy"}, ("scalar.npy", "electric.npy"))
    return result


def test_magnetic_defaults_and_no_writes(workspace, monkeypatch):
    input_file = write_input(workspace, "magnetic")
    before = snapshot(workspace)
    monkeypatch.chdir(workspace / "inputs")
    result = resolve_config(input_file, "magnetic", workspace)
    assert result.input_file == workspace / input_file
    assert result.paths == StagePaths("HIDRA", "standard", "IOTA3", output_root=workspace / "output")
    assert result.configuration["MAGNETIC"]["CONFIG_TOR"] == 0.9448
    assert result.configuration["MAGNETIC"]["CONFIG_HEL"] == 0.902284
    assert result.configuration["MAGNETIC"]["POLARITY_HEL"] == "default"
    assert result.configuration["MAGNETIC"]["ERROR_FIELD_XYZ_T"] == [
        4.097739488114457e-6, 1.5648635765167372e-4, 0.0,
    ]
    assert result.configuration["INTEGRATION"] == {
        "MAX_STEP_RAD": math.tau / 5 / 3,
        "SOLVER": "LSODA", "ATOL": 1e-8, "RTOL": 2.49e-12,
        "NTHREADS": -1, "SPINS": 600, "DOUBLE_LINE": False,
    }
    assert result.configuration["SAMPLING"]["PHI_DEG"] == list(range(1, 361))
    assert result.configuration["SAMPLING"]["NLINES"] == 53
    assert snapshot(workspace) == before


def test_step_limit_is_independent_of_output_planes(workspace):
    config = resolve(workspace, "magnetic", SAMPLING={"NPLANES": 7}).configuration
    assert config["INTEGRATION"]["MAX_STEP_RAD"] == math.tau / 5 / 3
    override = resolve(workspace, "magnetic", INTEGRATION={"MAX_STEP_RAD": 0.03})
    assert override.configuration["INTEGRATION"] == {**config["INTEGRATION"], "MAX_STEP_RAD": 0.03}


@pytest.mark.parametrize("key,value", [("TRACE_BLOCK_SPINS", 8), ("TRACE_METHOD", "toroidal_angle")])
def test_removed_tracing_keys_are_unknown(workspace, key, value):
    with pytest.raises(ConfigError, match=f"Unknown key INTEGRATION.{key}"):
        resolve(workspace, "magnetic", INTEGRATION={key: value})


def snapshot(base):
    return {p.relative_to(base): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in base.rglob("*")}


@pytest.mark.parametrize("contents,key", [
    ("{broken", "Expecting"), ("[]", "JSON object"),
    ('{"ANALYSIS":{"BFIELD":"a","BFIELD":"b"}}', "Duplicate key ANALYSIS.BFIELD"),
    ('{"ANALYSIS": {}, "ANALYSIS": {}}', "Duplicate key ANALYSIS"),
    ('{"MAGNETIC":{"CURRENT_HEL":1e500}}', "MAGNETIC.CURRENT_HEL"),
    ('{"SAMPLING":{"START_RADIUS":NaN}}', "SAMPLING.START_RADIUS"),
])
def test_bad_json(tmp_path, contents, key):
    path = tmp_path / "bad.json"
    path.write_text(contents)
    with pytest.raises(ConfigError, match=key):
        resolve_config(path, "magnetic")


@pytest.mark.parametrize("stage,section,key,value", [
    ("magnetic", "ANALYSIS", "MACHINE", "unknown"),
    ("magnetic", "ANALYSIS", "BASIS", "../other"),
    ("magnetic", "SAMPLING", "NLINES", True),
    ("magnetic", "SAMPLING", "NLINES", 5.1),
    ("magnetic", "SAMPLING", "NPLANES", 0),
    ("magnetic", "SAMPLING", "NPLANES", 7.5),
    ("magnetic", "INTEGRATION", "ATOL", -1),
    ("magnetic", "INTEGRATION", "MAX_STEP_RAD", 0),
    ("magnetic", "INTEGRATION", "RTOL", False),
    ("magnetic", "MAGNETIC", "ENABLE_ERRFIELD", 1),
    ("magnetic", "MAGNETIC", "CONFIG_TOR", "unknown"),
    ("magnetic", "MAGNETIC", "CONFIG_TOR", "default_poloidal_rev"),
    ("magnetic", "MAGNETIC", "CONFIG_TOR", "default_toroidal_rev"),
    ("magnetic", "MAGNETIC", "CONFIG_TOR", "reverse_helical"),
    ("magnetic", "MAGNETIC", "CONFIG_TOR", -0.9448),
    ("magnetic", "MAGNETIC", "CONFIG_HEL", "default_helical_rev"),
    ("magnetic", "MAGNETIC", "CONFIG_HEL", "default_toroidal"),
    ("magnetic", "MAGNETIC", "CONFIG_HEL", True),
    ("magnetic", "MAGNETIC", "POLARITY_VERT", "reverse"),
    ("magnetic", "MAGNETIC", "ERROR_FIELD_XYZ_T", [1.0, 0.0]),
    ("magnetic", "MAGNETIC", "ERROR_FIELD_XYZ_T", [1.0, True, 0.0]),
    ("magnetic", "MAGNETIC", "CURRENT_HEL", 10**500),
    ("magnetic", "SAMPLING", "START_RADIUS", 0.01),
    ("magnetic", "ANALYSIS", "BFIELD", "../escape"),
    ("magnetic", "ANALYSIS", "NAME", "obsolete"),
    ("magnetic", "ANALYSIS", "RUN", "surplus"),
    ("flux_profile", "MAGNETIC", "CURRENT_TOR", 0.5),
    ("flux_profile", "FLUX", "ISLAND_ALGORITHM", "histogram"),
    ("flux_profile", "FLUX", "SMOOTH_FCTR", 1e-6),
    ("flux_profile", "FLUX", "LCFS_INDEX", False),
    ("flux_profile", "FLUX", "LCFS_INDEX", "null"),
    ("flux_profile", "FLUX", "SPLINE_SMOOTHING", 0),
    ("flux_profile", "FLUX", "SURFACE_FIT", "spline"),
    ("flux_profile", "FLUX", "SURFACE_FIT", "fourier"),
    ("flux_profile", "FLUX", "FOURIER_MODES", 0),
    ("flux_profile", "FLUX", "FOURIER_REGULARIZATION", -1),
    ("flux_profile", "FLUX", "FOURIER_MAX_GAP_DEG", 361),
    ("flux_profile", "INTERPOLATION", "NTHETA", 50),
    ("ion_transport", "FLUX", "LCFS_INDEX", 17),
    ("ion_transport", "MAGNETIC", "CONFIG_HEL", 0.9),
    ("ion_transport", "SAMPLING", "N_PARTICLES", 100),
    ("ion_transport", "COLLISIONS", "ION_NEUTRAL", "fokker_planck"),
    ("ion_transport", "COLLISIONS", "ION_ION", False),
    ("ion_transport", "COLLISIONS", "ION_ION", "langevin"),
    ("ion_transport", "INTEGRATION", "DT", 0.0),
    ("ion_transport", "UNKNOWN", "ENABLED", True),
])
def test_rejects_bad_keys_and_values(workspace, stage, section, key, value):
    with pytest.raises(ConfigError, match=f"{section}.{key}"):
        values = dict(IDENTITY[stage]) if section == "ANALYSIS" else {}
        resolve(workspace, stage, **{section: {**values, key: value}})


@pytest.mark.parametrize("stage,analysis,missing", [
    ("magnetic", {"BASIS": "standard", "BFIELD": "a"}, "MACHINE"),
    ("magnetic", {"MACHINE": "HIDRA", "BFIELD": "a"}, "BASIS"),
    ("magnetic", {"MACHINE": "HIDRA", "BASIS": "standard"}, "BFIELD"),
    ("flux_profile", {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "a"}, "PROFILE"),
    ("ion_transport", {"MACHINE": "HIDRA", "BASIS": "standard", "BFIELD": "a", "PROFILE": "p"}, "RUN"),
])
def test_required_identity(workspace, stage, analysis, missing):
    with pytest.raises(ConfigError, match=f"ANALYSIS.{missing}"):
        resolve(workspace, stage, ANALYSIS=analysis)


@pytest.mark.parametrize("tor,tor_sign", [("default_toroidal", 1), ("reverse_toroidal", -1)])
@pytest.mark.parametrize("hel,hel_sign", [("default_helical", -1), ("reverse_helical", 1)])
def test_magnetic_override_loads_requested_basis_in_ka(workspace, monkeypatch, tor, tor_sign, hel, hel_sign):
    from illiad.mesh import Mesh, load_magnetic_field

    monkeypatch.chdir(workspace / "input_files")
    tor_basis = np.zeros((3, 3, 3, 3))
    hel_basis = np.zeros_like(tor_basis)
    tor_basis[0] = 1.0
    hel_basis[1] = 2.0
    paths = publish_basis(workspace / "output", tor_basis, hel_basis, name="alternate")
    resolved = resolve(workspace, "magnetic", ANALYSIS={**IDENTITY["magnetic"], "BASIS": "alternate"}, MAGNETIC={
        "CURRENT_TOR": 0.486, "CURRENT_HEL": 0.790, "ENABLE_ERRFIELD": False,
        "CONFIG_TOR": tor, "CONFIG_HEL": hel,
    })
    config = resolved.configuration["MAGNETIC"]
    assert Path(config["FIELD_FILE_TOR"]) == paths.data / "tor.npy"
    mesh = Mesh(R0=0.72, a=0.19)
    load_magnetic_field(mesh, config)
    assert not mesh.errField
    np.testing.assert_allclose(mesh.Bx, tor_sign * 0.486 * 0.9448)
    np.testing.assert_allclose(mesh.By, hel_sign * 2 * 0.790 * 0.955 * 0.9448)


def test_external_field_path_rejected(workspace):
    with pytest.raises(ConfigError, match="MAGNETIC.FIELD_FILE_TOR"):
        resolve(workspace, "magnetic", MAGNETIC={"FIELD_FILE_TOR": "absent.npy"})


def test_flux_defaults_and_selective_inheritance(workspace, magnetic):
    cfg = resolve(workspace, "flux_profile").configuration
    assert cfg["FLUX"]["LCFS_INDEX"] == 17
    assert cfg["FLUX"]["PHI_DEG"] == list(range(18, 361, 18))
    assert cfg["FLUX"]["NTHETA"] == 180
    assert cfg["FLUX"]["SURFACE_FIT"] == "fourier"
    assert cfg["FLUX"]["FOURIER_MODES"] == 24
    assert cfg["FLUX"]["FOURIER_REGULARIZATION"] == 1e-6
    assert cfg["FLUX"]["FOURIER_MAX_GAP_DEG"] == 90
    flux_defaults = {"INTEGRATE_EPSABS": 0.005, "INTEGRATE_EPSREL": 0.005,
                     "STRAIGHT_ANGLE": True, "PLOT_STRAIGHT_ANGLE": True, "SL_NTHETA": 64,
                     "SL_MODES": 8, "SL_REGULARIZATION": 1e-8, "SL_MAX_REL_ERROR": 0.03}
    assert {key: cfg["FLUX"][key] for key in flux_defaults} == flux_defaults
    assert cfg["INTERPOLATION"]["NPHI"] == 360
    fit_defaults = {"GUESS_PHI_INDEX": -1, "DEBUG": False, "RBF_KERNEL": "multiquadric",
                    "RBF_NEIGHBORS": 48, "RBF_SMOOTHING": 0.001, "RBF_EPSILON": 100.0,
                    "RBF_POINTS_PER_SURFACE_PER_PHI": 180}
    assert {key: cfg["INTERPOLATION"][key] for key in fit_defaults} == fit_defaults
    fit_overrides = {"GUESS_PHI_INDEX": 0, "DEBUG": True, "RBF_KERNEL": "gaussian",
                     "RBF_NEIGHBORS": None, "RBF_SMOOTHING": 0.0, "RBF_EPSILON": 2.0,
                     "RBF_POINTS_PER_SURFACE_PER_PHI": 72}
    flux_overrides = {"FOURIER_MODES": 8, "INTEGRATE_EPSABS": 0.01, "INTEGRATE_EPSREL": 0.02,
                      "SL_NTHETA": 16, "SL_MODES": 4, "SL_REGULARIZATION": 1e-7, "SL_MAX_REL_ERROR": 0.02}
    override = resolve(workspace, "flux_profile", FLUX=flux_overrides,
                       INTERPOLATION=fit_overrides).configuration
    assert {key: override["FLUX"][key] for key in flux_overrides} == flux_overrides
    assert {key: override["INTERPOLATION"][key] for key in fit_overrides} == fit_overrides
    assert cfg["GRADIENT"] == {"FILTER_OUTSIDE_LCFS": True, "FILTER_BUFFER_M": 0.005}
    assert cfg["GEOMETRY"] == magnetic.configuration["GEOMETRY"]
    assert cfg["MAGNETIC"]["CURRENT_TOR"] == -0.712
    assert cfg["MAGNETIC"]["CONFIG_HEL"] == 0.902284
    assert cfg["MAGNETIC"]["POLARITY_HEL"] == "reversed"
    assert cfg["MAGNETIC"]["MULTIPLIER_HEL"] == 0.902284 * 0.900
    assert "INTEGRATION" not in cfg and "SAMPLING" not in cfg
    assert resolve(workspace, "flux_profile", FLUX={"LCFS_INDEX": 0}).configuration["FLUX"]["LCFS_INDEX"] == 0
    with pytest.raises(ConfigError, match="FLUX.LCFS_INDEX"):
        resolve(workspace, "flux_profile", FLUX={"LCFS_INDEX": 19})


@pytest.mark.parametrize("options,enabled,plots", [
    ({}, True, True),
    ({"STRAIGHT_ANGLE": False}, False, False),
    ({"PLOT_STRAIGHT_ANGLE": False}, True, False),
    ({"STRAIGHT_ANGLE": False, "PLOT_STRAIGHT_ANGLE": True}, True, True),
    ({"STRAIGHT_ANGLE": False, "PLOT_STRAIGHT_ANGLE": False}, False, False),
])
def test_straight_angle_controls(workspace, magnetic, options, enabled, plots):
    cfg = resolve(workspace, "flux_profile", FLUX=options).configuration["FLUX"]
    assert cfg["STRAIGHT_ANGLE"] is enabled
    assert cfg["PLOT_STRAIGHT_ANGLE"] is plots
    assert ("SL_NTHETA" in cfg) is enabled


@pytest.mark.parametrize("sections,key", [
    ({"FLUX": {"NPHI": 11}}, "FLUX.NPHI"),
    ({"FLUX": {"STRAIGHT_ANGLE": False, "SL_NTHETA": 16}}, "FLUX.SL_NTHETA"),
    ({"INTERPOLATION": {"RBF_PHI_HALF_WINDOW": 180}}, "INTERPOLATION.RBF_PHI_HALF_WINDOW"),
    ({"INTERPOLATION": {"MODE": "2d", "RBF_PHI_SCALE": 2}}, "INTERPOLATION.RBF_PHI_SCALE"),
    ({"INTERPOLATION": {"INV_SURF_INDICES": [17]}}, "INTERPOLATION.INV_SURF_INDICES"),
    ({"INTERPOLATION": {"GUESS_PHI_INDEX": 20}}, "INTERPOLATION.GUESS_PHI_INDEX"),
    ({"GRADIENT": {"FILTER_OUTSIDE_LCFS": False, "FILTER_BUFFER_M": 0.03}}, "GRADIENT.FILTER_BUFFER_M"),
])
def test_flux_grid_conflicts(workspace, magnetic, sections, key):
    with pytest.raises(ConfigError, match=key):
        resolve(workspace, "flux_profile", **sections)


@pytest.mark.parametrize("target_count", [360, 721])
def test_independent_interpolation_grid(workspace, target_count):
    magnetic = resolve(workspace, "magnetic", SAMPLING={"NPLANES": 180})
    publish(magnetic, {"TOROIDAL_DIRECTION": 1, "DETECTED_LCFS_INDEX": 17, "AVAILABLE_SURFACE_INDICES": [17]})
    with pytest.raises(ConfigError, match="FLUX.NPHI"):
        resolve(workspace, "flux_profile", FLUX={"NPHI": 40})
    profile = resolve(workspace, "flux_profile", FLUX={"NPHI": 20}, INTERPOLATION={"NPHI": target_count})
    assert profile.configuration["FLUX"]["PHI_DEG"] == list(range(18, 361, 18))
    angles = profile.configuration["INTERPOLATION"]["PHI_DEG"]
    assert len(angles) == target_count
    assert angles[0] == 360 / target_count
    assert angles[-1] == 360
    publish(profile, {"SELECTED_LCFS_INDEX": 17, "FIELD_FILE_ELECTRIC": "electric.npy"}, ("electric.npy",))
    transport = resolve(workspace, "ion_transport", SAMPLING={"NPHI": 60})
    assert transport.configuration["INTERPOLATION"] == {"NPHI": target_count, "PHI_DEG": angles}
    with pytest.raises(ConfigError, match="SAMPLING.NPHI"):
        resolve(workspace, "ion_transport", SAMPLING={"NPHI": 120})


def test_external_gradient_source(workspace, magnetic):
    (workspace / "gradient-input.npy").touch()
    source = {"INPUT_FIELD_FILE": "gradient-input.npy", "FILTER_OUTSIDE_LCFS": False}
    cfg = resolve(workspace, "flux_profile", GRADIENT=source, INTERPOLATION={"NPHI": 7}).configuration
    assert cfg["GRADIENT"]["INPUT_FIELD_FILE"] == str(workspace / "gradient-input.npy")
    assert cfg["INTERPOLATION"].keys() == {"PHI_DEG", "NPHI"}
    with pytest.raises(ConfigError, match="INTERPOLATION.RBF_SMOOTHING"):
        resolve(workspace, "flux_profile", GRADIENT=source, INTERPOLATION={"RBF_SMOOTHING": 3.5})


def test_transport_handoff_and_time_convention(workspace, profile):
    file = write_input(workspace, "ion_transport", SAMPLING={"NPHI": 18, "NTHETA": 15, "DELTRS": [0, 0.01]},
                       TRACKING={"NPHI": 4, "NTHETA": 7, "STRIDE": 4},
                       INTEGRATION={"DT": 0.1, "TMAX": 1.0}, COLLISIONS={"ION_ION": "fokker_planck"},
                       PLASMA={"ELECTRON_TEMP_EV": 50.0})
    before = snapshot(workspace)
    result = resolve_config(file, "ion_transport", workspace)
    cfg = result.configuration
    assert cfg["MAGNETIC"] == profile.configuration["MAGNETIC"]
    assert cfg["FLUX"] == {key: profile.configuration["FLUX"][key] for key in
                           ("LCFS_INDEX", "FOURIER_MODES", "FOURIER_REGULARIZATION", "FOURIER_MAX_GAP_DEG")}
    assert cfg["INTERPOLATION"]["NPHI"] == 90
    assert "RBF_KERNEL" not in cfg["INTERPOLATION"]
    assert cfg["SAMPLING"]["N_EMITTERS"] == 540
    assert cfg["SAMPLING"]["N_PARTICLES"] == 5400
    assert cfg["SAMPLING"]["PHI_DEG"] == list(range(20, 361, 20))
    assert cfg["TRACKING"]["PHI_DEG"] == [20, 140, 240, 360]
    assert cfg["INTEGRATION"]["MAX_UPDATES"] == 9   # int(1 / 0.1) would be 10
    assert cfg["INTEGRATION"]["MAX_TIME_LEVELS"] == 10
    assert cfg["TRACKING"]["MAX_SAVED_LEVELS"] == 4  # 0, 4, 8, 9
    assert cfg["PLASMA"]["FIELD_FILE_DENSITY"] == "scalar.npy"
    assert cfg["PLASMA"]["BACKGROUND_MASS_AMU"] == 4.002603
    assert cfg["PLASMA"]["ELECTRON_DENSITY"] == 3e18
    assert cfg["PLASMA"]["BACKGROUND_ION_CHARGE_NUM"] == 1
    assert cfg["PLASMA"]["BACKGROUND_ION_TEMP_EV"] == 2.0
    assert cfg["PLASMA"]["PLASMA_POTENTIAL"] == pytest.approx(
        25 * math.log(2 * 4.002603 * 1.660539068e-27 / (2 * math.pi * 9.109383701e-31)))
    assert cfg["PLASMA"]["POTENTIAL_SOURCE"] == "calculated"
    assert json.loads(json.dumps(cfg, allow_nan=False)) == cfg
    cfg["SAMPLING"]["DELTRS"].append(9)
    assert result.configuration["SAMPLING"]["DELTRS"] == [0, 0.01]
    assert snapshot(workspace) == before


def test_transport_baseline(workspace, profile):
    cfg = resolve(workspace, "ion_transport").configuration
    assert cfg["ION"] == {"SPECIES": "Li", "INITIAL_TEMP_EV": 2.0, "CHARGE_NUM": 1, "MASS_AMU": 6.941}
    assert cfg["SAMPLING"]["N_PARTICLES"] == 120 * 60 * 10
    assert cfg["TRACKING"]["N_TRACKED"] == 60 * 30
    assert cfg["TRACKING"]["STRIDE"] == 15
    assert cfg["COLLISIONS"] == {"ION_NEUTRAL": None, "ION_ION": None}
    assert "FIELD_FILE_DENSITY" not in cfg["PLASMA"]
    assert "ELECTRON_DENSITY" not in cfg["PLASMA"]
    assert "BACKGROUND_ION_TEMP_EV" not in cfg["PLASMA"]
    assert cfg["PLASMA"]["PLASMA_POTENTIAL"] == 25.0
    assert cfg["PLASMA"]["POTENTIAL_SOURCE"] == "input"
    assert cfg["PLANE_CROSSINGS"] == {"PHI_DEG": [], "NR": 191, "NTHETA": 180, "TIME_BINS": 100}
    assert cfg["INTEGRATION"]["MAX_UPDATES"] == int(0.001 // 1e-8)


def test_transport_collision_defaults_when_enabled(workspace, profile):
    cfg = resolve(workspace, "ion_transport", COLLISIONS={"ION_NEUTRAL": "langevin", "ION_ION": "fokker_planck"}).configuration
    plasma = cfg["PLASMA"]
    assert plasma["ELECTRON_DENSITY"] == 3e18
    assert plasma["NEUTRAL_GAS_DENSITY"] == 3e17
    assert plasma["NEUTRAL_GAS_TEMP_EV"] == 0.025
    assert plasma["PLASMA_POTENTIAL"] == 25.0


def test_transport_species_lookup_and_overrides(workspace, profile):
    ion = {"SPECIES": "Li-7", "CHARGE_NUM": 2, "INITIAL_TEMP_EV": 0.5}
    plasma = {"BACKGROUND_GAS_SPECIES": "Ar", "BACKGROUND_ION_TEMP_EV": 4}
    models = {"ION_ION": "fokker_planck"}
    cfg = resolve(workspace, "ion_transport", ION=ion, PLASMA=plasma, COLLISIONS=models).configuration
    assert cfg["ION"] == {**ion, "MASS_AMU": 7.016004}
    assert cfg["PLASMA"]["BACKGROUND_MASS_AMU"] == 39.948
    assert cfg["PLASMA"]["BACKGROUND_ION_TEMP_EV"] == 4.0

    cfg = resolve(workspace, "ion_transport", ION={**ion, "MASS_AMU": 7.1},
                  PLASMA={**plasma, "BACKGROUND_MASS_AMU": 40}, COLLISIONS=models).configuration
    assert cfg["ION"]["MASS_AMU"] == 7.1
    assert cfg["PLASMA"]["BACKGROUND_MASS_AMU"] == 40


@pytest.mark.parametrize("model", [None, "fokker_planck"])
def test_multicharged_background_requires_explicit_potential(workspace, profile, model):
    models = {"ION_ION": model}
    plasma = {"BACKGROUND_ION_CHARGE_NUM": 2}
    with pytest.raises(ConfigError, match="PLASMA_POTENTIAL must be supplied explicitly"):
        resolve(workspace, "ion_transport", PLASMA=plasma, COLLISIONS=models)
    cfg = resolve(workspace, "ion_transport", PLASMA={**plasma, "PLASMA_POTENTIAL": 25},
                  COLLISIONS=models).configuration
    assert cfg["PLASMA"]["BACKGROUND_ION_CHARGE_NUM"] == 2
    assert cfg["PLASMA"]["PLASMA_POTENTIAL"] == 25


@pytest.mark.parametrize("sampling,expected", [
    ({}, 20), ({"LAUNCH_SURFACE_INDEX": None}, 20),
    ({"LAUNCH_SURFACE_INDEX": 11}, 11), ({"LAUNCH_SURFACE_INDEX": 0}, 0),
])
def test_transport_launch_surface(workspace, profile, sampling, expected):
    cfg = resolve(workspace, "ion_transport", SAMPLING=sampling).configuration
    assert cfg["SAMPLING"]["LAUNCH_SURFACE_INDEX"] == expected
    assert cfg["FLUX"]["LCFS_INDEX"] == 20


@pytest.mark.parametrize("value,reason", [
    (-1, "at least 0"), (False, "integer"), (True, "integer"), (1.5, "integer"),
    ("11", "integer"), ([], "integer"), ({}, "integer"), (1, "absent from results.AVAILABLE_SURFACE_INDICES"),
])
def test_invalid_launch_surface_fails_before_stage_creation(workspace, profile, value, reason):
    with pytest.raises(ConfigError, match=rf"SAMPLING\.LAUNCH_SURFACE_INDEX .*{reason}"):
        resolve(workspace, "ion_transport", SAMPLING={"LAUNCH_SURFACE_INDEX": value})
    assert not (profile.paths.directory / "transport").exists()


@pytest.mark.parametrize("sections,key", [
    ({"SAMPLING": {"NPHI": 12}}, "TRACKING.NPHI"),
    ({"SAMPLING": {"DELTRS": []}}, "SAMPLING.DELTRS"),
    ({"PLASMA": {"ELECTRON_TEMP_EV": 2, "PLASMA_POTENTIAL": 7}}, "PLASMA.ELECTRON_TEMP_EV"),
    ({"PLASMA": {"FIELD_FILE_DENSITY": "x.npy"}, "COLLISIONS": {"ION_ION": None}}, "FIELD_FILE_DENSITY"),
    ({"PLASMA": {"ELECTRON_DENSITY": 1e18}, "COLLISIONS": {"ION_ION": None}}, "PLASMA.ELECTRON_DENSITY"),
    ({"PLASMA": {"BACKGROUND_ION_TEMP_EV": 3}}, "PLASMA.BACKGROUND_ION_TEMP_EV"),
    ({"PLASMA": {"NEUTRAL_GAS_TEMP_EV": 0.03}},
     "PLASMA.NEUTRAL_GAS_TEMP_EV"),
])
def test_transport_conflicts(workspace, profile, sections, key):
    with pytest.raises(ConfigError, match=key):
        resolve(workspace, "ion_transport", **sections)


@pytest.mark.parametrize("section,key,value", [
    ("ION", "SPECIES", "unknown"), ("ION", "MASS_AMU", 0),
    ("ION", "INITIAL_TEMP_EV", -1), ("ION", "CHARGE_NUM", 1.5),
    ("PLASMA", "BACKGROUND_GAS_SPECIES", "unknown"), ("PLASMA", "BACKGROUND_MASS_AMU", -1),
    ("PLASMA", "BACKGROUND_ION_CHARGE_NUM", 0), ("PLASMA", "BACKGROUND_ION_TEMP_EV", 0),
    ("PLASMA", "ELECTRON_DENSITY", -1),
])
def test_invalid_collision_properties(workspace, profile, section, key, value):
    sections = {"PLASMA": {"PLASMA_POTENTIAL": 25}, "ION": {}}
    sections[section][key] = value
    with pytest.raises(ConfigError, match=rf"{section}\.{key}"):
        resolve(workspace, "ion_transport", COLLISIONS={"ION_ION": "fokker_planck"}, **sections)


def test_override_and_disabled_density(workspace, profile):
    (profile.paths.data / "scalar.npy").unlink()
    (workspace / "external.npy").touch()
    cfg = resolve(workspace, "ion_transport", COLLISIONS={"ION_NEUTRAL": "langevin", "ION_ION": None},
                  PLASMA={"FIELD_FILE_ELECTRIC": "external.npy", "PLASMA_POTENTIAL": -0.75}).configuration
    assert cfg["PLASMA"]["FIELD_FILE_ELECTRIC"] == str(workspace / "external.npy")
    assert cfg["PLASMA"]["POTENTIAL_SOURCE"] == "input"
    assert "FIELD_FILE_DENSITY" not in cfg["PLASMA"]
    assert cfg["COLLISIONS"]["ION_ION"] is None
    with pytest.raises(ConfigError, match="results.FIELD_FILE_DENSITY"):
        resolve(workspace, "ion_transport", COLLISIONS={"ION_ION": "fokker_planck"})


def test_magnetic_siblings_share_one_basis(workspace, magnetic):
    before = snapshot(magnetic.paths.directory)
    sibling = resolve(workspace, "magnetic", ANALYSIS={**IDENTITY["magnetic"], "BFIELD": "IOTA4"},
                      MAGNETIC={"CURRENT_TOR": 0.51})
    publish(sibling, {"TOROIDAL_DIRECTION": 1, "DETECTED_LCFS_INDEX": 1, "AVAILABLE_SURFACE_INDICES": [1]})
    assert magnetic.paths.ancestors == sibling.paths.ancestors
    first, second = (cfg.configuration["MAGNETIC"] for cfg in (magnetic, sibling))
    assert first["FIELD_FILE_TOR"] == second["FIELD_FILE_TOR"]
    assert first["MULTIPLIER_TOR"] != second["MULTIPLIER_TOR"]
    assert snapshot(magnetic.paths.directory) == before


@pytest.mark.parametrize("index,command", [(0, "fieldsolver"), (1, "poincare"), (2, "flux-profile")])
def test_missing_parent_identifies_stage_path_and_command(workspace, profile, index, command):
    missing = (*profile.paths.ancestors, profile.paths)[index]
    missing.manifest.unlink()
    with pytest.raises(ConfigError) as error:
        resolve(workspace, "ion_transport")
    message = str(error.value)
    assert missing.stage.value in message
    assert str(missing.manifest) in message
    assert f"Run illiad {command} " in message


@pytest.mark.parametrize("ancestor,keys,value,match", [
    (2, ["schema_version"], 2, "Regenerate the hierarchy"),
    (2, ["configuration", "ANALYSIS", "BASIS"], "other", "ANALYSIS.BASIS"),
    (2, ["configuration", "GEOMETRY", "RMAJOR_M"], 0.73, "HIDRA geometry"),
    (2, ["configuration", "FIELDSOLVER", "COIL_SETS", 0, "REFERENCE_CURRENT_A"], -500, "conflicts"),
    (2, ["results", "FIELD_FILE_TOR"], "elsewhere.npy", "FIELD_FILE_TOR"),
    (2, ["results", "STORED_MESH_COUNTS"], [3, 3, 2], "mesh counts"),
    (2, ["results", "LAYOUT", "UNITS"], "mT", "layout"),
    (0, ["complete"], False, "incomplete"), (1, ["complete"], False, "incomplete"),
    (0, ["stage"], "ion_transport", "Expected stage"),
    (1, ["schema_version"], 1, "schema_version"),
    (0, ["configuration", "ANALYSIS", "BFIELD"], "other", "ANALYSIS.BFIELD"),
    (1, ["configuration", "ANALYSIS", "PROFILE"], "other", "ANALYSIS.PROFILE"),
    (1, ["configuration", "GEOMETRY", "RMAJOR_M"], 0.73, "HIDRA geometry"),
    (0, ["results", "AVAILABLE_SURFACE_INDICES"], [True], "SAMPLING.LAUNCH_SURFACE_INDEX.*AVAILABLE_SURFACE_INDICES"),
    (0, ["results", "TOROIDAL_DIRECTION"], 0, "TOROIDAL_DIRECTION"),
    (0, ["results", "TOROIDAL_DIRECTION"], True, "TOROIDAL_DIRECTION"),
    (0, ["results", "DETECTED_LCFS_INDEX"], 99, "DETECTED_LCFS_INDEX"),
    (0, ["configuration", "MAGNETIC", "FIELD_FILE_HEL"], "relative.npy", "MAGNETIC.FIELD_FILE_HEL"),
    (0, ["configuration", "GEOMETRY", "RMINOR_M"], -0.1, "GEOMETRY.RMINOR_M"),
    (0, ["configuration", "SAMPLING", "PHI_DEG"], [10.0], "SAMPLING.PHI_DEG"),
    (1, ["configuration", "MAGNETIC", "CURRENT_TOR"], -5, "conflicts"),
    (1, ["results", "SELECTED_LCFS_INDEX"], 17, "SAMPLING.LAUNCH_SURFACE_INDEX.*SELECTED_LCFS_INDEX"),
    (1, ["results", "FIELD_FILE_ELECTRIC"], "../escape.npy", "FIELD_FILE_ELECTRIC"),
])
def test_rejects_bad_ancestor(workspace, magnetic, profile, ancestor, keys, value, match):
    path = (magnetic.paths, profile.paths, magnetic.paths.ancestors[0])[ancestor].manifest
    doc = json.loads(path.read_text())
    obj = doc
    for key in keys[:-1]:
        obj = obj[key]
    obj[keys[-1]] = value
    path.write_text(json.dumps(doc))
    with pytest.raises(ConfigError, match=match):
        resolve(workspace, "ion_transport")


def test_missing_toroidal_direction_rejected(workspace, magnetic):
    doc = json.loads(magnetic.paths.manifest.read_text())
    del doc["results"]["TOROIDAL_DIRECTION"]
    magnetic.paths.manifest.write_text(json.dumps(doc))
    with pytest.raises(ConfigError, match="TOROIDAL_DIRECTION"):
        resolve(workspace, "flux_profile")


def test_required_parent_metadata_is_never_defaulted(workspace, magnetic):
    doc = json.loads(magnetic.paths.manifest.read_text())
    del doc["configuration"]["MAGNETIC"]["CURRENT_HEL"]
    magnetic.paths.manifest.write_text(json.dumps(doc))
    with pytest.raises(ConfigError, match="Regenerate the upstream magnetic analysis.*MAGNETIC.CURRENT_HEL"):
        resolve(workspace, "flux_profile")


def test_relocated_tree(workspace, profile, tmp_path_factory):
    dest = tmp_path_factory.mktemp("new-workdir")
    shutil.move(workspace / "output", dest / "moved")
    analysis = {**IDENTITY["ion_transport"], "OUTPUT_ROOT": "moved"}
    result = resolve(dest, "ion_transport", ANALYSIS=analysis)
    assert result.paths.output_root == dest / "moved"
    cfg = result.configuration
    assert Path(cfg["MAGNETIC"]["FIELD_FILE_HEL"]).is_relative_to(dest / "moved")
    assert (result.paths.ancestors[-1].data / cfg["PLASMA"]["FIELD_FILE_ELECTRIC"]).is_file()
    assert str(workspace / "output") not in json.dumps(cfg)


def test_v2_examples_match_defaults_and_inherit_detected_lcfs(workspace):
    for stage in IDENTITY:
        example_name = "poincare" if stage == "magnetic" else stage
        example = EXAMPLES / f"v2_{example_name}.example.json"
        inputs = json.loads(example.read_text())
        result = resolve_config(example, stage, workspace)
        defaults = resolve(workspace, stage, ANALYSIS=inputs["ANALYSIS"])
        assert result.configuration == defaults.configuration
        if stage == "magnetic":
            publish(result, {"TOROIDAL_DIRECTION": 1, "DETECTED_LCFS_INDEX": 17, "AVAILABLE_SURFACE_INDICES": [17, 20]})
        elif stage == "flux_profile":
            assert inputs["FLUX"]["LCFS_INDEX"] is None
            selected = result.configuration["FLUX"]["LCFS_INDEX"]
            assert selected == 17
            publish(result, {"SELECTED_LCFS_INDEX": selected, "FIELD_FILE_ELECTRIC": "electric.npy"},
                    ("electric.npy",))
        else:
            assert result.configuration["FLUX"]["LCFS_INDEX"] == 17


def test_reconstruction_only(workspace, magnetic):
    result = resolve(workspace, "flux_profile", FLUX={"PRODUCT": "reconstruction", "NPHI": 1, "FOURIER_REGULARIZATION": 0})
    cfg = result.configuration
    assert cfg["FLUX"]["PHI_DEG"] == [360.0]
    assert "INTERPOLATION" not in cfg and "GRADIENT" not in cfg
    publish(result, {"SELECTED_LCFS_INDEX": 17})
    saved_flux = json.loads(result.paths.manifest.read_text())["configuration"]["FLUX"]
    assert saved_flux["SURFACE_FIT"] == "fourier"
    assert saved_flux["FOURIER_REGULARIZATION"] == 0
    with pytest.raises(ConfigError, match="PLASMA.FIELD_FILE_ELECTRIC"):
        resolve(workspace, "ion_transport")
    (workspace / "electric.npy").touch()
    transport = resolve(workspace, "ion_transport", PLASMA={"FIELD_FILE_ELECTRIC": "electric.npy"},
                        COLLISIONS={"ION_ION": None})
    assert "INTERPOLATION" not in transport.configuration
    assert transport.configuration["FLUX"]["LCFS_INDEX"] == 17
    with pytest.raises(ConfigError, match="INTERPOLATION"):
        resolve(workspace, "flux_profile", FLUX={"PRODUCT": "reconstruction"}, INTERPOLATION={"NPHI": 20})


def test_boris_entry_point_rejects_flat_overrides(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"NPHI": 71, "DT": 2e-8}')
    with pytest.raises(SystemExit) as exc:
        main(["boris", str(path)])
    assert exc.value.code == 2
