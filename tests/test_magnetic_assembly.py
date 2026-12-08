"""Synthetic magnetic basis normalization and laboratory-frame error fields."""

import json

import numpy as np
import pytest
import torch

from illiad.config import ConfigError, resolve_config
from illiad.manifest import start_stage
from illiad.mesh import Mesh, TorchMesh, load_field, load_magnetic_field, torch_mesh
from illiad.sol.tracer import build_torch_magnetic_field, compile_safe_interp_field
from illiad.utilities import coordtrans
from illiad.workflows.flux import _lcfs_plane_index, _physical_field_periods


# Distinct vectors isolate each coil contribution. The local toroidal grid
# starts at one angular step and ends at the first sector boundary (72 deg).
VECTORS = np.array([[2, 3, 7], [-4, 0.5, 2], [11, -5, 13]])
COUNTS = (4, 8, 12)


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setattr(torch_mesh, "device", torch.device("cpu"))
    for coil, vector in zip(("tor", "hel", "vert"), VECTORS):
        array = np.broadcast_to(vector[:, None, None, None], (3, *COUNTS))
        np.save(tmp_path / f"{coil}.npy", array.astype(np.float32))
    return tmp_path


def configured(sources, **magnetic):
    path = sources / "magnetic.json"
    path.write_text(json.dumps({
        "ANALYSIS": {"NAME": "test"},
        "MAGNETIC": {"FIELD_FILE_TOR": "tor.npy", "FIELD_FILE_HEL": "hel.npy", **magnetic},
    }))
    return resolve_config(path, "magnetic", sources).configuration


def write_sidecar(sources, coil, reference=250.0, **overrides):
    path = sources / f"{coil}.json"
    path.write_text(json.dumps({
        "REFERENCE_CURRENT_A": reference,
        "RMAJOR_M": 0.72, "RMINOR_M": 0.19, "MAGNETIC_PERIODICITY": [0, 1, 5],
        "STORED_MESH_COUNTS": list(COUNTS), "FULL_MESH_COUNTS": [4, 8, 60],
        "ANGULAR_GRID": {"UNITS": "rad", "THETA": "outboard_toward_positive_z",
                         "PHI": "clockwise_from_positive_x", "SAMPLING": "positive_step_to_sector_end"},
        "COMPONENT_ORDER": ["x", "y", "z"], "AXIS_ORDER": ["component", "r", "theta", "phi"], "UNITS": "T",
        **overrides,
    }))
    return path


@pytest.mark.parametrize("active", [(True, True, True), (True, False, False), (False, True, False),
                                    (False, False, True), (False, False, False)])
def test_signed_normalization_and_unsigned_coils(sources, active):
    write_sidecar(sources, "hel", -500.0)
    write_sidecar(sources, "vert", 250.0)
    config = configured(
        sources, FIELD_FILE_VERT="vert.npy", ENABLE_ERRFIELD=False,
        CURRENT_TOR=0.625 if active[0] else 0.0, CURRENT_HEL=-0.7 if active[1] else 0.0,
        CURRENT_VERT=0.125 if active[2] else 0.0, CONFIG_TOR=0.8, CONFIG_HEL=0.25, CONFIG_VERT=2.0,
        POLARITY_TOR="reversed", POLARITY_HEL="default", POLARITY_VERT="reversed",
    )
    settings = config["MAGNETIC"]
    assert [settings[f"REFERENCE_CURRENT_A_{key}"] for key in ("TOR", "HEL", "VERT")] == [1000, -500, 250]
    expected_multipliers = np.array([-0.5, -0.35, -1.0]) * active
    np.testing.assert_allclose([settings[f"MULTIPLIER_{key}"] for key in ("TOR", "HEL", "VERT")],
                               expected_multipliers)
    expected = np.broadcast_to((expected_multipliers @ VECTORS)[:, None, None, None], (3, *COUNTS))
    for mesh_type in (Mesh, TorchMesh):
        mesh = mesh_type(0.72, 0.19)
        load_magnetic_field(mesh, settings)
        np.testing.assert_allclose(np.stack((mesh.Bx, mesh.By, mesh.Bz)), expected, rtol=0, atol=4e-15)
    before = set(sources.iterdir())
    field = load_field(config)
    phi = 1.5 * field.dphi
    points = np.array([[0.08, 0.4, phi], [0.08, 0.4, phi + field.phi_max]])
    bx, by, bz = expected_multipliers @ VECTORS
    cos_phi, sin_phi = np.cos(field.phi_max), np.sin(field.phi_max)
    probes = [[bx, by, bz], [bx * cos_phi + by * sin_phi, by * cos_phi - bx * sin_phi, bz]]
    result = field.evaluate(points, "toroidal")
    np.testing.assert_allclose(result, probes, rtol=0, atol=6e-15)
    np.testing.assert_allclose(result, mesh.interpField(torch.as_tensor(points), Cart=False).T.numpy(),
                               rtol=0, atol=6e-15)
    assert set(sources.iterdir()) == before


def test_disabled_uses_unity_gains_and_rejects_an_inactive_vector(sources):
    settings = configured(sources, ENABLE_ERRFIELD=False)["MAGNETIC"]
    assert [settings[f"CONFIG_{coil}"] for coil in ("TOR", "HEL", "VERT")] == [1.0, 1.0, 1.0]
    assert settings["ERROR_FIELD_XYZ_T"] == [0.0, 0.0, 0.0]
    assert settings["MULTIPLIER_HEL"] == -0.9
    assert "FIELD_FILE_VERT" not in settings
    with pytest.raises(ConfigError, match="ERROR_FIELD_XYZ_T.*unused"):
        configured(sources, ENABLE_ERRFIELD=False, ERROR_FIELD_XYZ_T=[0.0, 0.0, 0.0])


def test_explicit_polarity_overrides_preset(sources):
    settings = configured(sources, CONFIG_HEL="reverse_helical", POLARITY_HEL="default")["MAGNETIC"]
    assert settings["CONFIG_HEL"] == 0.902284
    assert settings["MULTIPLIER_HEL"] == -0.902284 * 0.9


@pytest.mark.parametrize("key,value", [
    ("REFERENCE_CURRENT_A", 0.0), ("REFERENCE_CURRENT_A", "1000"), ("REFERENCE_CURRENT_A", float("nan")),
    ("RMAJOR_M", 0.73), ("RMINOR_M", False), ("MAGNETIC_PERIODICITY", [0, 1, 1]),
    ("STORED_MESH_COUNTS", [4, 8, 60]), ("FULL_MESH_COUNTS", [4, 8, 61]),
    ("ANGULAR_GRID", {}), ("COMPONENT_ORDER", ["y", "x", "z"]),
    ("AXIS_ORDER", ["component", "phi", "r", "theta"]), ("UNITS", "G"),
])
def test_invalid_sidecar_rejected(sources, key, value):
    write_sidecar(sources, "hel", **{key: value})
    with pytest.raises(ConfigError, match=rf"hel\.json.*{key}"):
        configured(sources)


def test_vertical_basis_required_if_active_and_checked_when_supplied(sources):
    with pytest.raises(ConfigError, match="FIELD_FILE_VERT is required"):
        configured(sources, CURRENT_VERT=0.1)
    write_sidecar(sources, "vert").write_text("{broken")
    with pytest.raises(ConfigError, match=r"vert\.json"):
        configured(sources, FIELD_FILE_VERT="vert.npy")


def test_descendant_keeps_the_published_calibration(sources):
    write_sidecar(sources, "vert", 500.0)
    configured(sources, FIELD_FILE_VERT="vert.npy", CURRENT_VERT=0.125, ERROR_FIELD_XYZ_T=[0., 0., 1e-4])
    parent = resolve_config(sources / "magnetic.json", "magnetic", sources)
    with start_stage(parent.paths, parent.configuration) as run:
        run.mark_complete({"DETECTED_LCFS_INDEX": 0, "AVAILABLE_SURFACE_INDICES": [0]})
    write_sidecar(sources, "vert", -200.0)
    path = sources / "profile.json"
    path.write_text(json.dumps({"ANALYSIS": {"NAME": "test", "PROFILE": "core"}}))
    child = resolve_config(path, "flux_profile", sources).configuration
    assert child["MAGNETIC"] == parent.configuration["MAGNETIC"]
    assert child["MAGNETIC"]["MULTIPLIER_VERT"] == 0.25


@pytest.mark.parametrize("vector", [[0., 0., 0.], [0.003, -0.001, 0.], [0., 0., 0.002], [0.003, 0., -0.002]])
@pytest.mark.parametrize("current", [0., 0.625])
def test_cartesian_error_added_once_in_each_sector_and_sol(sources, vector, current, monkeypatch):
    # Build coil nodes from a continuous, rotating vector for a seam test.
    phi = np.arange(1, 13) * np.pi / 30
    values = np.stack([np.cos(phi), -np.sin(phi), np.full_like(phi, 2.0)])
    np.save(sources / "tor.npy", np.broadcast_to(values[:, None, None, :], (3, *COUNTS)))
    options = dict(CURRENT_TOR=current, CURRENT_HEL=0., CONFIG_TOR=0.36)
    off = configured(sources, **options, ENABLE_ERRFIELD=False)
    on = configured(sources, **options, ERROR_FIELD_XYZ_T=vector)
    meshes = [Mesh(), Mesh()]
    for mesh, config in zip(meshes, (off, on)):
        load_magnetic_field(mesh, config["MAGNETIC"])
    angles = np.deg2rad([12., 72. - 1e-7, 72. + 1e-7, 156., 300.])
    rtp = np.column_stack([np.full_like(angles, 0.07), np.full_like(angles, 0.4), angles])
    xyz = coordtrans.RTP_to_XYZ_many(rtp)
    reference = np.stack([meshes[0].interpField(point, Cart=False)[0] for point in rtp])
    expected = reference + vector
    numpy_field = np.stack([meshes[1].interpField(point, Cart=False)[0] for point in rtp])
    np.testing.assert_allclose(numpy_field, expected, rtol=0., atol=2e-15)
    public_field = load_field(on)
    np.testing.assert_allclose(public_field.evaluate(rtp, "toroidal"), numpy_field, rtol=0., atol=2e-15)
    np.testing.assert_allclose(public_field.evaluate(xyz), expected, rtol=0., atol=2e-15)
    dev = torch.device("cpu")
    monkeypatch.setattr(coordtrans, "device", dev)
    mesh = build_torch_magnetic_field(on["MAGNETIC"], on["GEOMETRY"], dev)
    torch_field = mesh.interpField(torch.as_tensor(rtp), Cart=False).T.cpu().numpy()
    np.testing.assert_allclose(torch_field, expected, rtol=0., atol=2e-15)
    sol_field = compile_safe_interp_field(mesh, torch.as_tensor(xyz)).T.cpu().numpy()
    np.testing.assert_allclose(sol_field, expected, rtol=0., atol=2e-15)
    np.testing.assert_allclose(torch_field[1], torch_field[2], rtol=0., atol=9e-10)


@pytest.mark.parametrize("settings,periods", [
    ({"ENABLE_ERRFIELD": False}, 5),
    ({"ERROR_FIELD_XYZ_T": [0., 0., 0.]}, 5),
    ({"ERROR_FIELD_XYZ_T": [0., 0., 1e-4]}, 5),
    ({"ERROR_FIELD_XYZ_T": [0., 1e-9, 1e-4]}, 1),
    ({}, 1),
])
def test_physical_period_images_and_actual_plane_preference(sources, settings, periods):
    field_periods = _physical_field_periods(configured(sources, **settings))
    assert field_periods == periods
    assert _lcfs_plane_index(np.array([12., 84.]), 84., field_periods) == 1
    if periods > 1:
        assert _lcfs_plane_index(np.array([84., 156.]), 12., field_periods) == 0
    else:
        with pytest.raises(ValueError, match="corresponding Poincaré plane"):
            _lcfs_plane_index(np.array([84., 156.]), 12., field_periods)
