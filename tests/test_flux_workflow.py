"""CPU profile publication on synthetic indexed circular magnetic surfaces."""

import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

import illiad
from illiad.config import resolve_config
from illiad.flux import calculator, interpolator
from illiad.manifest import read_manifest, start_stage
from illiad.poincare_io import FORWARD_COUNTS_FILENAME, PHI_FILENAME, plane_path
from illiad.workflows import flux


@pytest.fixture
def parent(tmp_path, request):
    double = getattr(request, "param", False)
    angles = np.arange(1, 13) * 2*np.pi / 60
    basis = np.zeros((3, 5, 8, len(angles)))
    basis[0], basis[1] = -np.sin(angles), -np.cos(angles)
    np.save(tmp_path / "tor.npy", basis)
    np.save(tmp_path / "hel.npy", 0*basis)
    path = tmp_path / "magnetic.json"
    path.write_text(json.dumps({
        "ANALYSIS": {"NAME": "torus"},
        "MAGNETIC": {"FIELD_FILE_TOR": "tor.npy", "FIELD_FILE_HEL": "hel.npy", "ENABLE_ERRFIELD": False},
        "SAMPLING": {"NLINES": 4, "NPLANES": 6},
        "INTEGRATION": {"DOUBLE_LINE": double},
    }))
    magnetic = resolve_config(path, "magnetic", tmp_path)
    phi = np.array(magnetic.configuration["SAMPLING"]["PHI_DEG"])
    with start_stage(magnetic.paths, magnetic.configuration) as run:
        np.save(magnetic.paths.data / PHI_FILENAME, phi)
        theta = np.arange(32)*2*np.pi/32
        counts = np.empty((4, len(phi)), dtype=np.int64)
        for i, angle in enumerate(phi):
            # Concentric circles about a slightly displaced magnetic axis.
            radii = np.array([0.16, 0.12 + i*0.002, 0.05 + i*0.002, 0.0])
            xy = 0.015 + radii[:, None] * np.exp(1j*theta)
            plane = np.stack((np.angle(xy) % (2*np.pi), np.abs(xy)), axis=1)
            if double:
                split = 10 + i
                counts[:, i] = len(theta) - split
                plane = np.concatenate((plane[:, :, split:], plane[:, :, :split][:, :, ::-1]), axis=2)
            np.save(plane_path(magnetic.paths.data, i), plane)
        results = {"DETECTED_LCFS_INDEX": 0, "AVAILABLE_SURFACE_INDICES": [0, 1, 2, 3],
                   "NPLANES": len(phi), "PHI_DEG_FILE": PHI_FILENAME}
        if double:
            np.save(magnetic.paths.data / FORWARD_COUNTS_FILENAME, counts)
            results["FORWARD_COUNTS_FILE"] = FORWARD_COUNTS_FILENAME
        run.mark_complete(results)
    return magnetic.paths


def profile(tmp_path, name="core", *, product="fields", alpha=1, gradient=None, plot_all=False, big_mesh=True,
            target_planes=6, use_defaults=False, debug=None):
    config = {"ANALYSIS": {"NAME": "torus", "PROFILE": name},
              "FLUX": {"PRODUCT": product, "NPHI": 2, "NTHETA": 24, "MAX_SUBSETS": 1,
                       "LCFS_INDEX": 1, "PLOT_ALL": plot_all, "BIG_MESH": big_mesh}}
    if not use_defaults:
        config["FLUX"]["FOURIER_MODES"] = 8
    if product == "fields":
        config["GRADIENT"] = gradient or {"FILTER_OUTSIDE_LCFS": False}
        config["INTERPOLATION"] = {"NPHI": target_planes}
        if "INPUT_FIELD_FILE" not in config["GRADIENT"] and not use_defaults:
            config["INTERPOLATION"].update(ALPHA=alpha, GUESS_PHI_INDEX=-1, MODE="3d",
                                           RBF_PHI_HALF_WINDOW=1, RBF_POINTS_PER_SURFACE_PER_PHI=8,
                                           RBF_NEIGHBORS=12, RBF_SMOOTHING=1.0, RBF_EPSILON=1000.0)
        if debug is not None:
            config["INTERPOLATION"]["DEBUG"] = debug
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    return resolve_config(path, "flux_profile", tmp_path)


@pytest.mark.parametrize("error", [None, [0., 0., 0.], [0., 0., 1e-4], [1e-9, 0., 1e-4]])
def test_fitted_profile_uses_the_assembled_field_symmetry(parent, tmp_path, error):
    if error is not None:
        document = json.loads(parent.manifest.read_text())
        document["configuration"]["MAGNETIC"].update(ENABLE_ERRFIELD=True, ERROR_FIELD_XYZ_T=error)
        parent.manifest.write_text(json.dumps(document))
    config = profile(tmp_path, target_planes=30).configuration
    # Twelve degrees is absent in the saved 60-degree grid and shares a
    # magnetic period image with 300. The actual 60-degree plane is preferred.
    if error and error[0]:
        with pytest.raises(ValueError, match="target 12 deg"):
            flux._plane_inputs(config, parent)
    else:
        _, _, _, lcfs_indices, _ = flux._plane_inputs(config, parent)
        assert lcfs_indices[0] == 4
        assert lcfs_indices[4] == 0


@pytest.mark.parametrize("interactive", [True, False], ids=["terminal", "redirected"])
def test_fields_progress_and_defaults(parent, tmp_path, monkeypatch, capsys, interactive):
    cfg = profile(tmp_path, use_defaults=True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: interactive)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Workflow must not show a figure"))

    fit_fourier = calculator.fit_fourier_contour
    sample_surface = interpolator._surface_points
    rbf = interpolator.RBFInterpolator
    modes, max_points, fit_options = set(), set(), set()

    def record_fourier(*args, **kwargs):
        modes.add(kwargs["modes"])
        return fit_fourier(*args, **kwargs)

    def record_samples(*args, **kwargs):
        max_points.add(kwargs["max_points"])
        return sample_surface(*args, **kwargs)

    def record_rbf(*args, **kwargs):
        fit_options.add(tuple(kwargs[key] for key in ("kernel", "neighbors", "smoothing", "epsilon")))
        return rbf(*args, **kwargs)

    monkeypatch.setattr(calculator, "fit_fourier_contour", record_fourier)
    monkeypatch.setattr(interpolator, "_surface_points", record_samples)
    monkeypatch.setattr(interpolator, "RBFInterpolator", record_rbf)
    results = flux.run_flux_profile(cfg)
    assert modes == {24}
    assert max_points == {720}
    assert fit_options == {("multiquadric", 96, 0.01, 100.0)}
    psi_norm = np.load(cfg.paths.data / results["NORMALIZED_FLUX_FILE"])
    assert results["PROFILE_PLANE_INDEX"] == np.argmax(np.nansum(1 - psi_norm, axis=0))

    output = capsys.readouterr()
    assert "Calculating normalized flux...\n" in output.out
    assert "Calculating normalized flux... done (" in output.out
    assert "Computing electric field from the normalized potential... done (" in output.out
    assert f"Completed {cfg.paths.directory}" in output.out
    if interactive:
        assert "Reconstructing flux: 100%" in output.err and "2/2 [" in output.err
        assert "Interpolating normalized flux: 100%" in output.err and "6/6 [" in output.err
    else:
        assert output.err == "" and "\r" not in output.out and output.out.endswith("\n")
        assert "Interpolating normalized flux: 1/6 planes (17%), elapsed " in output.out
        assert "Interpolating normalized flux: 6/6 planes (100%), elapsed " in output.out
        assert "Reconstructing flux: 2/2 planes (100%), elapsed " in output.out
    log = (cfg.paths.logs / "flux_profile.log").read_text()
    assert "Interpolating normalized flux: completed 6 planes in " in log
    assert "Completed " in log


def test_interpolation_debug_saves_without_showing(parent, tmp_path, monkeypatch):
    cfg = profile(tmp_path, use_defaults=True, debug=True)
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("DEBUG must work without a display"))
    flux.run_flux_profile(cfg)
    assert (cfg.paths.plots / "selected_flux_profile.png").is_file()
    log = (cfg.paths.logs / "flux_profile.log").read_text()
    assert "Interpolation DEBUG: selected source profile diagnostic saved" in log


def test_installed_reconstruction_and_rerun(parent, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = profile(tmp_path, product="reconstruction")
    def cli():
        return subprocess.run(["illiad", "flux-profile", cfg.input_file],
                              capture_output=True, text=True, timeout=90)
    run = cli()
    assert run.returncode == 0, run.stderr
    paths = cfg.paths
    doc = read_manifest(paths)
    assert doc["configuration"] == cfg.configuration
    result = doc["results"]
    assert result["PRODUCT"] == "reconstruction" and result["SELECTED_LCFS_INDEX"] == 1
    assert "FIELD_FILE_ELECTRIC" not in result and result["ALPHA"] is None
    assert paths.directory == parent.directory / "profiles/core"
    raw = np.load(paths.data / result["NORMALIZED_FLUX_FILE"])
    # Uniform toroidal B on each plane gives an area ratio; planes 2 and 5 were read.
    edge = np.array([0.124, 0.130])
    radii = np.array([edge, edge, [0.054, 0.060], [0, 0]])
    expected_flux = 0.486 * np.pi * radii**2  # unity gain with correction disabled, in webers
    np.testing.assert_allclose(np.load(paths.data / result["TOROIDAL_FLUX_FILE"]), expected_flux, atol=1e-12)
    np.testing.assert_allclose(raw, (radii/edge)**2, atol=1e-12)
    np.testing.assert_array_equal(np.load(paths.data / result["RECONSTRUCTION_PHI_FILE"]), [180, 360])
    np.testing.assert_array_equal(np.load(paths.data / result["VALID_SURFACES_FILE"]),
                                  [[False]*2, [True]*2, [True]*2, [False]*2])
    assert np.isfinite(np.load(paths.data / result["POINT_MESH_FILE"])[1]).all()
    assert (paths.plots / "flux_by_surface.png").is_file()
    assert {p.name for p in paths.plots.iterdir()} == {"flux_by_surface.png"}
    assert cli().returncode == 1
    subprocess.run([sys.executable, "-m", "illiad", "flux-profile", cfg.input_file, "--rerun"],
                   check=True, timeout=90)
    np.testing.assert_array_equal(np.load(paths.data / result["NORMALIZED_FLUX_FILE"]), raw)
    archive, = paths.output_root.glob(".illiad/torus/archive-*/torus/profiles/core/manifest.json")
    assert json.loads(archive.read_text()) == doc
    assert {p.name for p in paths.plots.iterdir()} == {"flux_by_surface.png"}

    assert illiad.flux_profile(cfg.input_file, rerun=True) == result
    np.testing.assert_array_equal(np.load(paths.data / result["NORMALIZED_FLUX_FILE"]), raw)


def test_incomplete_selected_lcfs_fails_stage(parent, tmp_path):
    path = plane_path(parent.data, 2)
    plane = np.load(path)
    plane[1, :, 9:] = np.nan  # The selected boundary covers only a quarter-turn.
    np.save(path, plane)
    cfg = profile(tmp_path, product="reconstruction", plot_all=True)
    with pytest.raises(ValueError, match=r"Selected LCFS 1.*180 deg"):
        flux.run_flux_profile(cfg)
    assert not read_manifest(cfg.paths, require_complete=False)["complete"]
    assert not (cfg.paths.data / "psi_norm.npy").exists()
    assert not list(cfg.paths.plots.iterdir())


def test_containment_uses_the_shaped_lcfs(parent, tmp_path):
    theta = np.arange(32)*2*np.pi/32
    center = 0.015 + 0.008j
    # The inner circle crosses the short side of the LCFS while its maximum
    # radius remains below the maximum radius of the LCFS.
    for i in (2, 5):
        path = plane_path(parent.data, i)
        plane = np.load(path)
        radii = np.array([0.1 + 0.02*np.cos(2*theta), np.full_like(theta, 0.085), 0*theta])
        xy = center + radii*np.exp(1j*theta)
        plane[1:] = np.stack((np.angle(xy), np.abs(xy)), axis=1)
        np.save(path, plane)
    cfg = profile(tmp_path, product="reconstruction")
    result = flux.run_flux_profile(cfg)
    valid = np.load(cfg.paths.data / result["VALID_SURFACES_FILE"])
    assert valid[1].all() and not valid[2].any()
    assert np.isnan(np.load(cfg.paths.data / result["POINT_MESH_FILE"])[2]).all()


@pytest.mark.parametrize("parent", [False, True], indirect=True, ids=["single", "double"])
def test_fields_and_alpha(parent, tmp_path):
    fields = []
    for alpha in (1, 2):
        cfg = profile(tmp_path, f"alpha{alpha}", alpha=alpha, target_planes=30)
        result = flux.run_flux_profile(cfg)
        assert result == read_manifest(cfg.paths)["results"]
        assert {p.name for p in cfg.paths.plots.iterdir()} == {"flux_by_surface.png", "selected_flux_profile.png"}
        assert result["ALPHA"] == alpha and result["ELECTRIC_FIELD_UNITS"] == "1/m"
        data = cfg.paths.data
        raw = np.load(data / result["NORMALIZED_GRID_FILE"])
        scalar = np.load(data / result["POTENTIAL_FILE"])
        np.testing.assert_allclose(scalar, 1 - raw**alpha)
        assert scalar.shape == (30, 8, 5)
        # Six saved planes and their 72-degree images cover these targets.
        # Only the 180- and 360-degree planes had full reconstructions.
        # At theta=2pi the r=0.1425 node is 0.1275 m from the displaced axis.
        # The last two saved planes (300 and 360 deg) enclose this node.
        phi = np.asarray(cfg.configuration["INTERPOLATION"]["PHI_DEG"])
        confined = np.isin(phi % 72, [300 % 72, 360 % 72])
        np.testing.assert_array_equal(raw[~confined, -1, 3], 1.0)
        assert np.all(raw[confined, -1, 3] != 1.0)
        electric = np.load(data / result["FIELD_FILE_ELECTRIC"])
        assert electric.shape == (3, 5, 8, 30)
        assert result["FIELD_FILE_DENSITY"] == result["POTENTIAL_FILE"]
        fields.append((raw, electric))
    np.testing.assert_array_equal(fields[0][0], fields[1][0])
    assert not np.allclose(fields[0][1], fields[1][1])


def test_supplied_voltage_and_mask(parent, tmp_path):
    r = np.linspace(0, 0.19, 5)
    potential = np.broadcast_to(9*r*r, (7, 8, 5))
    np.save(tmp_path / "V.npy", potential)
    cfg = profile(tmp_path, target_planes=7, plot_all=True, big_mesh=False, gradient={"INPUT_FIELD_FILE": "V.npy", "INPUT_FIELD_UNITS": "volts",
                                      "FILTER_OUTSIDE_LCFS": True, "FILTER_BUFFER_M": 0.0})
    result = flux.run_flux_profile(cfg)
    assert result["POINT_MESH_FILE"] == "lcfs_points.npy"
    plots = cfg.paths.plots
    assert {p.name for p in plots.iterdir()} == {"flux_by_surface.png", "fields", "reconstruction"}
    assert {p.name for p in (plots / "fields").iterdir()} == {f"fields_{i:04d}.png" for i in range(7)}
    assert {p.name for p in (plots / "reconstruction").iterdir()} == {"splines_0000.png", "splines_0001.png"}
    assert result["ALPHA"] is None and "FIELD_FILE_DENSITY" not in result
    assert result["ELECTRIC_FIELD_UNITS"] == "V/m" and "NORMALIZED_GRID_FILE" not in result
    np.testing.assert_array_equal(np.load(cfg.paths.data / result["POTENTIAL_FILE"]), potential)
    electric = np.load(cfg.paths.data / result["FIELD_FILE_ELECTRIC"])
    np.testing.assert_allclose(electric[0, :3, -1, -1], -18*r[:3], atol=1e-14)
    np.testing.assert_array_equal(electric[:, -1], 0)


def test_preflight(parent, tmp_path):
    with pytest.raises(ValueError, match="ALPHA"):
        profile(tmp_path, alpha=-1)
    with pytest.raises(ValueError, match=r"corresponding Poincaré plane for target 51\.4286 deg"):
        flux.run_flux_profile(profile(tmp_path, target_planes=7))
    cfg = profile(tmp_path)
    plane_path(parent.data, 2).unlink()
    with pytest.raises(FileNotFoundError):
        flux.run_flux_profile(cfg)
    assert not cfg.paths.directory.parent.exists()
    parent.manifest.unlink()
    with pytest.raises(ValueError, match="Ancestor"):
        profile(tmp_path)
    assert not cfg.paths.directory.parent.exists()


def test_bad_override_leaves_previous_profile_intact(parent, tmp_path):
    cfg = profile(tmp_path, product="reconstruction")
    result = flux.run_flux_profile(cfg)
    np.save(tmp_path / "wrong.npy", np.zeros((5, 8, 7)))  # Transposed scalar grid.
    override = profile(tmp_path, target_planes=7, gradient={"INPUT_FIELD_FILE": "wrong.npy"})
    with pytest.raises(ValueError, match="shape"):
        flux.run_flux_profile(override, rerun=True)
    assert read_manifest(cfg.paths)["results"] == result
    assert not list(cfg.paths.output_root.glob(".illiad/torus/archive-*"))


@pytest.mark.parametrize("failure", ["numerics", "write"])
def test_failure_remains_incomplete(parent, tmp_path, monkeypatch, failure):
    cfg = profile(tmp_path)
    def fail(*args, **kwargs):
        raise OSError("synthetic failure")
    if failure == "numerics":
        monkeypatch.setattr(flux.FluxCalculator, "normalize_fluxes", fail)
    else:
        original = np.save
        def save(path, *args):
            if path.name == "electric_xyz.npy":
                fail()
            original(path, *args)
        monkeypatch.setattr(np, "save", save)
    with pytest.raises(OSError, match="synthetic failure"):
        flux.run_flux_profile(cfg)
    assert not read_manifest(cfg.paths, require_complete=False)["complete"]
    assert "Traceback" in (cfg.paths.logs / "flux_profile.log").read_text()
