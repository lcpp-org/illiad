"""Smoke checks for the installed distribution and its console scripts."""

from importlib.util import find_spec
from importlib.metadata import distribution, version
import subprocess

import pytest


COMMANDS = {
    "illiad-poincare": "magnetic",
    "illiad-flux-profile": "flux_profile",
    "illiad-boris": "ion_transport",
}


def test_core_imports():
    import illiad
    import illiad.flux
    import illiad.mesh
    import illiad.poincare
    import illiad.workflows.flux
    import illiad.workflows.poincare
    import illiad.workflows.transport

    assert find_spec("illiad.io") is None

    assert illiad.__version__ == version("illiad-fieldlines")


def test_installed_commands():
    scripts = distribution("illiad-fieldlines").entry_points.select(group="console_scripts")
    assert {script.name for script in scripts} == COMMANDS.keys() | {"illiad-fieldsolver"}


def test_fieldsolver_help(tmp_path):
    result = subprocess.run(["illiad-fieldsolver", "--help"], cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    assert "usage:" in result.stdout.lower()
    assert "--inputs" in result.stdout


def test_fieldsolver_rejects_flat_inputs(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"ANLYS_DIR": "run"}')
    result = subprocess.run(["illiad-fieldsolver", str(path)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2 and "Unknown key fieldsolver.ANLYS_DIR" in result.stderr
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("command", COMMANDS)
def test_cli_help(command, tmp_path):
    result = subprocess.run(
        [command, "--help"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "usage:" in result.stdout.lower()
    assert "--inputs" in result.stdout and "--rerun" in result.stdout


@pytest.mark.parametrize("command,stage", COMMANDS.items())
def test_cli_rejects_flat_inputs(command, stage, tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"ANLYS_DIR": "run"}')
    result = subprocess.run([command, str(path)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2
    assert f"ANLYS_DIR is not a writable section or key for {stage}" in result.stderr
    assert not (tmp_path / "output").exists()
