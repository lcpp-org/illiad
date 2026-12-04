"""Smoke checks for the installed distribution and its console scripts."""

from importlib.metadata import version
import subprocess

import pytest


def test_core_imports():
    import illiad
    import illiad.flux
    import illiad.mesh
    import illiad.poincare

    assert illiad.__version__ == version("illiad-fieldlines")


@pytest.mark.parametrize("command", [
    "illiad-fieldsolver",
    "illiad-poincare",
    "illiad-flux-profile",
    "illiad-flux-calc",
    "illiad-flux-grad",
    "illiad-sol-trace",
    "illiad-sol-regularize",
    "illiad-sol-density",
    "illiad-sol-potential",
    "illiad-boris",
])
def test_cli_help(command, tmp_path):
    result = subprocess.run(
        [command, "--help"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "usage:" in result.stdout.lower()
