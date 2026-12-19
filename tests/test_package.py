"""Smoke checks for the installed Python and command-line interfaces."""

from importlib.metadata import distribution, version
from importlib.util import find_spec
import subprocess
import sys

import pytest

import illiad
from illiad.cli import main
from illiad.config import ConfigError


COMMANDS = {
    "fieldsolver": "fieldsolve",
    "poincare": "poincare",
    "flux-profile": "flux_profile",
    "boris": "boris",
}


def test_core_imports():
    import illiad.flux
    import illiad.mesh
    from illiad.workflows import fieldsolver, flux, poincare, transport

    assert illiad.fieldsolve is fieldsolver.run_fieldsolver
    assert illiad.poincare is poincare.run_poincare
    assert illiad.flux_profile is flux.run_flux_profile
    assert illiad.boris is transport.run_ion_transport
    assert find_spec("illiad.io") is None
    assert find_spec("illiad.poincare") is None
    assert find_spec("illiad.boris") is None
    assert find_spec("illiad.cli").submodule_search_locations is None
    assert illiad.__version__ == version("illiad-fieldlines")


def test_installed_commands():
    scripts = distribution("illiad-fieldlines").entry_points.select(group="console_scripts")
    assert [(s.name, s.value) for s in scripts] == [("illiad", "illiad.cli:main")]


def test_lightweight_help_and_version(tmp_path):
    code = """
import sys
import illiad
from illiad.cli import main

for args in (["--help"], ["--version"], *([command, "--help"] for command in sys.argv[1:])):
    try:
        main(args)
    except SystemExit as exc:
        assert exc.code == 0
assert not {"numpy", "scipy", "matplotlib", "warp", "illiad.workflows"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", code, *COMMANDS], cwd=tmp_path, check=True)


@pytest.mark.parametrize("prefix", [["illiad"], [sys.executable, "-m", "illiad"]])
def test_cli_help_and_version(tmp_path, prefix):
    def output(*args):
        return subprocess.check_output([*prefix, *args], cwd=tmp_path, text=True)

    assert output("--version").strip() == f"illiad {illiad.__version__}"
    help_text = output("--help")
    for command in COMMANDS:
        assert command in help_text
        usage = output(command, "--help")
        assert "INPUTS" in usage and "--inputs" not in usage
        assert ("--rerun" in usage) == (command != "fieldsolver")


@pytest.mark.parametrize("command, name", COMMANDS.items())
def test_public_inputs_and_dispatch(command, name, tmp_path, monkeypatch):
    path = tmp_path / "missing.json"
    for arg in (str(path), path):
        with pytest.raises(ConfigError, match="missing.json"):
            getattr(illiad, name)(arg)

    calls = []
    monkeypatch.setattr(illiad, name, lambda path, **options: calls.append((path, options)))
    args = [command, "input.json"]
    assert main(args) == 0
    if command == "fieldsolver":
        assert calls == [("input.json", {})]
    else:
        assert main([*args, "--rerun"]) == 0
        assert calls == [("input.json", {"rerun": False}), ("input.json", {"rerun": True})]


@pytest.mark.parametrize("args", [
    [], ["illiad-poincare", "input.json"], ["poincare", "--inputs", "input.json"],
    ["fieldsolver", "input.json", "--rerun"],
])
def test_cli_usage_errors(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("command, error", [
    ("fieldsolver", "ANLYS_DIR is not a writable section or key for fieldsolver"),
    ("poincare", "ANLYS_DIR is not a writable section or key for magnetic"),
    ("flux-profile", "ANLYS_DIR is not a writable section or key for flux_profile"),
    ("boris", "ANLYS_DIR is not a writable section or key for ion_transport"),
])
def test_cli_rejects_flat_inputs(command, error, tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"ANLYS_DIR": "run"}')
    result = subprocess.run(["illiad", command, str(path)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2 and error in result.stderr
    assert list(tmp_path.iterdir()) == [path]
