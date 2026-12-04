"""Common invocation for the forthcoming v2 stage commands."""

import argparse
from pathlib import Path

from illiad.config import ConfigError, resolve_config


def parse_stage_args(stage, argv=None):
    """Read INPUTS or --inputs and return (resolved configuration, rerun flag)."""
    invocation_dir = Path.cwd()
    parser = argparse.ArgumentParser(description=f"Resolve an ILLIAD {stage} configuration.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("input_file", nargs="?", metavar="INPUTS")
    inputs.add_argument("--inputs", metavar="INPUTS")
    parser.add_argument("--rerun", action="store_true", help="Intentionally replace an existing leaf stage.")
    args = parser.parse_args(argv)
    try:
        return resolve_config(args.inputs or args.input_file, stage, invocation_dir), args.rerun
    except ConfigError as exc:
        parser.error(str(exc))
