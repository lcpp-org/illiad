"""Command-line interface for ILLIAD workflows."""

import argparse
import sys

import illiad


def main(argv: list[str] | None = None) -> int:
    """Run one workflow using its JSON input file."""
    parser = argparse.ArgumentParser(prog="illiad", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {illiad.__version__}")
    commands = parser.add_subparsers(required=True)
    for command, workflow, description in (
        ("fieldsolver", "fieldsolve", "Generate magnetic basis fields from coil geometry."),
        ("poincare", "poincare", "Trace field lines and find the last closed flux surface."),
        ("flux-profile", "flux_profile", "Reconstruct a flux profile and optional fields."),
        ("boris", "boris", "Run full-orbit ion transport."),
    ):
        sub = commands.add_parser(command, help=description, description=description)
        sub.add_argument("input_file", metavar="INPUTS", help="Path to the JSON input file.")
        if command != "fieldsolver":
            sub.add_argument("--rerun", action="store_true", help="Archive and replace an existing leaf stage.")
        sub.set_defaults(workflow=workflow, parser=sub)
    args = parser.parse_args(argv)

    from .config import ConfigError

    run = getattr(illiad, args.workflow)
    try:
        if hasattr(args, "rerun"):
            run(args.input_file, rerun=args.rerun)
        else:
            run(args.input_file)
    except ConfigError as exc:
        args.parser.error(str(exc))
    except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
        print(f"{args.parser.prog}: {exc}", file=sys.stderr)
        return 1
    return 0
