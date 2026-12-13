"""Installed command for generating magnetic reference fields."""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate magnetic basis fields from coil geometry.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("input_file", nargs="?", metavar="INPUTS")
    inputs.add_argument("--inputs", metavar="INPUTS")
    args = parser.parse_args(argv)

    from .._config_schema import ConfigError
    from ..workflows.fieldsolver import run_fieldsolver

    try:
        run_fieldsolver(args.inputs or args.input_file)
    except ConfigError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
        print(f"illiad-fieldsolver: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
