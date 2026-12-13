"""Installed v2 magnetic/Poincaré command."""

import sys

from ._config import parse_stage_args
from ..stages import StageType


def main(argv=None):
    resolved, rerun = parse_stage_args(StageType.MAGNETIC, argv)
    from ..workflows.poincare import run_poincare

    try:
        results = run_poincare(resolved, rerun=rerun)
    except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
        print(f"illiad-poincare: {exc}", file=sys.stderr)
        return 1
    print(f"Completed {resolved.paths.directory} with {results['NPLANES']} planes "
          f"and detected LCFS index {results['DETECTED_LCFS_INDEX']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
