"""Installed v2 flux-profile command."""

import sys

from ._config import parse_stage_args
from ..stages import StageType


def main(argv=None):
    resolved, rerun = parse_stage_args(StageType.FLUX_PROFILE, argv)
    from ..workflows.flux import run_flux_profile

    try:
        results = run_flux_profile(resolved, rerun=rerun)
    except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
        print(f"illiad-flux-profile: {exc}", file=sys.stderr)
        return 1
    print(f"Completed {resolved.paths.directory} ({results['PRODUCT']}, LCFS {results['SELECTED_LCFS_INDEX']}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
