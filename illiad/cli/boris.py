"""Installed v2 ion-transport command."""

import os
import sys

from ._config import parse_stage_args
from ..stages import StageType


def main(argv=None):
    resolved, rerun = parse_stage_args(StageType.ION_TRANSPORT, argv)
    from ..workflows.transport import run_ion_transport

    try:
        run_ion_transport(resolved, rerun=rerun, method=os.environ.get("ILLIAD_BORIS_METHOD", "torch"))
    except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
        print(f"illiad-boris: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
