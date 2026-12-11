"""Module execution entrypoint for python3 -m alginate_gel_viscosity."""

from __future__ import annotations

import sys
from typing import Sequence

from alginate_gel_viscosity.cli import main


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke the CLI dispatcher and translate errors into clean exit codes."""
    try:
        return int(main(argv))
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(run_entrypoint(sys.argv[1:]))
