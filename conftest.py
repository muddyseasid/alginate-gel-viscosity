"""Pytest bootstrap for the src/ layout.

The documented verification commands use ``PYTHONPATH=src`` (see RUNNING.md and
README.md). This conftest additionally makes a bare ``pytest`` invocation from the
repository root import the in-tree package without requiring an editable install.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
