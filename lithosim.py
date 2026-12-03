#!/usr/bin/env python
"""LithoSim command-line entry point.

Usage::

    python lithosim.py --target line --width 100nm
    python lithosim.py --module all --outdir results
"""

from __future__ import annotations

import sys
from pathlib import Path

# The bundled Python configuration may enable safe-path mode, which omits the
# script directory from sys.path.  Add the project root explicitly so that the
# ``lithosim_core`` package is importable regardless of the working directory.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from lithosim_core.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
