"""Pytest bootstrap.

The bundled Python distribution enables ``safe_path``, which removes the
current directory from ``sys.path``.  Pytest is invoked from the project root,
so add it explicitly before test modules import ``lithosim_core``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
