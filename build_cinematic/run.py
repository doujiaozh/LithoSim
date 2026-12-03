"""Entry point that makes the project importable under the safe-path runtime."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_cinematic.film import main  # noqa: E402

if __name__ == "__main__":
    main()
