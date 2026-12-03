"""Allow ``python -m lithosim_core`` when the package is on ``sys.path``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
