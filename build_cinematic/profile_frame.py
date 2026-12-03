import cProfile
import pstats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_cinematic.film import render_frame  # noqa: E402

render_frame(39.0)
pr = cProfile.Profile()
pr.enable()
for i in range(3):
    render_frame(39.0 + i * 0.04)
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(24)
