"""Shared timeline for picture and sound."""
from __future__ import annotations

import math
from dataclasses import dataclass

W, H = 1920, 1080
CONTENT_H = 816
BAR = (H - CONTENT_H) // 2  # 132

FPS = 24
DURATION = 90.0

S1, S2, S3, S4, S5 = 0.0, 15.0, 35.0, 55.0, 75.0

INTRO_LINE1 = "光，是这世界最锋利的刀。"
INTRO_LINE2 = "今天，我们在代码里造一台光刻机。"
INTRO_TYPE1_START = 1.15
INTRO_TYPE2_START = 5.35

TERM_CMD = "PS D:\\Code\\LithoSim> python -m pytest -q"
TERM_CMD_START = 75.9
TERM_DOTS_START = 78.55
TERM_DOTS_END = 79.45
TERM_RESULT = "37 passed in 12.28s"
TERM_RESULT_T = 79.62

OPC_SCAN_START = 37.4
OPC_SCAN_END = 40.8
OPC_SCAN_X0 = 40.0
OPC_SCAN_X1 = 1875.0
OPC_LOCK_T = 40.0
OPC_ERROR_T = 42.7

EUV_PID_START = 56.2
EUV_PID_END = 64.2
EUV_PEAK_T = 58.6
WARN_START = 67.2

TITLE_T = 80.9
URL_T = 85.0
FADE_OUT = 88.6


@dataclass(frozen=True)
class KeyEvent:
    t: float
    char: str


def _type_times(text: str, start: float, cps: float, seed: int) -> list[float]:
    """Deterministic, human-ish per-character times with punctuation pauses."""
    times: list[float] = []
    t = start
    rng = 1234567 + seed * 7919
    for i, ch in enumerate(text):
        times.append(t)
        gap = 1.0 / cps
        if ch in "，。":
            gap *= 2.8
        elif ch in "、":
            gap *= 1.8
        # cheap deterministic jitter
        rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
        jitter = 0.78 + 0.44 * ((rng >> 8) % 1000) / 999.0
        t += gap * jitter
    return times


TYPE1_TIMES = _type_times(INTRO_LINE1, INTRO_TYPE1_START, 6.2, 1)
TYPE2_TIMES = _type_times(INTRO_LINE2, INTRO_TYPE2_START, 7.6, 2)


def typed_count(times: list[float], t: float) -> int:
    count = 0
    for item in times:
        if item <= t:
            count += 1
        else:
            break
    return count


TYPE_EVENTS = [
    *[KeyEvent(t, c) for t, c in zip(TYPE1_TIMES, INTRO_LINE1)],
    *[KeyEvent(t, c) for t, c in zip(TYPE2_TIMES, INTRO_LINE2)],
]

TERM_CMD_TIMES = _type_times(TERM_CMD, TERM_CMD_START, 17.0, 3)


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1.0 - (1.0 - x) ** 3


def clamp01(x: float) -> float:
    return min(max(x, 0.0), 1.0)


def pulse(t: float, center: float, attack: float, release: float) -> float:
    """Fast attack / exponential release envelope, 0..1."""
    if t < center:
        return 0.0
    d = t - center
    if d < attack:
        return d / attack
    return math.exp(-(d - attack) / release)
