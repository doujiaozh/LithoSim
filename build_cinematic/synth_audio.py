"""Synthesise the 90 BPM score, mechanical SFX and mix the narration.

Everything is numpy/scipy; no samples are loaded except the five TTS wavs.
"""
from __future__ import annotations

import math
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_cinematic.timeline import (  # noqa: E402
    DURATION,
    OPC_ERROR_T,
    OPC_SCAN_END,
    OPC_SCAN_START,
    S2,
    S3,
    S4,
    S5,
    TERM_CMD_TIMES,
    TERM_DOTS_END,
    TERM_DOTS_START,
    TERM_RESULT_T,
    TYPE_EVENTS,
    WARN_START,
)

SR = 48000
N = int(round(SR * DURATION))
T = np.arange(N, dtype=np.float64) / SR
BEAT = 60.0 / 90.0
BAR = BEAT * 4
AUDIO = ROOT / "build_cinematic" / "audio"


def mtof(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def db(x: float) -> float:
    return 10.0 ** (x / 20.0)


def place(buf: np.ndarray, sig: np.ndarray, start: float, gain: float = 1.0, pan: float = 0.0) -> None:
    """Add a mono or stereo signal into a stereo bus at a time offset."""
    i0 = int(round(start * SR))
    if i0 >= N or i0 + len(sig) <= 0:
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    n = min(len(sig), N - i0)
    if n <= 0:
        return
    if sig.ndim == 1:
        l = math.cos((pan + 1) * math.pi / 4)
        r = math.sin((pan + 1) * math.pi / 4)
        buf[i0 : i0 + n, 0] += sig[:n] * gain * l
        buf[i0 : i0 + n, 1] += sig[:n] * gain * r
    else:
        buf[i0 : i0 + n, 0] += sig[:n, 0] * gain
        buf[i0 : i0 + n, 1] += sig[:n, 1] * gain


def env_exp(n: int, attack: float, decay: float) -> np.ndarray:
    tt = np.arange(n) / SR
    a = np.clip(tt / max(attack, 1e-4), 0.0, 1.0)
    return a * np.exp(-tt / max(decay, 1e-4))


def noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, n)


def onepole_lp(x: np.ndarray, cutoff: float) -> np.ndarray:
    a = 1.0 - math.exp(-2.0 * math.pi * max(cutoff, 20.0) / SR)
    return lfilter([a], [1.0, -(1.0 - a)], x)


def onepole_hp(x: np.ndarray, cutoff: float) -> np.ndarray:
    return x - onepole_lp(x, cutoff)


def bandpass(x: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    sos = butter(order, [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos")
    return sosfilt(sos, x)


# ---------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------
def kick(gain: float = 1.0, seed: int = 1) -> np.ndarray:
    n = int(0.42 * SR)
    tt = np.arange(n) / SR
    freq = 46.0 + 92.0 * np.exp(-tt / 0.045)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-tt / 0.19)
    click = noise(n, seed) * np.exp(-tt / 0.004) * 0.28
    return np.tanh((body + click) * 1.35) * gain


def snare(seed: int = 2, gain: float = 1.0) -> np.ndarray:
    n = int(0.26 * SR)
    tt = np.arange(n) / SR
    nz = bandpass(noise(n, seed), 900, 6200) * np.exp(-tt / 0.10)
    tone = np.sin(2 * np.pi * 185 * tt) * np.exp(-tt / 0.055) * 0.5
    return (nz * 0.9 + tone) * gain


def hat(seed: int = 3, open_: bool = False) -> np.ndarray:
    n = int((0.10 if open_ else 0.045) * SR)
    tt = np.arange(n) / SR
    nz = onepole_hp(noise(n, seed), 7600) * np.exp(-tt / (0.055 if open_ else 0.016))
    return nz * 0.55


def crash(seed: int = 4, dur: float = 2.2) -> np.ndarray:
    n = int(dur * SR)
    tt = np.arange(n) / SR
    nz = onepole_hp(noise(n, seed), 4200) * np.exp(-tt / (dur * 0.30))
    nz *= np.clip(tt / 0.006, 0, 1)
    return nz * 0.5


def bass_note(freq: float, dur: float, gain: float = 1.0) -> np.ndarray:
    n = int(dur * SR)
    tt = np.arange(n) / SR
    saw = 2.0 * ((freq * tt) % 1.0) - 1.0
    sub = np.sin(2 * np.pi * freq * tt)
    env = env_exp(n, 0.006, 0.16)
    return (onepole_lp(saw, 240) * 0.55 + sub * 0.75) * env * gain


def pluck(freq: float, dur: float, gain: float = 1.0, cutoff: float = 2100) -> np.ndarray:
    n = int(dur * SR)
    tt = np.arange(n) / SR
    saw = 2.0 * ((freq * tt) % 1.0) - 1.0
    sq = np.sign(np.sin(2 * np.pi * freq * tt)) * 0.35
    env = env_exp(n, 0.004, 0.13)
    return onepole_lp(saw + sq, cutoff) * env * gain


def pad_note(freq: float, dur: float, gain: float = 1.0, cutoff: float = 850) -> np.ndarray:
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for det in (-0.006, 0.0, 0.007):
        f = freq * (1.0 + det)
        sig += 2.0 * ((f * tt) % 1.0) - 1.0
    sig = onepole_lp(sig / 3.0, cutoff)
    a = np.clip(tt / 0.9, 0, 1)
    r = np.clip((dur - tt) / 1.4, 0, 1)
    return sig * (a * r) ** 1.2 * gain


def bell(freq: float, dur: float = 1.8, gain: float = 1.0) -> np.ndarray:
    n = int(dur * SR)
    tt = np.arange(n) / SR
    sig = np.zeros(n)
    for mult, amp, dec in ((1.0, 1.0, 0.9), (2.01, 0.45, 0.55), (3.92, 0.2, 0.3), (5.4, 0.1, 0.2)):
        sig += amp * np.sin(2 * np.pi * freq * mult * tt) * np.exp(-tt / dec)
    return sig * np.clip(tt / 0.004, 0, 1) * gain


def tick(freq: float = 2400, gain: float = 1.0, seed: int = 5) -> np.ndarray:
    n = int(0.022 * SR)
    tt = np.arange(n) / SR
    click = bandpass(noise(n, seed), 1800, 7000) * np.exp(-tt / 0.0035)
    ping = np.sin(2 * np.pi * freq * tt) * np.exp(-tt / 0.006)
    return (click * 0.8 + ping * 0.5) * gain


def lock_click(gain: float = 1.0) -> np.ndarray:
    n = int(0.65 * SR)
    tt = np.arange(n) / SR
    metal = (
        np.sin(2 * np.pi * 2380 * tt) * np.exp(-tt / 0.10)
        + np.sin(2 * np.pi * 3170 * tt) * np.exp(-tt / 0.07) * 0.7
        + np.sin(2 * np.pi * 1720 * tt) * np.exp(-tt / 0.14) * 0.4
    )
    clack = bandpass(noise(n, 7), 700, 5200) * np.exp(-tt / 0.012)
    thud = np.sin(2 * np.pi * 88 * tt) * np.exp(-tt / 0.09)
    return (metal * 0.22 + clack * 0.9 + thud * 0.7) * gain


def whoosh(dur: float = 0.9, gain: float = 1.0, up: bool = True) -> np.ndarray:
    n = int(dur * SR)
    tt = np.arange(n) / SR
    nz = noise(n, 11)
    nz = bandpass(nz, 220, 5800)
    env = np.sin(np.clip(tt / dur, 0, 1) * math.pi) ** 1.6
    sweep = np.sin(2 * np.pi * np.cumsum(180 + 1100 * (tt / dur) ** 2) / SR) * 0.15
    sig = (nz * 0.55 + sweep) * env
    if not up:
        sig = sig[::-1]
    return sig * gain


def impact(gain: float = 1.0) -> np.ndarray:
    n = int(1.6 * SR)
    tt = np.arange(n) / SR
    freq = 30 + 50 * np.exp(-tt / 0.09)
    boom = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-tt / 0.55)
    nz = onepole_lp(noise(n, 13), 900) * np.exp(-tt / 0.25) * 0.5
    return (boom + nz) * gain


def servo_whirr(dur: float = 0.8, gain: float = 1.0) -> np.ndarray:
    n = int(dur * SR)
    tt = np.arange(n) / SR
    f = 220 + 90 * (tt / dur)
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.3
    tone += np.sin(2 * np.pi * np.cumsum(f * 2.01) / SR) * 0.12
    env = np.sin(np.clip(tt / dur, 0, 1) * math.pi) ** 0.8
    return tone * env * gain


# ---------------------------------------------------------------------------
# reverb (Schroeder, block-vectorised)
# ---------------------------------------------------------------------------
def _comb(x: np.ndarray, delay: int, g: float) -> np.ndarray:
    y = x.copy()
    for start in range(delay, len(x), delay):
        end = min(start + delay, len(x))
        y[start:end] += g * y[start - delay : start - delay + (end - start)]
    return y


def _allpass(x: np.ndarray, delay: int, g: float = 0.7) -> np.ndarray:
    y = -g * x
    y[delay:] += x[:-delay]
    for start in range(delay, len(x), delay):
        end = min(start + delay, len(x))
        y[start:end] += g * y[start - delay : start - delay + (end - start)]
    return y


def reverb_stereo(x: np.ndarray, wet: float = 0.2) -> np.ndarray:
    out = np.zeros_like(x)
    for ch in range(2):
        y = np.zeros(len(x))
        for d, g in ((1557, 0.78), (1617, 0.77), (1491, 0.76), (1422, 0.75)):
            y += _comb(x[:, ch], d + ch * 23, g)
        y *= 0.25
        y = _allpass(y, 225 + ch * 11, 0.7)
        y = _allpass(y, 556 + ch * 7, 0.68)
        out[:, ch] = y
    return x * (1 - wet) + out * wet


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
CHORDS = {
    "Dm": [50, 53, 57],
    "Bb": [46, 50, 53],
    "F": [41, 45, 48],
    "C": [48, 52, 55],
    "Gm": [43, 46, 50],
    "A": [45, 49, 52],
    "D": [50, 54, 57],
    "Dadd9": [50, 54, 57, 64],
}
PROG = ["Dm", "Bb", "F", "C", "Gm", "A", "Dm", "Bb", "F", "C", "Gm", "A", "Dm", "Bb", "F", "C", "Dm"]


def build_music() -> np.ndarray:
    music = np.zeros((N, 2), np.float32)

    # ---- pads: one chord every 8 beats, whole film ------------------------
    k = 0
    while k * 8 * BEAT < 75.0:
        start = k * 8 * BEAT
        name = PROG[k % len(PROG)]
        dur = 8 * BEAT + 1.2
        amp = 0.12 if start < 15 else 0.17
        cutoff = 700 if start < 15 else 1100
        for j, midi in enumerate(CHORDS[name]):
            sig = pad_note(mtof(midi), dur, amp, cutoff)
            place(music, sig, start, 1.0, pan=(-0.45 if j == 0 else 0.0 if j == 1 else 0.45))
        k += 1

    # final chords: unresolved -> major lift -> dark resolve
    for start, name, amp, dur in (
        (75.0, "Dm", 0.18, 6.2),
        (80.9, "Dadd9", 0.24, 4.2),
        (85.0, "F", 0.18, 3.2),
        (87.6, "Dm", 0.16, 2.6),
    ):
        for j, midi in enumerate(CHORDS[name]):
            place(music, pad_note(mtof(midi), dur, amp, 1100), start, 1.0, pan=(-0.5 + j * 0.45))

    # ---- drone / sub -----------------------------------------------------
    drone = (
        np.sin(2 * np.pi * mtof(38) * T) * 0.045
        + np.sin(2 * np.pi * mtof(45) * T + 0.4) * 0.025
        + onepole_lp(noise(N, 21), 140) * 0.015
    )
    drone *= 0.55 + 0.45 * np.clip(T / 8.0, 0, 1)
    drone *= np.clip((DURATION - T) / 3.0, 0, 1)
    music[:, 0] += drone * 0.9
    music[:, 1] += drone * 0.9

    # ---- drums / bass / arp ---------------------------------------------
    beat_k = 0
    while True:
        tb = 15.0 + beat_k * BEAT
        if tb >= 88.0:
            break
        beat_in_bar = beat_k % 4
        full = 35.0 <= tb < 55.0
        half = 55.0 <= tb < 75.0
        build = 15.0 <= tb < 35.0
        if full:
            place(music, kick(0.8, 30 + beat_k), tb, 1.0)
            if beat_in_bar in (1, 3):
                place(music, snare(40 + beat_k, 0.8), tb, 0.9, pan=0.05)
            # 8th hats
            for sub in (0.0, BEAT / 2):
                place(music, hat(50 + beat_k, open_=(sub > 0 and beat_in_bar == 3)), tb + sub, 0.7, pan=0.25)
            # driving bass
            for sub in (0.0, BEAT / 2):
                root = CHORDS[PROG[int(tb / (8 * BEAT)) % len(PROG)]][0] - 12
                place(music, bass_note(mtof(root), BEAT * 0.46, 0.40), tb + sub, 1.0)
        elif half:
            if beat_in_bar == 0:
                place(music, kick(0.7, 80 + beat_k), tb, 1.0)
            if beat_in_bar == 2:
                place(music, snare(90 + beat_k, 0.92), tb, 0.85, pan=0.0)
            place(music, hat(60 + beat_k, open_=beat_in_bar == 3), tb + BEAT / 2, 0.5, pan=-0.2)
            if beat_in_bar == 0:
                root = CHORDS["Dm"][0] - 12 if tb >= 75 else CHORDS[PROG[int(tb / (8 * BEAT)) % len(PROG)]][0] - 12
                place(music, bass_note(mtof(root), BEAT * 1.8, 0.34), tb, 1.0)
        elif build:
            if beat_k % 2 == 0:
                place(music, kick(0.45, 100 + beat_k), tb, 1.0)
            if tb >= 23.0:
                place(music, hat(70 + beat_k), tb + BEAT / 2, 0.35, pan=0.3)
            if tb >= 19.0 and beat_k % 2 == 0:
                root = CHORDS[PROG[int(tb / (8 * BEAT)) % len(PROG)]][0] - 12
                place(music, bass_note(mtof(root), BEAT * 0.9, 0.26), tb, 1.0)
        beat_k += 1

    # arpeggio 19..67, 16th notes
    arp_t = 19.0
    step = 0
    while arp_t < 67.0:
        if arp_t < 55.0:
            name = PROG[int(arp_t / (8 * BEAT)) % len(PROG)]
            tones = [m + 12 for m in CHORDS[name]]
            pattern = (0, 1, 2, 1, 0, 2, 1, 2)
            midi = tones[pattern[step % len(pattern)]]
            g = 0.20 if arp_t < 35 else 0.17
            place(music, pluck(mtof(midi), 0.20, g, cutoff=3200), arp_t, 1.0, pan=(-0.35 if step % 2 else 0.35))
        arp_t += BEAT / 4
        step += 1

    # heartbeat / warning pulse
    for i in range(10):
        tw = 67.2 + i * 0.72
        if tw < 74.6:
            place(music, kick(0.5, 200 + i), tw, 0.8)
            if i % 2 == 0:
                place(music, kick(0.3, 220 + i), tw + 0.23, 0.7)

    # ---- transitions / impacts ------------------------------------------
    for tc in (S2, S3, S4, S5):
        place(music, whoosh(0.9, 0.7), tc - 0.55, 1.0)
        place(music, crash(300 + int(tc), 1.7), tc, 0.6)
        place(music, impact(0.55), tc, 0.8)
    place(music, impact(1.0), 80.9, 1.0)
    place(music, crash(999, 3.0), 80.9, 0.7)
    place(music, bell(mtof(74), 2.6, 0.22), 80.9, 1.0, pan=0.2)
    place(music, bell(mtof(81), 2.2, 0.16), 85.0, 1.0, pan=-0.2)

    # risers into the two biggest cuts
    for start, dur in ((30.2, 4.8), (50.2, 4.8), (70.4, 4.4)):
        n = int(dur * SR)
        tt = np.arange(n) / SR
        f = 70 * 2 ** (tt / dur * 3.0)
        rise = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.10
        nz = bandpass(noise(n, 400 + int(start)), 300, 7000) * (tt / dur) ** 2 * 0.10
        place(music, (rise + nz).astype(np.float32), start, 1.0, pan=0.0)

    return music


def build_sfx() -> np.ndarray:
    sfx = np.zeros((N, 2), np.float32)

    for ev in TYPE_EVENTS:
        place(sfx, tick(1800 + (ord(ev.char) % 800), 0.09, 600 + int(ev.t * 1000)), ev.t, 1.0, pan=0.1)

    # focus locks and OPC scanning
    place(sfx, tick(2600, 0.35), 32.45, 1.0)
    scan_dur = OPC_SCAN_END - OPC_SCAN_START
    n = int(scan_dur * SR)
    tt = np.arange(n) / SR
    scan = (
        np.sin(2 * np.pi * np.cumsum(240 + 900 * (tt / scan_dur)) / SR) * 0.10
        + bandpass(noise(n, 71), 600, 8000) * 0.20
    )
    scan *= np.sin(np.clip(tt / scan_dur, 0, 1) * math.pi) ** 0.6
    place(sfx, scan.astype(np.float32), OPC_SCAN_START, 1.0, pan=0.0)
    place(sfx, lock_click(0.9), 40.0, 1.0, pan=0.15)
    place(sfx, lock_click(0.45), 42.7, 1.0, pan=-0.1)
    place(sfx, servo_whirr(1.1, 0.22), 39.6, 1.0, pan=0.2)

    # EUV
    place(sfx, bell(mtof(79), 2.4, 0.30), 58.6, 1.0, pan=-0.25)
    place(sfx, lock_click(0.55), 64.2, 1.0, pan=0.2)
    place(sfx, servo_whirr(0.9, 0.18), 63.4, 1.0, pan=0.1)

    # warning: sonar pings + low pulse
    for i in range(6):
        tw = WARN_START + i * 1.333
        if tw < 74.5:
            place(sfx, bell(880, 0.9, 0.10), tw, 1.0, pan=(-0.5 if i % 2 else 0.5))
    n = int(7.6 * SR)
    tt = np.arange(n) / SR
    alarm = np.sin(2 * np.pi * 58 * tt) * (0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * tt)) ** 3
    alarm *= np.clip(tt / 0.2, 0, 1) * np.clip((7.6 - tt) / 1.0, 0, 1)
    place(sfx, alarm.astype(np.float32) * 0.22, WARN_START, 1.0)

    # terminal keys, dots, result
    for tt_key in TERM_CMD_TIMES:
        place(sfx, tick(1500 + (int(tt_key * 37) % 600), 0.10, 800 + int(tt_key * 100)), tt_key, 1.0, pan=0.0)
    for i in range(37):
        td = TERM_DOTS_START + (TERM_DOTS_END - TERM_DOTS_START) * i / 36
        place(sfx, tick(760 + i * 22, 0.075, 1000 + i), td, 1.0, pan=(-0.4 + 0.8 * (i % 10) / 9))
    for j, midi in enumerate((74, 78, 81)):
        place(sfx, bell(mtof(midi), 1.4, 0.10), TERM_RESULT_T + j * 0.07, 1.0, pan=(-0.3 + j * 0.3))

    # final signature
    place(sfx, whoosh(0.8, 0.35, up=True), 80.35, 1.0)
    place(sfx, bell(mtof(86), 2.2, 0.12), 85.0, 1.0, pan=0.3)
    return sfx


def load_voice() -> np.ndarray:
    voice = np.zeros((N, 2), np.float32)
    starts = {1: 0.9, 2: 16.0, 3: 36.0, 4: 56.0, 5: 77.0}
    for i in range(1, 6):
        path = AUDIO / f"nar_s{i}.wav"
        with wave.open(str(path), "rb") as wf:
            assert wf.getframerate() == SR and wf.getnchannels() == 1
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        data = data - float(np.mean(data))
        peak = float(np.max(np.abs(data))) or 1.0
        data = data / peak * 0.92
        # gentle de-esser-ish tilt: tame 6-9 kHz
        data = data - 0.12 * bandpass(data, 5800, 9500)
        place(voice, data.astype(np.float32), starts[i], 1.0, pan=0.0)
    return voice


def mixdown() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    print("music ...")
    music = build_music()
    print("sfx ...")
    sfx = build_sfx()
    print("voice ...")
    voice = load_voice()

    music = reverb_stereo(music, 0.22)
    sfx = reverb_stereo(sfx, 0.14)

    # tighten the low end and open the top so it reads on laptop speakers
    sos_hp = butter(2, 32 / (SR / 2), btype="high", output="sos")
    music = sosfilt(sos_hp, music, axis=0)
    high = sosfilt(butter(2, 1800 / (SR / 2), btype="high", output="sos"), music, axis=0)
    music = music + 0.35 * high
    music *= 0.72
    peak_m = float(np.max(np.abs(music))) or 1.0
    if peak_m > 0.95:
        music *= 0.95 / peak_m

    # duck music under narration: fast attack, slow release so it stays down
    venv = np.abs(voice).max(axis=1)
    af = 1.0 - math.exp(-1.0 / (0.012 * SR))
    aslow = 1.0 - math.exp(-1.0 / (0.35 * SR))
    fast = lfilter([af], [1.0, -(1.0 - af)], venv)
    slow = lfilter([aslow], [1.0, -(1.0 - aslow)], venv)
    venv = np.maximum(fast, slow)
    venv = np.clip(venv / 0.022, 0.0, 1.0)
    duck = 1.0 - 0.80 * venv

    mix = music * duck[:, None] + sfx * 0.65 + voice * 1.12
    # remove DC / sub-rumble
    sos = butter(2, 24 / (SR / 2), btype="high", output="sos")
    mix = sosfilt(sos, mix, axis=0)
    # glue
    mix = np.tanh(mix * 1.10) / math.tanh(1.10)
    peak = float(np.max(np.abs(mix))) or 1.0
    mix *= 0.89 / peak
    # 8 ms fade at both ends
    f = int(0.008 * SR)
    mix[:f] *= np.linspace(0, 1, f)[:, None]
    mix[-f:] *= np.linspace(1, 0, f)[:, None]
    return mix.astype(np.float32), {"music": music, "sfx": sfx, "voice": voice}


def write_wav(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(data * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"{path}  {len(data)/SR:.3f}s  peak={float(np.max(np.abs(data))):.3f}")


def main() -> None:
    mix, stems = mixdown()
    write_wav(AUDIO / "mix.wav", mix)
    for name, data in stems.items():
        write_wav(AUDIO / f"stem_{name}.wav", data)


if __name__ == "__main__":
    main()
