"""The five scenes. Every pixel is generated, no bitmaps are imported."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import design as dz
from .design import (
    AMBER,
    AMBER_DIM,
    BG,
    CYAN,
    CYAN_DIM,
    CYAN_HOT,
    CYAN_MID,
    FAINT,
    GREEN,
    GREEN_DIM,
    INK,
    INK_2,
    MUTED,
    RED,
    RED_DIM,
    VIOLET,
    WHITE,
    dashed,
    dim,
    font,
    glow_region,
    label_value,
    mix,
    panel,
    section_heading,
    text,
    text_width,
)
from .timeline import (
    CONTENT_H,
    DURATION,
    EUV_PEAK_T,
    EUV_PID_END,
    EUV_PID_START,
    INTRO_LINE1,
    INTRO_LINE2,
    OPC_ERROR_T,
    OPC_LOCK_T,
    OPC_SCAN_END,
    OPC_SCAN_START,
    OPC_SCAN_X0,
    OPC_SCAN_X1,
    S2,
    S3,
    S4,
    S5,
    TERM_CMD,
    TERM_CMD_TIMES,
    TERM_DOTS_END,
    TERM_DOTS_START,
    TERM_RESULT,
    TERM_RESULT_T,
    TITLE_T,
    TYPE1_TIMES,
    TYPE2_TIMES,
    URL_T,
    WARN_START,
    W,
    clamp01,
    pulse,
    smoothstep,
    typed_count,
)

HERE = Path(__file__).resolve().parent
ASSETS = np.load(HERE / "assets" / "assets.npz")
META = json.loads((HERE / "assets" / "meta.json").read_text(encoding="utf-8"))

X_NM = ASSETS["x_nm"]
DEFOCUS = ASSETS["defocus_nm"]
SECTIONS = ASSETS["defocus_sections"]
CONTRASTS = ASSETS["defocus_contrast"]
SECTION_BEFORE = ASSETS["section_before"]
SECTION_AFTER = ASSETS["section_after"]
EUV_WL = ASSETS["euv_wavelength"]
EUV_R = ASSETS["euv_wave_refl"]
SERVO_T = ASSETS["servo_t_ms"]
SERVO_E = ASSETS["servo_err_nm"]

CD_BEFORE = float(META["cd_before_nm"])
CD_AFTER = float(META["cd_after_nm"])
ERR = float(META["error_nm"])
R0 = float(META["euv_r0"])
PEAK = float(META["euv_peak_nm"])
RMS = float(META["servo_rms_nm"])
MAX_ERR = float(META["servo_max_nm"])

BG_INTRO = dz.make_bg_intro()
BG_DUV = dz.make_bg_duv()
BG_OPC = dz.make_bg_opc()
BG_EUV = dz.make_bg_euv()
BG_TERM = dz.make_bg_term()


# ---------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------
def find_edges(vals: np.ndarray, xs: np.ndarray, thr: float = 0.35):
    c = len(vals) // 2
    left = right = None
    for i in range(c, 0, -1):
        if vals[i] >= thr > vals[i - 1]:
            left = xs[i - 1] + (thr - vals[i - 1]) / (vals[i] - vals[i - 1]) * (xs[i] - xs[i - 1])
            break
    for i in range(c, len(vals) - 1):
        if vals[i] >= thr > vals[i + 1]:
            right = xs[i] + (thr - vals[i]) / (vals[i + 1] - vals[i]) * (xs[i + 1] - xs[i])
            break
    return left, right


def defocus_state(t: float):
    u = clamp01((t - 16.2) / 16.1)
    d = 300.0 * (1.0 - smoothstep(u))
    pos = (300.0 - d) / 300.0 * (len(DEFOCUS) - 1)
    i0 = int(min(max(math.floor(pos), 0), len(DEFOCUS) - 1))
    i1 = min(i0 + 1, len(DEFOCUS) - 1)
    frac = pos - i0
    sec = SECTIONS[i0] * (1 - frac) + SECTIONS[i1] * frac
    contrast = float(CONTRASTS[i0] * (1 - frac) + CONTRASTS[i1] * frac)
    return d, sec, contrast


def arrow_head(d, tip, direction, size=8, color=WHITE):
    x, y = tip
    dx, dy = direction
    norm = math.hypot(dx, dy) or 1.0
    dx, dy = dx / norm, dy / norm
    px, py = -dy, dx
    d.polygon(
        [
            (x, y),
            (x - dx * size + px * size * 0.45, y - dy * size + py * size * 0.45),
            (x - dx * size - px * size * 0.45, y - dy * size - py * size * 0.45),
        ],
        fill=color,
    )


# ---------------------------------------------------------------------------
# 01 — the statement
# ---------------------------------------------------------------------------
def scene_intro(t: float) -> Image.Image:
    img = BG_INTRO.copy()
    d = ImageDraw.Draw(img)

    # a slow blade of light in the dark
    x = 960 + 260 * math.sin(t * 0.18 + 0.4)
    glow_region(
        img,
        (x - 90, 80, x + 90, 760),
        lambda ld, s, ox, oy: ld.line(
            ((x - ox) / s, 0, (x - ox) / s, ld.im.size[1]),
            fill=(20, 74, 92),
            width=max(1, 3 // s),
        ),
        radius=34,
        scale=4,
    )

    f1 = font("light", 68)
    f2 = font("regular", 42)
    track1, track2 = 5.0, 3.0
    full1 = text_width(INTRO_LINE1, f1, track1)
    full2 = text_width(INTRO_LINE2, f2, track2)
    x1 = 960 - full1 / 2
    x2 = 960 - full2 / 2
    y1, y2 = 306, 414

    n1 = typed_count(TYPE1_TIMES, t)
    n2 = typed_count(TYPE2_TIMES, t)
    s1 = INTRO_LINE1[:n1]
    s2 = INTRO_LINE2[:n2]
    w1 = text_width(s1, f1, track1) if s1 else 0.0
    w2 = text_width(s2, f2, track2) if s2 else 0.0
    text(d, (x1, y1), s1, f1, WHITE, anchor="lm", tracking=track1)
    text(d, (x2, y2), s2, f2, (150, 224, 236), anchor="lm", tracking=track2)

    # caret
    caret_on = True
    if n1 >= len(INTRO_LINE1) and n2 >= len(INTRO_LINE2):
        caret_on = (t * 2.0) % 1.0 < 0.55
    if caret_on:
        if n2 < len(INTRO_LINE2):
            cx, cy, ch = x2 + w2 + 6, y2, 40
        elif n1 < len(INTRO_LINE1):
            cx, cy, ch = x1 + w1 + 6, y1, 62
        else:
            cx, cy, ch = x2 + full2 + 8, y2, 38
        d.rectangle((cx, cy - ch / 2, cx + 3, cy + ch / 2), fill=CYAN)

    # caption and rule
    a = smoothstep((t - 9.8) / 0.9)
    if a > 0:
        text(
            d,
            (960, 576),
            "A  L I T H O S I M  F I L M",
            font("mono", 13),
            dim(CYAN_MID, 0.85 * a),
            anchor="mm",
            tracking=4.0,
        )
        half = 170 * a
        d.line((960 - half, 552, 960 + half, 552), fill=dim(CYAN_DIM, a), width=1)

    # quiet technical footer, appears as the second line settles
    b = smoothstep((t - 11.6) / 0.8)
    if b > 0:
        text(
            d,
            (960, 660),
            "A 90-SECOND FILM RENDERED ENTIRELY IN PYTHON",
            font("mono", 11),
            dim(FAINT, 0.9 * b),
            anchor="mm",
            tracking=2.6,
        )
    return img


# ---------------------------------------------------------------------------
# 02 — diffraction / focus pull
# ---------------------------------------------------------------------------
_LUT_X = np.array([0.0, 0.18, 0.35, 0.55, 0.75, 0.95, 1.12], np.float32)
_LUT_C = np.array(
    [
        [1, 3, 7],
        [4, 22, 36],
        [7, 58, 84],
        [12, 110, 140],
        [34, 180, 210],
        [130, 245, 255],
        [235, 255, 255],
    ],
    np.float32,
)


def _aerial_strip(sec: np.ndarray) -> Image.Image:
    vals = np.clip(sec, 0.0, 1.12)
    rgb = np.empty((vals.size, 3), np.float32)
    for c in range(3):
        rgb[:, c] = np.interp(vals, _LUT_X, _LUT_C[:, c])
    line = Image.fromarray(rgb.astype(np.uint8)[None, :, :]).resize((1680, 1), Image.BILINEAR)
    arr = np.asarray(line).astype(np.float32)[0]
    h = 116
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    prof = np.exp(-(yy**2) * 2.6)
    alpha = 0.18 + 0.82 * prof
    tile = arr[None, :, :] * (0.55 + 0.45 * prof[:, None, None])
    rgba = np.dstack(
        [
            np.clip(tile, 0, 255),
            (np.clip(alpha, 0, 1) * 255)[:, None].repeat(arr.shape[0], axis=1),
        ]
    ).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def _intensity_plot(
    d: ImageDraw.ImageDraw,
    img: Image.Image,
    box,
    sec: np.ndarray,
    xs: np.ndarray,
    xlim: float,
    accent=CYAN,
    thr: float = 0.35,
    target: float | None = 50.0,
    show_cursor: bool = False,
    t: float = 0.0,
    glow: bool = True,
):
    x0, y0, x1, y1 = box

    def X(v):
        return x0 + (v + xlim) / (2 * xlim) * (x1 - x0)

    def Y(v):
        return y1 - min(max(v, 0.0), 1.08) / 1.08 * (y1 - y0)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y1 - frac * (y1 - y0)
        d.line((x0, yy, x1, yy), fill=(14, 34, 46), width=1)
        if frac > 0:
            text(d, (x0 - 8, yy), f"{frac*1.08:.2f}", font("mono", 10), FAINT, anchor="rm")
    for v in (-xlim, -xlim / 2, 0, xlim / 2, xlim):
        xx = X(v)
        d.line((xx, y0, xx, y1), fill=(12, 30, 42), width=1)
        text(d, (xx, y1 + 8), f"{v:+.0f}", font("mono", 10), FAINT, anchor="ma")

    pts = [(X(float(xv)), Y(float(v))) for xv, v in zip(xs, sec)]
    poly = [(x0, y1), *pts, (x1, y1)]
    d.polygon(poly, fill=(6, 23, 34))
    if glow:
        glow_region(
            img,
            (x0 - 20, y0 - 20, x1 + 20, y1 + 20),
            lambda ld, s, ox, oy: ld.line(
                [((px - ox) / s, (py - oy) / s) for px, py in pts],
                fill=dim(accent, 0.55),
                width=max(1, 5 // s),
            ),
            radius=9,
            scale=3,
        )
    d.line(pts, fill=accent, width=2, joint="curve")

    yt = Y(thr)
    dashed(d, (x0, yt), (x1, yt), AMBER, dash=8, gap=6, width=1, alpha=0.85)
    text(d, (x0 + 8, yt - 6), "RESIST THRESHOLD 0.35", font("mono", 10), dim(AMBER, 0.9), anchor="lb")

    if target is not None:
        for v in (-target, target):
            dashed(d, (X(v), y0), (X(v), y1), (170, 210, 225), dash=3, gap=5, width=1, alpha=0.5)
            text(d, (X(v), y0 - 4), f"{v:+.0f}", font("mono", 9), dim(MUTED, 0.8), anchor="mb")

    if show_cursor:
        xc = -xlim + 2 * xlim * ((t * 0.21) % 1.0)
        yc = float(np.interp(xc, xs, sec))
        px, py = X(xc), Y(yc)
        d.line((px, y0, px, y1), fill=(28, 66, 82), width=1)
        d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=CYAN_HOT)
        text(d, (px + 6, py - 6), f"{yc:.3f}", font("mono", 9), dim(CYAN, 0.85), anchor="lb")


def scene_duv(t: float) -> Image.Image:
    img = BG_DUV.copy()
    d = ImageDraw.Draw(img)
    dist, sec, contrast = defocus_state(t)
    focus = dist < 1.5

    section_heading(d, 100, 62, "02", "光学衍射", "DUV PROJECTION IMAGING / VECTOR MODEL")
    text(d, (1820, 60), "目标线宽", font("regular", 16), MUTED, anchor="ra", tracking=3.0)
    text(d, (1820, 84), "100", font("mono_bold", 78), WHITE, anchor="ra")
    text(d, (1818, 172), "nm", font("mono", 22), CYAN, anchor="ra")
    text(d, (1820, 202), "λ 193 nm · NA 1.35", font("mono", 11), FAINT, anchor="ra", tracking=1.0)

    # hero strip ------------------------------------------------------------
    sx0, sy0, sx1, sy1 = 100, 244, 1820, 444
    panel(d, (sx0, sy0, sx1, sy1), CYAN_MID, fill=(4, 11, 18))
    text(d, (sx0 + 18, sy0 + 12), "AERIAL IMAGE  /  X CROSS-SECTION", font("mono", 10), FAINT, tracking=1.6)
    text(d, (sx1 - 18, sy0 + 12), "λ=193 nm   NA=1.35   n=1.44", font("mono", 10), FAINT, anchor="ra", tracking=0.8)
    text(d, (sx0 + 18, sy0 + 34), "INTENSITY", font("mono", 9), dim(CYAN_MID, 0.8), tracking=1.4)

    strip = _aerial_strip(sec)
    img.paste(strip, (sx0 + 20, sy0 + 58), strip)
    d = ImageDraw.Draw(img)
    d.rectangle((sx0 + 20, sy0 + 58, sx1 - 20, sy0 + 174), outline=(16, 42, 56), width=1)
    # focus bracket
    d.line((960, sy0 + 178, 960, sy0 + 188), fill=CYAN, width=1)
    text(d, (960, sy0 + 192), "y = 0", font("mono", 9), dim(CYAN, 0.8), anchor="ma")

    # cross-section ---------------------------------------------------------
    px0, py0, px1, py1 = 100, 468, 1110, 760
    panel(d, (px0, py0, px1, py1), CYAN_MID, fill=(5, 13, 21))
    text(d, (px0 + 18, py0 + 12), "INTENSITY PROFILE  /  CENTER CUT", font("mono", 10), FAINT, tracking=1.6)
    text(d, (px1 - 18, py0 + 12), f"Imax {float(sec.max()):.3f}", font("mono", 10), dim(CYAN, 0.8), anchor="ra")
    _intensity_plot(d, img, (150, 518, 1060, 716), sec, X_NM, 300.0, target=50.0, show_cursor=True, t=t)
    text(d, (150, 726), "POSITION / nm", font("mono", 9), FAINT)
    text(d, (1060, 726), "THRESHOLD 0.35", font("mono", 9), dim(AMBER, 0.8), anchor="ra")

    # CD caliper
    left, right = find_edges(sec, X_NM, 0.35)
    if left is not None and right is not None:
        cd = right - left
        gy = 505
        xl = 150 + (left + 300) / 600 * (1060 - 150)
        xr = 150 + (right + 300) / 600 * (1060 - 150)
        col = AMBER if abs(cd - 100) > 0.8 else CYAN
        d.line((xl, gy, xr, gy), fill=col, width=1)
        d.line((xl, gy - 5, xl, gy + 5), fill=col, width=1)
        d.line((xr, gy - 5, xr, gy + 5), fill=col, width=1)
        text(d, ((xl + xr) / 2, gy - 8), f"CD {cd:.2f} nm", font("mono_bold", 14), col, anchor="mb")

    # data ------------------------------------------------------------------
    dx0, dy0, dx1, dy1 = 1140, 468, 1820, 760
    panel(d, (dx0, dy0, dx1, dy1), CYAN_MID, fill=(5, 13, 21))
    text(d, (dx0 + 18, dy0 + 12), "PROCESS WINDOW", font("mono", 10), FAINT, tracking=1.8)
    label_value(d, dx0 + 26, dy0 + 52, "CONTRAST", f"{contrast:.3f}", color=CYAN, size=34)
    label_value(d, dx0 + 26, dy0 + 140, "DEFOCUS", f"{dist:03.0f}", "nm", color=WHITE, size=34)
    cdl = "—" if left is None else f"{right-left:.2f}"
    label_value(d, dx0 + 26, dy0 + 228, "CRITICAL DIMENSION", cdl, "nm", color=AMBER if left is None else CYAN, size=34)

    # contrast meter
    mx0, my = dx0 + 26, dy0 + 318
    d.line((mx0, my, mx0 + 560, my), fill=(18, 40, 52), width=6)
    d.line((mx0, my, mx0 + 560 * clamp01(contrast), my), fill=mix(AMBER, CYAN, clamp01((contrast - 0.2) / 0.7)), width=6)
    for v in (0.0, 0.5, 1.0):
        d.line((mx0 + 560 * v, my - 6, mx0 + 560 * v, my + 6), fill=FAINT, width=1)
        text(d, (mx0 + 560 * v, my + 12), f"{v:.1f}", font("mono", 9), FAINT, anchor="ma")

    if focus:
        p = pulse(t, 32.4, 0.12, 1.2)
        text(d, (dx0 + 560, dy0 + 52), "FOCUS LOCKED", font("mono", 10), dim(GREEN, 0.8 + 0.2 * p), anchor="ra", tracking=1.4)
        d.ellipse((dx0 + 568, dy0 + 50, dx0 + 574, dy0 + 56), fill=GREEN)
    if left is None:
        text(d, (dx0 + 26, dy0 + 400), "RESIST NOT RESOLVED — INCREASE CONTRAST", font("mono", 10), dim(AMBER, 0.8), tracking=1.0)

    # proximity note near the end
    a = smoothstep((t - 32.5) / 0.6)
    if a > 0:
        text(d, (1820, 786 - 26), f"BIAS  +{CD_BEFORE-100:.2f} nm", font("mono", 12), dim(AMBER, a), anchor="ra", tracking=1.2)
        text(d, (100, 786 - 26), "FIG. 01 — MODEL OUTPUT, NOT A MICROGRAPH", font("mono", 10), dim(FAINT, a), tracking=1.2)
    return img


# ---------------------------------------------------------------------------
# 03 — OPC / the scan
# ---------------------------------------------------------------------------
def _resist_gradient(h: int = 118) -> Image.Image:
    arr = np.zeros((h, 1, 3), np.uint8)
    for y in range(h):
        u = y / (h - 1)
        c = mix((8, 44, 62), (26, 138, 158), math.sin(u * math.pi) ** 0.7)
        arr[y, 0] = c
    return Image.fromarray(arr, "RGB")


RESIST_GRAD = _resist_gradient()


def _opc_panel(
    img: Image.Image,
    box,
    label: str,
    sub: str,
    cd: float,
    sec: np.ndarray,
    accent,
    locked: bool,
    t: float,
    index: str,
) -> None:
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(img)
    panel(d, box, accent, fill=(5, 12, 20), border=dim(accent, 0.28))
    text(d, (x0 + 22, y0 + 18), index, font("mono", 11), dim(accent, 0.8), tracking=2.0)
    text(d, (x0 + 56, y0 + 12), label, font("medium", 22), WHITE, tracking=2.4)
    text(d, (x0 + 58, y0 + 44), sub, font("mono", 9), FAINT, tracking=1.2)

    status = "REFERENCE" if label.startswith("BEFORE") else ("LOCKED" if locked else "PRE-SCAN")
    scol = accent if locked else FAINT
    d.ellipse((x1 - 94, y0 + 24, x1 - 88, y0 + 30), fill=scol)
    text(d, (x1 - 22, y0 + 18), status, font("mono", 10), scol, anchor="ra", tracking=1.4)

    # top-down resist view
    vx0, vy0, vx1, vy1 = x0 + 30, y0 + 92, x1 - 30, y0 + 206
    d.rectangle((vx0, vy0, vx1, vy1), fill=(3, 9, 14), outline=(16, 38, 50), width=1)

    def X(v):
        return (vx0 + vx1) / 2 + v / 200.0 * (vx1 - vx0)

    for v in range(-90, 91, 15):
        d.line((X(v), vy0 + 1, X(v), vy1 - 1), fill=(10, 24, 32), width=1)
    for v in (-50, 50):
        dashed(d, (X(v), vy0 + 1), (X(v), vy1 - 1), (176, 206, 220), dash=3, gap=4, width=1, alpha=0.55)
    text(d, (X(-50), vy0 + 5), "TARGET", font("mono", 8), dim(MUTED, 0.8), anchor="lb")
    text(d, (X(50), vy0 + 5), "TARGET", font("mono", 8), dim(MUTED, 0.8), anchor="rb")

    half = cd / 2.0
    rx0, rx1 = X(-half), X(half)
    grad = RESIST_GRAD.resize((max(2, int(rx1 - rx0)), int(vy1 - vy0) - 10), Image.BILINEAR)
    img.paste(grad, (int(rx0), int(vy0 + 5)))
    d = ImageDraw.Draw(img)
    d.line((rx0, vy0 + 5, rx0, vy1 - 5), fill=CYAN_HOT if locked else AMBER, width=2)
    d.line((rx1, vy0 + 5, rx1, vy1 - 5), fill=CYAN_HOT if locked else AMBER, width=2)
    # mismatch wedges against target
    for edge, tgt in ((rx0, X(-50)), (rx1, X(50))):
        if abs(edge - tgt) > 1.2:
            d.rectangle(
                (min(edge, tgt), vy0 + 5, max(edge, tgt), vy1 - 5),
                fill=dim(AMBER, 0.22),
            )
            d.line((tgt, vy0 + 5, tgt, vy1 - 5), fill=dim(AMBER, 0.8), width=1)

    # caliper above the viewer
    cy = vy0 - 10
    d.line((rx0, cy, rx1, cy), fill=accent, width=1)
    d.line((rx0, cy - 4, rx0, cy + 4), fill=accent, width=1)
    d.line((rx1, cy - 4, rx1, cy + 4), fill=accent, width=1)
    text(d, ((rx0 + rx1) / 2, cy - 8), f"{cd:.2f} nm", font("mono_bold", 15), accent, anchor="mb")

    # cross-section
    gx0, gy0, gx1, gy1 = x0 + 34, y0 + 232, x1 - 34, y0 + 350
    _intensity_plot(d, img, (gx0, gy0, gx1, gy1), sec, X_NM, 100.0, accent=accent, target=50.0, glow=False)
    text(d, (gx0, gy1 + 8), "x / nm", font("mono", 9), FAINT)
    text(d, (gx1, gy1 + 8), "y = 0", font("mono", 9), FAINT, anchor="ra")

    # headline CD
    text(d, (x0 + 34, y0 + 378), "PRINTED CRITICAL DIMENSION", font("mono", 10), FAINT, tracking=1.6)
    text(d, (x0 + 30, y0 + 394), f"{cd:.2f}", font("mono_bold", 68), accent, tracking=1.0)
    text(d, (x0 + 320, y0 + 438), "nm", font("mono", 18), MUTED)
    delta = cd - 100.0
    text(
        d,
        (x0 + 34, y0 + 484),
        f"Δ {delta:+.2f} nm  /  EDGE {delta/2:+.2f} nm",
        font("mono", 11),
        dim(AMBER if abs(delta) > 0.5 else CYAN, 0.9),
        tracking=0.8,
    )
    text(d, (x1 - 34, y0 + 484), f"CD TARGET {100.0:.2f} nm", font("mono", 10), FAINT, anchor="ra")


def scene_opc(t: float) -> Image.Image:
    img = BG_OPC.copy()
    d = ImageDraw.Draw(img)
    section_heading(d, 100, 62, "03", "OPC 校正", "OPTICAL PROXIMITY CORRECTION / INVERSE MASK")
    text(d, (1820, 66), "100 nm NODE", font("mono", 11), FAINT, anchor="ra", tracking=2.0)
    text(d, (1820, 86), "2 ITERATIONS", font("mono", 11), dim(CYAN, 0.8), anchor="ra", tracking=2.0)

    locked = t >= OPC_LOCK_T
    _opc_panel(
        img,
        (100, 220, 920, 760),
        "BEFORE OPC",
        "MASK = TARGET GEOMETRY",
        CD_BEFORE,
        SECTION_BEFORE,
        AMBER,
        False,
        t,
        "01",
    )
    _opc_panel(
        img,
        (1000, 220, 1820, 760),
        "AFTER OPC",
        "MASK = INVERSE SOLUTION",
        CD_AFTER,
        SECTION_AFTER,
        CYAN,
        locked,
        t,
        "02",
    )

    # the verification scan -------------------------------------------------
    if OPC_SCAN_START <= t <= OPC_SCAN_END:
        u = (t - OPC_SCAN_START) / (OPC_SCAN_END - OPC_SCAN_START)
        x = OPC_SCAN_X0 + (OPC_SCAN_X1 - OPC_SCAN_X0) * u
        glow_region(
            img,
            (x - 90, 180, x + 90, 780),
            lambda ld, s, ox, oy: (
                ld.line(((x - ox) / s, 0, (x - ox) / s, ld.im.size[1]), fill=(90, 240, 255), width=max(2, 7 // s)),
                ld.line(((x - ox) / s, 0, (x - ox) / s, ld.im.size[1]), fill=(230, 255, 255), width=max(1, 2 // s)),
            ),
            radius=22,
            scale=3,
        )
        d = ImageDraw.Draw(img)
        d.line((x, 190, x, 772), fill=CYAN_HOT, width=2)
        d.line((x - 3, 190, x - 3, 772), fill=dim(VIOLET, 0.35), width=1)
        d.line((x + 3, 190, x + 3, 772), fill=dim(CYAN, 0.35), width=1)
        if int(t * 24) % 2 == 0:
            text(d, (x + 12, 196), "VERIFY", font("mono", 10), dim(CYAN, 0.9), tracking=2.0)

    # lock pulse
    if t >= OPC_LOCK_T:
        p = pulse(t, OPC_LOCK_T, 0.06, 0.55)
        if p > 0.02:
            r = 20 + 190 * (1 - p)
            glow_region(
                img,
                (1410 - int(r) - 30, 470 - int(r) - 30, 1410 + int(r) + 30, 470 + int(r) + 30),
                lambda ld, s, ox, oy: ld.ellipse(
                    ((1410 - r - ox) / s, (470 - r - oy) / s, (1410 + r - ox) / s, (470 + r - oy) / s),
                    outline=dim(CYAN, p),
                    width=max(1, 3 // s),
                ),
                radius=12,
                scale=3,
            )
            d = ImageDraw.Draw(img)

    # result card -----------------------------------------------------------
    a = smoothstep((t - OPC_ERROR_T) / 0.7)
    if a > 0:
        cx0, cy0, cx1, cy1 = 596, 318, 1324, 572
        layer = Image.new("RGB", (cx1 - cx0, cy1 - cy0), (3, 10, 16))
        layer = Image.blend(img.crop((cx0, cy0, cx1, cy1)), layer, 0.88)
        img.paste(layer, (cx0, cy0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((cx0, cy0, cx1, cy1), radius=6, outline=dim(CYAN, 0.7 * a), width=1)
        dz.corner_marks(d, (cx0, cy0, cx1, cy1), CYAN, length=16, width=2, alpha=a)
        text(d, (cx0 + 34, cy0 + 26), "OPC RESIDUAL / ERROR", font("mono", 10), dim(CYAN, 0.9 * a), tracking=2.0)
        text(d, (cx0 + 32, cy0 + 66), "误差仅", font("regular", 26), dim(MUTED, a), tracking=4.0)
        text(d, (cx0 + 32, cy0 + 104), f"{ERR:+.2f}", font("mono_bold", 116), dim(WHITE, a), tracking=1.0)
        text(d, (cx0 + 470, cy0 + 174), "nm", font("mono", 30), dim(CYAN, a))
        d.line((cx0 + 34, cy0 + 226, cx1 - 34, cy0 + 226), fill=dim(CYAN_DIM, a), width=1)
        text(
            d,
            (cx0 + 34, cy0 + 236),
            f"TARGET 100.00 nm   ·   MASK BIAS {abs(50-48.99):.2f} nm / EDGE",
            font("mono", 10),
            dim(FAINT, a),
            tracking=0.8,
        )
    return img


# ---------------------------------------------------------------------------
# 04 — EUV mirror and PID
# ---------------------------------------------------------------------------
def _wave(d, x0, y0, x1, y1, amp, freq, phase, color, width=2):
    pts = []
    n = 64
    for i in range(n + 1):
        u = i / n
        x = x0 + (x1 - x0) * u
        y = y0 + (y1 - y0) * u + amp * math.sin(u * freq * 2 * math.pi + phase)
        pts.append((x, y))
    d.line(pts, fill=color, width=width, joint="curve")
    return pts


def scene_euv(t: float) -> Image.Image:
    img = BG_EUV.copy()
    d = ImageDraw.Draw(img)
    section_heading(d, 100, 62, "04", "反射与控制", "EUV SOURCE · BRAGG MIRROR · NANOMETER SERVO")
    text(d, (1820, 64), "13.5 nm", font("mono_bold", 20), dim(VIOLET, 0.9), anchor="ra", tracking=2.0)
    text(d, (1820, 92), "REFLECTIVE OPTICS", font("mono", 10), FAINT, anchor="ra", tracking=1.6)

    # left panel ------------------------------------------------------------
    lx0, ly0, lx1, ly1 = 100, 220, 900, 760
    panel(d, (lx0, ly0, lx1, ly1), VIOLET, fill=(5, 11, 20), border=(38, 42, 78))
    text(d, (lx0 + 20, ly0 + 12), "MO/SI MULTILAYER  /  40 PAIRS", font("mono", 10), FAINT, tracking=1.6)

    sx0, sx1 = 150, 352
    sy0, sy1 = 366, 646
    n_show = 14
    layer_h = (sy1 - sy0) / n_show
    for i in range(n_show):
        y = sy0 + i * layer_h
        si_h = layer_h * (4.1 / 6.9)
        d.rectangle((sx0, y, sx1, y + si_h), fill=(14, 34, 54))
        d.rectangle((sx0, y + si_h, sx1, y + layer_h), fill=(40, 46, 66))
        d.line((sx0, y, sx1, y), fill=(58, 80, 110), width=1)
    # resonant glow inside the stack
    p = 0.35 + 0.25 * math.sin(t * 2.2)
    glow_region(
        img,
        (sx0 - 20, sy0 - 10, sx1 + 20, sy1 + 10),
        lambda ld, s, ox, oy: ld.rectangle(
            ((sx0 - ox) / s, (sy0 - oy) / s, (sx1 - ox) / s, (sy1 - oy) / s),
            outline=(70, 90, 160),
            width=max(1, 2 // s),
        ),
        radius=18,
        scale=3,
    )
    d = ImageDraw.Draw(img)
    d.rectangle((sx0, sy0, sx1, sy1), outline=dim(VIOLET, 0.55), width=1)
    text(d, (sx0 - 10, sy0 - 6), "Ru 2.0", font("mono", 9), dim(MUTED, 0.9), anchor="lb")
    text(d, (sx0 - 10, sy0 + layer_h - 6), "Si 4.1", font("mono", 9), dim(CYAN, 0.85), anchor="lb")
    text(d, (sx0 - 10, sy0 + layer_h + layer_h * 0.62), "Mo 2.8", font("mono", 9), dim(VIOLET, 0.85), anchor="lb")
    text(d, (sx1 + 12, sy0 + layer_h * 0.5), "×40", font("mono", 10), dim(FAINT, 0.9), anchor="lm")
    text(d, (sx1 + 12, sy0 + layer_h * 0.5 + 16), "schematic", font("mono", 8), FAINT, anchor="lm")

    # waves
    wav = 0.8 + 0.2 * math.sin(t * 3.1)
    inc = _wave(d, 96, 286, 300, 360, 9, 4.2, -t * 7.0, dim(CYAN, 0.85), 2)
    ref = _wave(d, 300, 352, 560, 250, 7, 4.2, t * 7.0 + 0.7, dim(VIOLET, 0.9 * wav), 2)
    glow_region(
        img,
        (80, 230, 580, 380),
        lambda ld, s, ox, oy: (
            ld.line([((x - ox) / s, (y - oy) / s) for x, y in inc], fill=(30, 120, 140), width=max(1, 4 // s)),
            ld.line([((x - ox) / s, (y - oy) / s) for x, y in ref], fill=(60, 62, 150), width=max(1, 4 // s)),
        ),
        radius=8,
        scale=3,
    )
    d = ImageDraw.Draw(img)
    arrow_head(d, (96, 286), (-1, -0.2), 7, dim(CYAN, 0.9))
    text(d, (104, 268), "INCIDENT", font("mono", 9), dim(CYAN, 0.8), tracking=1.2)
    text(d, (548, 236), "REFLECTED", font("mono", 9), dim(VIOLET, 0.9), anchor="ra", tracking=1.2)

    # R(lambda) curve
    rx0, ry0, rx1, ry1 = 470, 372, 856, 604

    def RX(v):
        return rx0 + (v - 12.5) / 2.0 * (rx1 - rx0)

    def RY(v):
        return ry1 - (v / 0.8) * (ry1 - ry0)

    for v in (0.0, 0.2, 0.4, 0.6, 0.8):
        d.line((rx0, RY(v), rx1, RY(v)), fill=(22, 30, 48), width=1)
        text(d, (rx0 - 8, RY(v)), f"{v:.1f}", font("mono", 9), FAINT, anchor="rm")
    for v in (12.5, 13.0, 13.5, 14.0, 14.5):
        d.line((RX(v), ry1, RX(v), ry1 + 4), fill=FAINT, width=1)
        text(d, (RX(v), ry1 + 6), f"{v:.1f}", font("mono", 9), FAINT, anchor="ma")
    pts = [(RX(float(wv)), RY(float(rv))) for wv, rv in zip(EUV_WL, EUV_R)]
    glow_region(
        img,
        (rx0 - 10, ry0 - 10, rx1 + 10, ry1 + 10),
        lambda ld, s, ox, oy: ld.line(
            [((x - ox) / s, (y - oy) / s) for x, y in pts], fill=(70, 62, 150), width=max(1, 4 // s)
        ),
        radius=8,
        scale=3,
    )
    d = ImageDraw.Draw(img)
    d.line(pts, fill=VIOLET, width=2)
    text(d, (rx1, ry0 - 18), "R(λ)", font("mono", 10), dim(VIOLET, 0.9), anchor="ra")

    peak_a = smoothstep((t - EUV_PEAK_T) / 0.6)
    if peak_a > 0:
        px, py = RX(PEAK), RY(R0)
        p = pulse(t, EUV_PEAK_T, 0.1, 0.9)
        r = 8 + 30 * p
        glow_region(
            img,
            (int(px - r - 20), int(py - r - 20), int(px + r + 20), int(py + r + 20)),
            lambda ld, s, ox, oy: ld.ellipse(
                ((px - r - ox) / s, (py - r - oy) / s, (px + r - ox) / s, (py + r - oy) / s),
                outline=dim(CYAN, peak_a * p),
                width=max(1, 3 // s),
            ),
            radius=8,
            scale=3,
        )
        d = ImageDraw.Draw(img)
        dashed(d, (px, py), (px, ry1), dim(CYAN, 0.65 * peak_a), dash=3, gap=4, width=1)
        d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=dim(CYAN_HOT, peak_a))
        text(d, (px - 14, py - 30), "BRAGG PEAK", font("mono", 9), dim(CYAN, peak_a), anchor="rb", tracking=1.0)
        text(d, (px - 14, py - 15), f"{PEAK:.3f} nm", font("mono_bold", 14), dim(WHITE, peak_a), anchor="rb")
        d.line((px - 10, py - 12, px - 3, py - 4), fill=dim(CYAN, 0.7 * peak_a), width=1)

    text(d, (lx0 + 22, ly0 + 500), f"λ_BRAGG  {PEAK:.3f} nm", font("mono", 12), WHITE, tracking=0.6)
    text(d, (lx0 + 22, ly0 + 524), f"R  {R0*100:.1f} %", font("mono", 12), dim(VIOLET, 0.95), tracking=0.6)

    # right panel -----------------------------------------------------------
    rx0p, ry0p, rx1p, ry1p = 980, 220, 1820, 760
    panel(d, (rx0p, ry0p, rx1p, ry1p), CYAN_MID, fill=(5, 12, 20))
    text(d, (rx0p + 20, ry0p + 12), "PID STAGE CONTROL  /  ERROR SIGNAL", font("mono", 10), FAINT, tracking=1.6)
    text(d, (rx1p - 20, ry0p + 12), "4 µs LOOP", font("mono", 10), dim(CYAN, 0.8), anchor="ra", tracking=1.2)

    gx0, gy0, gx1, gy1 = 1030, 320, 1778, 596

    def GX(v):
        return gx0 + min(max(v / float(SERVO_T[-1]), 0), 1) * (gx1 - gx0)

    def GY(v):
        return (gy0 + gy1) / 2 - v / 0.55 * (gy1 - gy0) / 2

    d.line((gx0, GY(0), gx1, GY(0)), fill=(24, 52, 66), width=1)
    for v in (-0.5, -0.25, 0.25, 0.5):
        d.line((gx0, GY(v), gx1, GY(v)), fill=(14, 34, 46), width=1)
        text(d, (gx0 - 8, GY(v)), f"{v:+.2f}", font("mono", 10), FAINT, anchor="rm")
    for v in (0, 200, 400, 600):
        d.line((GX(v), gy1, GX(v), gy1 + 4), fill=FAINT, width=1)
        text(d, (GX(v), gy1 + 7), f"{v}", font("mono", 9), FAINT, anchor="ma")
    text(d, (gx1 + 4, gy1 + 7), "ms", font("mono", 9), FAINT, anchor="la")
    text(d, (gx0, gy0 - 18), "ERROR / nm", font("mono", 10), dim(CYAN, 0.8), tracking=1.2)

    for sgn in (-1, 1):
        yy = GY(sgn * RMS)
        dashed(d, (gx0, yy), (gx1, yy), CYAN, dash=5, gap=6, width=1, alpha=0.5)
        text(d, (gx1 - 10, yy - 4), f"{sgn*RMS:+.3f}", font("mono", 10), dim(CYAN, 0.8), anchor="rb")

    prog = smoothstep((t - EUV_PID_START) / (EUV_PID_END - EUV_PID_START))
    n = max(2, int(prog * len(SERVO_E)))
    if prog > 0:
        head_x = GX(float(SERVO_T[n - 1]))
        pts = [(GX(float(tv)), GY(float(ev))) for tv, ev in zip(SERVO_T[:n], SERVO_E[:n])]
        poly = [(gx0, GY(0)), *pts, (head_x, GY(0))]
        d.polygon(poly, fill=(7, 27, 38))
        glow_region(
            img,
            (gx0 - 10, gy0 - 10, gx1 + 10, gy1 + 10),
            lambda ld, s, ox, oy: ld.line(
                [((x - ox) / s, (y - oy) / s) for x, y in pts], fill=(30, 130, 150), width=max(1, 3 // s)
            ),
            radius=6,
            scale=3,
        )
        d = ImageDraw.Draw(img)
        d.line(pts, fill=CYAN, width=2)
        hx, hy = pts[-1]
        pr = 4 + 9 * pulse(t, EUV_PID_START + (EUV_PID_END - EUV_PID_START) * (n / len(SERVO_E)), 0.05, 0.4)
        d.ellipse((hx - pr, hy - pr, hx + pr, hy + pr), outline=dim(CYAN, 0.5), width=1)
        d.ellipse((hx - 3, hy - 3, hx + 3, hy + 3), fill=CYAN_HOT)
        val = float(SERVO_E[n - 1])
        text(d, (min(hx + 10, gx1 - 60), max(hy - 22, gy0 + 2)), f"{val:+.3f}", font("mono", 10), dim(CYAN, 0.9))

    text(d, (gx0, ry1p - 128), "RMS", font("mono", 12), FAINT, tracking=2.0)
    text(d, (gx0, ry1p - 110), f"{RMS:.3f}", font("mono_bold", 54), WHITE, tracking=0.5)
    text(d, (gx0 + 210, ry1p - 72), "nm", font("mono", 18), CYAN)
    text(d, (gx0 + 300, ry1p - 118), "MAX", font("mono", 11), FAINT, tracking=1.6)
    text(d, (gx0 + 300, ry1p - 100), f"{MAX_ERR:.3f} nm", font("mono_bold", 24), MUTED, tracking=0.4)
    text(d, (gx0 + 540, ry1p - 118), "SETTLE", font("mono", 11), FAINT, tracking=1.6)
    text(d, (gx0 + 540, ry1p - 100), f"{float(SERVO_T[-1]):.0f} ms", font("mono_bold", 24), MUTED, tracking=0.4)

    if prog >= 0.999:
        a = smoothstep((t - EUV_PID_END) / 0.5)
        d.ellipse((1770, 246, 1776, 252), fill=dim(GREEN, a))
        text(d, (1758, 240), "LOCKED", font("mono", 10), dim(GREEN, a), anchor="ra", tracking=1.4)

    # warning ---------------------------------------------------------------
    wa = smoothstep((t - WARN_START) / 0.45)
    if wa > 0:
        p = 0.5 + 0.5 * math.sin((t - WARN_START) * 4.2)
        band = (100, 154, 1820, 214)
        lay = Image.new("RGB", (band[2] - band[0], band[3] - band[1]), (26, 4, 8))
        lay = Image.blend(img.crop(band), lay, 0.9)
        img.paste(lay, (band[0], band[1]))
        d = ImageDraw.Draw(img)
        d.rectangle(band, outline=dim(RED, 0.55 + 0.4 * p * wa), width=1)
        # triangle
        cx, cy = 136, 184
        tri = [(cx, cy - 15), (cx - 17, cy + 13), (cx + 17, cy + 13)]
        d.polygon(tri, outline=dim(RED, wa), width=2)
        d.line((cx, cy - 6, cx, cy + 4), fill=dim(RED, wa), width=2)
        d.ellipse((cx - 1.5, cy + 7, cx + 1.5, cy + 10), fill=dim(RED, wa))
        text(d, (176, 170), "极限精度：纳米级", font("medium", 30), dim((255, 224, 224), wa), tracking=4.0)
        text(d, (176, 206), "MECHANICAL + OPTICAL ERROR BUDGET", font("mono", 9), dim(RED, 0.8 * wa), tracking=1.6)
        text(d, (1800, 174), "±0.138 nm RMS", font("mono_bold", 22), dim(RED, wa), anchor="ra", tracking=1.0)
        text(d, (1800, 204), "SERVO · MIRROR · THERMAL", font("mono", 9), dim(RED, 0.65 * wa), anchor="ra", tracking=1.4)
        # frame pulse
        d.rectangle((12, 12, W - 12, CONTENT_H - 12), outline=dim(RED, 0.10 + 0.22 * p * wa), width=2)
    return img


# ---------------------------------------------------------------------------
# 05 — verification / signature
# ---------------------------------------------------------------------------
def scene_terminal(t: float) -> Image.Image:
    img = BG_TERM.copy()
    d = ImageDraw.Draw(img)

    tx0, ty0, tx1, ty1 = 240, 128, 1680, 660
    panel(d, (tx0, ty0, tx1, ty1), GREEN, fill=(3, 8, 12), border=(22, 62, 52), radius=6)
    d.rectangle((tx0 + 1, ty0 + 1, tx1 - 1, ty0 + 34), fill=(8, 22, 24))
    for i, col in enumerate(((255, 92, 92), (255, 190, 70), (74, 220, 140))):
        d.ellipse((tx0 + 16 + i * 18, ty0 + 13, tx0 + 26 + i * 18, ty0 + 23), fill=dim(col, 0.85))
    text(d, (tx0 + 90, ty0 + 11), "Windows PowerShell — lithosim", font("mono", 11), dim((190, 220, 220), 0.8), tracking=0.8)

    # CRT power-on
    if t < S5 + 0.42:
        u = smoothstep((t - S5) / 0.42)
        cy = (ty0 + ty1) / 2
        hh = max(1.0, (ty1 - ty0) / 2 * u)
        d.rectangle((tx0 + 1, cy - hh, tx1 - 1, cy + hh), fill=(2, 8, 10))
        if u < 0.55:
            d.line((tx0 + 1, cy, tx1 - 1, cy), fill=CYAN_HOT, width=2)
        return img

    typed = typed_count(TERM_CMD_TIMES, t)
    cmd = TERM_CMD[:typed]
    prompt_len = len("PS D:\\Code\\LithoSim> ")
    x, y = tx0 + 40, ty0 + 64
    f = font("mono", 19)
    head = cmd[: min(typed, prompt_len)]
    tail = cmd[prompt_len:] if typed > prompt_len else ""
    w = text(d, (x, y), head, f, dim(GREEN, 0.9))
    text(d, (x + w, y), tail, f, WHITE)
    caret_x = x + w + text_width(tail, f)
    if (t * 2.4) % 1 < 0.6:
        d.rectangle((caret_x + 2, y + 2, caret_x + 10, y + 19), fill=dim(CYAN, 0.8))

    if t >= 78.1:
        text(d, (x, y + 38), "collected 37 items", font("mono", 17), dim(MUTED, 0.8))

    # 37 dots, left column
    cols = 10
    dots = 37
    live = 0
    if t >= TERM_DOTS_START:
        u = clamp01((t - TERM_DOTS_START) / (TERM_DOTS_END - TERM_DOTS_START))
        live = int(u * dots)
    for i in range(dots):
        cx = x + 10 + (i % cols) * 34
        cy = y + 92 + (i // cols) * 34
        active = i < live
        if active:
            d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=GREEN)
            d.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), outline=dim(GREEN, 0.18), width=1)
        else:
            d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), outline=(18, 44, 38), width=1)
    status = "COMPLETE" if live >= dots else "RUNNING"
    text(d, (x + 10, y + 246), f"TEST SUITE / {status} / {live:02d} OF 37", font("mono", 10), dim(GREEN, 0.65), tracking=1.6)

    # right column: per-module progress
    rx = 1000
    d.line((rx - 32, y + 28, rx - 32, y + 330), fill=(16, 42, 36), width=1)
    text(d, (rx, y - 2), "TEST MODULES", font("mono", 10), dim(MUTED, 0.8), tracking=1.8)
    modules = [("test_optics", 12), ("test_opc", 9), ("test_euv", 7), ("test_control", 5), ("test_cli", 4)]
    start = 0
    for i, (name, count) in enumerate(modules):
        done = max(0, min(count, live - start))
        start += count
        ry = y + 40 + i * 38
        ratio = done / count
        text(d, (rx, ry), name, font("mono", 12), dim(WHITE if done == count else MUTED, 0.9))
        # bar
        bx0, bx1 = rx + 212, rx + 472
        d.rectangle((bx0, ry + 13, bx1, ry + 18), fill=(12, 34, 30))
        if ratio > 0:
            d.rectangle((bx0, ry + 13, bx0 + (bx1 - bx0) * ratio, ry + 18), fill=GREEN if done == count else CYAN_DIM)
        text(d, (rx + 600, ry), f"{done:02d}/{count:02d}", font("mono", 11), dim(GREEN if done == count else MUTED, 0.9), anchor="ra")
    text(d, (rx, y + 250), "0 failed  ·  0 skipped", font("mono", 10), dim(FAINT, 0.9), tracking=0.6)
    text(d, (rx, y + 272), "env  py311 / numpy 1.26 / pillow 10.4", font("mono", 9), dim(FAINT, 0.75))

    pct = int(round(live / dots * 100))
    text(d, (rx + 600, y + 6), f"{pct}%", font("mono_bold", 28), dim(GREEN if live >= dots else CYAN, 0.9), anchor="ra")
    text(d, (rx + 600, y + 42), f"{live:02d}/37", font("mono", 12), dim(MUTED, 0.8), anchor="ra")

    # bottom suite progress
    py = y + 348
    d.rectangle((x, py, tx1 - 40, py + 3), fill=(14, 38, 34))
    if live:
        d.rectangle((x, py, x + (tx1 - 40 - x) * live / dots, py + 3), fill=GREEN if live >= dots else CYAN_DIM)
    text(d, (x, py + 14), "SUITE PROGRESS", font("mono", 9), dim(FAINT, 0.8), tracking=1.4)
    text(d, (tx1 - 40, py + 14), f"{live:02d}/{dots}", font("mono", 9), dim(FAINT, 0.8), anchor="ra")

    if t >= TERM_RESULT_T:
        a = smoothstep((t - TERM_RESULT_T) / 0.35)
        d.line((x, y + 286, rx - 40, y + 286), fill=dim(GREEN, 0.22 * a), width=1)
        w1 = text(d, (x, y + 308), "37 passed", font("mono_bold", 40), dim(GREEN, a), tracking=1.0)
        text(d, (x + w1 + 14, y + 324), "in 12.28s", font("mono", 20), dim(MUTED, a))
        text(d, (x, y + 368), "exit code 0  ·  37 collected  ·  0 failed", font("mono", 10), dim(FAINT, a), tracking=0.5)
        # check badge
        bx, by = rx - 60, y + 320
        d.ellipse((bx - 24, by - 24, bx + 24, by + 24), outline=dim(GREEN, a), width=2)
        d.line((bx - 10, by + 1, bx - 3, by + 9, bx + 12, by - 8), fill=dim(GREEN, a), width=3, joint="curve")
        # green wash
        if a > 0:
            wash = Image.new("RGB", (tx1 - tx0, ty1 - ty0), (10, 60, 36))
            region = img.crop((tx0, ty0, tx1, ty1))
            img.paste(Image.blend(region, wash, 0.10 * a), (tx0, ty0))
            d = ImageDraw.Draw(img)

    # cut to black, then signature
    if 80.55 < t < 81.2:
        k = smoothstep((t - 80.55) / 0.5)
        img = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), k)
        d = ImageDraw.Draw(img)

    a = smoothstep((t - TITLE_T) / 0.85)
    if a > 0:
        text(d, (960, 292), "AI 辅助编程，", font("light", 56), dim(WHITE, a), anchor="mm", tracking=6.0)
        text(d, (960, 392), "用数学驾驭物理。", font("medium", 76), dim(CYAN, a), anchor="mm", tracking=7.0)
        half = 300 * a
        d.line((960 - half, 476, 960 + half, 476), fill=dim(CYAN_DIM, a), width=1)
        text(d, (960, 510), "37 TESTS  ·  ZERO FAILURES  ·  ONE MODEL", font("mono", 11), dim(MUTED, a), anchor="mm", tracking=2.2)

    ua = smoothstep((t - URL_T) / 0.7)
    if ua > 0:
        text(d, (960, 578), "github.com/doujiaozh/LithoSim", font("mono_bold", 30), dim(WHITE, ua), anchor="mm", tracking=0.8)
        d.line((960 - 268, 604, 960 + 268, 604), fill=dim(CYAN, 0.45 * ua), width=1)
        text(d, (960, 636), "PYTHON · NUMPY · PILLOW · MOVIEPY · EDGE-TTS", font("mono", 10), dim(FAINT, ua), anchor="mm", tracking=1.8)

    if t > 87.2:
        b = smoothstep((t - 87.2) / 1.0)
        text(d, (960, 700), "RENDERED FROM SOURCE — NO STOCK FOOTAGE", font("mono", 9), dim(FAINT, 0.7 * b), anchor="mm", tracking=2.0)
    return img


def render_scene(t: float) -> Image.Image:
    t = min(max(t, 0.0), DURATION - 0.001)
    if t < S2:
        return scene_intro(t)
    if t < S3:
        return scene_duv(t)
    if t < S4:
        return scene_opc(t)
    if t < S5:
        return scene_euv(t)
    return scene_terminal(t)
