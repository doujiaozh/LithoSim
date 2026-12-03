"""Visual language for the LithoSim cinematic: palette, type, panels, light."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from .timeline import CONTENT_H, W

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------------
BG = (3, 7, 14)
BG_DEEP = (1, 3, 7)
INK = (6, 15, 24)
INK_2 = (8, 21, 32)
CYAN = (64, 232, 255)
CYAN_HOT = (198, 252, 255)
CYAN_MID = (36, 150, 182)
CYAN_DIM = (22, 82, 104)
WHITE = (230, 247, 255)
MUTED = (118, 156, 176)
FAINT = (58, 92, 110)
AMBER = (255, 176, 64)
AMBER_DIM = (122, 78, 30)
RED = (255, 58, 74)
RED_DIM = (120, 26, 34)
GREEN = (64, 255, 150)
GREEN_DIM = (22, 110, 70)
VIOLET = (132, 142, 255)

FONT_DIR = Path("C:/Windows/Fonts")
FONT_FILES = {
    "light": FONT_DIR / "msyhl.ttc",
    "regular": FONT_DIR / "Noto Sans SC (TrueType).otf",
    "medium": FONT_DIR / "Noto Sans SC Medium (TrueType).otf",
    "bold": FONT_DIR / "Noto Sans SC Bold (TrueType).otf",
    "mono": FONT_DIR / "consola.ttf",
    "mono_bold": FONT_DIR / "consolab.ttf",
}

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = ImageFont.truetype(str(FONT_FILES[kind]), size)
        _FONT_CACHE[key] = f
    return f


def dim(color: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    a = min(max(alpha, 0.0), 1.0)
    return (int(color[0] * a), int(color[1] * a), int(color[2] * a))


def mix(a: tuple[int, int, int], b: tuple[int, int, int], u: float) -> tuple[int, int, int]:
    u = min(max(u, 0.0), 1.0)
    return (
        int(a[0] + (b[0] - a[0]) * u),
        int(a[1] + (b[1] - a[1]) * u),
        int(a[2] + (b[2] - a[2]) * u),
    )


def text(
    d: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    s: str,
    f: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    anchor: str = "la",
    tracking: float = 0.0,
    alpha: float = 1.0,
) -> float:
    """Draw text with optional letter-spacing. Returns the advance width."""
    if not s or alpha <= 0:
        return 0.0
    col = dim(fill, alpha)
    if tracking == 0:
        d.text(xy, s, font=f, fill=col, anchor=anchor)
        return f.getlength(s)
    widths = [f.getlength(ch) for ch in s]
    total = sum(widths) + tracking * (len(s) - 1)
    x = float(xy[0])
    if anchor[0] == "m":
        x -= total / 2.0
    elif anchor[0] == "r":
        x -= total
    y = float(xy[1])
    vanchor = "l" + anchor[1]
    for ch, w in zip(s, widths):
        d.text((x, y), ch, font=f, fill=col, anchor=vanchor)
        x += w + tracking
    return total


def text_width(s: str, f: ImageFont.FreeTypeFont, tracking: float = 0.0) -> float:
    if not s:
        return 0.0
    return sum(f.getlength(ch) for ch in s) + tracking * (len(s) - 1)


# ----------------------------------------------------------------------------
# Backgrounds
# ----------------------------------------------------------------------------
def make_bg(
    glows: list[tuple[float, float, float, float, tuple[int, int, int], float]],
    seed: int = 1,
    grid: bool = True,
) -> Image.Image:
    h, w = CONTENT_H, W
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (yy / (h - 1))[..., None]
    top = np.array((4, 10, 18), np.float32)
    bottom = np.array((1, 3, 8), np.float32)
    arr = top * (1.0 - g) + bottom * g
    for cx, cy, sx, sy, col, amp in glows:
        r2 = ((xx - cx * w) / sx) ** 2 + ((yy - cy * h) / sy) ** 2
        arr += np.asarray(col, np.float32) * (amp * np.exp(-r2))[..., None]
    nx = (xx / w - 0.5) * 2.0
    ny = (yy / h - 0.5) * 2.0
    vig = np.clip(1.0 - 0.42 * (0.72 * nx * nx + ny * ny), 0.32, 1.0)
    arr *= vig[..., None]
    rng = np.random.default_rng(seed)
    arr += rng.normal(0.0, 1.6, (h, w, 1))
    # faint horizontal scan structure, baked once
    arr[::3, :, :] += 1.6
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if grid:
        ov = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(ov)
        for x in range(0, w, 80):
            a = 0.30 if x % 400 == 0 else 0.16
            d.line((x, 0, x, h), fill=dim(CYAN_MID, a), width=1)
        for y in range(0, h, 80):
            a = 0.28 if y % 400 == 0 else 0.13
            d.line((0, y, w, y), fill=dim(CYAN_MID, a), width=1)
        img = ImageChops.add(img, ov)
    return img


def make_bg_intro() -> Image.Image:
    return make_bg(
        [
            (0.50, 0.46, 560, 330, (10, 52, 70), 0.55),
            (0.50, 0.46, 150, 110, (24, 110, 140), 0.22),
            (0.82, 0.80, 500, 420, (8, 18, 40), 0.5),
        ],
        seed=1,
        grid=False,
    )


def make_bg_duv() -> Image.Image:
    return make_bg(
        [
            (0.63, 0.38, 620, 320, (14, 82, 108), 0.62),
            (0.20, 0.72, 420, 380, (10, 28, 60), 0.6),
            (0.93, 0.20, 260, 200, (20, 90, 110), 0.28),
        ],
        seed=2,
    )


def make_bg_opc() -> Image.Image:
    return make_bg(
        [
            (0.24, 0.42, 400, 300, (56, 36, 14), 0.55),
            (0.76, 0.42, 400, 300, (12, 74, 96), 0.62),
            (0.50, 0.88, 520, 260, (8, 26, 52), 0.5),
        ],
        seed=3,
    )


def make_bg_euv() -> Image.Image:
    return make_bg(
        [
            (0.22, 0.38, 430, 300, (36, 34, 92), 0.55),
            (0.76, 0.40, 480, 320, (12, 68, 92), 0.6),
            (0.50, 0.52, 200, 140, (16, 60, 80), 0.22),
        ],
        seed=4,
    )


def make_bg_term() -> Image.Image:
    return make_bg(
        [
            (0.50, 0.40, 540, 320, (10, 60, 62), 0.5),
            (0.50, 0.48, 180, 140, (16, 90, 90), 0.16),
        ],
        seed=5,
    )


# ----------------------------------------------------------------------------
# Panels and annotations
# ----------------------------------------------------------------------------
def corner_marks(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    length: int = 14,
    width: int = 2,
    alpha: float = 1.0,
) -> None:
    col = dim(color, alpha)
    x0, y0, x1, y1 = box
    for x, sx in ((x0, 1), (x1, -1)):
        for y, sy in ((y0, 1), (y1, -1)):
            d.line((x, y, x + sx * length, y), fill=col, width=width)
            d.line((x, y, x, y + sy * length), fill=col, width=width)


def panel(
    d: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    accent: tuple[int, int, int] = CYAN_MID,
    fill: tuple[int, int, int] = INK,
    border: tuple[int, int, int] = (19, 46, 62),
    radius: int = 8,
    alpha: float = 1.0,
) -> None:
    d.rounded_rectangle(
        box,
        radius=radius,
        fill=dim(fill, alpha),
        outline=dim(border, alpha),
        width=1,
    )
    d.line((box[0] + 14, box[1] + 1, box[0] + 74, box[1] + 1), fill=dim(accent, alpha), width=2)
    corner_marks(d, box, accent, length=10, width=1, alpha=alpha * 0.7)


def dashed(
    d: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    dash: float = 7.0,
    gap: float = 6.0,
    width: int = 1,
    alpha: float = 1.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    pos = 0.0
    col = dim(color, alpha)
    while pos < length:
        end = min(pos + dash, length)
        d.line(
            (x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end),
            fill=col,
            width=width,
        )
        pos += dash + gap


def glow_region(
    base: Image.Image,
    box: tuple[int, int, int, int],
    painter,
    radius: float = 15.0,
    scale: int = 3,
) -> None:
    """Additive blurred glow restricted to a region. painter(draw, s, ox, oy)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(base.width, x1)
    y1 = min(base.height, y1)
    if x1 <= x0 or y1 <= y0:
        return
    sw, sh = max(2, (x1 - x0) // scale), max(2, (y1 - y0) // scale)
    layer = Image.new("RGB", (sw, sh), (0, 0, 0))
    ld = ImageDraw.Draw(layer)
    painter(ld, scale, x0, y0)
    layer = layer.filter(ImageFilter.GaussianBlur(max(0.6, radius / scale)))
    layer = layer.resize((x1 - x0, y1 - y0), Image.BILINEAR)
    region = base.crop((x0, y0, x1, y1))
    base.paste(ImageChops.add(region, layer), (x0, y0))


def bloom(img: Image.Image, threshold: float = 168.0, strength: float = 0.72) -> Image.Image:
    small = img.resize((480, 204), Image.BILINEAR)
    a = np.asarray(small).astype(np.float32)
    lum = a.max(axis=2)
    m = np.clip((lum - threshold) / (255.0 - threshold), 0.0, 1.0) ** 1.15
    b = Image.fromarray((a * m[..., None]).astype(np.uint8)).filter(ImageFilter.GaussianBlur(7))
    b = b.resize((W, CONTENT_H), Image.BILINEAR)
    base = np.asarray(img).astype(np.uint16)
    add = (np.asarray(b).astype(np.uint16) * strength).astype(np.uint16)
    return Image.fromarray(np.clip(base + add, 0, 65535).astype(np.uint16).clip(0, 255).astype(np.uint8))


_GRAINS = [
    np.random.default_rng(100 + i).normal(0.0, 3.4, (CONTENT_H, W, 1)).astype(np.int16)
    for i in range(6)
]


def grain(img: Image.Image, idx: int) -> Image.Image:
    a = np.asarray(img).astype(np.int16)
    a += _GRAINS[idx % len(_GRAINS)]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def flash(img: Image.Image, color: tuple[int, int, int], alpha: float) -> Image.Image:
    if alpha <= 0:
        return img
    return Image.blend(img, Image.new("RGB", img.size, color), min(alpha, 1.0))


def hud(
    img: Image.Image,
    d: ImageDraw.ImageDraw,
    t: float,
    code: str,
    right: str,
    timecode: str,
    progress: float,
) -> None:
    y = 30
    d.rectangle((48, y + 5, 54, y + 11), fill=CYAN)
    text(d, (66, y), "LITHOSIM", font("mono_bold", 15), CYAN, tracking=3.0)
    text(d, (186, y + 1), "/", font("mono", 14), FAINT)
    text(d, (202, y), code, font("mono", 14), MUTED, tracking=2.0)
    text(d, (1872, y), right, font("mono", 13), FAINT, anchor="ra", tracking=1.2)
    text(d, (1872, 786), timecode, font("mono", 12), FAINT, anchor="ra", tracking=1.0)
    text(d, (48, 786), "CODE-DRIVEN LITHOGRAPHY / 90 S", font("mono", 11), dim(FAINT, 0.8), tracking=1.6)
    # progress rail
    d.line((48, 806, 1872, 806), fill=(16, 38, 50), width=2)
    x = 48 + (1872 - 48) * min(max(progress, 0.0), 1.0)
    if x > 49:
        d.line((48, 806, x, 806), fill=CYAN_MID, width=2)
        d.rectangle((x - 2, 804, x + 2, 808), fill=CYAN)


def section_heading(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    number: str,
    title: str,
    sub: str,
    accent: tuple[int, int, int] = CYAN,
    alpha: float = 1.0,
) -> None:
    text(d, (x, y), number, font("mono", 13), dim(accent, 0.75 * alpha), tracking=2.0)
    text(d, (x + 34, y - 8), title, font("medium", 30), dim(WHITE, alpha), tracking=2.0)
    if sub:
        text(d, (x + 36, y + 33), sub, font("mono", 13), dim(MUTED, 0.9 * alpha), tracking=1.2)


def label_value(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    label: str,
    value: str,
    unit: str = "",
    color: tuple[int, int, int] = WHITE,
    size: int = 30,
    alpha: float = 1.0,
) -> None:
    text(d, (x, y), label, font("mono", 12), dim(FAINT, alpha), tracking=1.6)
    w = text(d, (x, y + 20), value, font("mono_bold", size), dim(color, alpha), tracking=0.5)
    if unit:
        text(d, (x + w + 6, y + 26), unit, font("mono", 13), dim(MUTED, alpha), tracking=1.0)
