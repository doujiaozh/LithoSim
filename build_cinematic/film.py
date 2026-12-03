"""Assemble the film: scene -> bloom -> grain -> bars -> HUD -> encode."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import design as dz
from .scenes import render_scene
from .timeline import BAR, CONTENT_H, DURATION, FADE_OUT, FPS, H, S2, S3, S4, S5, W, smoothstep

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build_cinematic" / "out"
PREVIEW = ROOT / "build_cinematic" / "preview"

SCENE_META = [
    (0.0, "01 / SIGNAL", "A FILM IN CODE"),
    (S2, "02 / DIFFRACTION", "DUV · 193 nm · NA 1.35"),
    (S3, "03 / CORRECTION", "OPC · INVERSE MASK"),
    (S4, "04 / REFLECTION", "EUV · BRAGG · PID"),
    (S5, "05 / VERIFICATION", "PYTEST · 37 PASSED"),
]


def _scene_meta(t: float):
    cur = SCENE_META[0]
    for item in SCENE_META:
        if t >= item[0]:
            cur = item
    return cur


def _glitch(img: Image.Image, t: float) -> Image.Image:
    a = np.asarray(img).astype(np.int16).copy()
    shift = int(10 * (0.5 + 0.5 * math.sin(t * 91.0)))
    a[..., 0] = np.roll(a[..., 0], shift, axis=1)
    a[..., 2] = np.roll(a[..., 2], -shift, axis=1)
    rng = np.random.default_rng(int(t * 1000))
    for _ in range(7):
        y = int(rng.integers(60, CONTENT_H - 60))
        h = int(rng.integers(2, 16))
        dx = int(rng.integers(-40, 40))
        a[y : y + h] = np.roll(a[y : y + h], dx, axis=1)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _transition_flash(img: Image.Image, t: float) -> Image.Image:
    for center, color, amp in (
        (S2, (185, 242, 255), 0.62),
        (S3, (200, 250, 255), 0.50),
        (S4, (160, 220, 255), 0.42),
        (S5, (175, 255, 220), 0.50),
    ):
        dt = t - center
        if -0.16 <= dt <= 0.40:
            a = amp * math.exp(-abs(dt) / 0.085)
            img = dz.flash(img, color, a)
    return img


def render_frame(t: float) -> Image.Image:
    t = min(max(t, 0.0), DURATION - 1e-4)
    img = render_scene(t)

    # tear the last frames of the EUV act before the cut
    if 74.70 <= t < S5:
        k = (t - 74.70) / 0.30
        if k > 0.35 and int(t * FPS) % 2 == 0:
            img = _glitch(img, t)

    img = dz.bloom(img, threshold=170.0, strength=0.68)
    img = dz.grain(img, int(round(t * FPS)))

    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(img, (0, BAR))
    d = ImageDraw.Draw(canvas)

    if t > 0.55:
        _, code, right = _scene_meta(t)
        tc = f"{int(t)//60:02d}:{int(t)%60:02d}:{int((t % 1) * FPS):02d}"
        dz.hud(canvas, d, t, code, right, tc, t / DURATION)

    # hairline where the image meets the bars
    d.line((0, BAR - 1, W, BAR - 1), fill=(9, 18, 24), width=1)
    d.line((0, H - BAR, W, H - BAR), fill=(9, 18, 24), width=1)

    canvas = _transition_flash(canvas, t)

    # fade from and to black
    if t < 1.0:
        canvas = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), canvas, smoothstep(t / 1.0))
    if t > FADE_OUT:
        k = min(max((t - FADE_OUT) / (DURATION - FADE_OUT), 0.0), 1.0)
        canvas = Image.blend(canvas, Image.new("RGB", (W, H), (0, 0, 0)), k * k)
    return canvas


def _preview(times: list[float]) -> None:
    PREVIEW.mkdir(parents=True, exist_ok=True)
    for t in times:
        t0 = time.perf_counter()
        img = render_frame(t)
        path = PREVIEW / f"frame_{t:06.2f}.png"
        img.save(path)
        print(f"{path.name}  {time.perf_counter()-t0:.3f}s")


def _contact_sheet(times: list[float]) -> None:
    PREVIEW.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for t in times:
        img = render_frame(t).resize((480, 270), Image.LANCZOS)
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, 66, 18), fill=(0, 0, 0))
        d.text((5, 3), f"{t:05.1f}s", font=dz.font("mono", 12), fill=(64, 232, 255))
        thumbs.append(img)
    cols = 3
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * 480, rows * 270), (0, 0, 0))
    for i, img in enumerate(thumbs):
        sheet.paste(img, ((i % cols) * 480, (i // cols) * 270))
    path = PREVIEW / "contact_sheet.png"
    sheet.save(path)
    print(path)


def _render_video() -> None:
    from moviepy import VideoClip

    OUT.mkdir(parents=True, exist_ok=True)
    silent = OUT / "lithosim_silent.mp4"
    clip = VideoClip(lambda t: np.asarray(render_frame(t)), duration=DURATION)
    start = time.perf_counter()
    clip.write_videofile(
        str(silent),
        fps=FPS,
        codec="libx264",
        preset="medium",
        threads=4,
        ffmpeg_params=["-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        logger="bar",
    )
    print(f"silent video -> {silent}  ({time.perf_counter()-start:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preview", "sheet", "render"], nargs="?", default="preview")
    ap.add_argument("times", nargs="*", type=float)
    args = ap.parse_args()
    if args.mode == "render":
        _render_video()
        return
    times = args.times or [3.0, 9.0, 13.5, 20.0, 28.0, 33.5, 39.0, 44.0, 50.0, 59.0, 66.0, 70.0, 77.0, 80.0, 84.0, 88.0]
    if args.mode == "sheet":
        _contact_sheet(times)
    else:
        _preview(times)


if __name__ == "__main__":
    main()
