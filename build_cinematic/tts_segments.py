"""Generate narration segments with edge-tts and report their durations."""
from __future__ import annotations

import asyncio
import subprocess
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "audio"
OUT.mkdir(exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

VOICE = "zh-CN-YunjianNeural"
RATE = "-3%"
PITCH = "-3Hz"

SEGMENTS = {
    "s1": "光，是这世界最锋利的刀。今天，我们在代码里，造一台光刻机。",
    "s2": "一百九十三纳米深紫外光，穿过掩膜，在硅片上方衍射、干涉。"
          "数值孔径一点三五，浸没式投影。目标线宽，一百纳米。"
          "离焦收敛，光斑收束成线。",
    "s3": "但光学邻近效应，让线条变宽。一百零二点五二纳米。"
          "边缘偏置，两次迭代，九十九点八七纳米。误差，负零点一三纳米。",
    "s4": "极紫外，十三点五纳米。钼硅多层膜，布拉格反射，峰值十三点四八纳米。"
          "双工件台，PID 闭环，均方根误差零点一三八纳米。",
    "s5": "三十七项测试，全部通过。AI 辅助编程，用数学，驾驭物理。",
}


def mp3_to_wav(src: Path, dst: Path) -> None:
    subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


async def synth(name: str, text: str) -> Path:
    mp3 = OUT / f"nar_{name}.mp3"
    communicate = edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH)
    await communicate.save(str(mp3))
    wav = OUT / f"nar_{name}.wav"
    mp3_to_wav(mp3, wav)
    return wav


async def main() -> None:
    total = 0.0
    for name, text in SEGMENTS.items():
        wav = await synth(name, text)
        duration = wav_duration(wav)
        total += duration
        print(f"{name}: {duration:6.2f}s  chars={len(text)}  {wav.name}")
    print(f"total narration: {total:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
