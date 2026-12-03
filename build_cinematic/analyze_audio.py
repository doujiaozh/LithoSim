import sys
import wave
from pathlib import Path

import numpy as np

AUDIO = Path(__file__).resolve().parent / "audio"


def read(name):
    with wave.open(str(AUDIO / name), "rb") as wf:
        assert wf.getnchannels() == 2
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return data.reshape(-1, 2)


voice = read("stem_voice.wav")
music = read("stem_music.wav")
sfx = read("stem_sfx.wav")
mix = read("mix.wav")

print("clip counts", [(n, int(np.sum(np.abs(d) >= 0.999))) for n, d in (("mix", mix), ("music", music), ("sfx", sfx), ("voice", voice))])
for name, d in (("voice", voice), ("music", music), ("sfx", sfx), ("mix", mix)):
    print(name, "rms", f"{20*np.log10(np.sqrt(np.mean(d**2))+1e-9):.1f}", "peak", f"{20*np.log10(np.max(np.abs(d))+1e-9):.1f}")

print("\nwindow  voice  music  sfx  mix   (dBFS RMS)")
for a, b in ((0, 15), (15, 35), (35, 55), (55, 75), (75, 90), (0, 90)):
    i0, i1 = int(a * 48000), int(b * 48000)
    vals = []
    for d in (voice, music, sfx, mix):
        vals.append(20 * np.log10(np.sqrt(np.mean(d[i0:i1] ** 2)) + 1e-9))
    print(f"{a:02d}-{b:02d}   " + "  ".join(f"{v:5.1f}" for v in vals))

# spectral balance of music
mono = music.mean(axis=1)
spec = np.abs(np.fft.rfft(mono[: 48000 * 60])) ** 2
freq = np.fft.rfftfreq(48000 * 60, 1 / 48000)
total = spec.sum()
for lo, hi in ((20, 60), (60, 250), (250, 1000), (1000, 4000), (4000, 12000), (12000, 20000)):
    m = (freq >= lo) & (freq < hi)
    print(f"{lo:5d}-{hi:5d} Hz  {100*spec[m].sum()/total:5.1f}%")
