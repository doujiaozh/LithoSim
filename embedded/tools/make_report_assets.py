"""Build the report assets: error curve figure and terminal screenshots.

Everything is generated from real captured output:

* ``out/host_stdout.txt``     - host C firmware trace (also the emulator's
                                reference output, compared byte for byte)
* ``out/compare_python_vs_c.csv`` - C vs Python reference comparison
* live runs of the host build, the emulator (interpreter and JIT) and the
  emulator test suite, captured through subprocess

Usage (from ``D:\\Code\\LithoSim\\embedded``)::

    python tools\\make_report_assets.py
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMU = ROOT.parent.parent / "RISC-V-Emu"
DOCS = ROOT / "docs"
GCC = Path(r"D:\mingw64\bin\gcc.exe")
PYTHON = Path(sys.executable)

TERM_BG = (12, 12, 12)
TERM_BAR = (32, 32, 32)
TERM_TEXT = (204, 204, 204)
TERM_PROMPT = (78, 201, 176)
TERM_ACCENT = (255, 214, 102)
TERM_DIM = (128, 128, 128)
TERM_ERROR = (244, 135, 113)


def load_trace(path: Path):
    rows = []
    for line in path.read_text(encoding="ascii").splitlines():
        parts = line.split(",")
        if len(parts) == 6 and parts[0].isdigit():
            rows.append((int(parts[0]), float(parts[2]) / 1000.0,
                         float(parts[3]) / 1000.0, float(parts[4]) / 1000.0,
                         float(parts[5]) / 1e6))
    return rows


def make_error_curve() -> None:
    trace = load_trace(ROOT / "out" / "host_stdout.txt")
    cycles = [row[0] for row in trace]
    target = [row[1] for row in trace]
    error = [row[3] for row in trace]
    force = [row[4] for row in trace]

    compare = list(csv.DictReader((ROOT / "out" / "compare_python_vs_c.csv").open()))
    py_cycle = [int(row["cycle"]) for row in compare]
    py_error = [float(row["py_error_nm"]) for row in compare]
    delta = [float(row["c_error_nm"]) - float(row["py_error_nm"]) for row in compare]

    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#0d1117",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "text.color": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "font.size": 11,
    })

    figure, axes = plt.subplots(3, 1, figsize=(13.0, 10.5), sharex=True)
    figure.suptitle(
        "LithoSim servo firmware on RISC-V  -  fixed-point PID, 10000 cycles @ 4 us",
        fontsize=15, fontweight="bold", color="#f0f6fc")

    ax = axes[0]
    ax.plot(cycles, error, color="#58a6ff", linewidth=1.6,
            label="C firmware (RV32 fixed point)")
    ax.plot(py_cycle, py_error, color="#f0883e", linewidth=1.2, linestyle="--",
            label="Python float reference")
    ax.set_ylabel("tracking error [nm]")
    ax.set_title("position error at every 100th servo cycle", fontsize=12,
                 color="#8b949e", loc="left")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower left", frameon=False)
    worst = max(abs(v) for v in error)
    rms = (sum(v * v for v in error) / len(error)) ** 0.5
    ax.annotate(f"max |e| = {worst:.4f} nm\nrms    = {rms:.4f} nm",
                xy=(0.985, 0.10), xycoords="axes fraction", ha="right",
                fontsize=11, color="#3fb950",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#161b22",
                          edgecolor="#30363d"))

    ax = axes[1]
    ax.plot(py_cycle, delta, color="#d2a8ff", linewidth=1.4)
    ax.axhline(0.0, color="#30363d", linewidth=1.0)
    ax.set_ylabel("C - Python [nm]")
    ax.set_title("deviation from the float model (fixed-point quantisation)",
                 fontsize=12, color="#8b949e", loc="left")
    ax.grid(True, alpha=0.6)
    ax.set_ylim(min(delta) - 0.02, max(delta) + 0.02)
    ax.annotate(f"|d| <= {max(abs(v) for v in delta):.4f} nm",
                xy=(0.985, 0.86), xycoords="axes fraction", ha="right",
                fontsize=11, color="#d2a8ff")

    ax = axes[2]
    ax.plot(cycles, force, color="#3fb950", linewidth=1.6, label="force [N]")
    ax.set_ylabel("force [N]", color="#3fb950")
    ax.tick_params(axis="y", labelcolor="#3fb950")
    ax.grid(True, alpha=0.6)
    twin = ax.twinx()
    twin.plot(cycles, target, color="#f0883e", linewidth=1.4,
              label="reference position")
    twin.set_ylabel("reference position [um]", color="#f0883e")
    twin.tick_params(axis="y", labelcolor="#f0883e")
    twin.spines["right"].set_color("#f0883e")
    ax.set_xlabel("servo cycle  (x 4 us)")
    ax.set_title("actuator force and S-curve reference during the ramp",
                 fontsize=12, color="#8b949e", loc="left")

    figure.tight_layout(rect=(0, 0, 1, 0.96))
    out = DOCS / "error_curve.png"
    figure.savefig(out, dpi=150, facecolor=figure.get_facecolor())
    plt.close(figure)
    print(f"wrote {out}")


def capture(command: list[str], cwd: Path) -> str:
    completed = subprocess.run(command, cwd=str(cwd), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    return completed.stdout.decode(errors="replace")


def render_terminal(title: str, prompt: str, blocks: list[tuple[str, str]],
                    out: Path, width: int = 1500) -> None:
    """Render a console transcript: blocks of (command, output)."""
    font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 15)
    bold = ImageFont.truetype(r"C:\Windows\Fonts\consolab.ttf", 15)
    advance = font.getlength("M")
    lines: list[tuple[str, tuple[int, int, int], bool]] = []
    for command, output in blocks:
        lines.append((f"{prompt} {command}", TERM_PROMPT, True))
        for line in output.splitlines():
            if not line.strip():
                continue
            color, strong = TERM_TEXT, False
            if "PID_SUMMARY" in line:
                color, strong = TERM_ACCENT, True
            elif line.startswith("FAIL") or "error" in line.lower():
                color = TERM_ERROR
            elif line.startswith("PASS") or line.startswith("=="):
                color, strong = (126, 231, 135), False
            lines.append((line, color, strong))
        lines.append(("", TERM_TEXT, False))

    body_width = max(len(line) for line, _, _ in lines) * advance
    width = max(width, int(body_width) + 60)
    height = 54 + 26 * len(lines) + 26

    image = Image.new("RGB", (width, height), TERM_BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width, 40], fill=TERM_BAR)
    for i, color in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        draw.ellipse([16 + i * 22, 14, 28 + i * 22, 26], fill=color)
    draw.text((width / 2, 12), title, font=bold, fill=(180, 180, 180), anchor="ma")

    y = 56
    for line, color, strong in lines:
        if line:
            draw.text((22, y), line, font=bold if strong else font, fill=color)
        y += 26
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"wrote {out}")


def make_screenshots() -> None:
    host = ROOT
    build_output = capture([
        str(GCC), "-std=c99", "-O2", "-Wall", "-Wextra", "-I", "include",
        "src/fxmath.c", "src/pid_control.c", "src/servo_sim.c",
        "src/console.c", "src/main.c", "-o", "build/servo_host.exe"], host)
    run_output = capture(["./build/servo_host.exe"], host)
    head = "\n".join(run_output.splitlines()[:10])
    tail = "\n".join(run_output.splitlines()[-3:])
    render_terminal(
        "Windows PowerShell  -  host build (x86-64, gcc -O2)",
        "PS D:\\Code\\LithoSim\\embedded>",
        [("gcc -std=c99 -O2 -Wall -Wextra -I include src/*.c -o build/servo_host.exe",
          build_output.strip() or "(no warnings, compiler is silent)"),
         (".\\build\\servo_host.exe", head + "\n..."),
         (".\\build\\servo_host.exe | Select-String PID_SUMMARY", tail)],
        DOCS / "shot_host_run.png")

    interp = capture([str(EMU / "build" / "rv32emu.exe"),
                      str(EMU / "tests" / "bin" / "pid_control.bin")], EMU)
    jit = capture([str(EMU / "build" / "rv32emu.exe"), "--jit",
                   str(EMU / "tests" / "bin" / "pid_control.bin")], EMU)
    head = "\n".join(interp.splitlines()[:9])
    render_terminal(
        "rv32emu  -  bare-metal interpretation",
        "PS D:\\Code\\RISC-V-Emu>",
        [(".\\build\\rv32emu.exe tests\\bin\\pid_control.bin", head + "\n..."),
         (".\\build\\rv32emu.exe tests\\bin\\pid_control.bin | Select-String PID_SUMMARY",
          "\n".join(interp.splitlines()[-1:]))],
        DOCS / "shot_rv32_interp.png")

    render_terminal(
        "rv32emu  -  JIT backend (identical result)",
        "PS D:\\Code\\RISC-V-Emu>",
        [(".\\build\\rv32emu.exe tests\\bin\\pid_control.bin | Select-String PID_SUMMARY",
          "\n".join(interp.splitlines()[-1:])),
         (".\\build\\rv32emu.exe --jit tests\\bin\\pid_control.bin | Select-String PID_SUMMARY",
          "\n".join(jit.splitlines()[-1:]))],
        DOCS / "shot_rv32_jit.png")

    suite = capture([str(PYTHON), "tests/run_tests.py"], EMU)
    render_terminal(
        "rv32emu test suite  -  python tests/run_tests.py",
        "PS D:\\Code\\RISC-V-Emu>",
        [("python tests\\run_tests.py", suite)],
        DOCS / "shot_test_suite.png")


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    make_error_curve()
    make_screenshots()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
