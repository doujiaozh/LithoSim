"""Render a 10 second animation of the RISC-V execution flow.

The animation walks through a dense, contiguous instruction trace of the
fixed-point servo firmware (``pid_test.s``) while the emulator runs it: the
assembly listing scrolls, the current instruction is highlighted and the
register file plus the tracking-error curve update in step with the program
counter.

Typical use (from ``D:\\Code\\LithoSim\\embedded``)::

    python tools\\make_trace_animation.py \
        --full-trace ..\\..\\RISC-V-Emu\\build\\full_trace_pc.txt \
        --entry 0x16e4 --start-cycle 5000 --cycles 20

The script
  1. streams the full PC trace to locate cycle boundaries (``servo_sim_step``
     entries) and picks the instruction index that starts ``--start-cycle``,
  2. asks the emulator for a dense window (``--trace-skip/--trace-count``,
     with ``--trace-regs``) around that point,
  3. renders 200 frames of 50 ms into a GIF.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EMU = ROOT.parent.parent / "RISC-V-Emu"
OBJDUMP = Path(r"D:\xpack-riscv\xpack-riscv-none-elf-gcc-13.2.0-1\bin"
               r"\riscv-none-elf-objdump.exe")

BG = (11, 15, 25)
PANEL = (17, 24, 39)
EDGE = (37, 47, 63)
TEXT = (209, 213, 219)
DIM = (107, 114, 128)
ADDR = (96, 165, 250)
CUR_BG = (30, 58, 95)
CUR_BAR = (74, 222, 128)
ACCENT = (251, 191, 36)
WARN = (248, 113, 113)

REG_NAMES = (
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1",
    "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
)

MNEMONIC_COLORS = (
    (("lb", "lh", "lw", "lbu", "lhu"), (96, 165, 250)),
    (("sb", "sh", "sw"), (248, 113, 113)),
    (("beq", "bne", "blt", "bge", "bltu", "bgeu", "jal", "jalr", "j ", "ret"),
     (251, 191, 36)),
    (("mul", "mulh", "div", "divu", "rem", "remu"), (192, 132, 252)),
    (("ecall", "ebreak"), (244, 114, 182)),
    (("nop",), (75, 85, 99)),
)


def mnemonic_color(text: str):
    for prefixes, color in MNEMONIC_COLORS:
        for prefix in prefixes:
            if text.startswith(prefix):
                return color
    return TEXT


def load_disassembly(elf: Path):
    output = subprocess.run([str(OBJDUMP), "-d", str(elf)],
                            stdout=subprocess.PIPE, check=True).stdout.decode()
    labels = {}
    code = []
    line_re = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(.*)$")
    label_re = re.compile(r"^([0-9a-f]{8}) <(.+)>:$")
    for line in output.splitlines():
        match = label_re.match(line.strip())
        if match:
            labels[int(match.group(1), 16)] = match.group(2)
            continue
        match = line_re.match(line)
        if match:
            text = re.sub(r"\s+", " ", match.group(3)).strip()
            code.append((int(match.group(1), 16), text))
    code.sort()
    return code, labels


def function_of(addr: int, labels: dict[int, str]) -> str:
    name = "?"
    for start in sorted(labels):
        if start <= addr:
            name = labels[start]
        else:
            break
    return name


def stream_cycle_boundaries(path: Path, entry_pc: int) -> list[int]:
    """Return the instruction index of every servo_sim_step() entry."""
    needle = f"{entry_pc:08x}".encode()
    boundaries = []
    index = 0
    with path.open("rb") as handle:
        for line in handle:
            if line[:8] == needle:
                boundaries.append(index)
            index += 1
    return boundaries


def capture_window(skip: int, count: int, binary: Path, out: Path) -> list[tuple[int, list[int]]]:
    subprocess.run([str(EMU / "build" / "rv32emu.exe"), "--trace-log", str(out),
                    "--trace-skip", str(skip), "--trace-count", str(count),
                    "--trace-regs", str(binary)],
                   stdout=subprocess.DEVNULL, check=True)
    rows = []
    for line in out.read_text(encoding="ascii").splitlines():
        parts = line.split()
        rows.append((int(parts[0], 16), [int(v, 16) for v in parts[1:]]))
    return rows


def load_error_curve(path: Path):
    curve = []
    for line in path.read_text(encoding="ascii").splitlines():
        parts = line.split(",")
        if len(parts) == 6 and parts[0].isdigit():
            curve.append((int(parts[0]), float(parts[1]), float(parts[2]) / 1000.0,
                          float(parts[4]) / 1000.0))
    return curve


def error_at(curve, cycle: int) -> float:
    best = min(curve, key=lambda row: abs(row[0] - cycle))
    return best[3]


def draw_frame(size, state, fonts, code_window, index_in_window, total_rows,
               registers, previous, curve, cycle):
    width, height = size
    image = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(image)
    font, font_small, font_bold = fonts

    # ---- header -----------------------------------------------------------
    draw.rectangle([0, 0, width, 74], fill=PANEL)
    draw.text((18, 8), "RISC-V execution flow  ·  pid_test.s  ·  RV32IMA_Zicsr",
              font=font_bold, fill=(229, 231, 235))
    draw.text((18, 30),
              f"insn {state['insn']:,} / {state['total_insns']:,}   "
              f"pc 0x{state['pc']:08x}   {state['function']}",
              font=font, fill=TEXT)
    draw.text((width - 18, 30),
              f"interpreter · error {state['error_nm']:+.4f} nm",
              font=font, fill=ACCENT, anchor="ra")
    bar_x, bar_y, bar_w, bar_h = 18, 56, width - 36, 8
    draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], fill=EDGE)
    filled = int(bar_w * state["progress"])
    draw.rectangle([bar_x, bar_y, bar_x + max(2, filled), bar_y + bar_h],
                   fill=(59, 130, 246))

    # ---- assembly --------------------------------------------------------
    panel_w = int(width * 0.60)
    draw.rectangle([14, 86, panel_w, height - 16], fill=PANEL, outline=EDGE)
    draw.text((26, 92), "DISASSEMBLY", font=font_small, fill=DIM)
    row_h = 20
    top = 112
    rows = len(code_window)
    for row, (addr, text, is_current) in enumerate(code_window):
        y = top + row * row_h
        if is_current:
            draw.rectangle([18, y - 2, panel_w - 6, y + row_h - 3], fill=CUR_BG)
            draw.rectangle([18, y - 2, 22, y + row_h - 3], fill=CUR_BAR)
            draw.text((26, y), "▶", font=font_small, fill=CUR_BAR)
        else:
            draw.text((26, y), " ", font=font_small, fill=DIM)
        draw.text((44, y), f"{addr:05x}", font=font_small, fill=ADDR)
        draw.text((100, y), text, font=font_small, fill=mnemonic_color(text))

    # ---- registers -------------------------------------------------------
    reg_x = panel_w + 26
    draw.rectangle([panel_w + 14, 86, width - 14, height - 16], fill=PANEL,
                   outline=EDGE)
    draw.text((reg_x, 92), "REGISTER FILE", font=font_small, fill=DIM)
    for slot in range(16):
        y = 112 + slot * 19
        for column, base in ((0, 0), (1, 16)):
            number = slot + base
            x = reg_x + column * 225
            draw.text((x, y), f"x{number:<2d}", font=font_small, fill=DIM)
            draw.text((x + 34, y), f"{REG_NAMES[number]:<4s}",
                      font=font_small, fill=(156, 163, 175))
            value = registers[number] if number < len(registers) else 0
            changed = previous is not None and number < len(previous) and previous[number] != value
            draw.text((x + 78, y), f"0x{value:08x}", font=font_small,
                      fill=(250, 204, 21) if changed else TEXT)

    # ---- simulated state -------------------------------------------------
    state_y = 112 + 16 * 19 + 14
    draw.line([reg_x, state_y, width - 26, state_y], fill=EDGE)
    draw.text((reg_x, state_y + 8), "SERVO STATE", font=font_small, fill=DIM)
    draw.text((reg_x, state_y + 28),
              f"cycle {cycle}/10000   t = {cycle * 4.0:8.3f} us",
              font=font, fill=TEXT)
    exact = error_at(curve, cycle)
    draw.text((reg_x, state_y + 48),
              f"tracking error {exact:+.4f} nm  (curve below)",
              font=font_small, fill=ACCENT)

    # ---- error curve -----------------------------------------------------
    cx0, cy0, cx1, cy1 = reg_x + 10, state_y + 76, width - 40, height - 34
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(8, 12, 20), outline=EDGE)
    values = [row[3] for row in curve]
    peak = max(0.2, max(abs(v) for v in values))
    mid = (cy0 + cy1) / 2
    draw.line([cx0, mid, cx1, mid], fill=(55, 65, 81))
    points = []
    for row in curve:
        px = cx0 + (cx1 - cx0) * row[0] / 10000.0
        py = mid - (cy1 - cy0) * 0.42 * row[3] / peak
        points.append((px, py))
    if len(points) > 1:
        draw.line(points, fill=(56, 189, 248), width=2)
    marker_x = cx0 + (cx1 - cx0) * min(1.0, cycle / 10000.0)
    draw.line([marker_x, cy0 + 4, marker_x, cy1 - 4], fill=CUR_BAR, width=2)
    draw.text((cx0 + 6, cy0 + 4), f"error vs cycle (peak {peak:.2f} nm)",
              font=font_small, fill=DIM)

    # ---- footer ----------------------------------------------------------
    draw.text((18, height - 12),
              "green bar = current instruction   yellow register = changed in this frame",
              font=font_small, fill=DIM, anchor="ls")
    return image


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-trace", type=Path,
                        default=EMU / "build" / "full_trace_pc.txt")
    parser.add_argument("--binary", type=Path,
                        default=EMU / "tests" / "bin" / "pid_control.bin")
    parser.add_argument("--elf", type=Path,
                        default=ROOT / "build" / "pid_test.elf")
    parser.add_argument("--csv", type=Path, default=ROOT / "out" / "host_stdout.txt")
    parser.add_argument("--entry", type=lambda v: int(v, 0), default=0x16e4,
                        help="address of servo_sim_step()")
    parser.add_argument("--start-cycle", type=int, default=5000)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "exec_flow.gif")
    parser.add_argument("--poster", type=Path, default=ROOT / "docs" / "exec_flow_frame.png")
    parser.add_argument("--window", type=Path,
                        default=EMU / "build" / "trace_window.txt")
    args = parser.parse_args(argv)

    if not args.full_trace.exists():
        print(f"missing full trace {args.full_trace}; run the emulator with "
              f"--trace-log first")
        return 2

    print("locating cycle boundaries in the full trace ...")
    boundaries = stream_cycle_boundaries(args.full_trace, args.entry)
    if len(boundaries) <= args.start_cycle + args.cycles:
        print(f"only {len(boundaries)} cycle boundaries found")
        return 2
    begin = boundaries[args.start_cycle]
    end = boundaries[args.start_cycle + args.cycles]
    count = end - begin
    print(f"cycle {args.start_cycle} starts at instruction {begin:,}, "
          f"window {count:,} instructions")

    print("capturing register trace ...")
    rows = capture_window(begin, count, args.binary, args.window)

    code, labels = load_disassembly(args.elf)
    addresses = [addr for addr, _ in code]
    position = {addr: i for i, addr in enumerate(addresses)}
    curve = load_error_curve(args.csv)
    total_insns = sum(1 for _ in args.full_trace.open("rb"))

    font_path = Path(r"C:\Windows\Fonts\consola.ttf")
    bold_path = Path(r"C:\Windows\Fonts\consolab.ttf")
    fonts = (ImageFont.truetype(str(font_path), 15),
             ImageFont.truetype(str(font_path), 14),
             ImageFont.truetype(str(bold_path), 18))

    size = (1280, 720)
    frames = []
    previous_regs = None
    cycle_cursor = args.start_cycle
    boundary_index = 0
    step = max(1, len(rows) // args.frames)
    print(f"rendering {args.frames} frames, {step} instructions per frame ...")
    for frame in range(args.frames):
        cursor = min(len(rows) - 1, frame * step)
        pc, regs = rows[cursor]
        while boundary_index + 1 < len(boundaries):
            nxt = boundaries[boundary_index + 1] - begin
            if nxt <= cursor:
                boundary_index += 1
            else:
                break
        cycle = args.start_cycle + boundary_index
        index = position.get(pc, 0)
        start = max(0, index - 11)
        window = []
        for offset in range(26):
            slot = start + offset
            if slot >= len(code):
                break
            addr, text = code[slot]
            window.append((addr, text, slot == index))
        state = {
            "insn": begin + cursor,
            "total_insns": total_insns,
            "pc": pc,
            "function": function_of(pc, labels),
            "progress": (begin + cursor) / max(1, total_insns),
            "error_nm": error_at(curve, cycle),
        }
        image = draw_frame(size, state, fonts, window, cursor, len(window),
                           regs, previous_regs, curve, cycle)
        frames.append(image.convert("P", palette=Image.ADAPTIVE, colors=128))
        previous_regs = regs

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB, "
          f"{args.frames / args.fps:.1f} s)")
    frames[len(frames) // 2].save(args.poster)
    print(f"wrote {args.poster}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
