"""Compare the fixed-point C firmware against the Python reference model.

The C trace (``out/host_stdout.txt``) samples the first 10000 servo cycles of
the S-curve move; the Python model is run with the same constants and cropped
to the same window.  Both use the identical scenario: 0.35 m move, 0.6 m/s
peak, 70 ms ramp, 80 ms settle, 7 Hz ripple plus viscous friction disturbance
and a +0.02 % plant mass error.

Run from ``D:\\Code\\LithoSim``:  python embedded/tools/compare_python.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lithosim_core import control  # noqa: E402

EMBEDDED = ROOT / "embedded"
HOST_STDOUT = EMBEDDED / "out" / "host_stdout.txt"
COMPARE_CSV = EMBEDDED / "out" / "compare_python_vs_c.csv"
SAMPLES = 10000


def load_c_trace(path: Path) -> dict[str, list[float]]:
    columns: dict[str, list[float]] = {
        "step": [], "time_us": [], "target": [], "pos": [], "err": [], "force": [],
    }
    with path.open("r", encoding="ascii") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not line[0].isdigit():
                continue
            parts = line.split(",")
            if len(parts) != 6:
                continue
            step, time_us, target, pos, err, force = (float(v) for v in parts)
            columns["step"].append(step)
            columns["time_us"].append(time_us)
            columns["target"].append(target)
            columns["pos"].append(pos)
            columns["err"].append(err)
            columns["force"].append(force)
    return columns


def main() -> int:
    c = load_c_trace(HOST_STDOUT)
    if len(c["step"]) < SAMPLES // 100:
        print(f"unexpected trace length {len(c['step'])}")
        return 1

    result = control.simulate_stage(dt_s=4.0e-6, model_error_fraction=2.0e-4)
    py_target = result.target_position_nm[:SAMPLES]
    py_error = result.error_nm[:SAMPLES]
    # ``position_nm`` in the Python model is sampled after the plant update,
    # one step ahead of ``error_nm``; rebuild the boundary position instead so
    # that both series describe the same instant.
    py_position = py_target - py_error

    # The C trace stores milli-nanometres at every 100th cycle.
    idx = [int(step) for step in c["step"]]
    c_target = [c["target"][i] / 1000.0 for i in range(len(idx))]
    c_pos = [c["pos"][i] / 1000.0 for i in range(len(idx))]
    c_err = [c["err"][i] / 1000.0 for i in range(len(idx))]

    d_target = max(abs(a - py_target[j]) for a, j in zip(c_target, idx))
    d_pos = max(abs(a - py_position[j]) for a, j in zip(c_pos, idx))
    d_err = max(abs(a - py_error[j]) for a, j in zip(c_err, idx))

    print("== fixed-point C vs Python reference (first 10000 cycles) ==")
    print(f"  samples compared        : {len(idx)} (every 100th cycle)")
    print(f"  max |target_c - target_py| : {d_target:.6f} nm")
    print(f"  max |pos_c    - pos_py|    : {d_pos:.6f} nm")
    print(f"  max |err_c    - err_py|    : {d_err:.6f} nm")
    print()
    print(f"  {'':22s} {'C firmware':>14s} {'Python model':>14s}")
    print(f"  {'max |error| [nm]':22s} {max(abs(v) for v in c_err):14.4f} "
          f"{max(abs(v) for v in py_error):14.4f}")
    rms_c = (sum(v * v for v in c_err) / len(c_err)) ** 0.5
    rms_py = float((py_error ** 2).mean()) ** 0.5
    print(f"  {'rms error [nm]':22s} {rms_c:14.4f} {rms_py:14.4f}")
    print(f"  {'peak force [N]':22s} "
          f"{max(abs(v) for v in c['force']) / 1e6:14.4f} "
          f"{max(abs(v) for v in result.force_n[:SAMPLES]):14.4f}")

    # The firmware summary covers every cycle; compare it with the same window
    # of the model instead of the 100-cycle samples above.
    summary = next((line for line in HOST_STDOUT.read_text(encoding="ascii").splitlines()
                    if line.startswith("PID_SUMMARY")), "")
    match = re.search(r"max_err_nm_milli=(\d+) rms_err_nm_milli=(\d+)", summary)
    if match:
        fw_max = int(match.group(1)) / 1000.0
        fw_rms = int(match.group(2)) / 1000.0
        py_max = float(abs(py_error).max())
        py_rms = float((py_error ** 2).mean() ** 0.5)
        print()
        print("  full 10000-cycle window (every cycle, firmware summary vs model)")
        print(f"  {'':22s} {'C firmware':>14s} {'Python model':>14s}")
        print(f"  {'max |error| [nm]':22s} {fw_max:14.4f} {py_max:14.4f}")
        print(f"  {'rms error [nm]':22s} {fw_rms:14.4f} {py_rms:14.4f}")

    with COMPARE_CSV.open("w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cycle", "py_target_nm", "c_target_nm",
                         "py_error_nm", "c_error_nm"])
        for k, j in enumerate(idx):
            writer.writerow([j, f"{py_target[j]:.6f}", f"{c_target[k]:.6f}",
                             f"{py_error[j]:.6f}", f"{c_err[k]:.6f}"])
    print(f"\nwrote {COMPARE_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
