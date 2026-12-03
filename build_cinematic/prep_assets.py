"""Pre-compute every physical array used by the cinematic renderer.

Outputs build_cinematic/assets/assets.npz + meta.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lithosim_core.control import SCurveProfile, simulate_stage  # noqa: E402
from lithosim_core.euv_mirror import EUVStack  # noqa: E402
from lithosim_core.optics import (  # noqa: E402
    OpticalParameters,
    make_pattern,
    simulate_aerial_image,
)
from lithosim_core.resist_opc import (  # noqa: E402
    ResistParameters,
    develop,
    run_opc,
    threshold_edges_1d,
)

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)

GRID = 512
PIXEL = 2.0


def main() -> None:
    meta: dict[str, object] = {}
    pattern = make_pattern("line", 100.0, grid_size=GRID, pixel_nm=PIXEL)
    optics = OpticalParameters(grid_size=GRID, pixel_nm=PIXEL)
    resist_params = ResistParameters(threshold=0.35)
    x_nm = pattern.x_nm

    # ------------------------------------------------------------------
    # 1. Defocus pull: 41 levels from 300 nm to 0 nm
    # ------------------------------------------------------------------
    defocus_values = np.linspace(300.0, 0.0, 41)
    sections = []
    contrasts = []
    centers = []
    print("defocus sweep ...")
    for i, d in enumerate(defocus_values):
        aerial = simulate_aerial_image(
            pattern.transmission,
            OpticalParameters(grid_size=GRID, pixel_nm=PIXEL, defocus_nm=float(d)),
        )
        sections.append(aerial.intensity[GRID // 2, :].copy())
        contrasts.append(aerial.contrast)
        centers.append(float(aerial.intensity[GRID // 2, GRID // 2]))
        if i % 10 == 0:
            print(f"  {i:02d}/40  defocus={d:6.1f}  contrast={aerial.contrast:.3f}")
    sections = np.asarray(sections, dtype=np.float32)
    contrasts = np.asarray(contrasts, dtype=np.float32)
    print(
        f"  contrast range {contrasts.min():.3f}..{contrasts.max():.3f}, "
        f"strip max {sections.max():.3f}"
    )

    # In-focus aerial for the OPC chain
    aerial_before = simulate_aerial_image(pattern.transmission, optics)
    resist_before = develop(aerial_before.intensity, resist_params, PIXEL)
    edges_before = threshold_edges_1d(
        aerial_before.intensity[GRID // 2, :], x_nm, 0.35, center=GRID // 2
    )
    assert edges_before is not None
    cd_before = float(edges_before[1] - edges_before[0])

    print("OPC ...")
    opc = run_opc(pattern, optics, resist_params, max_iter=8, tolerance_nm=0.75,
                  verbose=True)
    aerial_after = opc.aerial
    resist_after = opc.resist
    section_before = aerial_before.intensity[GRID // 2, :].copy()
    section_after = aerial_after.intensity[GRID // 2, :].copy()
    edges_after = threshold_edges_1d(
        section_after, x_nm, 0.35, center=GRID // 2
    )
    assert edges_after is not None
    cd_after = float(edges_after[1] - edges_after[0])
    print(f"  CD {cd_before:.3f} -> {cd_after:.3f} nm, error {cd_after-100:+.3f}")

    # ------------------------------------------------------------------
    # 2. EUV
    # ------------------------------------------------------------------
    print("EUV ...")
    stack = EUVStack(bilayers=40)
    wave = stack.scan_wavelength(12.5, 14.5, 241)
    ang = stack.scan_angles(0.0, 60.0, 181)
    peak_nm = float(wave.peak_wavelength_nm)
    print(f"  R0={float(ang.reflectivity_s[0]):.4f} peak={peak_nm:.3f} nm")

    # ------------------------------------------------------------------
    # 3. Servo
    # ------------------------------------------------------------------
    print("servo ...")
    csv_path = ROOT / "results_accept" / "control_error.csv"
    t_ms_list: list[float] = []
    err_list: list[float] = []
    with csv_path.open() as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            t_ms_list.append(float(row[0]) * 1e3)
            err_list.append(float(row[3]))
    t_ms = np.asarray(t_ms_list, dtype=np.float64)
    err = np.asarray(err_list, dtype=np.float64)
    rms = float(np.sqrt(np.mean(err ** 2)))
    max_abs = float(np.max(np.abs(err)))
    # Downsample for drawing while keeping the envelope.
    target_n = 1600
    step = max(1, len(t_ms) // target_n)
    t_ds = t_ms[::step]
    # Min/max envelope would be nicer, but the ripple is high frequency; take
    # every step-th sample plus the global extrema.
    err_ds = err[::step]
    print(f"  n={len(t_ms)} rms={rms:.4f} max={max_abs:.4f} ds={len(t_ds)}")

    # ------------------------------------------------------------------
    # 4. Pytest output (real run)
    # ------------------------------------------------------------------
    meta.update(
        {
            "target_cd_nm": 100.0,
            "cd_before_nm": cd_before,
            "cd_after_nm": cd_after,
            "error_nm": cd_after - 100.0,
            "opc_iterations": int(opc.iterations),
            "mask_edges_nm": list(opc.mask_edges_nm),
            "euv_r0": float(ang.reflectivity_s[0]),
            "euv_peak_nm": peak_nm,
            "euv_rs_10deg": float(ang.reflectivity_s[10]),
            "servo_rms_nm": rms,
            "servo_max_nm": max_abs,
            "servo_duration_ms": float(t_ms[-1]),
            "grid": GRID,
            "pixel_nm": PIXEL,
        }
    )

    np.savez_compressed(
        ASSETS / "assets.npz",
        x_nm=x_nm.astype(np.float32),
        defocus_nm=defocus_values.astype(np.float32),
        defocus_sections=sections,
        defocus_contrast=contrasts,
        defocus_center=np.asarray(centers, dtype=np.float32),
        section_before=section_before.astype(np.float32),
        section_after=section_after.astype(np.float32),
        resist_before=resist_before.astype(np.uint8),
        resist_after=resist_after.astype(np.uint8),
        mask_before=pattern.transmission.astype(np.float32),
        mask_after=opc.mask.astype(np.float32),
        target=pattern.target.astype(np.uint8),
        euv_wavelength=wave.wavelengths_nm.astype(np.float32),
        euv_wave_refl=wave.reflectivity_s.astype(np.float32),
        euv_angle=ang.angle_deg.astype(np.float32),
        euv_rs=ang.reflectivity_s.astype(np.float32),
        euv_rp=ang.reflectivity_p.astype(np.float32),
        servo_t_ms=t_ds.astype(np.float32),
        servo_err_nm=err_ds.astype(np.float32),
        servo_rms_nm=np.float32(rms),
        servo_max_nm=np.float32(max_abs),
    )
    (ASSETS / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"assets -> {ASSETS}")


if __name__ == "__main__":
    main()
