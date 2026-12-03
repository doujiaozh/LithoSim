"""Command-line interface for LithoSim.

Examples
--------
    python lithosim.py --target line --width 100nm
    python lithosim.py --module euv --angle-max 45
    python lithosim.py --module control --distance 350mm
    python lithosim.py --module all --grid 256 --outdir results_demo
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

from .control import PIDGains, SCurveProfile, StageParameters, simulate_stage
from .euv_mirror import EUVStack
from .optics import OpticalParameters, make_pattern, simulate_aerial_image
from .resist_opc import ResistParameters, develop, run_opc

__all__ = ["main", "build_parser", "parse_length_nm"]

_LENGTH_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(nm|um|µm|mm|m)?\s*$",
    re.IGNORECASE,
)
_UNIT_TO_NM = {"nm": 1.0, "um": 1e3, "µm": 1e3, "mm": 1e6, "m": 1e9, None: 1.0}


def parse_length_nm(text: str | float) -> float:
    """Parse a length such as ``100nm``, ``0.1um`` or ``2.5e-3mm`` into nm."""
    if isinstance(text, (int, float)):
        return float(text)
    match = _LENGTH_RE.match(str(text))
    if match is None:
        raise argparse.ArgumentTypeError(
            f"invalid length {text!r}; use e.g. 100nm, 0.1um or 350mm"
        )
    value = float(match.group(1))
    unit = match.group(2).lower() if match.group(2) else None
    return value * _UNIT_TO_NM[unit]


def _length_arg(text: str) -> float:
    try:
        return parse_length_nm(text)
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lithosim.py",
        description="LithoSim: DUV aerial image, EUV mirror, OPC and stage servo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--module",
        choices=["all", "litho", "lithography", "euv", "control"],
        default="all",
        help="which simulation to run",
    )
    parser.add_argument("--target", choices=["line", "contact", "space"],
                        default="line", help="mask pattern type")
    parser.add_argument("--width", type=str, default="100nm",
                        help="target critical dimension (nm/um/mm)")
    parser.add_argument("--pitch", type=str, default=None,
                        help="optional line/contact pitch, e.g. 200nm")
    parser.add_argument("--grid", type=int, default=512,
                        help="simulation grid size (even, >= 32)")
    parser.add_argument("--pixel", type=float, default=2.0,
                        help="pixel pitch in nm")
    parser.add_argument("--wavelength", type=float, default=193.0,
                        help="DUV wavelength in nm")
    parser.add_argument("--na", type=float, default=1.35,
                        help="projection numerical aperture")
    parser.add_argument("--n-immersion", type=float, default=1.44,
                        help="final immersion medium index")
    parser.add_argument("--defocus", type=_length_arg, default=0.0,
                        help="defocus in nm")
    parser.add_argument("--source", choices=["annular", "conventional", "dipole"],
                        default="annular", help="illumination source shape")
    parser.add_argument("--sigma", type=float, default=0.80,
                        help="outer source sigma")
    parser.add_argument("--sigma-in", type=float, default=0.55,
                        help="inner sigma for annular illumination")
    parser.add_argument("--source-points", type=int, default=12,
                        help="number of Abbe source points")
    parser.add_argument("--threshold", type=float, default=0.35,
                        help="resist threshold in normalised intensity")
    parser.add_argument("--max-iter", type=int, default=8,
                        help="maximum OPC iterations")
    parser.add_argument("--tolerance", type=_length_arg, default=0.75,
                        help="OPC CD convergence tolerance in nm")
    parser.add_argument("--no-opc", action="store_true",
                        help="skip OPC and print the uncorrected result")
    parser.add_argument("--bilayers", type=int, default=40,
                        help="number of Mo/Si bilayers")
    parser.add_argument("--angle-max", type=float, default=60.0,
                        help="maximum EUV incidence angle in degrees")
    parser.add_argument("--distance", type=_length_arg, default=350e6,
                        help="stage move distance, e.g. 350mm")
    parser.add_argument("--vmax", type=float, default=0.6,
                        help="stage peak velocity in m/s")
    parser.add_argument("--accel-time", type=float, default=0.07,
                        help="S-curve acceleration time in s")
    parser.add_argument("--settle-time", type=float, default=0.08,
                        help="stage settle time in s")
    parser.add_argument("--control-dt", type=float, default=4e-6,
                        help="servo sample period in s")
    parser.add_argument("--outdir", type=Path, default=Path("results"),
                        help="directory for matrices, CSV files and PNG figures")
    parser.add_argument("--no-plots", action="store_true",
                        help="do not create matplotlib figures")
    parser.add_argument("--show", action="store_true",
                        help="show figures instead of only writing PNGs")
    parser.add_argument("--quiet", action="store_true", help="reduce console output")
    return parser


# ---------------------------------------------------------------------------
# Individual simulations
# ---------------------------------------------------------------------------


def _run_lithography(args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    width_nm = parse_length_nm(args.width)
    pitch_nm = parse_length_nm(args.pitch) if args.pitch else None
    optics = OpticalParameters(
        wavelength_nm=args.wavelength,
        na=args.na,
        n_immersion=args.n_immersion,
        grid_size=args.grid,
        pixel_nm=args.pixel,
        defocus_nm=args.defocus,
        source_shape=args.source,
        sigma=args.sigma,
        sigma_in=args.sigma_in,
        source_points=args.source_points,
    )
    pattern = make_pattern(
        args.target, width_nm, grid_size=args.grid, pixel_nm=args.pixel,
        pitch_nm=pitch_nm,
    )
    resist_params = ResistParameters(threshold=args.threshold)

    opc = None
    if not args.no_opc:
        opc = run_opc(
            pattern,
            optics,
            resist_params,
            max_iter=args.max_iter,
            tolerance_nm=args.tolerance,
            verbose=not args.quiet,
        )
        mask = opc.mask
        aerial = opc.aerial
        resist = opc.resist
        plot_pattern = replace(pattern, transmission=mask)
    else:
        aerial = simulate_aerial_image(pattern.transmission, optics)
        resist = develop(aerial.intensity, resist_params, args.pixel)
        mask = pattern.transmission
        plot_pattern = pattern

    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / "mask.npy", mask)
    np.save(outdir / "aerial_intensity.npy", aerial.intensity)
    np.save(outdir / "resist.npy", resist.astype(np.uint8))
    np.save(outdir / "target.npy", pattern.target)
    cut = aerial.intensity[aerial.intensity.shape[0] // 2]
    np.savetxt(
        outdir / "litho_cross_section.csv",
        np.column_stack([aerial.x_nm, cut, resist[aerial.intensity.shape[0] // 2]]),
        delimiter=",",
        header="x_nm,aerial_intensity,resist",
        comments="",
        fmt="%.9g",
    )

    if not args.quiet:
        print("\n=== Module 1/3: DUV lithography + resist/OPC ===")
        print(f"pattern          : {args.target}, target width {width_nm:g} nm")
        print(f"optics            : {optics.wavelength_nm:g} nm, NA {optics.na:g}, "
              f"{optics.source_shape}, sigma {optics.sigma:g}")
        print(f"field of view     : {optics.fov_nm / 1000:.2f} um, "
              f"grid {optics.grid_size}^2, pixel {optics.pixel_nm:g} nm")
        print(f"aerial contrast   : {aerial.contrast:.3f}")
        if opc is not None:
            print(f"target CD         : {opc.target_cd_nm:.2f} nm")
            print(f"initial CD        : {opc.initial_cd_nm:.2f} nm")
            print(f"OPC CD            : {opc.final_cd_nm:.2f} nm "
                  f"(error {opc.final_error_nm:+.2f} nm, "
                  f"{opc.iterations} iterations, converged={opc.converged})")
            print(f"OPC mask edges    : {opc.mask_edges_nm}")
        else:
            from .resist_opc import measure_cd
            print(f"printed CD        : {measure_cd(resist, args.pixel, args.target):.2f} nm")
        print(f"matrices          : {outdir / 'mask.npy'}, "
              f"{outdir / 'aerial_intensity.npy'}")

    return {
        "pattern": plot_pattern,
        "aerial": aerial,
        "resist": resist,
        "opc": opc,
        "mask": mask,
    }


def _run_euv(args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    stack = EUVStack(bilayers=args.bilayers)
    angle_scan = stack.scan_angles(0.0, args.angle_max, 181)
    wavelength_scan = stack.scan_wavelength(12.5, 14.5, 241)
    outdir.mkdir(parents=True, exist_ok=True)
    angle_scan.to_csv(outdir / "euv_reflectivity_vs_angle.csv")
    wavelength_scan.to_csv(outdir / "euv_reflectivity_vs_wavelength.csv")
    np.savez(
        outdir / "euv_scan.npz",
        angle_deg=angle_scan.angle_deg,
        reflectivity_s=angle_scan.reflectivity_s,
        reflectivity_p=angle_scan.reflectivity_p,
        phase_s_deg=angle_scan.phase_s_deg,
        phase_p_deg=angle_scan.phase_p_deg,
        wavelengths_nm=wavelength_scan.wavelengths_nm,
    )

    if not args.quiet:
        print("\n=== Module 2: EUV Mo/Si multilayer (TMM) ===")
        print(f"stack             : {stack.bilayers} x "
              f"(Si {stack.si_thickness_nm:g} / Mo {stack.mo_thickness_nm:g}) nm, "
              f"period {stack.period_nm:.2f} nm")
        print(f"R at 0 deg (s)    : {angle_scan.reflectivity_s[0]:.4f}")
        i10 = int(np.argmin(np.abs(angle_scan.angle_deg - 10.0)))
        print(f"R at {angle_scan.angle_deg[i10]:.1f} deg (s/p): "
              f"{angle_scan.reflectivity_s[i10]:.4f} / "
              f"{angle_scan.reflectivity_p[i10]:.4f}")
        print(f"Bragg peak        : {wavelength_scan.peak_wavelength_nm:.3f} nm")
        print(f"CSV               : {outdir / 'euv_reflectivity_vs_angle.csv'}")

    return {"stack": stack, "angle": angle_scan, "wavelength": wavelength_scan}


def _run_control(args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    distance_m = args.distance * 1e-9
    profile = SCurveProfile(
        distance_m=distance_m,
        max_velocity_m_s=args.vmax,
        accel_time_s=args.accel_time,
        settle_time_s=args.settle_time,
    )
    stage = StageParameters(max_velocity_m_s=max(args.vmax, 1e-12))
    servo = simulate_stage(profile=profile, stage=stage, gains=PIDGains(),
                           dt_s=args.control_dt)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        outdir / "control_error.csv",
        np.column_stack([
            servo.time_s, servo.target_position_nm, servo.position_nm,
            servo.error_nm, servo.velocity_mm_s, servo.force_n,
        ]),
        delimiter=",",
        header="time_s,target_position_nm,position_nm,error_nm,velocity_mm_s,force_N",
        comments="",
        fmt="%.9g",
    )

    if not args.quiet:
        print("\n=== Module 4: dual-stage servo (PID + feedforward) ===")
        print(f"move              : {distance_m * 1e3:.1f} mm, "
              f"vmax {profile.peak_velocity_m_s:.3f} m/s, "
              f"apeak {profile.peak_acceleration_m_s2:.2f} m/s^2")
        print(f"duration          : {profile.total_time_s * 1e3:.1f} ms, "
              f"sample {args.control_dt * 1e6:.2f} us")
        print(f"max |error|       : {servo.max_abs_error_nm:.3f} nm")
        print(f"RMS error         : {servo.rms_error_nm:.3f} nm")
        print(f"after move        : {servo.error_after_move_nm:.3f} nm")
        print(f"spec (< 1 nm)     : {'PASS' if servo.within_spec else 'FAIL'}")
        print(f"CSV               : {outdir / 'control_error.csv'}")

    return {"profile": profile, "stage": stage, "servo": servo}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.module == "lithography":
        args.module = "litho"
    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    try:
        litho = euv = control = None
        if args.module in {"all", "litho"}:
            litho = _run_lithography(args, outdir)
        if args.module in {"all", "euv"}:
            euv = _run_euv(args, outdir)
        if args.module in {"all", "control"}:
            control = _run_control(args, outdir)

        if not args.no_plots:
            from . import plotting

            if litho is not None:
                plotting.plot_lithography(
                    litho["pattern"], litho["aerial"], litho["resist"],
                    litho["opc"], outdir / "lithography_2d.png",
                    threshold=args.threshold, show=args.show,
                )
                plotting.plot_target_vs_resist(
                    litho["pattern"], litho["resist"],
                    outdir / "target_vs_resist.png",
                    opc=litho["opc"], show=args.show,
                )
                plotting.plot_aerial_3d(
                    litho["aerial"], outdir / "aerial_3d.png", show=args.show,
                )
            if euv is not None:
                plotting.plot_euv(
                    euv["angle"], euv["wavelength"],
                    outdir / "euv_reflectivity.png", show=args.show,
                )
            if control is not None:
                plotting.plot_control(
                    control["servo"], outdir / "control_error.png", show=args.show,
                )
            if litho is not None and euv is not None and control is not None:
                plotting.plot_overview(
                    litho["pattern"], litho["aerial"], litho["resist"],
                    litho["opc"], euv["angle"], control["servo"],
                    outdir / "overview.png", show=args.show,
                )

        if not args.quiet:
            print(f"\nResults written to: {outdir.resolve()}")
        return 0
    except (ValueError, RuntimeError, OSError, argparse.ArgumentTypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
