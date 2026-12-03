"""Matplotlib rendering for the four LithoSim modules.

The module forces the non-interactive Agg backend so that the CLI and the
test-suite can generate figures on headless machines.  Pass ``show=True`` to
open a window when a display is available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .control import ServoResult
from .euv_mirror import EUVResult
from .optics import AerialImage, MaskPattern
from .resist_opc import OPCResult

Array = np.ndarray

__all__ = [
    "plot_lithography",
    "plot_target_vs_resist",
    "plot_aerial_3d",
    "plot_euv",
    "plot_control",
    "plot_overview",
]


def _finish(fig: Figure, output: str | Path | None, show: bool) -> Path | None:
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        if not show:
            plt.close(fig)
        return path
    if not show:
        plt.close(fig)
        return None
    return None


def _extent_um(aerial: AerialImage) -> tuple[float, float, float, float]:
    x0, x1 = aerial.x_nm[0] / 1e3, aerial.x_nm[-1] / 1e3
    y0, y1 = aerial.y_nm[0] / 1e3, aerial.y_nm[-1] / 1e3
    return x0, x1, y0, y1


# ---------------------------------------------------------------------------
# Lithography: mask, aerial image, resist, cross-section
# ---------------------------------------------------------------------------


def plot_lithography(
    pattern: MaskPattern,
    aerial: AerialImage,
    resist: Array,
    opc: OPCResult | None = None,
    output: str | Path | None = None,
    *,
    threshold: float = 0.35,
    show: bool = False,
) -> Path | None:
    """Four-panel lithography overview: mask, aerial image, resist, cut."""
    extent = _extent_um(aerial)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 9.0), constrained_layout=True)

    ax = axes[0, 0]
    ax.imshow(pattern.transmission, extent=extent, origin="lower", cmap="gray",
              vmin=0.0, vmax=1.0, interpolation="nearest")
    if pattern.target_edges_nm is not None:
        for edge in pattern.target_edges_nm[:2]:
            ax.axvline(edge / 1e3, color="#e63946", lw=1.0, ls="--", label="target edge")
    if opc is not None and len(opc.mask_edges_nm) >= 2:
        for edge in opc.mask_edges_nm[:2]:
            ax.axvline(edge / 1e3, color="#00b4d8", lw=1.0, ls=":", label="OPC edge")
    ax.set_title("Mask transmission (module 1)")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique: dict[str, Any] = {}
        for handle, label in zip(handles, labels):
            unique.setdefault(label, handle)
        ax.legend(unique.values(), unique.keys(), loc="upper right", fontsize=8)

    ax = axes[0, 1]
    im = ax.imshow(aerial.intensity, extent=extent, origin="lower",
                   cmap="inferno", interpolation="nearest")
    fig.colorbar(im, ax=ax, shrink=0.85, label="normalised intensity")
    ax.set_title(f"Aerial image (contrast {aerial.contrast:.2f})")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")

    ax = axes[1, 0]
    ax.imshow(resist.astype(float), extent=extent, origin="lower", cmap="gray",
              vmin=0.0, vmax=1.0, interpolation="nearest")
    if pattern.target.min() < 0.5 < pattern.target.max():
        ax.contour(pattern.x_nm / 1e3, pattern.y_nm / 1e3, pattern.target,
                   levels=[0.5], colors=["#e63946"], linewidths=1.0,
                   linestyles="--")
    ax.set_title("Developed resist (threshold model)")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")

    ax = axes[1, 1]
    cut = aerial.intensity[aerial.intensity.shape[0] // 2]
    ax.plot(aerial.x_nm, cut, color="#1d3557", lw=2.0, label="aerial intensity")
    ax.axhline(threshold, color="#e63946", lw=1.0, ls="--",
               label=f"threshold ({threshold:.2f})")
    if pattern.target_edges_nm is not None:
        for edge in pattern.target_edges_nm[:2]:
            ax.axvline(edge, color="#2a9d8f", lw=1.2, ls=":", label="target edge")
    if opc is not None:
        ax.set_title(
            f"Cross-section: target {opc.target_cd_nm:.1f} nm, "
            f"printed {opc.final_cd_nm:.1f} nm"
        )
    else:
        ax.set_title("Aerial-image cross-section")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("normalised intensity")
    ax.set_xlim(aerial.x_nm[0], aerial.x_nm[-1])
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    ax.legend(unique.values(), unique.keys(), fontsize=8)

    fig.suptitle("LithoSim - DUV aerial image and resist development", fontsize=13)
    return _finish(fig, output, show)


def plot_target_vs_resist(
    pattern: MaskPattern,
    resist: Array,
    output: str | Path | None = None,
    *,
    opc: OPCResult | None = None,
    show: bool = False,
) -> Path | None:
    """Target, developed resist and an agreement map on one row.

    The agreement map uses red for target-only pixels, green for
    resist-only pixels and yellow for the overlap, which makes edge placement
    errors immediately visible.
    """
    extent = (
        pattern.x_nm[0] / 1e3, pattern.x_nm[-1] / 1e3,
        pattern.y_nm[0] / 1e3, pattern.y_nm[-1] / 1e3,
    )
    target = pattern.target.astype(bool)
    developed = np.asarray(resist, dtype=bool)
    rgb = np.zeros(target.shape + (3,), dtype=float)
    rgb[..., 0] = target.astype(float)
    rgb[..., 1] = developed.astype(float)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), constrained_layout=True)

    axes[0].imshow(target, extent=extent, origin="lower", cmap="gray",
                   vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("Target resist image")
    axes[0].set_xlabel("x (um)")
    axes[0].set_ylabel("y (um)")

    axes[1].imshow(developed, extent=extent, origin="lower", cmap="gray",
                   vmin=0, vmax=1, interpolation="nearest")
    title = "Developed resist"
    if opc is not None:
        title += f"\nCD {opc.final_cd_nm:.1f} nm (target {opc.target_cd_nm:.1f} nm)"
    axes[1].set_title(title)
    axes[1].set_xlabel("x (um)")
    axes[1].set_ylabel("y (um)")

    axes[2].imshow(rgb, extent=extent, origin="lower", interpolation="nearest")
    axes[2].set_title("Agreement: red=target only, green=resist only, yellow=both")
    axes[2].set_xlabel("x (um)")
    axes[2].set_ylabel("y (um)")

    fig.suptitle("LithoSim - target versus developed pattern", fontsize=13)
    return _finish(fig, output, show)


def plot_aerial_3d(
    aerial: AerialImage,
    output: str | Path | None = None,
    *,
    show: bool = False,
    stride: int = 4,
) -> Path | None:
    """3-D surface of the aerial-image intensity."""
    x = aerial.x_nm[::stride] / 1e3
    y = aerial.y_nm[::stride] / 1e3
    z = aerial.intensity[::stride, ::stride]
    xx, yy = np.meshgrid(x, y)
    fig = plt.figure(figsize=(9.5, 7.0))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(xx, yy, z, cmap="inferno", linewidth=0, antialiased=True,
                           rstride=1, cstride=1)
    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.08, label="normalised intensity")
    ax.set_title("3-D aerial image (193 nm immersion, annular source)")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_zlabel("intensity")
    ax.view_init(elev=35, azim=-55)
    return _finish(fig, output, show)


# ---------------------------------------------------------------------------
# EUV
# ---------------------------------------------------------------------------


def plot_euv(
    angle_scan: EUVResult,
    wavelength_scan: EUVResult | None = None,
    output: str | Path | None = None,
    *,
    show: bool = False,
) -> Path | None:
    """Reflectivity and phase curves for the Mo/Si multilayer."""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(angle_scan.angle_deg, angle_scan.reflectivity_s, lw=2.0,
            color="#1d3557", label="s (TE)")
    ax.plot(angle_scan.angle_deg, angle_scan.reflectivity_p, lw=2.0,
            color="#e63946", label="p (TM)")
    ax.set_title(f"Reflectivity vs incidence angle ({angle_scan.wavelength_nm:.2f} nm)")
    ax.set_xlabel("incidence angle (deg)")
    ax.set_ylabel("reflectivity")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(angle_scan.angle_deg, angle_scan.phase_s_deg, lw=2.0,
            color="#1d3557", label="s phase")
    ax.plot(angle_scan.angle_deg, angle_scan.phase_p_deg, lw=2.0,
            color="#e63946", label="p phase")
    ax.set_title("Reflected phase vs angle")
    ax.set_xlabel("incidence angle (deg)")
    ax.set_ylabel("phase (deg)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    if wavelength_scan is not None and wavelength_scan.wavelengths_nm is not None:
        w = wavelength_scan.wavelengths_nm
        r = (wavelength_scan.reflectivity_s
             if wavelength_scan.reflectivity_s.size else wavelength_scan.reflectivity_p)
        ax.plot(w, r, lw=2.0, color="#2a9d8f")
        peak = wavelength_scan.peak_wavelength_nm
        if peak is not None:
            ax.axvline(peak, color="#e63946", ls="--", lw=1.0,
                       label=f"peak {peak:.3f} nm")
            ax.legend()
        ax.set_title("Reflectivity vs wavelength (normal incidence)")
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("reflectivity")
        ax.grid(alpha=0.3)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "wavelength scan not requested", ha="center", va="center")

    ax = axes[1, 1]
    ax.axis("off")
    stack = angle_scan.stack
    lines = [
        "EUV Mo/Si multilayer (TMM)",
        "",
        f"bilayers: {stack.bilayers} x (Si {stack.si_thickness_nm:g} nm / "
        f"Mo {stack.mo_thickness_nm:g} nm)",
        f"period: {stack.period_nm:.2f} nm",
        f"Ru cap: {stack.cap_thickness_nm:g} nm",
        f"R at normal incidence: {angle_scan.reflectivity_s[0]:.4f}",
    ]
    if wavelength_scan is not None:
        peak = wavelength_scan.peak_wavelength_nm
        if peak is not None:
            lines.append(f"Bragg peak: {peak:.3f} nm")
    ax.text(0.02, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=10)

    fig.suptitle("LithoSim - EUV multilayer mirror (module 2)", fontsize=13)
    return _finish(fig, output, show)


# ---------------------------------------------------------------------------
# Servo
# ---------------------------------------------------------------------------


def plot_control(
    result: ServoResult,
    output: str | Path | None = None,
    *,
    show: bool = False,
) -> Path | None:
    """Position, velocity, tracking error and actuator force."""
    t_ms = result.time_s * 1e3
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(t_ms, result.target_position_nm / 1e6, lw=2.0, color="#1d3557",
            label="reference")
    ax.plot(t_ms, result.position_nm / 1e6, lw=1.3, ls="--", color="#e63946",
            label="stage")
    ax.set_title("Position")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("position (mm)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(t_ms, result.target_velocity_mm_s, lw=2.0, color="#1d3557",
            label="reference")
    ax.plot(t_ms, result.velocity_mm_s, lw=1.3, ls="--", color="#e63946",
            label="stage")
    ax.set_title("Velocity (accel / constant / decel)")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("velocity (mm/s)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(t_ms, result.error_nm, lw=1.3, color="#2a9d8f")
    ax.axhline(1.0, color="#e63946", ls="--", lw=1.0, label="+1 nm spec")
    ax.axhline(-1.0, color="#e63946", ls="--", lw=1.0)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_title(f"Tracking error: max {result.max_abs_error_nm:.3f} nm, "
                 f"RMS {result.rms_error_nm:.3f} nm")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("position error (nm)")
    ax.set_ylim(-1.8, 1.8)
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(t_ms, result.force_n, lw=1.2, color="#6a4c93")
    ax.set_title("Actuator force (PID + feedforward)")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("force (N)")
    ax.grid(alpha=0.3)

    fig.suptitle("LithoSim - dual-stage nanometre servo (module 4)", fontsize=13)
    return _finish(fig, output, show)


# ---------------------------------------------------------------------------
# One-page overview
# ---------------------------------------------------------------------------


def plot_overview(
    pattern: MaskPattern,
    aerial: AerialImage,
    resist: Array,
    opc: OPCResult | None,
    angle_scan: EUVResult,
    servo: ServoResult,
    output: str | Path | None = None,
    *,
    show: bool = False,
) -> Path | None:
    """Compact 2x3 dashboard used by the CLI ``--module all`` default."""
    extent = _extent_um(aerial)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), constrained_layout=True)

    axes[0, 0].imshow(pattern.transmission, extent=extent, origin="lower",
                      cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Mask")
    axes[0, 0].set_xlabel("x (um)")
    axes[0, 0].set_ylabel("y (um)")

    im = axes[0, 1].imshow(aerial.intensity, extent=extent, origin="lower",
                           cmap="inferno")
    fig.colorbar(im, ax=axes[0, 1], shrink=0.8)
    axes[0, 1].set_title("Aerial image")
    axes[0, 1].set_xlabel("x (um)")
    axes[0, 1].set_ylabel("y (um)")

    axes[0, 2].imshow(resist.astype(float), extent=extent, origin="lower",
                      cmap="gray", vmin=0, vmax=1)
    if pattern.target.min() < 0.5 < pattern.target.max():
        axes[0, 2].contour(pattern.x_nm / 1e3, pattern.y_nm / 1e3,
                           pattern.target, levels=[0.5], colors=["#e63946"],
                           linewidths=1.0, linestyles="--")
    title = "Developed resist (red = target)"
    if opc is not None:
        title += f"\nCD {opc.final_cd_nm:.1f} / {opc.target_cd_nm:.1f} nm"
    axes[0, 2].set_title(title)
    axes[0, 2].set_xlabel("x (um)")
    axes[0, 2].set_ylabel("y (um)")

    axes[1, 0].plot(angle_scan.angle_deg, angle_scan.reflectivity_s, lw=2,
                    label="s")
    axes[1, 0].plot(angle_scan.angle_deg, angle_scan.reflectivity_p, lw=2,
                    label="p")
    axes[1, 0].set_title("EUV reflectivity")
    axes[1, 0].set_xlabel("angle (deg)")
    axes[1, 0].set_ylabel("R")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(servo.time_s * 1e3, servo.error_nm, lw=1.2,
                    color="#2a9d8f")
    axes[1, 1].axhline(1, color="#e63946", ls="--", lw=1)
    axes[1, 1].axhline(-1, color="#e63946", ls="--", lw=1)
    axes[1, 1].set_title(f"Servo error (max {servo.max_abs_error_nm:.3f} nm)")
    axes[1, 1].set_xlabel("time (ms)")
    axes[1, 1].set_ylabel("error (nm)")
    axes[1, 1].set_ylim(-1.8, 1.8)
    axes[1, 1].grid(alpha=0.3)

    axes[1, 2].axis("off")
    stack = angle_scan.stack
    summary = [
        "LithoSim summary",
        "",
        f"DUV: {aerial.params.wavelength_nm:g} nm, "
        f"NA {aerial.params.na:g}, {aerial.params.source_shape}",
        f"aerial contrast: {aerial.contrast:.2f}",
    ]
    if opc is not None:
        summary.extend([
            f"target CD: {opc.target_cd_nm:.1f} nm",
            f"printed CD: {opc.final_cd_nm:.1f} nm",
            f"CD error: {opc.final_error_nm:+.2f} nm",
            f"OPC iterations: {opc.iterations}",
        ])
    summary.extend([
        f"EUV: {stack.bilayers} bilayers, R0={angle_scan.reflectivity_s[0]:.3f}",
        f"servo: max {servo.max_abs_error_nm:.3f} nm, "
        f"{'PASS' if servo.within_spec else 'FAIL'} < 1 nm",
    ])
    axes[1, 2].text(0.0, 0.98, "\n".join(summary), va="top", family="monospace",
                    fontsize=9)

    fig.suptitle("LithoSim - end-to-end lithography simulation", fontsize=14)
    return _finish(fig, output, show)
