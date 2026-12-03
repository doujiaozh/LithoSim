"""Threshold resist development and edge-bias OPC (module 3).

The resist model is intentionally compact: a blurred aerial image is compared
with a constant threshold, producing a binary developed pattern.  This is the
classic "constant threshold model" (CTM) and is sufficient to demonstrate
optical proximity effects.

The OPC loop measures the printed edge positions from the simulated intensity
cross-section rather than from the pixel-quantised binary image.  Mask edges
are then moved by a damped correction.  Because the mask generator supports
anti-aliased sub-pixel edges, the loop can converge to a fraction of a pixel.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .optics import (
    AerialImage,
    MaskPattern,
    OpticalParameters,
    contact_mask_from_half_widths,
    line_mask_from_edges,
    simulate_aerial_image,
)

Array = np.ndarray

__all__ = [
    "ResistParameters",
    "OPCIteration",
    "OPCResult",
    "develop",
    "measure_cd",
    "threshold_edges_1d",
    "run_opc",
]


@dataclass(frozen=True)
class ResistParameters:
    """Constant-threshold resist model parameters.

    ``threshold`` is in the same normalised units as the aerial image (a clear
    field is 1.0).  ``diffusion_sigma_nm`` applies an optional Gaussian blur
    to the latent image.  For a positive tone, resist remains where the
    intensity is *below* the threshold.
    """

    threshold: float = 0.35
    diffusion_sigma_nm: float = 0.0
    tone: str = "positive"

    def __post_init__(self) -> None:
        if not (0.0 < self.threshold < 1.0):
            raise ValueError("threshold must be in (0, 1)")
        if self.diffusion_sigma_nm < 0:
            raise ValueError("diffusion_sigma_nm must be non-negative")
        if self.tone not in {"positive", "negative"}:
            raise ValueError("tone must be 'positive' or 'negative'")


@dataclass
class OPCIteration:
    iteration: int
    mask_width_nm: float
    cd_nm: float
    error_nm: float
    left_edge_nm: float | None
    right_edge_nm: float | None


@dataclass
class OPCResult:
    target: MaskPattern
    mask: Array
    aerial: AerialImage
    resist: Array
    target_cd_nm: float
    initial_cd_nm: float
    final_cd_nm: float
    final_error_nm: float
    iterations: int
    converged: bool
    history: list[OPCIteration]
    resist_params: ResistParameters
    mask_edges_nm: tuple[float, ...]
    target_edges_nm: tuple[float, ...]

    @property
    def final_mask_width_nm(self) -> float:
        if len(self.mask_edges_nm) == 2:
            return float(self.mask_edges_nm[1] - self.mask_edges_nm[0])
        if len(self.mask_edges_nm) == 4:
            return float(self.mask_edges_nm[0] + self.mask_edges_nm[1])
        return float("nan")


# ---------------------------------------------------------------------------
# Resist development
# ---------------------------------------------------------------------------


def _gaussian_kernel(sigma_px: float) -> Array:
    radius = max(1, int(math.ceil(4.0 * sigma_px)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma_px) ** 2)
    return kernel / kernel.sum()


def _blur(image: Array, sigma_px: float) -> Array:
    if sigma_px <= 0:
        return image
    kernel = _gaussian_kernel(sigma_px)
    radius = kernel.size // 2
    padded = np.pad(image, radius, mode="reflect")
    rows = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, padded)
    out = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"), 0, rows)
    return out


def develop(intensity: Array, params: ResistParameters | None = None,
            pixel_nm: float = 1.0) -> Array:
    """Apply the threshold resist model.

    Returns a boolean array where ``True`` means resist remains after
    development.  The optional diffusion length is expressed in nanometres and
    converted with ``pixel_nm``.
    """
    params = params or ResistParameters()
    intensity = np.asarray(intensity, dtype=float)
    if intensity.ndim != 2:
        raise ValueError("intensity must be 2-D")
    if params.diffusion_sigma_nm > 0:
        intensity = _blur(intensity, params.diffusion_sigma_nm / pixel_nm)
    if params.tone == "positive":
        return intensity < params.threshold
    return intensity >= params.threshold


# ---------------------------------------------------------------------------
# Edge metrology
# ---------------------------------------------------------------------------


def _central_run(mask_1d: Array, center: int | None = None) -> tuple[int, int] | None:
    """Return the inclusive-exclusive central run of True values."""
    mask_1d = np.asarray(mask_1d, dtype=bool)
    n = mask_1d.size
    if n == 0:
        return None
    center = n // 2 if center is None else int(center)
    center = min(max(center, 0), n - 1)
    if not mask_1d[center]:
        # Snap to the nearest True pixel; this keeps the metrology stable when
        # a narrow feature is shifted by one pixel.
        candidates = np.flatnonzero(mask_1d)
        if candidates.size == 0:
            return None
        center = int(candidates[np.argmin(np.abs(candidates - center))])
    left = center
    while left > 0 and mask_1d[left - 1]:
        left -= 1
    right = center
    while right < n - 1 and mask_1d[right + 1]:
        right += 1
    return left, right + 1


def threshold_edges_1d(
    intensity: Array,
    x_nm: Array,
    threshold: float,
    *,
    inside_high: bool = False,
    center: int | None = None,
) -> tuple[float, float] | None:
    """Sub-pixel edges of the threshold crossing around the centre.

    ``inside_high=False`` describes a dark feature in a bright field (a
    resist line): the feature is where ``I < threshold``.  Set
    ``inside_high=True`` for a clear trench in a dark field.
    """
    intensity = np.asarray(intensity, dtype=float)
    x_nm = np.asarray(x_nm, dtype=float)
    if intensity.ndim != 1 or x_nm.size != intensity.size:
        raise ValueError("intensity and x_nm must be 1-D and the same length")
    inside = intensity > threshold if inside_high else intensity < threshold
    run = _central_run(inside, center)
    if run is None:
        return None
    i0, i1 = run

    # Left crossing: outside pixel i0-1 to inside pixel i0.
    if i0 > 0:
        v_out = intensity[i0 - 1]
        v_in = intensity[i0]
        if abs(v_in - v_out) > 1e-15:
            frac = (threshold - v_out) / (v_in - v_out)
            left = x_nm[i0 - 1] + frac * (x_nm[i0] - x_nm[i0 - 1])
        else:
            left = x_nm[i0] - 0.5 * (x_nm[1] - x_nm[0] if x_nm.size > 1 else 1.0)
    else:
        left = x_nm[0] - 0.5 * (x_nm[1] - x_nm[0] if x_nm.size > 1 else 1.0)

    # Right crossing: inside pixel i1-1 to outside pixel i1.
    if i1 < intensity.size:
        v_in = intensity[i1 - 1]
        v_out = intensity[i1]
        if abs(v_out - v_in) > 1e-15:
            frac = (threshold - v_in) / (v_out - v_in)
            right = x_nm[i1 - 1] + frac * (x_nm[i1] - x_nm[i1 - 1])
        else:
            right = x_nm[i1 - 1] + 0.5 * (x_nm[1] - x_nm[0] if x_nm.size > 1 else 1.0)
    else:
        right = x_nm[-1] + 0.5 * (x_nm[1] - x_nm[0] if x_nm.size > 1 else 1.0)

    if right <= left:
        return None
    return float(left), float(right)


def measure_cd(resist: Array, pixel_nm: float, kind: str = "line") -> float:
    """Measure a printed critical dimension from a binary resist image."""
    resist = np.asarray(resist, dtype=bool)
    if resist.ndim != 2:
        raise ValueError("resist must be 2-D")
    if kind in {"line", "space"}:
        row = resist[resist.shape[0] // 2]
        inside = row if kind == "line" else ~row
        run = _central_run(inside)
        return 0.0 if run is None else float((run[1] - run[0]) * pixel_nm)
    if kind == "contact":
        row = resist[resist.shape[0] // 2]
        col = resist[:, resist.shape[1] // 2]
        rx = _central_run(row)
        ry = _central_run(col)
        if rx is None or ry is None:
            return 0.0
        wx = (rx[1] - rx[0]) * pixel_nm
        wy = (ry[1] - ry[0]) * pixel_nm
        return float(math.sqrt(wx * wy))
    raise ValueError("kind must be 'line', 'space' or 'contact'")


def _cd_from_edges(kind: str, edges: tuple[float | None, ...]) -> float:
    """Convert measured edge positions into a scalar CD."""
    if kind in {"line", "space"}:
        if edges[0] is None or edges[1] is None:
            return 0.0
        return float(edges[1] - edges[0])
    if edges[0] is None or edges[1] is None or edges[2] is None or edges[3] is None:
        return 0.0
    cd_x = float(edges[1] - edges[0])
    cd_y = float(edges[3] - edges[2])
    return float(math.sqrt(max(cd_x * cd_y, 0.0)))


def _edges_for_pattern(
    aerial: AerialImage,
    kind: str,
    threshold: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return (left, right, bottom, top) printed edges."""
    n = aerial.intensity.shape[0]
    cx = n // 2
    if kind in {"line", "space"}:
        inside_high = kind == "space"
        edges = threshold_edges_1d(
            aerial.intensity[cx, :], aerial.x_nm, threshold,
            inside_high=inside_high, center=cx,
        )
        if edges is None:
            return None, None, None, None
        return edges[0], edges[1], None, None

    # Contact: horizontal and vertical cuts through the centre.
    ex = threshold_edges_1d(aerial.intensity[cx, :], aerial.x_nm, threshold,
                            center=cx)
    ey = threshold_edges_1d(aerial.intensity[:, cx], aerial.y_nm, threshold,
                            center=cx)
    if ex is None or ey is None:
        return None, None, None, None
    return ex[0], ex[1], ey[0], ey[1]


# ---------------------------------------------------------------------------
# OPC
# ---------------------------------------------------------------------------


def _clamp_edges(
    left: float,
    right: float,
    fov_nm: float,
    min_width_nm: float,
) -> tuple[float, float]:
    margin = 0.02 * fov_nm
    left = max(left, -0.5 * fov_nm + margin)
    right = min(right, 0.5 * fov_nm - margin)
    if right - left < min_width_nm:
        centre = 0.5 * (left + right)
        left = centre - 0.5 * min_width_nm
        right = centre + 0.5 * min_width_nm
        left = max(left, -0.5 * fov_nm + margin)
        right = min(right, 0.5 * fov_nm - margin)
    return float(left), float(right)


def run_opc(
    pattern: MaskPattern,
    optics: OpticalParameters | None = None,
    resist_params: ResistParameters | None = None,
    *,
    max_iter: int = 8,
    gain: float = 0.80,
    tolerance_nm: float = 0.75,
    min_width_nm: float = 20.0,
    verbose: bool = False,
) -> OPCResult:
    """Run an edge-bias OPC loop until the printed CD matches the target.

    The correction is the classic damped fixed-point update

    ``edge_mask <- edge_mask + gain * (edge_target - edge_printed)``.

    For a line or a trench (space), the left and right edges are corrected
    independently.  For a contact, the x and y half-widths are corrected from
    the horizontal and vertical cuts through the centre.
    """
    if pattern.kind not in {"line", "space", "contact"}:
        raise ValueError("OPC supports 'line', 'space' and 'contact' targets")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if not (0.0 < gain <= 1.0):
        raise ValueError("gain must be in (0, 1]")
    if tolerance_nm <= 0:
        raise ValueError("tolerance_nm must be positive")

    optics = optics or OpticalParameters(
        grid_size=pattern.grid_size,
        pixel_nm=pattern.pixel_nm,
    )
    if optics.grid_size != pattern.grid_size:
        raise ValueError("optics.grid_size must match the mask grid")
    resist_params = resist_params or ResistParameters()
    dx = pattern.pixel_nm
    fov = optics.fov_nm

    history: list[OPCIteration] = []
    best_score = float("inf")
    best_payload: tuple[Array, AerialImage, Array, tuple[float, ...]] | None = None

    if pattern.kind in {"line", "space"}:
        assert pattern.target_edges_nm is not None
        target_left, target_right = pattern.target_edges_nm
        target_cd = float(target_right - target_left)
        is_space = pattern.kind == "space"
        left, right = target_left, target_right
        converged = False
        final_edges: tuple[float, ...] = (left, right)

        for iteration in range(max_iter + 1):
            mask = line_mask_from_edges(
                pattern.grid_size, dx, left, right, dark=not is_space
            )
            aerial = simulate_aerial_image(mask, optics)
            resist = develop(aerial.intensity, resist_params, dx)
            edges = _edges_for_pattern(aerial, pattern.kind, resist_params.threshold)
            if edges[0] is None or edges[1] is None:
                cd = 0.0
                left_meas = right_meas = None
                error = target_cd - cd
                # Recover from an unprintable (too narrow) mask.
                if iteration < max_iter:
                    left -= 0.05 * target_cd + dx
                    right += 0.05 * target_cd + dx
                    left, right = _clamp_edges(left, right, fov, min_width_nm)
            else:
                left_meas, right_meas = edges[0], edges[1]
                cd = float(right_meas - left_meas)
                error = cd - target_cd
                score = abs(error)
                if score < best_score:
                    best_score = score
                    best_payload = (mask, aerial, resist, (left, right))
                if verbose:
                    print(
                        f"  OPC {iteration:02d}: mask=({left:8.2f},{right:8.2f}) "
                        f"CD={cd:7.2f} nm error={error:+6.2f} nm"
                    )
                if score <= tolerance_nm:
                    converged = True
                    final_edges = (left, right)
                    history.append(OPCIteration(iteration, right - left, cd,
                                                error, left_meas, right_meas))
                    break
                history.append(OPCIteration(iteration, right - left, cd,
                                            error, left_meas, right_meas))
                if iteration == max_iter:
                    final_edges = (left, right)
                    break
                # Independent edge correction.
                left += gain * (target_left - left_meas)
                right += gain * (target_right - right_meas)
                left, right = _clamp_edges(left, right, fov, min_width_nm)

            if iteration == max_iter:
                final_edges = (left, right)
                break
            if edges[0] is None:
                history.append(OPCIteration(iteration, right - left, cd,
                                            error, left_meas, right_meas))

        # If the final evaluation was worse than the best one, return the best.
        if best_payload is not None and best_score < abs(cd - target_cd):
            mask, aerial, resist, final_edges = best_payload
            edges = _edges_for_pattern(aerial, pattern.kind, resist_params.threshold)
            final_cd = _cd_from_edges(pattern.kind, edges)
        else:
            final_cd = float(cd)
        target_edges = (target_left, target_right)

    else:  # contact
        assert pattern.target_edges_nm is not None
        target_half = 0.5 * pattern.width_nm
        target_cd = float(pattern.width_nm)
        half_x = half_y = target_half
        converged = False
        final_edges = (half_x, half_y)
        final_cd = 0.0
        cd = 0.0

        for iteration in range(max_iter + 1):
            mask = contact_mask_from_half_widths(pattern.grid_size, dx, half_x, half_y)
            aerial = simulate_aerial_image(mask, optics)
            resist = develop(aerial.intensity, resist_params, dx)
            left, right, bottom, top = _edges_for_pattern(
                aerial, "contact", resist_params.threshold
            )
            if left is None or right is None or bottom is None or top is None:
                cd_x = cd_y = 0.0
                error = -target_cd
                if iteration < max_iter:
                    half_x += 0.05 * target_half + dx
                    half_y += 0.05 * target_half + dx
            else:
                cd_x = float(right - left)
                cd_y = float(top - bottom)
                cd = float(math.sqrt(max(cd_x * cd_y, 0.0)))
                error = cd - target_cd
                if abs(error) < best_score:
                    best_score = abs(error)
                    best_payload = (mask, aerial, resist, (half_x, half_y))
                if verbose:
                    print(
                        f"  OPC {iteration:02d}: half=({half_x:7.2f},{half_y:7.2f}) "
                        f"CD=({cd_x:6.2f},{cd_y:6.2f}) mean={cd:6.2f} "
                        f"error={error:+6.2f} nm"
                    )
                history.append(OPCIteration(
                    iteration, 2.0 * 0.5 * (half_x + half_y), cd, error,
                    left, right,
                ))
                if abs(error) <= tolerance_nm:
                    converged = True
                    final_edges = (half_x, half_y)
                    break
                if iteration == max_iter:
                    final_edges = (half_x, half_y)
                    break
                half_x += 0.5 * gain * (target_cd - cd_x)
                half_y += 0.5 * gain * (target_cd - cd_y)
                half_x = max(half_x, 0.5 * min_width_nm)
                half_y = max(half_y, 0.5 * min_width_nm)
                max_half = 0.45 * fov
                half_x = min(half_x, max_half)
                half_y = min(half_y, max_half)

            if iteration == max_iter:
                final_edges = (half_x, half_y)
                break
            if left is None:
                history.append(OPCIteration(
                    iteration, 2.0 * 0.5 * (half_x + half_y), cd, error,
                    None, None,
                ))

        if best_payload is not None and best_score < abs(cd - target_cd):
            mask, aerial, resist, final_edges = best_payload
            edges = _edges_for_pattern(aerial, "contact", resist_params.threshold)
            final_cd = _cd_from_edges("contact", edges)
        else:
            final_cd = float(cd)
        target_edges = (-target_half, target_half)

    if best_payload is None:
        # Should not happen, but keep the function total.
        mask = pattern.transmission
        aerial = simulate_aerial_image(mask, optics)
        resist = develop(aerial.intensity, resist_params, dx)
        final_cd = measure_cd(resist, dx, pattern.kind)

    return OPCResult(
        target=pattern,
        mask=mask,
        aerial=aerial,
        resist=resist,
        target_cd_nm=float(target_cd),
        initial_cd_nm=float(history[0].cd_nm) if history else float(final_cd),
        final_cd_nm=float(final_cd),
        final_error_nm=float(final_cd - target_cd),
        iterations=len(history),
        converged=bool(converged),
        history=history,
        resist_params=resist_params,
        mask_edges_nm=tuple(float(v) for v in final_edges),
        target_edges_nm=tuple(float(v) for v in target_edges),
    )
