"""DUV projection-lithography aerial-image engine (module 1).

The simulator uses the *Abbe* formulation of partially coherent imaging.  Each
point of the illumination pupil produces an obliquely incident plane wave at
the mask.  The transmitted field is propagated to the wafer with the angular
spectrum method (a.k.a. Fourier / transfer-function propagation), and the
resulting intensities are incoherently summed.

Only scalar diffraction is modelled.  This is deliberate: the module is a
fast, dependency-light teaching/engineering model, not a calibrated commercial
OPC engine.  For the 193 nm examples in this repository it reproduces the
important behaviour - partial coherence, NA filtering, defocus, proximity
effects and line-end rounding - to a useful accuracy.

Conventions
-----------
* Lengths in the public API are nanometres.
* A mask value of 1 is clear (100 % transmission); 0 is opaque.
* The returned intensity is normalised such that a clear mask in focus gives
  an intensity of 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

Array = np.ndarray

__all__ = [
    "OpticalParameters",
    "SourcePoint",
    "AerialImage",
    "MaskPattern",
    "generate_source_points",
    "simulate_aerial_image",
    "make_pattern",
    "coordinate_nm",
    "line_mask_from_edges",
    "contact_mask_from_half_widths",
]


# ---------------------------------------------------------------------------
# Configuration objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpticalParameters:
    """Optical column and simulation-grid parameters.

    Parameters
    ----------
    wavelength_nm:
        Vacuum wavelength.  The DUV default is 193 nm (ArF excimer).
    na:
        Image-side numerical aperture.  A state-of-the-art 193i scanner uses
        NA = 1.35 with water immersion.
    n_immersion:
        Refractive index of the final medium (water ~= 1.44).  Must satisfy
        ``na <= n_immersion``.
    grid_size:
        Number of samples per side.  Powers of two are fastest for the FFT.
    pixel_nm:
        Sample pitch on the wafer/mask grid.  The mask is treated as a thin
        binary (or anti-aliased) amplitude object at the same scale.
    defocus_nm:
        Positive defocus moves the wafer away from the best focus.
    source_shape:
        ``"annular"``, ``"conventional"`` or ``"dipole"``.
    sigma:
        Outer partial-coherence factor (source radius / pupil radius).
    sigma_in:
        Inner radius of the annular source.
    source_points:
        Approximate number of discrete source points (Abbe quadrature).
    source_rotation_deg:
        Rotation of the source distribution.
    """

    wavelength_nm: float = 193.0
    na: float = 1.35
    n_immersion: float = 1.44
    grid_size: int = 512
    pixel_nm: float = 2.0
    defocus_nm: float = 0.0
    source_shape: str = "annular"
    sigma: float = 0.80
    sigma_in: float = 0.55
    source_points: int = 12
    source_rotation_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.wavelength_nm <= 0:
            raise ValueError("wavelength_nm must be positive")
        if self.na <= 0:
            raise ValueError("na must be positive")
        if self.na > self.n_immersion + 1e-12:
            raise ValueError("na cannot exceed n_immersion")
        if self.grid_size < 32 or self.grid_size % 2:
            raise ValueError("grid_size must be an even integer >= 32")
        if self.pixel_nm <= 0:
            raise ValueError("pixel_nm must be positive")
        if self.source_shape not in {"annular", "conventional", "dipole"}:
            raise ValueError("source_shape must be annular, conventional or dipole")
        if not (0.0 < self.sigma <= 1.0):
            raise ValueError("sigma must be in (0, 1]")
        if self.source_shape == "annular" and not (0.0 <= self.sigma_in < self.sigma):
            raise ValueError("sigma_in must satisfy 0 <= sigma_in < sigma")
        if self.source_points < 1:
            raise ValueError("source_points must be >= 1")

    @property
    def fov_nm(self) -> float:
        """Field of view in nanometres."""
        return self.grid_size * self.pixel_nm

    @property
    def cutoff_frequency_per_nm(self) -> float:
        """Coherent cutoff frequency, NA / lambda."""
        return self.na / self.wavelength_nm


@dataclass(frozen=True)
class SourcePoint:
    """One Abbe source point in normalised pupil coordinates."""

    sx: float
    sy: float
    weight: float = 1.0

    @property
    def radius(self) -> float:
        return math.hypot(self.sx, self.sy)


@dataclass
class AerialImage:
    """Result of :func:`simulate_aerial_image`.

    Attributes
    ----------
    mask:
        The amplitude transmission used for the calculation.
    intensity:
        2-D normalised aerial-image intensity.
    x_nm, y_nm:
        1-D physical coordinates of the pixel centres.
    params:
        Optical parameters.
    source_points:
        The Abbe source points and weights (weights sum to one).
    """

    mask: Array
    intensity: Array
    x_nm: Array
    y_nm: Array
    params: OpticalParameters
    source_points: Sequence[SourcePoint]

    @property
    def shape(self) -> tuple[int, int]:
        return self.intensity.shape

    @property
    def contrast(self) -> float:
        lo = float(np.min(self.intensity))
        hi = float(np.max(self.intensity))
        if hi + lo == 0:
            return 0.0
        return (hi - lo) / (hi + lo)

    def cross_section(self, axis: str = "x") -> tuple[Array, Array]:
        """Return a central-line cross-section.

        ``axis="x"`` scans along x at the vertical centre of the image.
        """
        cy = self.intensity.shape[0] // 2
        cx = self.intensity.shape[1] // 2
        if axis == "x":
            return self.x_nm.copy(), self.intensity[cy, :].copy()
        if axis == "y":
            return self.y_nm.copy(), self.intensity[:, cx].copy()
        raise ValueError("axis must be 'x' or 'y'")


@dataclass
class MaskPattern:
    """Mask transmission together with the intended resist pattern.

    ``transmission`` is the object fed to the optical simulator, while
    ``target`` is the ideal developed resist image (1 = resist remains).
    """

    kind: str
    width_nm: float
    transmission: Array
    target: Array
    x_nm: Array
    y_nm: Array
    pixel_nm: float
    pitch_nm: float | None = None
    target_edges_nm: tuple[float, float] | None = None

    @property
    def grid_size(self) -> int:
        return int(self.transmission.shape[0])

    @property
    def extent_um(self) -> tuple[float, float, float, float]:
        half = 0.5 * self.grid_size * self.pixel_nm / 1000.0
        return (-half, half, -half, half)


# ---------------------------------------------------------------------------
# Source generation
# ---------------------------------------------------------------------------


def _unit_vectors(count: int, phase0: float) -> list[tuple[float, float]]:
    """Return ``count`` equally spaced unit vectors."""
    if count <= 0:
        return []
    return [
        (math.cos(phase0 + 2.0 * math.pi * k / count),
         math.sin(phase0 + 2.0 * math.pi * k / count))
        for k in range(count)
    ]


def generate_source_points(params: OpticalParameters) -> tuple[SourcePoint, ...]:
    """Discretise the effective source into weighted Abbe points.

    The sampling is deliberately symmetric so that a centred line remains
    centred.  The number of returned points is close to, but not necessarily
    exactly, ``params.source_points``.
    """
    n = int(params.source_points)
    rot = math.radians(params.source_rotation_deg)
    raw: list[tuple[float, float]] = []

    if params.source_shape == "conventional":
        if n == 1:
            raw = [(0.0, 0.0)]
        else:
            # Centre point plus concentric rings.  Give each ring a number of
            # points proportional to its circumference.
            n_rings = max(1, int(round(math.sqrt(max(n - 1, 1) / 2.0))))
            remaining = n - 1
            radii = [params.sigma * (k + 1) / n_rings for k in range(n_rings)]
            circumference = sum((k + 1) for k in range(n_rings))
            counts: list[int] = []
            for k in range(n_rings):
                c = max(4, int(round(remaining * (k + 1) / circumference)))
                counts.append(c)
            # Correct the total while keeping rings even for symmetry.
            while sum(counts) > remaining:
                j = max(range(n_rings), key=lambda q: counts[q])
                if counts[j] > 4:
                    counts[j] -= 2
                else:
                    break
            while sum(counts) < remaining:
                counts[-1] += 2
            raw.append((0.0, 0.0))
            for r, c in zip(radii, counts):
                phase = 0.0 if c % 2 == 0 else math.pi / 2.0
                raw.extend((r * ux, r * uy) for ux, uy in _unit_vectors(c, phase))

    elif params.source_shape == "annular":
        n_rings = max(1, int(round(n / 8.0)))
        per_ring = max(4, int(round(n / n_rings)))
        if per_ring % 2:
            per_ring += 1
        radii = np.linspace(params.sigma_in, params.sigma, n_rings)
        for k, r in enumerate(radii):
            phase = (math.pi / per_ring) * (k % 2)
            raw.extend((float(r) * ux, float(r) * uy)
                       for ux, uy in _unit_vectors(per_ring, phase))

    else:  # dipole
        half = max(1, n // 2)
        pole_radius = max(0.05, 0.18 * params.sigma)
        for sign in (-1.0, 1.0):
            cx = sign * params.sigma
            # A small cluster around each pole; a single point is enough for
            # a first-order dipole but a cluster looks smoother.
            cluster = _unit_vectors(half, 0.0)
            for ux, uy in cluster:
                raw.append((cx + pole_radius * ux, pole_radius * uy))

    if not raw:
        raw = [(0.0, 0.0)]

    # Remove degenerate duplicates and enforce the pupil limit.
    points: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for sx, sy in raw:
        if sx * sx + sy * sy > 1.0 + 1e-9:
            continue
        key = (round(sx, 12), round(sy, 12))
        if key in seen:
            continue
        seen.add(key)
        points.append((sx, sy))
    if not points:
        points = [(0.0, 0.0)]

    # Rotate if requested.
    if rot:
        c, s = math.cos(rot), math.sin(rot)
        points = [(c * x - s * y, s * x + c * y) for x, y in points]

    count = len(points)
    weight = 1.0 / count
    return tuple(SourcePoint(float(x), float(y), weight) for x, y in points)


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------


def coordinate_nm(grid_size: int, pixel_nm: float) -> Array:
    """Pixel-centre coordinates with the origin at the array centre."""
    return (np.arange(grid_size, dtype=float) - 0.5 * (grid_size - 1)) * pixel_nm


def _interval_coverage(x: Array, left: float, right: float, dx: float) -> Array:
    """Fraction of each pixel covered by the interval [left, right]."""
    lo = np.maximum(x - 0.5 * dx, left)
    hi = np.minimum(x + 0.5 * dx, right)
    return np.clip((hi - lo) / dx, 0.0, 1.0)


def _transfer_function(params: OpticalParameters, fx: Array, fy: Array) -> Array:
    """Pupil function times the defocus phase (angular spectrum)."""
    f2 = fx * fx + fy * fy
    cutoff = params.na / params.wavelength_nm
    pupil = (f2 <= cutoff * cutoff + 1e-18).astype(float)

    if params.defocus_nm == 0.0:
        return pupil.astype(complex)

    # kz = 2*pi*sqrt((n/lambda)^2 - fx^2 - fy^2).  Remove the piston term so
    # that zero defocus gives exactly H=1.
    k_medium = params.n_immersion / params.wavelength_nm
    kz = 2.0 * math.pi * np.sqrt(np.maximum(k_medium * k_medium - f2, 0.0))
    piston = 2.0 * math.pi * k_medium
    return pupil * np.exp(1j * (kz - piston) * params.defocus_nm)


# ---------------------------------------------------------------------------
# Aerial-image simulation
# ---------------------------------------------------------------------------


def simulate_aerial_image(
    mask: Array,
    params: OpticalParameters | None = None,
) -> AerialImage:
    """Simulate the aerial image of a thin mask.

    Parameters
    ----------
    mask:
        Square 2-D amplitude transmission array.  Values need not be strictly
        binary; anti-aliased edge pixels are allowed.
    params:
        Optical configuration.  The default is a 193 nm, NA 1.35 immersion
        column with an annular source.

    Returns
    -------
    AerialImage
    """
    params = params or OpticalParameters()
    mask = np.asarray(mask, dtype=float)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError("mask must be a square 2-D array")
    if mask.shape[0] != params.grid_size:
        raise ValueError(
            f"mask grid {mask.shape[0]} does not match params.grid_size "
            f"{params.grid_size}"
        )
    if not np.all(np.isfinite(mask)):
        raise ValueError("mask contains non-finite values")
    if np.min(mask) < -1e-9 or np.max(mask) > 1.0 + 1e-9:
        raise ValueError("mask transmission must lie in [0, 1]")

    n = params.grid_size
    dx = params.pixel_nm
    freq = np.fft.fftshift(np.fft.fftfreq(n, d=dx))
    fx, fy = np.meshgrid(freq, freq)

    source = generate_source_points(params)
    spectrum = np.fft.fftshift(np.fft.fft2(mask))
    intensity = np.zeros((n, n), dtype=float)
    weight_sum = 0.0

    for point in source:
        # In the Abbe formulation the mask spectrum is fixed and the pupil is
        # displaced by the source frequency.  Evaluating the pupil
        # analytically at (fx - fx_source, fy - fy_source) avoids the
        # amplitude artefacts of interpolating a shifted delta spectrum.
        transfer = _transfer_function(
            params,
            fx - point.sx * params.cutoff_frequency_per_nm,
            fy - point.sy * params.cutoff_frequency_per_nm,
        )
        field = np.fft.ifft2(np.fft.ifftshift(spectrum * transfer))
        intensity += point.weight * np.abs(field) ** 2
        weight_sum += point.weight

    if weight_sum <= 0:
        raise RuntimeError("illumination source has zero total weight")
    intensity /= weight_sum

    return AerialImage(
        mask=mask.copy(),
        intensity=intensity,
        x_nm=coordinate_nm(n, dx),
        y_nm=coordinate_nm(n, dx),
        params=params,
        source_points=source,
    )


# ---------------------------------------------------------------------------
# Mask / target generation
# ---------------------------------------------------------------------------


def _line_centres(width: float, pitch: float | None, fov: float) -> list[float]:
    if pitch is None:
        return [0.0]
    if pitch <= width:
        raise ValueError("pitch_nm must be larger than width_nm")
    count = int(math.ceil(fov / (2.0 * pitch))) + 1
    return [k * pitch for k in range(-count, count + 1)]


def make_pattern(
    kind: str = "line",
    width_nm: float = 100.0,
    *,
    grid_size: int = 512,
    pixel_nm: float = 2.0,
    pitch_nm: float | None = None,
) -> MaskPattern:
    """Create a mask and its ideal developed-resist target.

    Supported targets
    -----------------
    ``"line"``
        An opaque line on a clear field.  Positive resist remains under the
        dark line, so the target is a centred resist line.
    ``"contact"``
        An opaque square on a clear field, producing a resist dot.
    ``"space"``
        A clear trench in an opaque field.  Positive resist is removed in the
        trench; the target is therefore the *absence* of resist.
    """
    if kind not in {"line", "contact", "space"}:
        raise ValueError("kind must be 'line', 'contact' or 'space'")
    if width_nm <= 0:
        raise ValueError("width_nm must be positive")
    if width_nm >= 0.8 * grid_size * pixel_nm:
        raise ValueError("width_nm is too large for the simulation field of view")
    if pitch_nm is not None and pitch_nm <= width_nm:
        raise ValueError("pitch_nm must exceed width_nm")

    x = coordinate_nm(grid_size, pixel_nm)
    y = coordinate_nm(grid_size, pixel_nm)
    fov = grid_size * pixel_nm

    if kind in {"line", "space"}:
        centres = _line_centres(width_nm, pitch_nm, fov)
        coverage = np.zeros_like(x)
        for c in centres:
            coverage += _interval_coverage(x, c - 0.5 * width_nm,
                                           c + 0.5 * width_nm, pixel_nm)
        coverage = np.clip(coverage, 0.0, 1.0)
        if kind == "line":
            transmission_1d = 1.0 - coverage
        else:
            transmission_1d = coverage
        transmission = np.broadcast_to(transmission_1d[None, :],
                                       (grid_size, grid_size)).copy()
        target_1d = (np.abs(x) <= 0.5 * width_nm).astype(float)
        if kind == "space":
            target_1d = 1.0 - target_1d
        target = np.broadcast_to(target_1d[None, :],
                                 (grid_size, grid_size)).copy()
        target_edges = (-0.5 * width_nm, 0.5 * width_nm)

    else:  # contact
        if pitch_nm is None:
            centres_x, centres_y = [0.0], [0.0]
        else:
            centres_x = _line_centres(width_nm, pitch_nm, fov)
            centres_y = centres_x
        cov_x = np.zeros_like(x)
        cov_y = np.zeros_like(y)
        for c in centres_x:
            cov_x += _interval_coverage(x, c - 0.5 * width_nm,
                                        c + 0.5 * width_nm, pixel_nm)
        for c in centres_y:
            cov_y += _interval_coverage(y, c - 0.5 * width_nm,
                                        c + 0.5 * width_nm, pixel_nm)
        coverage = np.clip(cov_y[:, None] * cov_x[None, :], 0.0, 1.0)
        transmission = 1.0 - coverage
        target_x = (np.abs(x) <= 0.5 * width_nm)
        target_y = (np.abs(y) <= 0.5 * width_nm)
        target = (target_y[:, None] & target_x[None, :]).astype(float)
        target_edges = (-0.5 * width_nm, 0.5 * width_nm)

    return MaskPattern(
        kind=kind,
        width_nm=float(width_nm),
        transmission=transmission,
        target=target,
        x_nm=x,
        y_nm=y,
        pixel_nm=float(pixel_nm),
        pitch_nm=None if pitch_nm is None else float(pitch_nm),
        target_edges_nm=target_edges,
    )


def line_mask_from_edges(
    grid_size: int,
    pixel_nm: float,
    left_nm: float,
    right_nm: float,
    *,
    dark: bool = True,
) -> Array:
    """Return a vertical-line mask with arbitrary (sub-pixel) edges."""
    if right_nm <= left_nm:
        raise ValueError("right_nm must exceed left_nm")
    x = coordinate_nm(grid_size, pixel_nm)
    cov = _interval_coverage(x, left_nm, right_nm, pixel_nm)
    line = 1.0 - cov if dark else cov
    return np.broadcast_to(line[None, :], (grid_size, grid_size)).copy()


def contact_mask_from_half_widths(
    grid_size: int,
    pixel_nm: float,
    half_x_nm: float,
    half_y_nm: float,
    *,
    dark: bool = True,
) -> Array:
    """Return an anti-aliased square contact mask with sub-pixel half widths."""
    if half_x_nm <= 0 or half_y_nm <= 0:
        raise ValueError("half widths must be positive")
    x = coordinate_nm(grid_size, pixel_nm)
    y = coordinate_nm(grid_size, pixel_nm)
    cov_x = _interval_coverage(x, -half_x_nm, half_x_nm, pixel_nm)
    cov_y = _interval_coverage(y, -half_y_nm, half_y_nm, pixel_nm)
    cov = np.clip(cov_y[:, None] * cov_x[None, :], 0.0, 1.0)
    return 1.0 - cov if dark else cov
