"""EUV Mo/Si multilayer reflectance simulator (module 2).

The stack is solved with the transfer-matrix method (TMM) for a stratified
medium.  Complex refractive indices are written as ``n + i k``.  The time
convention is ``exp(-i omega t)``; consequently a positive ``k`` absorbs and
the propagated field decays as ``exp(-2*pi*k*z/lambda)``.

The material constants below are the commonly quoted values near 13.5 nm
(91.8 eV).  They are held fixed during a scan, which is adequate for
demonstrating the Bragg resonance and the angle dependence of a Mo/Si mirror.
For production-grade coating design, replace them with a tabulated
CXRO/Henke dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np

Array = np.ndarray

__all__ = [
    "Material",
    "Layer",
    "EUVStack",
    "EUVResult",
    "MO",
    "SI",
    "RU",
    "VACUUM",
]


@dataclass(frozen=True)
class Material:
    """Complex refractive index at the EUV design wavelength."""

    name: str
    n: complex

    @classmethod
    def from_delta_beta(cls, name: str, delta: float, beta: float) -> "Material":
        return cls(name=name, n=complex(1.0 - delta, beta))

    @property
    def delta(self) -> float:
        return float(1.0 - self.n.real)

    @property
    def beta(self) -> float:
        return float(self.n.imag)


@dataclass(frozen=True)
class Layer:
    material: Material
    thickness_nm: float

    def __post_init__(self) -> None:
        if self.thickness_nm < 0:
            raise ValueError("layer thickness must be non-negative")


# Values near 13.5 nm.  Mo and Si provide the Bragg contrast; Ru is a typical
# protective capping layer.
MO = Material("Mo", complex(0.9238, 0.0064))
SI = Material("Si", complex(0.9993, 0.0018))
RU = Material("Ru", complex(0.8868, 0.0169))
VACUUM = Material("Vacuum", complex(1.0, 0.0))


@dataclass
class EUVStack:
    """A substrate / [Mo/Si] x N / Ru-cap EUV multilayer.

    The layer list is ordered from the incident medium (vacuum) towards the
    substrate.  Each bilayer consists of a Si spacer followed by a Mo
    absorber; the Ru cap sits on top.
    """

    bilayers: int = 40
    mo_thickness_nm: float = 2.8
    si_thickness_nm: float = 4.1
    cap_material: Material | None = RU
    cap_thickness_nm: float = 2.0
    substrate: Material = SI

    def __post_init__(self) -> None:
        if self.bilayers < 1:
            raise ValueError("bilayers must be >= 1")
        if self.mo_thickness_nm <= 0 or self.si_thickness_nm <= 0:
            raise ValueError("Mo and Si thicknesses must be positive")
        if self.cap_material is not None and self.cap_thickness_nm < 0:
            raise ValueError("cap thickness must be non-negative")

    @property
    def period_nm(self) -> float:
        return self.mo_thickness_nm + self.si_thickness_nm

    def layers(self) -> list[Layer]:
        result: list[Layer] = []
        if self.cap_material is not None and self.cap_thickness_nm > 0:
            result.append(Layer(self.cap_material, self.cap_thickness_nm))
        for _ in range(self.bilayers):
            result.append(Layer(SI, self.si_thickness_nm))
            result.append(Layer(MO, self.mo_thickness_nm))
        return result

    # -- TMM core ---------------------------------------------------------

    @staticmethod
    def _cos_theta(n: complex, sin_theta0: float) -> complex:
        """Complex propagation cosine with a passive-medium branch."""
        value = 1.0 - (sin_theta0 / n) ** 2
        c = np.sqrt(complex(value))
        # For exp(-i omega t), a passive medium must satisfy Im(n*cos)>0 so
        # that the field decays into the material.
        if (n * c).imag < 0:
            c = -c
        return complex(c)

    @staticmethod
    def _admittance(n: complex, cos_theta: complex, polarization: str) -> complex:
        if polarization == "s":
            return n * cos_theta
        if polarization == "p":
            return n / cos_theta
        raise ValueError("polarization must be 's' or 'p'")

    def reflection_coefficient(
        self,
        angle_deg: float,
        wavelength_nm: float = 13.5,
        polarization: str = "s",
    ) -> complex:
        """Return the complex field reflection coefficient ``r``.

        Parameters
        ----------
        angle_deg:
            Vacuum incidence angle in degrees (0 = normal incidence).
        wavelength_nm:
            Vacuum wavelength.
        polarization:
            ``"s"`` (TE) or ``"p"`` (TM).
        """
        if not (0.0 <= angle_deg < 90.0):
            raise ValueError("angle_deg must be in [0, 90)")
        if wavelength_nm <= 0:
            raise ValueError("wavelength_nm must be positive")
        if polarization not in {"s", "p"}:
            raise ValueError("polarization must be 's' or 'p'")

        theta0 = np.deg2rad(angle_deg)
        sin0 = float(np.sin(theta0))
        cos0 = complex(np.cos(theta0))
        eta0 = self._admittance(VACUUM.n, cos0, polarization)
        eta_sub = self._admittance(
            self.substrate.n,
            self._cos_theta(self.substrate.n, sin0),
            polarization,
        )

        # Characteristic matrix accumulated from the top layer to the bottom.
        matrix = np.eye(2, dtype=complex)
        for layer in self.layers():
            n = layer.material.n
            c = self._cos_theta(n, sin0)
            eta = self._admittance(n, c, polarization)
            delta = 2.0 * np.pi * n * layer.thickness_nm * c / wavelength_nm
            cos_d = np.cos(delta)
            sin_d = np.sin(delta)
            # With the exp(-i*omega*t) convention the characteristic matrix
            # carries -i in its off-diagonal terms.
            m = np.array(
                [[cos_d, -1j * sin_d / eta],
                 [-1j * eta * sin_d, cos_d]],
                dtype=complex,
            )
            matrix = matrix @ m

        b = matrix[0, 0] + matrix[0, 1] * eta_sub
        c = matrix[1, 0] + matrix[1, 1] * eta_sub
        denom = eta0 * b + c
        if abs(denom) == 0:
            return complex(0.0, 0.0)
        return complex((eta0 * b - c) / denom)

    def reflectivity(
        self,
        angle_deg: float,
        wavelength_nm: float = 13.5,
        polarization: str = "s",
    ) -> float:
        r = self.reflection_coefficient(angle_deg, wavelength_nm, polarization)
        return float(abs(r) ** 2)

    # -- Scans ------------------------------------------------------------

    def scan_angles(
        self,
        angle_min_deg: float = 0.0,
        angle_max_deg: float = 60.0,
        points: int = 181,
        wavelength_nm: float = 13.5,
    ) -> "EUVResult":
        if points < 2:
            raise ValueError("points must be >= 2")
        if not (0.0 <= angle_min_deg < angle_max_deg < 90.0):
            raise ValueError("need 0 <= angle_min < angle_max < 90")
        angles = np.linspace(angle_min_deg, angle_max_deg, int(points))
        rs, rp = [], []
        ps, pp = [], []
        for a in angles:
            r_s = self.reflection_coefficient(a, wavelength_nm, "s")
            r_p = self.reflection_coefficient(a, wavelength_nm, "p")
            rs.append(abs(r_s) ** 2)
            rp.append(abs(r_p) ** 2)
            ps.append(np.degrees(np.angle(r_s)))
            pp.append(np.degrees(np.angle(r_p)))
        return EUVResult(
            kind="angle",
            wavelength_nm=float(wavelength_nm),
            angle_deg=angles,
            reflectivity_s=np.asarray(rs),
            reflectivity_p=np.asarray(rp),
            phase_s_deg=np.asarray(ps),
            phase_p_deg=np.asarray(pp),
            stack=self,
        )

    def scan_wavelength(
        self,
        wavelength_min_nm: float = 12.5,
        wavelength_max_nm: float = 14.5,
        points: int = 241,
        angle_deg: float = 0.0,
        polarization: str = "s",
    ) -> "EUVResult":
        if points < 2:
            raise ValueError("points must be >= 2")
        if wavelength_min_nm <= 0 or wavelength_max_nm <= wavelength_min_nm:
            raise ValueError("invalid wavelength range")
        wavelengths = np.linspace(wavelength_min_nm, wavelength_max_nm, int(points))
        r = np.array([
            self.reflection_coefficient(angle_deg, w, polarization)
            for w in wavelengths
        ])
        refl = np.abs(r) ** 2
        phase = np.degrees(np.angle(r))
        return EUVResult(
            kind="wavelength",
            # The scan spans a range, so keep the design wavelength in the
            # generic summary field instead of overloading it with an angle.
            wavelength_nm=13.5,
            angle_deg=np.asarray([angle_deg]),
            reflectivity_s=refl if polarization == "s" else np.asarray([]),
            reflectivity_p=refl if polarization == "p" else np.asarray([]),
            phase_s_deg=phase if polarization == "s" else np.asarray([]),
            phase_p_deg=phase if polarization == "p" else np.asarray([]),
            stack=self,
            wavelengths_nm=wavelengths,
        )


@dataclass
class EUVResult:
    """Container for an angle or wavelength scan."""

    kind: str
    wavelength_nm: float
    angle_deg: Array
    reflectivity_s: Array
    reflectivity_p: Array
    phase_s_deg: Array
    phase_p_deg: Array
    stack: EUVStack
    wavelengths_nm: Array | None = None

    @property
    def peak_reflectivity(self) -> float:
        values = [self.reflectivity_s, self.reflectivity_p]
        return float(max(np.max(v) for v in values if v.size))

    @property
    def peak_angle_deg(self) -> float:
        if self.angle_deg.size == 1:
            return float(self.angle_deg[0])
        values = self.reflectivity_s if self.reflectivity_s.size else self.reflectivity_p
        return float(self.angle_deg[int(np.argmax(values))])

    @property
    def peak_wavelength_nm(self) -> float | None:
        if self.wavelengths_nm is None:
            return None
        values = self.reflectivity_s if self.reflectivity_s.size else self.reflectivity_p
        return float(self.wavelengths_nm[int(np.argmax(values))])

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if self.kind == "angle":
                writer.writerow(["angle_deg", "R_s", "R_p", "phase_s_deg", "phase_p_deg"])
                for row in zip(
                    self.angle_deg, self.reflectivity_s, self.reflectivity_p,
                    self.phase_s_deg, self.phase_p_deg,
                ):
                    writer.writerow([f"{v:.8g}" for v in row])
            else:
                assert self.wavelengths_nm is not None
                r = self.reflectivity_s if self.reflectivity_s.size else self.reflectivity_p
                p = self.phase_s_deg if self.phase_s_deg.size else self.phase_p_deg
                writer.writerow(["wavelength_nm", "reflectivity", "phase_deg"])
                for w, rv, pv in zip(self.wavelengths_nm, r, p):
                    writer.writerow([f"{w:.8g}", f"{float(rv):.8g}", f"{float(pv):.8g}"])
        return path
