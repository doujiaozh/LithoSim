"""Dual-stage nanometre servo model (module 4).

The plant is a single rigid body driven by a force actuator::

    m * x'' + c * x' + k * x = F + d(t)

A jerk-limited S-curve generates the reference position, velocity and
acceleration.  The controller combines

* model-based feedforward (mass, damping and stiffness terms), and
* a PID feedback law acting on position error and velocity error.

The feedforward cancels the nominal dynamics, so the PID only has to reject
the residual model error and external disturbances.  With the default
parameters the worst-case tracking error over the complete move is below
1 nm, which is the acceptance target of the module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np

Array = np.ndarray

__all__ = [
    "StageParameters",
    "PIDGains",
    "SCurveProfile",
    "ServoResult",
    "StageController",
    "simulate_stage",
]


# ---------------------------------------------------------------------------
# Plant and controller parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageParameters:
    """Rigid-body stage and actuator limits.

    The default values describe a lithography wafer stage: a 12 kg moving
    mass, light damping, a 600 N force limit and a 0.6 m/s scan speed.
    """

    mass_kg: float = 12.0
    damping_ns_per_m: float = 6.0
    stiffness_n_per_m: float = 0.0
    force_limit_n: float = 600.0
    max_velocity_m_s: float = 0.6
    max_acceleration_m_s2: float = 15.0

    def __post_init__(self) -> None:
        if self.mass_kg <= 0:
            raise ValueError("mass_kg must be positive")
        if self.damping_ns_per_m < 0:
            raise ValueError("damping_ns_per_m must be non-negative")
        if self.stiffness_n_per_m < 0:
            raise ValueError("stiffness_n_per_m must be non-negative")
        if self.force_limit_n <= 0:
            raise ValueError("force_limit_n must be positive")
        if self.max_velocity_m_s <= 0 or self.max_acceleration_m_s2 <= 0:
            raise ValueError("velocity and acceleration limits must be positive")


@dataclass(frozen=True)
class PIDGains:
    """PID gains and feedforward scaling.

    ``kp`` is in N/m, ``ki`` in N/(m*s) and ``kd`` in N/(m/s).  The default
    gains place the closed-loop rigid-body pair at roughly 400 Hz with
    critical damping.  ``feedforward_scale`` models the accuracy of the
    identified force constant; 1.0 is a perfectly identified actuator.
    """

    kp: float = 7.6e7
    ki: float = 2.0e9
    kd: float = 6.0e4
    feedforward_scale: float = 1.0
    integral_limit_m_s: float = 2.0e-6

    def __post_init__(self) -> None:
        if self.kp < 0 or self.ki < 0 or self.kd < 0:
            raise ValueError("PID gains must be non-negative")
        if self.feedforward_scale <= 0:
            raise ValueError("feedforward_scale must be positive")
        if self.integral_limit_m_s <= 0:
            raise ValueError("integral_limit_m_s must be positive")


# ---------------------------------------------------------------------------
# Jerk-limited reference trajectory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SCurveProfile:
    """Smooth acceleration / constant velocity / smooth deceleration move.

    During acceleration the velocity is

    ``v(t) = 0.5 * v_peak * (1 - cos(pi * t / T_a))``

    so acceleration starts and ends at zero and jerk is finite.  The move may
    be triangular (no cruise phase) when ``distance`` is short.
    """

    distance_m: float = 0.35
    max_velocity_m_s: float = 0.6
    accel_time_s: float = 0.07
    settle_time_s: float = 0.08

    def __post_init__(self) -> None:
        if self.distance_m <= 0:
            raise ValueError("distance_m must be positive")
        if self.max_velocity_m_s <= 0:
            raise ValueError("max_velocity_m_s must be positive")
        if self.accel_time_s <= 0:
            raise ValueError("accel_time_s must be positive")
        if self.settle_time_s < 0:
            raise ValueError("settle_time_s must be non-negative")

    @property
    def peak_velocity_m_s(self) -> float:
        if self.distance_m <= self.max_velocity_m_s * self.accel_time_s:
            return self.distance_m / self.accel_time_s
        return self.max_velocity_m_s

    @property
    def cruise_time_s(self) -> float:
        v_peak = self.peak_velocity_m_s
        if v_peak >= self.max_velocity_m_s - 1e-15:
            return max(0.0, (self.distance_m - self.max_velocity_m_s * self.accel_time_s)
                       / self.max_velocity_m_s)
        return 0.0

    @property
    def move_time_s(self) -> float:
        return 2.0 * self.accel_time_s + self.cruise_time_s

    @property
    def total_time_s(self) -> float:
        return self.move_time_s + self.settle_time_s

    @property
    def peak_acceleration_m_s2(self) -> float:
        return math.pi * self.peak_velocity_m_s / (2.0 * self.accel_time_s)

    def evaluate(self, t: float) -> tuple[float, float, float]:
        """Return ``(position_m, velocity_m_s, acceleration_m_s2)`` at ``t``."""
        t = float(t)
        if t <= 0.0:
            return 0.0, 0.0, 0.0
        if t >= self.total_time_s:
            return self.distance_m, 0.0, 0.0

        ta = self.accel_time_s
        tc = self.cruise_time_s
        vp = self.peak_velocity_m_s
        t1 = ta + tc

        if t <= ta:
            w = math.pi * t / ta
            x = vp * (0.5 * t - ta * math.sin(w) / (2.0 * math.pi))
            v = 0.5 * vp * (1.0 - math.cos(w))
            a = 0.5 * vp * math.pi / ta * math.sin(w)
            return x, v, a
        if t <= t1:
            x = 0.5 * vp * ta + vp * (t - ta)
            return x, vp, 0.0
        if t <= self.move_time_s:
            u = t - t1
            w = math.pi * u / ta
            x_base = self.distance_m - 0.5 * vp * ta
            x = x_base + vp * (0.5 * u + ta * math.sin(w) / (2.0 * math.pi))
            v = 0.5 * vp * (1.0 + math.cos(w))
            a = -0.5 * vp * math.pi / ta * math.sin(w)
            return x, v, a
        return self.distance_m, 0.0, 0.0

    def sample(self, dt_s: float) -> tuple[Array, Array, Array, Array]:
        """Sample the trajectory uniformly, including both end points."""
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        steps = max(1, int(math.ceil(self.total_time_s / dt_s)))
        t = np.linspace(0.0, steps * dt_s, steps + 1)
        stacked = np.array([self.evaluate(float(ti)) for ti in t], dtype=float)
        return t, stacked[:, 0], stacked[:, 1], stacked[:, 2]


# ---------------------------------------------------------------------------
# Feedback controller
# ---------------------------------------------------------------------------


@dataclass
class StageController:
    """PID + feedforward controller for the rigid-body stage."""

    stage: StageParameters = field(default_factory=StageParameters)
    gains: PIDGains = field(default_factory=PIDGains)
    integral_m_s: float = 0.0

    def reset(self) -> None:
        self.integral_m_s = 0.0

    def force(
        self,
        *,
        x_ref: float,
        v_ref: float,
        a_ref: float,
        x: float,
        v: float,
        dt_s: float,
        x_ff: float | None = None,
        v_ff: float | None = None,
        a_ff: float | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Compute the actuator force for one control sample.

        Feedback uses the current reference (``x_ref``/``v_ref``), while the
        feedforward terms may use a mid-step preview (``*_ff``).  The preview
        compensates the zero-order hold of the digital controller.  The
        measured velocity is used directly in the damping term, avoiding
        numerical differentiation of a noisy position signal.
        """
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")

        x_ff = x_ref if x_ff is None else x_ff
        v_ff = v_ref if v_ff is None else v_ff
        a_ff = a_ref if a_ff is None else a_ff

        error = x_ref - x
        velocity_error = v_ref - v
        self.integral_m_s += error * dt_s
        limit = self.gains.integral_limit_m_s
        self.integral_m_s = min(max(self.integral_m_s, -limit), limit)

        m = self.stage.mass_kg
        c = self.stage.damping_ns_per_m
        k = self.stage.stiffness_n_per_m
        ff = self.gains.feedforward_scale * (m * a_ff + c * v_ff + k * x_ff)
        fb = (
            self.gains.kp * error
            + self.gains.kd * velocity_error
            + self.gains.ki * self.integral_m_s
        )
        force = ff + fb
        limit_f = self.stage.force_limit_n
        force = min(max(force, -limit_f), limit_f)
        return force, {
            "feedforward_n": ff,
            "feedback_n": fb,
            "error_nm": error * 1e9,
            "velocity_error_nm_s": velocity_error * 1e9,
        }


# ---------------------------------------------------------------------------
# Closed-loop simulation
# ---------------------------------------------------------------------------


@dataclass
class ServoResult:
    """Time histories and performance metrics of a closed-loop move."""

    time_s: Array
    target_position_nm: Array
    position_nm: Array
    error_nm: Array
    target_velocity_mm_s: Array
    velocity_mm_s: Array
    acceleration_m_s2: Array
    force_n: Array
    disturbance_n: Array
    params: StageParameters
    gains: PIDGains
    profile: SCurveProfile
    dt_s: float

    @property
    def max_abs_error_nm(self) -> float:
        return float(np.max(np.abs(self.error_nm)))

    @property
    def rms_error_nm(self) -> float:
        return float(np.sqrt(np.mean(self.error_nm ** 2)))

    @property
    def error_after_move_nm(self) -> float:
        """Worst error once the reference has reached its final position."""
        mask = self.time_s >= self.profile.move_time_s
        return float(np.max(np.abs(self.error_nm[mask]))) if np.any(mask) else float("nan")

    @property
    def within_spec(self) -> bool:
        return self.max_abs_error_nm < 1.0


Disturbance = Callable[[float, float, float], float]


def _default_disturbance(t: float, x: float, v: float) -> float:
    """Small, zero-mean force ripple plus a velocity-dependent friction term."""
    ripple = 0.012 * math.sin(2.0 * math.pi * 7.0 * t)
    friction = 0.004 * math.tanh(v / 0.01)
    return ripple + friction


def simulate_stage(
    profile: SCurveProfile | None = None,
    stage: StageParameters | None = None,
    gains: PIDGains | None = None,
    *,
    dt_s: float = 4.0e-6,
    model_error_fraction: float = 2.0e-4,
    disturbance: Disturbance | None = None,
    initial_position_m: float = 0.0,
) -> ServoResult:
    """Simulate the complete move and return sampled trajectories.

    Parameters
    ----------
    dt_s:
        Servo sample period.  The default 4 us is representative of a modern
        lithography stage controller.
    model_error_fraction:
        Relative mass-identification error used by the plant while the
        controller keeps its nominal feedforward model.  The default 0.02 %
        leaves a small residual that the PID loop rejects.
    disturbance:
        Optional force disturbance ``f(t, x, v)`` in newtons.
    """
    if dt_s <= 0:
        raise ValueError("dt_s must be positive")
    if model_error_fraction < 0:
        raise ValueError("model_error_fraction must be non-negative")

    profile = profile or SCurveProfile()
    stage = stage or StageParameters()
    gains = gains or PIDGains()
    disturbance = disturbance or _default_disturbance

    if profile.peak_acceleration_m_s2 > stage.max_acceleration_m_s2:
        raise ValueError(
            "trajectory peak acceleration exceeds stage.max_acceleration_m_s2"
        )
    if profile.peak_velocity_m_s > stage.max_velocity_m_s:
        raise ValueError("trajectory peak velocity exceeds stage.max_velocity_m_s")

    n = max(1, int(math.ceil(profile.total_time_s / dt_s)))
    time = np.linspace(0.0, n * dt_s, n + 1)
    target = np.empty((n + 1, 3), dtype=float)
    for i, ti in enumerate(time):
        target[i] = profile.evaluate(float(ti))

    position = np.empty(n + 1, dtype=float)
    velocity = np.empty(n + 1, dtype=float)
    acceleration = np.empty(n + 1, dtype=float)
    force_hist = np.empty(n + 1, dtype=float)
    disturbance_hist = np.empty(n + 1, dtype=float)

    x = float(initial_position_m)
    v = 0.0
    controller = StageController(stage=stage, gains=gains)
    controller.reset()
    plant_mass = stage.mass_kg * (1.0 + model_error_fraction)

    for i in range(n + 1):
        position[i] = x
        velocity[i] = v
        disturbance_hist[i] = disturbance(float(time[i]), x, v)
        if i == n:
            acceleration[i] = 0.0
            force_hist[i] = 0.0
            break

        x_ref, v_ref, a_ref = target[i]
        # Mid-step reference preview for the feedforward path: it cancels the
        # zero-order hold of the digital-to-analogue actuator command.
        x_mid, v_mid, a_mid = profile.evaluate(float(time[i] + 0.5 * dt_s))
        u, _ = controller.force(
            x_ref=x_ref,
            v_ref=v_ref,
            a_ref=a_ref,
            x=x,
            v=v,
            dt_s=dt_s,
            x_ff=x_mid,
            v_ff=v_mid,
            a_ff=a_mid,
        )
        force_hist[i] = u
        a = (
            u
            - stage.damping_ns_per_m * v
            - stage.stiffness_n_per_m * x
            + disturbance_hist[i]
        ) / plant_mass
        acceleration[i] = a
        # Exact constant-acceleration update.  This removes the first-order
        # position lag of a naive ``v += a*dt; x += v*dt`` integrator, which
        # would otherwise dominate the sub-nanometre error budget.
        x += v * dt_s + 0.5 * a * dt_s * dt_s
        v += a * dt_s

    target_position_nm = target[:, 0] * 1e9
    position_nm = position * 1e9

    return ServoResult(
        time_s=time,
        target_position_nm=target_position_nm,
        position_nm=position_nm,
        error_nm=position_nm - target_position_nm,
        target_velocity_mm_s=target[:, 1] * 1e3,
        velocity_mm_s=velocity * 1e3,
        acceleration_m_s2=acceleration,
        force_n=force_hist,
        disturbance_n=disturbance_hist,
        params=stage,
        gains=gains,
        profile=profile,
        dt_s=dt_s,
    )
