"""Tests for the nanometre stage servo (module 4)."""

from __future__ import annotations

import numpy as np
import pytest

from lithosim_core.control import (
    PIDGains,
    SCurveProfile,
    StageController,
    StageParameters,
    simulate_stage,
)


def test_s_curve_endpoints_and_limits():
    profile = SCurveProfile(distance_m=0.35, max_velocity_m_s=0.6,
                            accel_time_s=0.07, settle_time_s=0.08)
    assert profile.peak_velocity_m_s == pytest.approx(0.6)
    assert profile.peak_acceleration_m_s2 < 15.0
    assert profile.move_time_s == pytest.approx(0.6533333333, abs=1e-9)
    assert profile.total_time_s == pytest.approx(0.7333333333, abs=1e-9)
    assert profile.evaluate(0.0) == (0.0, 0.0, 0.0)
    assert profile.evaluate(profile.total_time_s)[0] == pytest.approx(0.35)
    assert profile.evaluate(1.0)[0] == pytest.approx(0.35)


def test_s_curve_is_continuous_and_velocity_is_non_negative():
    profile = SCurveProfile(distance_m=0.05)
    t, x, v, a = profile.sample(1e-4)
    assert np.all(np.diff(x) >= -1e-12)
    assert np.all(v >= -1e-12)
    assert np.max(np.abs(np.diff(x) / np.diff(t) - 0.5 * (v[:-1] + v[1:]))) < 5e-3
    assert x[-1] == pytest.approx(0.05)


def test_short_move_is_triangular():
    profile = SCurveProfile(distance_m=0.01, max_velocity_m_s=0.6,
                            accel_time_s=0.07)
    assert profile.cruise_time_s == 0.0
    assert profile.peak_velocity_m_s == pytest.approx(0.01 / 0.07)
    assert profile.peak_velocity_m_s < 0.6


def test_closed_loop_error_below_one_nanometre():
    result = simulate_stage(dt_s=1e-5)
    assert len(result.time_s) == len(result.position_nm)
    assert result.max_abs_error_nm < 1.0
    assert result.rms_error_nm < 0.5
    assert result.error_after_move_nm < 1.0
    assert result.within_spec
    assert np.all(np.abs(result.force_n) <= result.params.force_limit_n + 1e-9)
    assert np.max(np.abs(result.acceleration_m_s2)) < 15.0
    assert result.target_position_nm[0] == pytest.approx(0.0)
    assert result.target_position_nm[-1] == pytest.approx(350e6)


def test_pid_force_sign_and_validation():
    controller = StageController()
    force, terms = controller.force(
        x_ref=1e-9, v_ref=0.0, a_ref=0.0, x=0.0, v=0.0, dt_s=1e-6,
    )
    assert force > 0.0
    assert terms["error_nm"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        controller.force(x_ref=0, v_ref=0, a_ref=0, x=0, v=0, dt_s=0.0)


def test_stage_parameter_validation():
    with pytest.raises(ValueError):
        StageParameters(mass_kg=0.0)
    with pytest.raises(ValueError):
        PIDGains(kp=-1.0)
    with pytest.raises(ValueError):
        simulate_stage(profile=SCurveProfile(accel_time_s=0.005))
    with pytest.raises(ValueError):
        simulate_stage(dt_s=0.0)
