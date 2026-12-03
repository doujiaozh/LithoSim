"""Tests for the threshold resist model and edge-bias OPC (module 3)."""

from __future__ import annotations

import numpy as np
import pytest

from lithosim_core.optics import make_pattern
from lithosim_core.resist_opc import (
    ResistParameters,
    develop,
    measure_cd,
    run_opc,
    threshold_edges_1d,
)


def test_positive_and_negative_tone_development():
    intensity = np.array([[0.1, 0.5], [0.8, 0.2]], dtype=float)
    positive = develop(intensity, ResistParameters(threshold=0.35))
    negative = develop(intensity, ResistParameters(threshold=0.35, tone="negative"))
    assert positive.tolist() == [[True, False], [False, True]]
    assert negative.tolist() == [[False, True], [True, False]]


def test_diffusion_keeps_shape_and_finite_values():
    intensity = np.zeros((16, 16))
    intensity[:, 8] = 1.0
    blurred = develop(
        intensity,
        ResistParameters(threshold=0.35, diffusion_sigma_nm=4.0),
        pixel_nm=2.0,
    )
    assert blurred.shape == intensity.shape
    assert blurred.dtype == bool
    assert np.isfinite(blurred).all()


def test_threshold_edges_are_subpixel():
    x = np.arange(11, dtype=float)
    intensity = np.array([1.0, 1.0, 1.0, 0.8, 0.4, 0.2, 0.2, 0.4, 0.8, 1.0, 1.0])
    edges = threshold_edges_1d(intensity, x, 0.5)
    assert edges is not None
    assert edges[0] == pytest.approx(3.75)
    assert edges[1] == pytest.approx(7.25)
    assert edges[1] - edges[0] == pytest.approx(3.5)
    assert threshold_edges_1d(np.ones(11), x, 0.5) is None


def test_measure_cd_for_binary_line_and_contact():
    resist = np.zeros((20, 20), dtype=bool)
    resist[8:12, :] = True
    assert measure_cd(resist, pixel_nm=2.0, kind="line") == pytest.approx(40.0)
    contact = np.zeros((20, 20), dtype=bool)
    contact[6:14, 6:14] = True
    assert measure_cd(contact, pixel_nm=2.0, kind="contact") == pytest.approx(16.0)


def test_opc_line_converges_to_target():
    pattern = make_pattern("line", 100.0, grid_size=256, pixel_nm=2.0)
    result = run_opc(pattern, max_iter=8, tolerance_nm=0.75)
    assert result.target_cd_nm == pytest.approx(100.0)
    assert result.initial_cd_nm < 100.0
    assert result.final_cd_nm == pytest.approx(100.0, abs=1.0)
    assert abs(result.final_error_nm) < 1.0
    assert result.converged
    assert 1 <= result.iterations <= 9
    assert result.mask.shape == pattern.transmission.shape
    assert result.resist.dtype == bool
    assert len(result.history) == result.iterations
    assert result.final_mask_width_nm > 0.0


def test_opc_contact_converges_to_target():
    pattern = make_pattern("contact", 100.0, grid_size=256, pixel_nm=2.0)
    result = run_opc(pattern, max_iter=6, tolerance_nm=0.75)
    assert result.target_cd_nm == pytest.approx(100.0)
    assert result.final_cd_nm == pytest.approx(100.0, abs=2.0)
    assert abs(result.final_error_nm) < 2.0
    assert result.mask_edges_nm[0] > 0.0
    assert result.mask_edges_nm[1] > 0.0


def test_opc_space_converges_to_target():
    pattern = make_pattern("space", 100.0, grid_size=256, pixel_nm=2.0)
    result = run_opc(pattern, max_iter=8, tolerance_nm=0.75)
    assert result.target_cd_nm == pytest.approx(100.0)
    assert result.initial_cd_nm < 100.0
    assert result.final_cd_nm == pytest.approx(100.0, abs=1.0)
    assert abs(result.final_error_nm) < 1.0
    assert result.converged
    assert result.mask_edges_nm[0] < 0.0 < result.mask_edges_nm[1]


def test_opc_rejects_bad_parameters():
    line = make_pattern("line", 100.0, grid_size=64, pixel_nm=4.0)
    with pytest.raises(ValueError):
        run_opc(line, max_iter=0)
    with pytest.raises(ValueError):
        run_opc(line, gain=0.0)
    with pytest.raises(ValueError):
        ResistParameters(threshold=1.0)
