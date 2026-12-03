"""Tests for the DUV aerial-image engine (module 1)."""

from __future__ import annotations

import numpy as np
import pytest

from lithosim_core.optics import (
    OpticalParameters,
    coordinate_nm,
    generate_source_points,
    make_pattern,
    simulate_aerial_image,
)


def test_clear_mask_has_unit_intensity():
    params = OpticalParameters(grid_size=128, pixel_nm=4.0)
    aerial = simulate_aerial_image(np.ones((128, 128)), params)
    assert aerial.intensity.shape == (128, 128)
    assert np.allclose(aerial.intensity, 1.0, atol=1e-9)
    assert aerial.contrast == pytest.approx(0.0, abs=1e-9)


def test_source_weights_are_normalised_and_inside_pupil():
    params = OpticalParameters(grid_size=64, source_points=12)
    points = generate_source_points(params)
    assert len(points) >= 8
    assert sum(p.weight for p in points) == pytest.approx(1.0)
    for point in points:
        assert point.radius <= 1.0 + 1e-9
        assert 0.55 - 1e-9 <= point.radius <= 0.80 + 1e-9


def test_line_pattern_has_expected_mask_and_target():
    pattern = make_pattern("line", 100.0, grid_size=128, pixel_nm=2.0)
    assert pattern.transmission.shape == (128, 128)
    assert pattern.target.shape == (128, 128)
    centre = pattern.grid_size // 2
    assert pattern.transmission[centre, centre] == pytest.approx(0.0)
    assert pattern.transmission[centre, 0] == pytest.approx(1.0)
    assert pattern.target[centre, centre] == pytest.approx(1.0)
    assert pattern.target[centre, 0] == pytest.approx(0.0)
    assert pattern.target_edges_nm == (-50.0, 50.0)


def test_aerial_image_of_dark_line_is_dark_at_centre():
    params = OpticalParameters(grid_size=256, pixel_nm=2.0)
    pattern = make_pattern("line", 100.0, grid_size=256, pixel_nm=2.0)
    aerial = simulate_aerial_image(pattern.transmission, params)
    centre = aerial.intensity.shape[0] // 2
    assert aerial.intensity[centre, centre] < 0.10
    assert aerial.intensity[centre, 0] > 0.80
    assert aerial.contrast > 0.80
    assert 0.0 <= aerial.intensity.min() <= aerial.intensity.max() <= 1.1


def test_defocus_reduces_line_contrast():
    params = OpticalParameters(grid_size=128, pixel_nm=2.0)
    pattern = make_pattern("line", 100.0, grid_size=128, pixel_nm=2.0)
    in_focus = simulate_aerial_image(pattern.transmission, params)
    defocused = simulate_aerial_image(
        pattern.transmission,
        OpticalParameters(grid_size=128, pixel_nm=2.0, defocus_nm=150.0),
    )
    assert defocused.contrast < in_focus.contrast
    assert np.all(np.isfinite(defocused.intensity))


def test_cross_section_returns_physical_coordinates():
    params = OpticalParameters(grid_size=64, pixel_nm=3.0)
    aerial = simulate_aerial_image(np.ones((64, 64)), params)
    x, cut = aerial.cross_section("x")
    assert x.shape == cut.shape == (64,)
    assert x[0] == pytest.approx(-94.5)
    assert x[-1] == pytest.approx(94.5)
    assert np.allclose(cut, 1.0)


def test_coordinate_centres_and_validation():
    x = coordinate_nm(4, 2.0)
    assert np.allclose(x, [-3.0, -1.0, 1.0, 3.0])
    with pytest.raises(ValueError):
        OpticalParameters(na=1.5, n_immersion=1.44)
    with pytest.raises(ValueError):
        OpticalParameters(grid_size=63)
    with pytest.raises(ValueError):
        OpticalParameters(source_shape="quadrupole")


def test_mask_shape_must_match_grid():
    params = OpticalParameters(grid_size=64)
    with pytest.raises(ValueError):
        simulate_aerial_image(np.ones((32, 32)), params)
    with pytest.raises(ValueError):
        simulate_aerial_image(np.ones((64, 64)) * 2.0, params)
