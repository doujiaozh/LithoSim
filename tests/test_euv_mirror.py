"""Tests for the EUV Mo/Si multilayer TMM (module 2)."""

from __future__ import annotations

import numpy as np
import pytest

from lithosim_core.euv_mirror import (
    EUVStack,
    Layer,
    Material,
    MO,
    SI,
    VACUUM,
)


def test_default_stack_bragg_reflectivity():
    stack = EUVStack()
    assert stack.period_nm == pytest.approx(6.9)
    r0 = stack.reflectivity(0.0)
    assert 0.65 < r0 < 0.80
    assert r0 == pytest.approx(0.7444, abs=5e-3)


def test_reflectivity_is_bounded_and_falls_with_angle():
    stack = EUVStack()
    angles = np.linspace(0.0, 60.0, 61)
    rs = np.array([stack.reflectivity(a, polarization="s") for a in angles])
    rp = np.array([stack.reflectivity(a, polarization="p") for a in angles])
    assert np.all(rs >= 0.0) and np.all(rs <= 1.0)
    assert np.all(rp >= 0.0) and np.all(rp <= 1.0)
    assert rs[0] > rs[10] > rs[20]
    assert rp[10] < rs[10]
    assert stack.reflectivity(10.0, polarization="s") == pytest.approx(0.5219, abs=2e-3)


def test_bragg_peak_near_thirteen_point_five_nm():
    scan = EUVStack().scan_wavelength(12.5, 14.5, 241)
    peak = scan.peak_wavelength_nm
    assert peak is not None
    assert 13.3 < peak < 13.7
    assert scan.reflectivity_s.max() > 0.70
    assert np.all(np.isfinite(scan.phase_s_deg))
    assert scan.wavelength_nm == pytest.approx(13.5)


def test_angle_scan_shapes_and_phase():
    scan = EUVStack(bilayers=20).scan_angles(0.0, 45.0, 46)
    assert scan.angle_deg.shape == (46,)
    assert scan.reflectivity_s.shape == (46,)
    assert scan.reflectivity_p.shape == (46,)
    assert scan.phase_s_deg.shape == (46,)
    assert scan.peak_angle_deg == pytest.approx(0.0)
    assert scan.peak_reflectivity > 0.6
    assert np.all(np.abs(scan.phase_s_deg) <= 180.0)


def test_stack_layers_order_and_thickness_validation():
    stack = EUVStack(bilayers=2, cap_thickness_nm=0.0)
    layers = stack.layers()
    assert len(layers) == 4
    assert layers[0].material is SI
    assert layers[1].material is MO
    assert stack.cap_material is not None
    with pytest.raises(ValueError):
        EUVStack(bilayers=0)
    with pytest.raises(ValueError):
        EUVStack(mo_thickness_nm=0.0)
    with pytest.raises(ValueError):
        Layer(MO, -1.0)


def test_material_delta_beta_and_polarization_validation():
    material = Material.from_delta_beta("test", delta=0.1, beta=0.02)
    assert material.delta == pytest.approx(0.1)
    assert material.beta == pytest.approx(0.02)
    assert MO.n.real < 1.0 and MO.n.imag > 0.0
    assert VACUUM.n == complex(1.0, 0.0)
    with pytest.raises(ValueError):
        EUVStack().reflection_coefficient(10.0, polarization="x")
    with pytest.raises(ValueError):
        EUVStack().reflection_coefficient(90.0)


def test_scan_csv_round_trip(tmp_path):
    scan = EUVStack(bilayers=5).scan_angles(0.0, 20.0, 11)
    path = scan.to_csv(tmp_path / "nested" / "euv.csv")
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "angle_deg,R_s,R_p,phase_s_deg,phase_p_deg"
    assert len(text.splitlines()) == 12
