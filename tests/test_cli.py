"""End-to-end tests for the argparse CLI."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from lithosim_core.cli import build_parser, main, parse_length_nm
from lithosim_core.resist_opc import measure_cd


def test_parse_length_units():
    assert parse_length_nm("100nm") == pytest.approx(100.0)
    assert parse_length_nm("0.1um") == pytest.approx(100.0)
    assert parse_length_nm("0.1µm") == pytest.approx(100.0)
    assert parse_length_nm("2.5e-3mm") == pytest.approx(2500.0)
    assert parse_length_nm("350mm") == pytest.approx(350e6)
    assert parse_length_nm(12.5) == pytest.approx(12.5)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_length_nm("100 furlongs")


def test_parser_defaults_and_module_aliases():
    args = build_parser().parse_args([])
    assert args.module == "all"
    assert args.target == "line"
    assert args.width == "100nm"
    assert args.grid == 512
    assert args.threshold == 0.35
    assert not args.no_opc
    assert not args.no_plots


def test_cli_lithography_writes_matrices(tmp_path):
    outdir = tmp_path / "litho"
    code = main([
        "--module", "litho", "--target", "line", "--width", "100nm",
        "--grid", "128", "--no-opc", "--no-plots", "--quiet",
        "--outdir", str(outdir),
    ])
    assert code == 0
    for name in ("mask.npy", "aerial_intensity.npy", "resist.npy",
                 "target.npy", "litho_cross_section.csv"):
        assert (outdir / name).exists()
    mask = np.load(outdir / "mask.npy")
    aerial = np.load(outdir / "aerial_intensity.npy")
    assert mask.shape == aerial.shape == (128, 128)
    assert aerial.min() >= 0.0 and aerial.max() <= 1.1


def test_cli_euv_writes_curves(tmp_path):
    outdir = tmp_path / "euv"
    code = main([
        "--module", "euv", "--angle-max", "30", "--no-plots", "--quiet",
        "--outdir", str(outdir),
    ])
    assert code == 0
    angle_csv = outdir / "euv_reflectivity_vs_angle.csv"
    wave_csv = outdir / "euv_reflectivity_vs_wavelength.csv"
    assert angle_csv.exists() and wave_csv.exists()
    assert len(angle_csv.read_text().splitlines()) == 182
    assert len(wave_csv.read_text().splitlines()) == 242
    data = np.load(outdir / "euv_scan.npz")
    assert data["reflectivity_s"][0] > 0.7


def test_cli_control_writes_error_csv(tmp_path):
    outdir = tmp_path / "control"
    code = main([
        "--module", "control", "--distance", "10mm",
        "--control-dt", "1e-5", "--no-plots", "--quiet",
        "--outdir", str(outdir),
    ])
    assert code == 0
    csv = outdir / "control_error.csv"
    assert csv.exists()
    table = np.loadtxt(csv, delimiter=",", skiprows=1)
    assert table.ndim == 2 and table.shape[1] == 6
    assert np.max(np.abs(table[:, 3])) < 1.0


def test_cli_all_generates_all_figures(tmp_path):
    outdir = tmp_path / "all"
    code = main([
        "--module", "all", "--target", "line", "--width", "100nm",
        "--grid", "128", "--no-opc", "--distance", "20mm",
        "--control-dt", "1e-5", "--quiet", "--outdir", str(outdir),
    ])
    assert code == 0
    for name in ("lithography_2d.png", "target_vs_resist.png", "aerial_3d.png",
                 "euv_reflectivity.png", "control_error.png", "overview.png"):
        path = outdir / name
        assert path.exists()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_space_target_runs_opc(tmp_path):
    outdir = tmp_path / "space"
    code = main([
        "--module", "litho", "--target", "space", "--width", "100nm",
        "--grid", "128", "--no-plots", "--quiet", "--outdir", str(outdir),
    ])
    assert code == 0
    resist = np.load(outdir / "resist.npy")
    assert measure_cd(resist, 2.0, "space") == pytest.approx(100.0, abs=1.5)


def test_cli_bad_length_returns_error_code(tmp_path):
    code = main([
        "--module", "litho", "--width", "not-a-length", "--grid", "64",
        "--no-plots", "--quiet", "--outdir", str(tmp_path),
    ])
    assert code == 2
