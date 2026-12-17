"""Profiles across a band, checked on an exact synthetic shear band (SYNTHETIC)."""

import json

import numpy as np
import pandas as pd
import pytest

from strainlink.bands.profiles import Window, export_profiles
from strainlink.strain import compute_strain

SPACING = 5.0
ANGLE_DEG = 30.0
HALF_WIDTH = 20.0      # a in u = (D/2) tanh(d / a)
SLIP = 6.0             # total slip across the band at the last photo (mm)
OPENING = 0.6          # total opening across the band at the last photo (mm)
LENGTH = 500.0


def _write_test(folder, lose_centre=False, slip=SLIP, opening=OPENING):
    x, z = np.meshgrid(np.arange(0, 600 + 1e-9, SPACING), np.arange(400, -100 - 1e-9, -SPACING))
    t = np.array([np.cos(np.radians(ANGLE_DEG)), np.sin(np.radians(ANGLE_DEG))])
    n = np.array([-t[1], t[0]])
    d = x * n[0] + z * n[1]                      # signed distance from the band through the origin
    shape = np.tanh(d / HALF_WIDTH) / 2
    photos = [0.0, 0.5, 1.0]
    ux, uz, gamma = [], [], []
    for f in photos:
        along, across = f * slip * shape, f * opening * shape
        u, w = along * t[0] + across * n[0], along * t[1] + across * n[1]
        g = compute_strain(u, w, SPACING, -SPACING, 5).gamma_max if f else np.zeros_like(u)
        if lose_centre and f == 1.0:
            # Lost correlation on the centreline stays a gap: no value is invented there.
            u = np.where(np.abs(d) < 3, np.nan, u)
        ux.append(u), uz.append(w), gamma.append(g)
    np.savez_compressed(folder / "fields.npz", x_mm=x, z_mm=z, gamma=np.array(gamma), ux=np.array(ux),
                        uz=np.array(uz), push_mm=np.array(photos) * 10)
    points = (np.linspace(0, LENGTH, 60)[:, None] * t[None, :]).round(3).tolist()
    band = {"name": "band-1", "label": "primary", "points": points, "width_mm": 1.76 * HALF_WIDTH, "flags": []}
    (folder / "bands.json").write_text(json.dumps([[], [band], [band]]))
    return Window(resolution_mm=15.0, subset_mm=21.0, strain_window_points=5, grid_spacing_mm=SPACING)


def _mean_row(folder, photo):
    summary = pd.read_csv(folder / "band_profiles_summary.csv")
    return summary[(summary.photo == photo) & (summary.station == "mean")].iloc[0]


def test_slip_opening_and_widths_match_the_exact_band(tmp_path):
    meta = export_profiles(tmp_path, _write_test(tmp_path))
    row = _mean_row(tmp_path, 2)
    # Outer parts of a tanh profile lie slightly inside its asymptotes (3 widths out, 70-100%).
    expected = SLIP * np.mean(np.tanh(np.linspace(0.7, 1.0, 50) * meta["bands"]["band-1"]["half_length_mm"] / HALF_WIDTH))
    assert row.slip_mm == pytest.approx(expected, rel=0.02)
    assert row.opening_mm == pytest.approx(OPENING * expected / SLIP, rel=0.05)
    # 10-90% of a tanh step spans 2 atanh(0.8) a; the displacement is sampled directly, so no smoothing.
    assert row.jump_width_10_90_mm == pytest.approx(2 * np.arctanh(0.8) * HALF_WIDTH, rel=0.05)
    assert row.jump_angle_deg == pytest.approx(np.degrees(np.arctan(OPENING / SLIP)), abs=0.5)
    # The strain peak is widened by the strain-fit window: the FWHM is at least the true sech^2 width.
    assert row.gamma_fwhm_mm >= 2 * np.arccosh(np.sqrt(2)) * HALF_WIDTH * 0.97
    # Half the slip at the half-way photo.
    assert _mean_row(tmp_path, 1).slip_mm == pytest.approx(0.5 * row.slip_mm, rel=0.02)


def test_files_stations_and_sign_convention(tmp_path):
    meta = export_profiles(tmp_path, _write_test(tmp_path))
    info = meta["bands"]["band-1"]
    assert info["station_spacing_mm"] == 50.0 and info["stations"] == 10
    data = np.load(tmp_path / "band_profiles.npz")
    along = data["band-1__u_along_mm"]
    assert along.shape[:2] == (3, 11)
    assert np.isnan(along[0]).all()                # no band in the first photo
    offsets = data["band-1__offsets_mm"]
    # Positive offsets (left of the band direction) move forwards along the band.
    assert np.nanmean(along[2, 5][offsets > 40]) > 0 > np.nanmean(along[2, 5][offsets < -40])
    long = pd.read_csv(tmp_path / "band_profiles.csv")
    assert set(long.columns) == {"photo", "push_mm", "band", "station", "offset_mm", "gamma", "u_along_mm", "u_across_mm"}
    assert meta["window"]["resolution_mm"] == 15.0


def test_lost_points_are_left_as_gaps(tmp_path):
    export_profiles(tmp_path, _write_test(tmp_path, lose_centre=True))
    along = np.load(tmp_path / "band_profiles.npz")["band-1__u_along_mm"]
    offsets = np.load(tmp_path / "band_profiles.npz")["band-1__offsets_mm"]
    assert np.isnan(along[2, 5][np.abs(offsets) < 2]).all()
    assert np.isfinite(along[2, 5][np.abs(offsets) > 20]).all()
    assert np.isfinite(_mean_row(tmp_path, 2).slip_mm)


def test_a_crack_is_measured_along_its_opening(tmp_path):
    export_profiles(tmp_path, _write_test(tmp_path, slip=0.0, opening=4.0))
    row = _mean_row(tmp_path, 2)
    assert row.jump_angle_deg == pytest.approx(90.0, abs=0.5)
    assert abs(row.slip_mm) < 0.01
    assert row.jump_width_10_90_mm == pytest.approx(2 * np.arctanh(0.8) * HALF_WIDTH, rel=0.05)
