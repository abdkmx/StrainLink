"""Dilation angle of shear bands, checked against bands with a known dilation (SYNTHETIC)."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from strainlink.bands.profiles import Window, dilation_series, export_profiles
from strainlink.strain import compute_strain
from strainlink.synth.wall import WallExperiment, preset

SPACING = 5.0
PSI = 12.0
UNTIL = 30.0


def test_slope_of_opening_against_slip_gives_the_angle():
    slip = np.arange(0, 40.0)
    opening = np.where(slip <= 20, slip * np.tan(np.radians(PSI)), 20 * np.tan(np.radians(PSI)))
    psi, half = dilation_series(slip, opening, min_slip_mm=1.0)
    assert psi[5:20] == pytest.approx(PSI, abs=1e-6)       # dilating
    assert psi[25:] == pytest.approx(0.0, abs=1e-6)        # critical state, once the 5-photo window has passed
    assert np.all(half[5:20] < 1e-6)                       # exact data: no spread
    contracting, _ = dilation_series(slip, -opening, min_slip_mm=1.0)
    assert contracting[10] == pytest.approx(-PSI, abs=1e-6)


def test_straight_band_dilation_is_exact(tmp_path):
    """A straight band whose sides separate at PSI while dilating, then slide parallel."""
    from test_band_profiles import HALF_WIDTH

    x, z = np.meshgrid(np.arange(0, 600 + 1e-9, SPACING), np.arange(400, -100 - 1e-9, -SPACING))
    t = np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])
    n = np.array([-t[1], t[0]])
    step = np.tanh((x * n[0] + z * n[1]) / HALF_WIDTH) / 2
    pushes = np.arange(0, 41.0)
    along = pushes.copy()
    away = np.minimum(pushes, 20) * np.tan(np.radians(PSI))
    ux = np.array([step * (a * t[0] + o * n[0]) for a, o in zip(along, away)])
    uz = np.array([step * (a * t[1] + o * n[1]) for a, o in zip(along, away)])
    gamma = np.array([compute_strain(u, w, SPACING, -SPACING, 5).gamma_max for u, w in zip(ux, uz)])
    np.savez_compressed(tmp_path / "fields.npz", x_mm=x, z_mm=z, gamma=gamma, ux=ux, uz=uz, push_mm=pushes)
    band = {"name": "B", "label": "zone", "points": (np.linspace(0, 500, 60)[:, None] * t).tolist(),
            "width_mm": 35.0, "flags": []}
    (tmp_path / "bands.json").write_text(json.dumps([[]] + [[band]] * 40))
    export_profiles(tmp_path, Window(resolution_mm=20.0, subset_mm=21.0, strain_window_points=5, grid_spacing_mm=SPACING))
    table = pd.read_csv(tmp_path / "band_profiles_summary.csv")
    mean = table[table.station == "mean"].set_index("push_mm")
    assert mean.loc[5:19, "dilation_deg"].to_numpy() == pytest.approx(PSI, abs=0.1)
    assert mean.loc[25:, "dilation_deg"].to_numpy() == pytest.approx(0.0, abs=0.1)


def _exact_wall_test(folder):
    """A dilating band-1 (no secondary bands), with the exact displacement field (no images)."""
    spec = dataclasses.replace(preset("medium"), secondary=(), dilation_deg=PSI, dilation_until_mm=UNTIL)
    test = WallExperiment(spec)
    x, z = np.meshgrid(np.arange(0, 900 + 1e-9, SPACING), np.arange(390, -150 - 1e-9, -SPACING))
    pushes = np.arange(0, 61.0, 1.0)
    ux, uz, gamma, bands = [], [], [], []
    for d in pushes:
        u, w = test.displacement(x, z, d)
        ux.append(u), uz.append(w)
        gamma.append(compute_strain(u, w, SPACING, -SPACING, 5).gamma_max if d else np.zeros_like(u))
        truth = test.truth(d)
        bands.append([{"name": "band-1", "label": "primary", "points": b.centreline.round(3).tolist(),
                       "width_mm": b.width_mm, "flags": []} for b in truth.bands if b.name == "band-1"])
    np.savez_compressed(folder / "fields.npz", x_mm=x, z_mm=z, gamma=np.array(gamma), ux=np.array(ux),
                        uz=np.array(uz), push_mm=pushes)
    (folder / "bands.json").write_text(json.dumps(bands))
    export_profiles(folder, Window(resolution_mm=20.0, subset_mm=21.0, strain_window_points=5, grid_spacing_mm=SPACING))
    return spec, pd.read_csv(folder / "band_profiles_summary.csv")


def test_dilation_of_a_band_with_known_dilation(tmp_path):
    spec, table = _exact_wall_test(tmp_path)
    # Stations away from the wall. Next to the wall the generator turns the movement horizontal,
    # and along the curve its smoothed flow direction departs from the band by up to ~1.5 deg,
    # so the dilation there is not exactly the set value; the tolerance covers that.
    band = table[(table.band == "band-1") & (table.station != "mean")]
    away = band[band.s_mm >= 250]
    dilating = away[(away.push_mm >= 20) & (away.push_mm <= UNTIL - 1)]
    critical = away[away.push_mm >= UNTIL + 5]
    assert dilating.dilation_deg.median() == pytest.approx(PSI, abs=1.0)
    assert (dilating.dilation_deg - PSI).abs().max() < 2.0
    assert critical.dilation_deg.median() == pytest.approx(0.0, abs=0.5)
    # Overall (secant) angle: total opening over total slip, which falls once dilation stops.
    end = away[away.push_mm == 60]
    expected = np.degrees(np.arctan2(*spec.slip_components(60.0)[::-1]))
    assert end.jump_angle_deg.median() == pytest.approx(expected, abs=1.0)
