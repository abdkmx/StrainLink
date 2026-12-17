"""Profiles across each band: shear strain and displacement against distance from the centreline.

A shear band has no sharp edge: the movement fades from the sliding material
into the still material around it. What a numerical model of localisation
can be checked against is the gradient across the band, so the full profiles
are exported, not only a width.

For every band and photo, profiles are sampled along the band's normal at
stations a fixed arc length apart, measured from the band's start (its
attachment end), so the same station is followed from photo to photo. Each
profile holds the maximum shear strain and the cumulative displacement split
into the part along the band (slip) and the part across it (opening).

Sign convention: the band runs from its start towards its tip; the normal
points to the left of that direction (90 degrees counter-clockwise in the
x-z plane). For a passive wall's main band, which runs from the wall toe up
to the surface, positive offsets are on the wedge side. Positions are in the
first photo's (reference) coordinates, the same as fields.npz.

Every value is the true field smoothed by the DIC measurement window (the
subset plus the strain-fit window). The window is written with the profiles
so a simulation can be smoothed the same way before comparison.

Two widths are reported per station, neither needing a band edge: the full
width at half the strain peak above the local background, and the distance
over which the displacement rises from 10% to 90% of its total jump across the
band (taken along the direction the two sides separate in).

For shear bands the dilation angle is reported through the test: how much the
sides move apart per unit of slip (incremental, with a 95% range), and the
overall angle from the total opening and slip.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

# Stations along a band: about this many over its longest extent in the test,
# rounded to a 1-2-5 spacing so positions are easy to quote.
TARGET_STATIONS = 10
# Profiles reach this many band widths (or DIC windows, whichever is larger) either side.
HALF_LENGTH_WIDTHS = 3.0
# Sample step across the band, as a fraction of the grid spacing.
SAMPLE_STEP_GRID = 0.5
# The jump across the band is the difference between the outer parts of the profile
# (beyond this fraction of its half-length) on the two sides.
OUTER_FRACTION = 0.7
# Below this many photos the long-format CSV holds every photo; above it, an even
# subset (the .npz file always holds all of them).
CSV_MAX_PHOTOS = 100
# The 10-90% slip width is only defined when the jump stands out from the scatter
# of the outer profile parts by this factor.
MIN_JUMP_TO_SCATTER = 3.0
# Dilation angle: from the change of opening against the change of slip over recent photos,
# taken over at least this many photos and this much new slip (in grid spacings), so a
# single noisy photo pair cannot set it.
DILATION_MIN_PHOTOS = 5
DILATION_MIN_SLIP_GRID = 0.2
# A zone whose jump is mostly opening is a crack; a dilation angle is not defined for it.
SHEAR_JUMP_MAX_DEG = 45.0
QUANTITIES = ("gamma", "u_along_mm", "u_across_mm")


@dataclass
class Window:
    """The DIC measurement window that smooths every measured profile."""
    resolution_mm: float      # half-width reached by one strain value: half subset + half strain window
    subset_mm: float          # full subset size
    strain_window_points: int
    grid_spacing_mm: float


def _nice_spacing(length_mm: float, minimum_mm: float) -> float:
    """The 1-2-5 value closest (on a log scale) to length / TARGET_STATIONS, but not below the minimum."""
    raw = max(length_mm / TARGET_STATIONS, minimum_mm)
    exponent = np.floor(np.log10(raw))
    candidates = [f * 10 ** e for e in (exponent - 1, exponent, exponent + 1) for f in (1.0, 2.0, 5.0)]
    candidates = [c for c in candidates if c >= minimum_mm]
    return float(min(candidates, key=lambda c: abs(np.log(c / raw))))


def _grid_affine(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Least-squares map from (x, z, 1) in mm to (row, col) grid coordinates."""
    rows, cols = np.indices(x.shape)
    ok = np.isfinite(x) & np.isfinite(z)
    design = np.column_stack([x[ok], z[ok], np.ones(ok.sum())])
    coef, *_ = np.linalg.lstsq(design, np.column_stack([rows[ok], cols[ok]]), rcond=None)
    return coef  # (3, 2)


def _arc_length(points: np.ndarray) -> np.ndarray:
    seg = np.hypot(*np.diff(points, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _stations(points: np.ndarray, spacing_mm: float, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions, unit tangents and arc lengths of the stations that lie on this band."""
    s = _arc_length(points)
    wanted = (np.arange(count) + 0.5) * spacing_mm
    wanted = np.where(wanted <= s[-1], wanted, np.nan)
    pos = np.column_stack([np.interp(wanted, s, points[:, 0]), np.interp(wanted, s, points[:, 1])])
    # Tangent from the chord over one station spacing, so grid-scale wiggles don't tilt the normal.
    half = 0.5 * spacing_mm
    ahead = np.column_stack([np.interp(wanted + half, s, points[:, 0]), np.interp(wanted + half, s, points[:, 1])])
    behind = np.column_stack([np.interp(wanted - half, s, points[:, 0]), np.interp(wanted - half, s, points[:, 1])])
    tangent = ahead - behind
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = tangent / np.where(norm > 0, norm, np.nan)
    pos[~np.isfinite(wanted)] = np.nan
    return pos, tangent, wanted


def _sample(field: np.ndarray, coef: np.ndarray, xz: np.ndarray) -> np.ndarray:
    """Linear interpolation of a grid field at mm positions. NaN off the grid, and wherever any
    of the four surrounding points is missing (lost correlation is left as a gap, not filled)."""
    shape = xz.shape[:-1]
    flat = xz.reshape(-1, 2)
    rc = np.column_stack([flat, np.ones(len(flat))]) @ coef
    finite = np.isfinite(rc).all(axis=1)
    rc = np.where(finite[:, None], rc, -1.0)
    have = np.isfinite(field)
    values = ndimage.map_coordinates(np.where(have, field, 0.0), [rc[:, 0], rc[:, 1]], order=1, mode="constant", cval=0.0)
    support = ndimage.map_coordinates(have.astype(float), [rc[:, 0], rc[:, 1]], order=1, mode="constant", cval=0.0)
    inside = (rc[:, 0] >= 0) & (rc[:, 0] <= field.shape[0] - 1) & (rc[:, 1] >= 0) & (rc[:, 1] <= field.shape[1] - 1)
    return np.where(finite & inside & (support > 0.999), values, np.nan).reshape(shape)


def _fwhm(offsets: np.ndarray, gamma: np.ndarray) -> float:
    """Full width at half the peak above the profile's own minimum (NaN if a side is cut off)."""
    if np.isfinite(gamma).sum() < 5:
        return np.nan
    # Peak searched within 2 grid steps of the centreline, so a neighbouring band can't capture it.
    centre = np.abs(offsets) <= 4 * abs(offsets[1] - offsets[0])
    if not np.isfinite(gamma[centre]).any():
        return np.nan
    k = int(np.flatnonzero(centre)[np.nanargmax(gamma[centre])])
    base = np.nanmin(gamma)
    half = base + 0.5 * (gamma[k] - base)
    if gamma[k] - base <= 0:
        return np.nan
    left = right = np.nan
    for step in (-1, 1):
        j = k
        while 0 <= j + step < len(gamma) and np.isfinite(gamma[j + step]) and gamma[j] > half:
            j += step
        if gamma[j] > half:
            return np.nan
        crossing = float(np.interp(half, [gamma[j], gamma[j - step]], [offsets[j], offsets[j - step]]))
        left, right = (crossing, right) if step < 0 else (left, crossing)
    return right - left


def _jump(offsets: np.ndarray, values: np.ndarray, half_length: float) -> tuple[float, float, float, float]:
    """Mean of the outer parts on each side, their difference, and the outer scatter."""
    outer = np.abs(offsets) >= OUTER_FRACTION * half_length
    neg, pos = values[outer & (offsets < 0)], values[outer & (offsets > 0)]
    if np.isfinite(neg).sum() < 2 or np.isfinite(pos).sum() < 2:
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = float(np.nanmean(neg)), float(np.nanmean(pos))
    scatter = float(np.sqrt(0.5 * (np.nanvar(neg) + np.nanvar(pos))))
    return lo, hi, hi - lo, scatter


def _width_10_90(offsets: np.ndarray, values: np.ndarray, lo: float, hi: float) -> float:
    """Distance over which the profile moves from 10% to 90% of the way between the two sides."""
    ok = np.isfinite(values)
    if ok.sum() < 5 or not np.isfinite(hi - lo) or hi == lo:
        return np.nan
    frac = (values[ok] - lo) / (hi - lo)
    x = offsets[ok]
    # Running extremes make the profile monotonic, so noise cannot add crossings.
    rising = np.maximum.accumulate(frac)
    falling = np.minimum.accumulate(frac[::-1])[::-1]
    mono = 0.5 * (rising + falling)
    if mono[0] > 0.1 or mono[-1] < 0.9:
        return np.nan
    a = float(np.interp(0.1, mono, x))
    b = float(np.interp(0.9, mono, x))
    return b - a


def _station_metrics(offsets, gamma, along, across, half_length) -> dict:
    lo_a, hi_a, slip, scatter_a = _jump(offsets, along, half_length)
    lo_c, hi_c, opening, scatter_c = _jump(offsets, across, half_length)
    jump = float(np.hypot(slip, opening))
    width = np.nan
    if np.isfinite(jump) and jump > 0:
        # The width is measured along the direction the two sides actually separate in, so it
        # is defined for a shear band (sliding), a crack (opening) and anything in between.
        e = np.array([slip, opening]) / jump
        moved = along * e[0] + across * e[1]
        scatter = float(np.hypot(scatter_a * e[0], scatter_c * e[1]))
        if jump >= MIN_JUMP_TO_SCATTER * max(scatter, 1e-12):
            width = _width_10_90(offsets, moved, lo_a * e[0] + lo_c * e[1], hi_a * e[0] + hi_c * e[1])
    step = offsets[1] - offsets[0]
    gradient = np.gradient(along, step)
    return {
        "gamma_peak": float(np.nanmax(gamma)) if np.isfinite(gamma).any() else np.nan,
        "gamma_fwhm_mm": _fwhm(offsets, gamma),
        "slip_mm": slip,
        "opening_mm": opening,
        "jump_angle_deg": float(np.degrees(np.arctan2(opening, abs(slip)))) if np.isfinite(jump) and jump > 0 else np.nan,
        "jump_width_10_90_mm": width,
        "max_slip_gradient": float(np.nanmax(np.abs(gradient))) if np.isfinite(gradient).any() else np.nan,
    }


def dilation_series(slip: np.ndarray, opening: np.ndarray, min_slip_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Incremental dilation angle (degrees) and its 95% half-range at each photo.

    tan(psi) = d(opening) / d(slip): the slope of opening against slip, fitted over the
    latest photos that add at least min_slip_mm of slip (and DILATION_MIN_PHOTOS photos).
    Positive = the band dilates (its sides move apart as they slide); negative = it contracts.
    """
    from scipy import stats

    n = len(slip)
    psi, half = np.full(n, np.nan), np.full(n, np.nan)
    ok = np.isfinite(slip) & np.isfinite(opening)
    for k in range(n):
        if not ok[k]:
            continue
        j = k
        while j > 0 and ok[j - 1] and (k - j + 1 < DILATION_MIN_PHOTOS or abs(slip[k] - slip[j]) < min_slip_mm):
            j -= 1
        x, y = np.abs(slip[j:k + 1]), opening[j:k + 1]
        if len(x) < DILATION_MIN_PHOTOS or np.ptp(x) < min_slip_mm:
            continue
        fit = stats.linregress(x, y)
        psi[k] = np.degrees(np.arctan(fit.slope))
        t = stats.t.ppf(0.975, len(x) - 2)
        spread = t * fit.stderr if np.isfinite(fit.stderr) else 0.0
        half[k] = 0.5 * np.degrees(np.arctan(fit.slope + spread) - np.arctan(fit.slope - spread))
    return psi, half


def _add_dilation(summary: pd.DataFrame, grid_spacing_mm: float) -> pd.DataFrame:
    """Dilation angle per band and station through the test (shear bands only)."""
    summary["dilation_deg"] = np.nan
    summary["dilation_ci95_deg"] = np.nan
    if summary.empty:
        return summary
    key = summary["station"].astype(str)
    for (band, station), rows in summary.groupby([summary["band"], key]):
        rows = rows.sort_values("photo")
        psi, half = dilation_series(rows["slip_mm"].to_numpy(float), rows["opening_mm"].to_numpy(float),
                                    DILATION_MIN_SLIP_GRID * grid_spacing_mm)
        crack = np.abs(rows["jump_angle_deg"].to_numpy(float)) > SHEAR_JUMP_MAX_DEG
        psi[crack], half[crack] = np.nan, np.nan
        summary.loc[rows.index, "dilation_deg"] = psi
        summary.loc[rows.index, "dilation_ci95_deg"] = half
    return summary


def export_profiles(results_dir: str | Path, window: Window) -> dict:
    """Write band_profiles.npz, band_profiles.csv, band_profiles_summary.csv and
    band_profiles.json into a finished results folder; return the json metadata."""
    results_dir = Path(results_dir)
    fields = np.load(results_dir / "fields.npz")
    bands = json.loads((results_dir / "bands.json").read_text(encoding="utf-8"))
    x, z = fields["x_mm"], fields["z_mm"]
    gamma, ux, uz = fields["gamma"], fields["ux"], fields["uz"]
    push = fields["push_mm"]
    n = gamma.shape[0]
    coef = _grid_affine(x, z)

    # Per band name: longest extent and median width over the test fix the stations and profile length.
    extents: dict[str, dict] = {}
    for frame in bands:
        for b in frame:
            pts = np.asarray(b["points"], dtype=float)
            if b.get("name") and len(pts) >= 2:
                e = extents.setdefault(b["name"], {"length": 0.0, "widths": [], "label": b.get("label", "")})
                e["length"] = max(e["length"], float(_arc_length(pts)[-1]))
                if b.get("width_mm") is not None and np.isfinite(b["width_mm"]):
                    e["widths"].append(float(b["width_mm"]))

    step = SAMPLE_STEP_GRID * window.grid_spacing_mm
    arrays: dict[str, np.ndarray] = {"push_mm": np.asarray(push, dtype=float)}
    summary_rows, meta_bands = [], {}
    for name, e in extents.items():
        width = float(np.median(e["widths"])) if e["widths"] else 2 * window.resolution_mm
        half_length = HALF_LENGTH_WIDTHS * max(width, window.resolution_mm)
        offsets = np.arange(-np.ceil(half_length / step), np.ceil(half_length / step) + 1) * step
        spacing = _nice_spacing(e["length"], minimum_mm=max(width, 2 * window.grid_spacing_mm))
        count = max(int(e["length"] // spacing), 1)
        # Stations 0..count-1, plus one more row: the mean profile along the whole band.
        shape = (n, count + 1, len(offsets))
        store = {q: np.full(shape, np.nan) for q in QUANTITIES}
        where = np.full((n, count, 2), np.nan)
        for k in range(n):
            band = next((b for b in bands[k] if b.get("name") == name), None) if k < len(bands) else None
            if band is None or len(band["points"]) < 2:
                continue
            pts = np.asarray(band["points"], dtype=float)
            pos, tangent, s = _stations(pts, spacing, count)
            normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
            xz = pos[:, None, :] + normal[:, None, :] * offsets[None, :, None]
            g = _sample(gamma[k], coef, xz)
            u = _sample(ux[k], coef, xz)
            w = _sample(uz[k], coef, xz)
            store["gamma"][k, :count] = g
            store["u_along_mm"][k, :count] = u * tangent[:, 0:1] + w * tangent[:, 1:2]
            store["u_across_mm"][k, :count] = u * normal[:, 0:1] + w * normal[:, 1:2]
            where[k] = pos
            for q in QUANTITIES:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # a column with no data stays NaN
                    present = np.isfinite(store[q][k, :count]).any(axis=1)
                    if present.any():
                        store[q][k, count] = np.nanmean(store[q][k, :count][present], axis=0)
            for i in range(count + 1):
                if not np.isfinite(store["gamma"][k, i]).any():
                    continue
                metrics = _station_metrics(offsets, store["gamma"][k, i], store["u_along_mm"][k, i],
                                           store["u_across_mm"][k, i], half_length)
                is_mean = i == count
                summary_rows.append({
                    "photo": k, "push_mm": float(push[k]), "band": name, "station": "mean" if is_mean else i,
                    "s_mm": np.nan if is_mean else float((i + 0.5) * spacing),
                    "x_mm": np.nan if is_mean else float(where[k, i, 0]),
                    "z_mm": np.nan if is_mean else float(where[k, i, 1]),
                    **metrics, "window_mm": window.resolution_mm,
                })
        key = name.replace("/", "_")
        arrays[f"{key}__offsets_mm"] = offsets
        arrays[f"{key}__station_s_mm"] = (np.arange(count) + 0.5) * spacing
        arrays[f"{key}__station_xz_mm"] = where
        for q in QUANTITIES:
            arrays[f"{key}__{q}"] = store[q]
        meta_bands[name] = {"label": e["label"], "stations": count, "station_spacing_mm": spacing,
                            "half_length_mm": float(offsets[-1]), "sample_step_mm": step,
                            "median_width_mm": width}

    np.savez_compressed(results_dir / "band_profiles.npz", **arrays)
    summary = _add_dilation(pd.DataFrame(summary_rows), window.grid_spacing_mm)
    summary.to_csv(results_dir / "band_profiles_summary.csv", index=False, float_format="%.6g")
    csv_photos = _csv_photos(n)
    _write_long_csv(results_dir / "band_profiles.csv", arrays, meta_bands, push, csv_photos)
    meta = {
        "window": {"resolution_mm": window.resolution_mm, "subset_mm": window.subset_mm,
                   "strain_window_points": window.strain_window_points, "grid_spacing_mm": window.grid_spacing_mm,
                   "note": "Each measured value is the true field smoothed over the subset and the strain-fit "
                           "window. Smooth a simulation the same way before comparing."},
        "conventions": {
            "offset": "distance from the centreline along the band normal (mm); the normal points to the left "
                      "of the band's direction (start to tip). For a passive wall's main band, positive = wedge side.",
            "u_along_mm": "cumulative displacement along the band (start to tip direction), mm",
            "u_across_mm": "cumulative displacement along the normal, mm (positive = towards positive offsets)",
            "gamma": "maximum shear strain (Hencky), dimensionless",
            "positions": "first-photo (reference) coordinates, same as fields.npz",
            "stations": "fixed arc lengths from the band start, so a station is followed through the test; "
                        "station 'mean' is the average of all stations on the band in that photo",
            "gamma_fwhm_mm": "full width at half the strain peak above the profile's minimum",
            "slip_mm, opening_mm": "difference between the outer parts of the profile on the two sides "
                                   "(beyond 70% of the profile half-length), along and across the band",
            "jump_angle_deg": "direction of the jump: 0 = pure sliding (shear band), 90 = pure opening (crack)",
            "jump_width_10_90_mm": "distance over which the displacement, taken along the jump direction, rises "
                                   "from 10% to 90% of the jump (only when the jump is at least 3x the scatter "
                                   "outside the band)",
            "dilation_deg": "incremental dilation angle psi of a shear band: tan(psi) = change of opening / change "
                            "of slip over the latest photos adding at least "
                            f"{DILATION_MIN_SLIP_GRID:g} grid spacings of slip (and {DILATION_MIN_PHOTOS} photos). "
                            "Positive = dilating, negative = contracting. Not given for cracks "
                            f"(jump more than {SHEAR_JUMP_MAX_DEG:g} deg from the band). jump_angle_deg is the overall "
                            "(secant) angle: total opening / total slip.",
            "dilation_ci95_deg": "95% half-range of dilation_deg from the scatter of the fit (random part only: on "
                                 "synthetic tests with a known angle the median was about 1 deg low)",
            "max_slip_gradient": "largest |d u_along / d offset| across the band (engineering shear strain)",
        },
        "bands": meta_bands,
        "csv_photos": csv_photos if len(csv_photos) < n else "all",
        "files": {"band_profiles.npz": "every photo, every station: <band>__gamma / __u_along_mm / __u_across_mm "
                                       "arrays of shape (photos, stations + 1 [mean], offsets)",
                  "band_profiles.csv": "the same in long format (one row per sample)",
                  "band_profiles_summary.csv": "per photo, band and station: widths, slip, opening"},
    }
    (results_dir / "band_profiles.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def _csv_photos(n: int) -> list[int]:
    if n <= CSV_MAX_PHOTOS:
        return list(range(n))
    return sorted(set(np.linspace(0, n - 1, CSV_MAX_PHOTOS).round().astype(int).tolist()))


def _write_long_csv(path: Path, arrays: dict, meta_bands: dict, push, photos: list[int]) -> None:
    frames = []
    for name, info in meta_bands.items():
        key = name.replace("/", "_")
        offsets = arrays[f"{key}__offsets_mm"]
        g, a, c = (arrays[f"{key}__{q}"] for q in QUANTITIES)
        count = info["stations"]
        labels = [str(i) for i in range(count)] + ["mean"]
        for k in photos:
            have = np.isfinite(g[k]).any(axis=1)
            for i in np.flatnonzero(have):
                frames.append(pd.DataFrame({
                    "photo": k, "push_mm": float(push[k]), "band": name, "station": labels[i],
                    "offset_mm": offsets, "gamma": g[k, i], "u_along_mm": a[k, i], "u_across_mm": c[k, i]}))
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["photo", "push_mm", "band", "station", "offset_mm", "gamma", "u_along_mm", "u_across_mm"])
    table.to_csv(path, index=False, float_format="%.6g")


def window_for_results(results_dir: str | Path, project: dict) -> Window:
    """The measurement window of an existing analysis, from its project settings and grid
    (for exporting profiles from results analysed before this export existed)."""
    from ..general import pipeline as general_pipeline
    from .. import pipeline as wall_pipeline

    results_dir = Path(results_dir)
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    defaults = general_pipeline if summary.get("kind") == "general" else wall_pipeline
    dic = project.get("dic", {})
    radius = int(dic.get("subset_radius_px", defaults.DEFAULT_SUBSET_RADIUS_PX))
    step_px = int(dic.get("step_px", defaults.DEFAULT_STEP_PX))
    points = int(dic.get("strain_window", defaults.DEFAULT_STRAIN_WINDOW))
    with np.load(results_dir / "fields.npz") as fields:
        x, z = fields["x_mm"], fields["z_mm"]
    spacing = float(np.nanmedian(np.hypot(np.diff(x, axis=1), np.diff(z, axis=1))))
    mm_per_px = spacing / step_px
    return Window(resolution_mm=radius * mm_per_px + (points // 2) * spacing,
                  subset_mm=(2 * radius + 1) * mm_per_px, strain_window_points=points, grid_spacing_mm=spacing)
