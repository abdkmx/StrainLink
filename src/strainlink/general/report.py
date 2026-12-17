"""The shareable HTML report for any test (kind "general")."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import __version__
from ..report import INK, STYLE, _num, _png, _style_axes, accuracy_section, findings_section, profile_section
from .events import MODE_NAMES

MODE_COLOURS = {"opening": "#e8590c", "shear": "#7048e8", "mixed": "#1098ad", "": INK}


def _last(values):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return finite[-1] if finite else None


def _series_figure(per_photo: pd.DataFrame, axis_label: str, columns: list[str], title: str) -> str | None:
    columns = [c for c in columns if c in per_photo and per_photo[c].notna().sum() > 1]
    if not columns:
        return None
    fig, axes = plt.subplots(len(columns), 1, figsize=(8.5, 1.6 * len(columns) + 0.6), sharex=True, squeeze=False)
    for ax, column in zip(axes[:, 0], columns):
        ax.plot(per_photo[axis_label], per_photo[column], color=INK, lw=1.4)
        ax.set_ylabel(column, fontsize=8)
        _style_axes(ax)
    axes[-1, 0].set_xlabel(axis_label, fontsize=9)
    axes[0, 0].set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    return _png(fig)


def _strain_maps(results_dir: Path, summary: dict) -> list[tuple[str, str]]:
    fields = np.load(results_dir / "fields.npz")
    bands = json.loads((results_dir / "bands.json").read_text(encoding="utf-8"))
    axis = fields["push_mm"]
    x, z, gamma = fields["x_mm"], fields["z_mm"], fields["gamma"]
    unit = summary["axis"]["unit"]
    moments = [(e["label"], int(np.nanargmin(np.abs(axis - e["push_mm"]))))
               for e in summary["correlation"]["events"] if e["key"].endswith((".onset", ".peak", ".drop"))]
    moments.append(("End of test", len(axis) - 1))
    vmax = float(np.nanpercentile(gamma[-1], 99)) if np.isfinite(gamma[-1]).any() else 1.0
    seen, figures = set(), []
    for title, k in moments:
        if k in seen:
            continue
        seen.add(k)
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        ax.pcolormesh(x, z, gamma[k], cmap="magma_r", vmin=0, vmax=vmax, shading="auto")
        for b in bands[k]:
            pts = np.array(b["points"], dtype=float)
            colour = MODE_COLOURS.get(b.get("mode", ""), INK)
            ax.plot(pts[:, 0], pts[:, 1], color=colour, lw=1.6)
            ax.text(pts[-1, 0], pts[-1, 1], " " + b["name"], fontsize=7, color=colour)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)", fontsize=8)
        ax.set_ylabel("z (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
        figures.append((f"{title} — photo {k + 1} ({axis[k]:.3g} {unit})", _png(fig)))
    return figures


def _geometry_section(results_dir: Path, summary: dict) -> str:
    """alpha1, alpha2, L and A of the main zone, with a map of what was measured."""
    g = summary.get("failure_zone")
    if not g:
        return ""
    if not g.get("measured"):
        return ("<h2>Failure-zone geometry</h2><p class=\"meta\">Not measured: "
                f"{html.escape(g.get('reason', ''))}. α1, α2, L and A are measured for a zone that runs from one side "
                "of the measured area to its top surface (e.g. the backfill behind a retaining wall).</p>")
    k = g["photo"] - 1
    fields = np.load(results_dir / "fields.npz")
    x, z, gamma = fields["x_mm"], fields["z_mm"], fields["gamma"][k]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    vmax = float(np.nanpercentile(gamma, 99)) if np.isfinite(gamma).any() else 1.0
    ax.pcolormesh(x, z, gamma, cmap="magma_r", vmin=0, vmax=vmax, shading="auto")
    line = np.array(g["line_mm"], dtype=float)
    traced = line[:-1] if g["exit_gap_mm"] > 0 else line
    ax.plot(traced[:, 0], traced[:, 1], color="#1098ad", lw=2.2, label="failure line (centre of the band)")
    if g["exit_gap_mm"] > 0:
        ax.plot(line[-2:, 0], line[-2:, 1], color="#1098ad", lw=2.2, ls=":", label="continued straight to the surface")
    if g.get("affected_edge_mm"):
        edge = np.array(g["affected_edge_mm"], dtype=float)
        ax.plot(edge[:, 0], edge[:, 1], color="#2f9e44", lw=1.8, ls="--", label="affected zone (outer edge of the band)")
    for point, name in ((g["start_mm"], "start"), (g["exit_mm"], "exit")):
        ax.plot(*point, "o", color="#1098ad", ms=6)
        ax.annotate(name, point, textcoords="offset points", xytext=(6, 6), fontsize=8, color="#1098ad")
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)", fontsize=8)
    ax.set_ylabel("z (mm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="lower right")
    figure = _png(fig)
    rows = [
        ("α1 — inclination where the zone leaves the side", f"{g['alpha1_deg']:.1f}° ± {g['alpha1_u95_deg']:.1f}°"
                                                              f" (over its first {g.get('alpha1_span_mm', float('nan')):.0f} mm)"),
        ("α2 — inclination where it meets the top surface", f"{g['alpha2_deg']:.1f}° ± {g['alpha2_u95_deg']:.1f}°"),
        ("L — affected zone, along the top surface to the band's outer edge",
         f"{g['affected_length_mm']:.0f} ± {g['affected_length_u95_mm']:.0f} mm"),
        ("A — affected zone, to the band's outer edge",
         f"{g['affected_area_mm2'] / 1e4:.1f} ± {g['affected_area_u95_mm2'] / 1e4:.1f} × 10⁴ mm²"),
        ("L — to the failure line (centre of the band)", f"{g['length_mm']:.0f} ± {g['length_u95_mm']:.0f} mm"
                                                          f" ({g['horizontal_mm']:.0f} mm horizontally)"),
        ("A — to the failure line", f"{g['area_mm2'] / 1e4:.1f} ± {g['area_u95_mm2'] / 1e4:.1f} × 10⁴ mm²"),
        ("Top surface slope (side to exit)", f"{g['surface_slope_deg']:.1f}°"),
        ("Band width / centre line to outer edge", f"{g['band_width_mm']:.0f} mm / {g.get('edge_offset_mm', float('nan')):.0f} mm"),
        ("Followed along the faint ridge / continued straight", f"{g['faint_mm']:.0f} mm / {g['exit_gap_mm']:.0f} mm"),
    ]
    table = "".join(f"<tr><td>{html.escape(a)}</td><td><b>{html.escape(b)}</b></td></tr>" for a, b in rows)
    used = g.get("photos_used") or [g["photo"]]
    photos = f"photos {used[0]}–{used[-1]}" if len(used) > 1 else f"photo {g['photo']}"
    return f"""<h2>Failure-zone geometry — {html.escape(g['zone'])}, {photos}</h2>
<table class="geometry">{table}</table>
<figure><img src="data:image/png;base64,{figure}"><figcaption>Shear strain γmax in photo {g['photo']}, with the failure line and the affected zone's outer edge.</figcaption></figure>
<p class="meta">The four numbers papers report for a soil wedge (e.g. Xu et al. 2024, Table 6), for the main zone at the end of the test,
which starts at the {html.escape(g['side'])} side. Each number is the median over the last {len(used)} photo(s) (the last 5% of the test),
and its ± includes how much it changes from photo to photo. Two boundaries are measured: the failure line (the centre of the band, the
slip surface) and the affected zone (the soil that moves, out to the band's outer edge where the strain falls to half its peak; papers
usually outline this region on their contour plots). Angles are to the horizontal, positive rising away from that side: α1 over the
band's first straight stretch from the side ({g.get('alpha1_span_mm', float('nan')):.0f} mm here, straight within 5 mm), α2 over the last two band
widths before the surface layer the strain cannot resolve. L follows the top surface from the side's
top corner to where the zone comes out; A is enclosed by the side, the top surface and the boundary (centre line or outer edge). ± are 95%: the angles
from the scatter of the centre line (α1 also from halving or doubling the straightness tolerance and from the band's turn within the
stretch, so a band curving right from the side gets a wide range); L from where across the band the zone comes out and, if the band was continued to the surface,
from that continuation's direction; A from where across the band's width the failure surface lies;
for the affected zone, L and A also from drawing its edge at a quarter instead of half of the peak strain. Positions are on the first photo
(reference) grid. The side is assumed to be the wall or loading face: check this on the map.</p>"""


def build_general(results_dir: Path, summary: dict) -> Path:
    per_photo = pd.read_csv(results_dir / "per_photo.csv")
    axis = summary["axis"]
    zones = summary.get("zones", [])
    cards = [
        ("Photos analysed", str(summary["frames"]), f"{summary['area']['points']} measurement points"),
        ("Object size", f"{summary['area']['size_mm'][0]:.1f} × {summary['area']['size_mm'][1]:.1f} mm", "measured area"),
        ("Peak shear strain γmax", _num(_last(per_photo.get("peak shear strain γmax", [])), 4), "end of test (99th percentile)"),
        ("Localisation zones", str(len(zones)),
         ", ".join(f"{z['name']} ({MODE_NAMES.get(z['mode'], 'zone')})" for z in zones) or "none found"),
    ]
    if summary.get("unconfirmed_detections"):
        cards[-1] = (cards[-1][0], cards[-1][1], cards[-1][2] + f" · {summary['unconfirmed_detections']} single-photo "
                     "detection(s) left out as noise")
    g = summary.get("failure_zone") or {}
    if g.get("measured"):
        cards += [("Failure zone α1 / α2", f"{g['alpha1_deg']:.1f}° / {g['alpha2_deg']:.1f}°",
                   f"± {g['alpha1_u95_deg']:.1f}° / ± {g['alpha2_u95_deg']:.1f}° (95%)"),
                  ("Affected zone L", f"{g['affected_length_mm']:.0f} mm",
                   f"± {g['affected_length_u95_mm']:.0f} mm along the top surface · failure line {g['length_mm']:.0f} mm"),
                  ("Affected zone A", f"{g['affected_area_mm2'] / 1e4:.1f} × 10⁴ mm²",
                   f"± {g['affected_area_u95_mm2'] / 1e4:.1f} · failure line {g['area_mm2'] / 1e4:.1f} × 10⁴ mm²")]
    for z in zones[:3]:
        cards.append((f"{z['name']} appears at", _num(z["onset"], 3, axis["unit"]), axis["name"]))
    sync = summary["sync"]
    if "clock_offset_s" in sync:
        cards.append(("Clock offset (logger − photos)", _num(sync["clock_offset_s"], 2, "s"),
                      f"± {_num(sync.get('offset_sigma_s'), 2)} s ({sync['source']})"))
    card_html = "".join(f'<div class="card"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div>'
                        f'<div class="s">{html.escape(s)}</div></div>' for k, v, s in cards)
    flags_html = "".join(f"<li>{html.escape(f)}</li>" for f in summary["flags"]) or "<li>Nothing flagged.</li>"
    sensors_png = _series_figure(per_photo, axis["label"], summary.get("sensor_columns", []), "Sensor records at each photo")
    object_png = _series_figure(per_photo, axis["label"],
                                ["strain εxx", "strain εzz", "peak shear strain γmax", "peak major strain ε1"]
                                + [c for c in summary.get("object_columns", []) if c.startswith("Z")],
                                "What the object does")
    maps = "".join(f'<figure><img src="data:image/png;base64,{png}"><figcaption>{html.escape(t)}</figcaption></figure>'
                   for t, png in _strain_maps(results_dir, summary))
    synthetic = ('<div class="synthetic">SYNTHETIC DATA — generated test with known answers, not a real experiment.</div>'
                 if summary.get("synthetic") else "")
    img = lambda png: f'<img src="data:image/png;base64,{png}">' if png else ""  # noqa: E731
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>{html.escape(summary['project'])} — StrainLink report</title>
<style>
{STYLE}
</style></head><body><main>
<h1>{html.escape(summary['project'])}</h1>
<div class="meta">StrainLink {html.escape(summary['version'])} · any-test mode · analysed {html.escape(summary['finished'])} · {summary['frames']} photos · {summary['seconds']:.0f} s</div>
{synthetic}
<h2>Key results</h2><div class="cards">{card_html}</div>
{accuracy_section(summary)}
<h2>Needs your review</h2><ul class="flags">{flags_html}</ul>
<h2>Findings (correlation engine)</h2>
<p class="meta">Graded by the strength of the evidence. Every statement is computed from the data; open “Evidence and method” for the numbers.</p>
{findings_section(summary["correlation"]["findings"])}
{_geometry_section(results_dir, summary)}
<h2>Over the test</h2>{img(object_png)}{img(sensors_png)}
<h2>Shear strain and localisation zones at key moments</h2>
<p class="meta">Zone colours: orange = crack (the sides open), violet = shear band (the sides slide), teal = mixed.</p>
<div class="grid">{maps}</div>
{profile_section(results_dir)}
<h2>Methods</h2>
<p class="meta">The object is found automatically as the textured, in-focus area. Displacements by digital image correlation (IC-GN, ZNSSD,
incremental Lagrangian tracking); lost-correlation gaps refilled from the displacement on both sides; strains: Green–Lagrange components and
Hencky principal strains, γmax = ε1 − ε2; localisation zones by multi-scale ridge detection on γmax and tracked through the test (a zone may be missed in a few photos
and is still the same zone; only zones seen in consecutive photos are reported); a zone is a
crack or a shear band according to the displacement jump across it (opening vs slip); the object's strain is the median over the measured area.
Photos are matched to the logger by fitting the DIC stretch of the object to the logger displacement. Findings: event timing coincidences and
screening of frame-to-frame changes with an exact circular-shift permutation test and false-discovery control.</p>
<div class="foot">Generated by StrainLink {html.escape(__version__)}. Flags mark results that need an engineer's check.</div>
</main></body></html>"""
    out = results_dir / "report.html"
    out.write_text(page, encoding="utf-8")
    return out
