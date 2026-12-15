"""Failure-zone geometry: the four numbers papers tabulate for a soil wedge.

For a zone that runs from one side of the object to its top surface (the
backfill behind a retaining wall, a slope, the soil beside a footing),
papers describe the affected wedge by (e.g. Xu et al. 2024, Acta
Geotechnica 19:7893, Table 6):

    alpha1  inclination of the zone to the horizontal where it leaves the side
            (for a wall: at the base of the wall)
    alpha2  inclination of the zone to the horizontal where it meets the top surface
    L       length of the affected zone along the top surface, from the side
            to where the zone comes out
    A       area enclosed by the side, the top surface and the zone

Each is measured for two boundaries of the wedge:
- the failure line, the centre of the band (the slip surface): alpha1,
  alpha2, L and A;
- the affected zone, the soil that moves with the wall. It reaches to the
  band's outer edge, where the soil stops moving. This is what papers
  outline on their strain or displacement contours as the "affected
  region" or "mobilized soil mass". The edge is where the strain across
  the band falls to half its peak above the background, the same
  half-maximum that defines the band's width. L and A are reported for it
  too.

The side and the top surface are the object's own outline (the measured
area), so a sloping surface needs no input. Coordinates are the reference
(first-photo) grid in mm, z up. Angles are measured away from the side the
zone starts at, positive upwards.

A band fades as it nears a free surface (the soil there moves as a block),
so its sharp part often stops short of it. The ridge it leaves (still above
the detection threshold) is followed first, and only the remaining gap is
bridged by a straight line in the band's final direction; the length of
that gap is reported and sets the uncertainty of the exit point.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from ..bands.detect import (END_FIT_WIDTHS, HOOK_ANGLE_DEG, LIFT_OFF_SIGMA_LIMIT_DEG, MIN_SNR,
                            DetectedBand, _polygon_area,
                            _trim_hooks)
from ..bands.ridges import fill_missing
from ..bands.shape import STRAIGHT_TOLERANCE_MM, lift_off_angle

# A zone starts at a side when its end is within this many band widths of the side.
SIDE_ATTACH_WIDTHS = 2.0
# The straight bridge from the end of the traced ridge to the top surface may be at most this
# many band widths long; further than that the exit point would be a guess, so nothing is measured.
MAX_EXIT_GAP_WIDTHS = 4.0
# Near a free surface the band's strain profile is cut off by the surface, and every strain value is
# also spread over the measurement's own window (DIC subset + strain fit), so the ridge drifts towards
# the surface. The band is trusted only deeper than this many band widths PLUS that resolution length
# (`resolution_mm` in measure()); above it the line continues straight in the band's resolved direction.
RESOLVED_DEPTH_WIDTHS = 1.0
# Ridge following moves on by this fraction of a band width per step and looks for the peak only
# as far to either side as a band can turn: HOOK_ANGLE_DEG per band width (its radius of curvature
# cannot be below ~2 widths at its resolution).
FOLLOW_STEP_WIDTHS = 0.5
# Sampling across the path when looking for the peak (grid steps).
FOLLOW_SAMPLE_GRID = 0.25
# Ray-marching step for the bridge, in grid steps.
MARCH_STEP_GRID = 0.25
# The top surface read off the grid is a staircase; it is smoothed over this many grid steps
# (Gaussian sigma) before its length is taken, or the steps would add to L.
SURFACE_SMOOTHING_GRID = 2.0
# alpha1's dependence on the straightness tolerance is checked at these multiples of it.
STRAIGHT_TOLERANCE_FACTORS = (0.5, 2.0)
# A band that curves evenly from the side: its tangent there comes from a parabola fitted over the
# straight stretch, used only when the parabola's tangent over the first half of the stretch agrees
# with it within their noise or this tolerance (constant curvature). A band that is straight and then
# bends (the parabola would misread the bend) keeps the stretch's mean direction.
CURVED_START_TOLERANCE_DEG = 0.5
# 95% coverage factor for the 1-sigma angle uncertainties.
COVERAGE_95 = 1.96
# The band's outer edge is where the strain across it falls to this fraction of its peak above
# the background (half maximum, as for the band width). The edge is also found at the CHECK level;
# the difference is how much the affected zone depends on where its edge is drawn, and goes into
# its uncertainty.
EDGE_LEVEL = 0.5
EDGE_LEVEL_CHECK = 0.25
# The edge is looked for out to this many band widths from the centre line; the peak is the
# highest strain within half a band width of it.
EDGE_SEARCH_WIDTHS = 3.0
# An edge further than this many band widths from the centre line is not this band's edge.
EDGE_MAX_WIDTHS = 1.0
# Edge offsets are smoothed along the band over about this many band widths (median), so single
# noisy profiles do not make the edge ragged.
EDGE_SMOOTH_WIDTHS = 1.0


@dataclass
class FailureZoneGeometry:
    zone: str
    photo: int                    # 1-based photo the geometry was measured in
    side: str                     # "left" or "right": the side the zone starts at (the wall)
    alpha1_deg: float
    alpha1_u95_deg: float
    alpha1_span_mm: float         # length of the straight stretch from the side alpha1 is measured over
    alpha2_deg: float
    alpha2_u95_deg: float
    length_mm: float              # L, along the top surface
    length_u95_mm: float
    horizontal_mm: float          # L projected on the horizontal
    area_mm2: float               # A, with the zone at its centreline
    area_u95_mm2: float
    surface_slope_deg: float      # top surface between the side and the exit (rising away from the side > 0)
    exit_gap_mm: float            # straight bridge from the traced ridge to the surface
    faint_mm: float               # part of the line followed along the faint ridge
    band_width_mm: float
    start_mm: list[float]         # where the zone leaves the side (x, z)
    exit_mm: list[float]          # where it meets the top surface (x, z)
    line_mm: list[list[float]]    # the measured failure line, start to exit
    # The affected zone: to the band's outer edge (where the soil stops moving).
    affected_length_mm: float     # L along the top surface, side to where the outer edge comes out
    affected_length_u95_mm: float
    affected_area_mm2: float      # A enclosed by the side, the top surface and the outer edge
    affected_area_u95_mm2: float
    edge_offset_mm: float         # median distance from the centre line to the outer edge
    affected_exit_mm: list[float]
    affected_edge_mm: list[list[float]]
    flags: list[str] = field(default_factory=list)
    photos_used: list[int] = field(default_factory=list)   # photos the numbers are the median of

    def as_dict(self) -> dict:
        return asdict(self)


# Values combined over several photos, each with its 95% uncertainty.
_WITH_U95 = (("alpha1_deg", "alpha1_u95_deg"), ("alpha2_deg", "alpha2_u95_deg"), ("length_mm", "length_u95_mm"),
             ("area_mm2", "area_u95_mm2"), ("affected_length_mm", "affected_length_u95_mm"),
             ("affected_area_mm2", "affected_area_u95_mm2"))
_MEDIAN_ONLY = ("alpha1_span_mm", "horizontal_mm", "surface_slope_deg", "exit_gap_mm", "faint_mm", "band_width_mm",
                "edge_offset_mm")


def combine(per_photo: list[FailureZoneGeometry]) -> FailureZoneGeometry:
    """One result from the same zone measured in several photos of the final state.

    Each number is the median over the photos. Its 95% uncertainty combines the typical
    single-photo uncertainty with the photo-to-photo scatter (1.96 standard deviations).
    Measuring one photo can look precise and still jump by several degrees in the next one,
    because the strain near a free surface is noisy. The line drawn on the map is the last
    photo's.
    """
    last = per_photo[-1]
    if len(per_photo) == 1:
        return FailureZoneGeometry(**{**asdict(last), "photos_used": [last.photo]})
    values = {}
    for name, u_name in _WITH_U95:
        v = np.array([getattr(g, name) for g in per_photo], dtype=float)
        u = np.array([getattr(g, u_name) for g in per_photo], dtype=float)
        values[name] = float(np.median(v))
        values[u_name] = float(np.hypot(np.median(u), COVERAGE_95 * np.std(v, ddof=1)))
    for name in _MEDIAN_ONLY:
        values[name] = float(np.median([getattr(g, name) for g in per_photo]))
    flags = [f for f in last.flags if not f.endswith("-uncertain")]
    for angle in ("alpha1", "alpha2"):
        if values[f"{angle}_u95_deg"] / COVERAGE_95 > LIFT_OFF_SIGMA_LIMIT_DEG:
            flags.append(f"{angle}-uncertain")
    return FailureZoneGeometry(**{**asdict(last), **values, "flags": flags,
                                  "photos_used": [g.photo for g in per_photo]})


@dataclass
class _Outline:
    """The measured area's outline on a regular grid, mirrored so the zone's side is on the left."""
    xc: np.ndarray        # column positions (mm, increasing)
    top: np.ndarray       # top surface z per column (NaN: no data in that column)
    zr: np.ndarray        # row positions (mm, increasing)
    left: np.ndarray      # leftmost x per row (NaN: no data in that row)
    spacing: float

    def top_at(self, x: float) -> float:
        ok = np.isfinite(self.top)
        return float(np.interp(x, self.xc[ok], self.top[ok], left=np.nan, right=np.nan))

    def side_at(self, z: float) -> float:
        ok = np.isfinite(self.left)
        return float(np.interp(z, self.zr[ok], self.left[ok], left=np.nan, right=np.nan))


def _outline(x: np.ndarray, z: np.ndarray, inside: np.ndarray, mirror: bool) -> _Outline:
    xs = -x[0, ::-1] if mirror else x[0]
    mask = inside[:, ::-1] if mirror else inside
    zs, rows = z[:, 0], np.arange(z.shape[0])
    order = np.argsort(zs)
    top = np.array([zs[mask[:, c]].max() if mask[:, c].any() else np.nan for c in range(mask.shape[1])])
    left = np.array([xs[mask[r]].min() if mask[r].any() else np.nan for r in rows])
    return _Outline(xc=xs, top=top, zr=zs[order], left=left[order], spacing=float(abs(xs[1] - xs[0])))


def _side_gap(outline: _Outline, p: np.ndarray) -> float:
    edge = outline.side_at(p[1])
    return p[0] - edge if np.isfinite(edge) else np.inf


def _top_gap(outline: _Outline, p: np.ndarray) -> float:
    top = outline.top_at(p[0])
    return top - p[1] if np.isfinite(top) else np.inf


def _arc(points: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])


def _rotate(direction: np.ndarray, degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([c * direction[0] - s * direction[1], s * direction[0] + c * direction[1]])


def _bridge(outline: _Outline, start: np.ndarray, direction: np.ndarray, max_mm: float) -> np.ndarray | None:
    """Straight line from start in `direction` up to the top surface (None if too far)."""
    step = MARCH_STEP_GRID * outline.spacing
    for travelled in np.arange(step, max_mm + step, step):
        p = start + travelled * direction
        gap = _top_gap(outline, p)
        if not np.isfinite(gap):
            return None   # left the measured area sideways
        if gap <= 0:
            return p
    return None


def _direction(line: np.ndarray, fit_mm: float) -> np.ndarray:
    """Unit direction of travel over the line's last fit_mm (orthogonal regression)."""
    s = _arc(line)
    tail = line[s >= s[-1] - fit_mm]
    if len(tail) < 2:
        tail = line[-2:]
    direction = np.linalg.svd(tail - tail.mean(axis=0), full_matrices=False)[2][0]
    return direction if np.dot(direction, tail[-1] - tail[0]) >= 0 else -direction


def _peak(offsets: np.ndarray, values: np.ndarray) -> float | None:
    """Sub-sample position of the largest value (parabola through it and its neighbours)."""
    if not np.isfinite(values).any():
        return None
    k = int(np.nanargmax(values))
    if 0 < k < len(values) - 1 and np.all(np.isfinite(values[k - 1:k + 2])):
        a, b, c = values[k - 1:k + 2]
        curvature = a - 2 * b + c
        if curvature < 0:
            return float(offsets[k] + 0.5 * (a - c) / curvature * (offsets[1] - offsets[0]))
    return float(offsets[k])


def _follow_ridge(line: np.ndarray, sample, outline: _Outline, width: float, floor: float,
                  resolved_depth: float) -> np.ndarray:
    """Points of the strain ridge beyond the line's end, down to the resolved depth below the surface.

    Each step moves on along the band's current direction and takes the strain peak across the
    path, within the band's possible turn; it stops where the peak's contrast over its
    surroundings falls below `floor` (the band has faded into noise).
    """
    step = FOLLOW_STEP_WIDTHS * width
    reach = step * np.tan(np.radians(HOOK_ANGLE_DEG * FOLLOW_STEP_WIDTHS))
    offsets = np.arange(-reach, reach + 1e-9, FOLLOW_SAMPLE_GRID * outline.spacing)
    profile = np.arange(-width, width + 1e-9, 0.5 * outline.spacing)
    found = [line[-1]]
    longest = np.ptp(outline.xc) + np.ptp(outline.zr)
    while len(found) * step < longest and _top_gap(outline, found[-1]) > resolved_depth:
        d = _direction(np.vstack([line, found[1:]]) if len(found) > 1 else line, END_FIT_WIDTHS * width)
        n = np.array([-d[1], d[0]])
        ahead = found[-1] + step * d
        offset = _peak(offsets, sample(ahead + offsets[:, None] * n))
        if offset is None:
            break
        best = ahead + offset * n
        across = sample(best + profile[:, None] * n)
        if not np.isfinite(across).any() or float(sample(best[None])[0]) - np.nanmin(across) < floor:
            break
        found.append(best)
    return np.array(found[1:]).reshape(-1, 2)


def _straight_stretch_mm(line: np.ndarray, tolerance_mm: float) -> float:
    """Length of the longest stretch from the line's start lying within tolerance_mm of its own straight line."""
    s = _arc(line)
    best = float(s[min(2, len(s) - 1)])
    for k in range(3, len(line) + 1):
        piece = line[:k]
        centre = piece.mean(axis=0)
        normal = np.linalg.svd(piece - centre, full_matrices=False)[2][1]
        if np.max(np.abs((piece - centre) @ normal)) <= tolerance_mm:
            best = float(s[k - 1])
    return best


def _parabola_tangent(line: np.ndarray, span: float) -> tuple[float, float]:
    """Direction (deg) at the line's start of a parabola fitted to its first `span` mm, and its 1-sigma."""
    s = _arc(line)
    seg = line[s <= span]
    if len(seg) < 5:
        return np.nan, np.inf
    chord = seg[-1] - seg[0]
    d = chord / np.linalg.norm(chord)
    n = np.array([-d[1], d[0]])
    u, v = (seg - seg[0]) @ d, (seg - seg[0]) @ n
    design = np.column_stack([np.ones_like(u), u, u * u])
    coef = np.linalg.lstsq(design, v, rcond=None)[0]
    residual = v - design @ coef
    cov = (residual @ residual / max(len(u) - 3, 1)) * np.linalg.pinv(design.T @ design)
    slope = coef[1] + 2.0 * coef[2] * u[0]
    angle = np.degrees(np.arctan2(d[1], d[0]) + np.arctan(slope))
    return float(angle), float(np.degrees(np.sqrt(max(cov[1, 1], 0.0)) / (1.0 + slope * slope)))


def _start_angle(line: np.ndarray, min_span_mm: float, width: float) -> tuple[float, float, float]:
    """alpha1: direction of the zone's first straight stretch from the side, its 95% uncertainty, and the stretch length.

    "The inclination at the base of the wall" depends on the stretch it is measured over: the
    first band width or so can be bent by friction against the side, and a short span then
    reads the bend, not the band. The band's own first straight stretch (practical straightness,
    the same tolerance as the shape classifier) is a span set by the band itself. The 95%
    uncertainty combines the scatter about the line, the change when the tolerance is halved or
    doubled (how much the answer depends on that choice) and the band's turn within the stretch.
    """
    def angle(tolerance: float) -> tuple[float, float, float]:
        span = max(_straight_stretch_mm(line, tolerance), min_span_mm)
        a, sigma = lift_off_angle(line, span, width)
        return a, sigma, span

    alpha, sigma, span = angle(STRAIGHT_TOLERANCE_MM)
    others = [angle(STRAIGHT_TOLERANCE_MM * f)[0] for f in STRAIGHT_TOLERANCE_FACTORS]
    definition = max(abs(a - alpha) for a in others)
    # A band curving gently within its "straight" stretch: the mean direction then differs from the
    # tangent at the side by about half the turn over the stretch, which is the difference between
    # the directions of its two halves (zero for a straight band).
    s = _arc(line)
    first, _ = lift_off_angle(line, 0.5 * span, width)
    second_half = line[(s >= 0.5 * span) & (s <= span)]
    second, _ = lift_off_angle(second_half, 0.5 * span, width) if len(second_half) >= 3 else (first, 0.0)
    turning = abs(second - first)
    u95 = float(np.sqrt((COVERAGE_95 * np.nan_to_num(sigma, nan=np.inf)) ** 2 + definition ** 2 + turning ** 2))
    # Evenly curving from the side: the mean direction of the stretch lags the tangent at the side by
    # about half the turn, so take the parabola's tangent there instead.
    full, sigma_full = _parabola_tangent(line, span)
    half, sigma_half = _parabola_tangent(line, 0.5 * span)
    if np.isfinite(full) and np.isfinite(half):
        agree = max(CURVED_START_TOLERANCE_DEG, COVERAGE_95 * float(np.hypot(sigma_full, sigma_half)))
        if abs(full - half) <= agree:
            return full, float(np.hypot(COVERAGE_95 * sigma_full, abs(full - half))), span
    return alpha, u95, span


def _normals_away(line: np.ndarray, smooth_mm: float = 0.0) -> np.ndarray:
    """Unit normals pointing away from the wedge (below the line, which runs from the side to the top).

    The traced centre line zigzags by a grid step or so; its direction is smoothed over smooth_mm
    first, or the normals would swing from point to point and cross each other."""
    if smooth_mm > 0 and len(line) > 2:
        step = float(np.median(np.diff(_arc(line)))) or 1.0
        line = gaussian_filter1d(line, smooth_mm / step, axis=0, mode="nearest")
    t = np.gradient(line, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
    return np.column_stack([t[:, 1], -t[:, 0]])


def _edge_offsets(line: np.ndarray, sample, width: float, spacing: float, level: float) -> tuple[np.ndarray, bool]:
    """Distance from each centre-line point to where the strain outside the band falls to `level`
    of its peak above the background. Returns the offsets and whether any profile was measured."""
    normals = _normals_away(line, EDGE_SMOOTH_WIDTHS * width)
    s = np.arange(0.0, EDGE_SEARCH_WIDTHS * width, FOLLOW_SAMPLE_GRID * spacing)
    centre = s <= 0.5 * width
    offsets = np.full(len(line), np.nan)
    for i, (p, n) in enumerate(zip(line, normals)):
        profile = sample(p + s[:, None] * n)
        if not np.isfinite(profile[centre]).any():
            continue
        top = int(np.nanargmax(np.where(centre, profile, -np.inf)))
        peak, background = profile[top], np.nanmin(profile[top:])
        if not np.isfinite(background) or peak <= background:
            continue
        target = background + level * (peak - background)
        below = np.flatnonzero(profile[top:] < target)
        if not len(below):
            continue
        j = top + int(below[0])
        # linear interpolation between the last sample above the level and the first below it
        f = (profile[j - 1] - target) / (profile[j - 1] - profile[j])
        offset = s[j - 1] + f * (s[j] - s[j - 1])
        # The half-maximum edge of one band lies about half a width from its centre; much further
        # out the profile has run into another ridge or a broad tail, not this band's edge.
        if offset <= EDGE_MAX_WIDTHS * width:
            offsets[i] = offset
    found = np.isfinite(offsets)
    if not found.any():
        return np.full(len(line), 0.5 * width), False
    arc = _arc(line)
    offsets = np.interp(arc, arc[found], offsets[found])
    step = float(np.median(np.diff(arc))) if len(arc) > 1 else 1.0
    half = max(int(round(0.5 * EDGE_SMOOTH_WIDTHS * width / max(step, 1e-9))), 0)
    smooth = np.array([np.median(offsets[max(0, i - half):i + half + 1]) for i in range(len(offsets))])
    return smooth, True


def _cut_at_surface(outline: _Outline, line: np.ndarray) -> np.ndarray:
    """The line up to (and including) its first point at the top surface."""
    tol = 0.5 * outline.spacing
    for i, p in enumerate(line):
        if _top_gap(outline, p) <= tol:
            return line[:i + 1]
    return line


def _surface_path(outline: _Outline, x_from: float, x_to: float) -> np.ndarray:
    ok = np.isfinite(outline.top)
    smooth = gaussian_filter1d(outline.top[ok], SURFACE_SMOOTHING_GRID, mode="nearest")
    xs = outline.xc[ok]
    inner = (xs > x_from) & (xs < x_to)
    xp = np.concatenate([[x_from], xs[inner], [x_to]])
    return np.column_stack([xp, np.interp(xp, xs, smooth)])


def _zone_area(outline: _Outline, corner: np.ndarray, boundary: np.ndarray) -> tuple[float, float, np.ndarray]:
    """L and A of the wedge between the side, the top surface and `boundary` (side -> surface)."""
    surface = _surface_path(outline, float(corner[0]), float(boundary[-1, 0]))
    rows = (outline.zr < corner[1]) & (outline.zr > boundary[0, 1]) & np.isfinite(outline.left)
    side = np.column_stack([outline.left[rows], outline.zr[rows]])[::-1]
    return float(_arc(surface)[-1]), float(_polygon_area(np.vstack([boundary, surface[::-1][1:], side]))), surface


def _affected_zone(outline: _Outline, corner: np.ndarray, traced: np.ndarray, end_direction: np.ndarray,
                   sample, width: float, level: float):
    """The band's outer edge (offset from the traced centre line), carried to the surface in the band's
    final direction and to the side horizontally; with its L and A. None if it never reaches the surface."""
    offsets, measured = _edge_offsets(traced, sample, width, outline.spacing, level)
    edge = traced + _normals_away(traced, EDGE_SMOOTH_WIDTHS * width) * offsets[:, None]
    end = _bridge(outline, edge[-1], end_direction, (MAX_EXIT_GAP_WIDTHS + EDGE_SEARCH_WIDTHS) * width)
    if end is None:
        return None
    edge = _cut_at_surface(outline, np.vstack([edge, end]))
    edge = np.vstack([[outline.side_at(edge[0, 1]), edge[0, 1]], edge])
    if not np.isfinite(edge[0, 0]):
        return None
    length, area, _ = _zone_area(outline, corner, edge)
    return length, area, edge, float(np.median(offsets)), measured


def _orient(band: DetectedBand, x: np.ndarray, z: np.ndarray, inside: np.ndarray):
    """The zone's full line oriented side -> top (in mirrored coordinates if it starts on the right)."""
    line = np.vstack([band.faint_start[::-1].reshape(-1, 2), band.points, band.faint_end.reshape(-1, 2)])
    own = np.zeros(len(line), dtype=bool)
    own[len(band.faint_start):len(band.faint_start) + len(band.points)] = True
    best = None
    for mirror in (False, True):
        outline = _outline(x, z, inside, mirror)
        pts = line * [-1.0, 1.0] if mirror else line
        for forward in (True, False):
            oriented, flags = (pts, own) if forward else (pts[::-1], own[::-1])
            cost = _side_gap(outline, oriented[0]) + max(_top_gap(outline, oriented[-1]), 0.0)
            if best is None or cost < best[0]:
                best = (cost, mirror, outline, oriented, flags)
    return best[1:]


def _sampler(gamma: np.ndarray, x: np.ndarray, z: np.ndarray, inside: np.ndarray, mirror: bool):
    """Bilinear strain at points given in the (possibly mirrored) frame; NaN outside the measured area."""
    filled = fill_missing(np.where(inside, gamma, np.nan))
    x0, dx, z0, dz = x[0, 0], x[0, 1] - x[0, 0], z[0, 0], z[1, 0] - z[0, 0]
    sign = -1.0 if mirror else 1.0

    def sample(points: np.ndarray) -> np.ndarray:
        coords = np.stack([(points[:, 1] - z0) / dz, (sign * points[:, 0] - x0) / dx])
        values = map_coordinates(filled, coords, order=1, mode="nearest")
        within = map_coordinates(inside.astype(float), coords, order=0, mode="constant", cval=0.0) > 0
        return np.where(within, values, np.nan)
    return sample


def measure(band: DetectedBand, zone: str, photo: int, x: np.ndarray, z: np.ndarray, inside: np.ndarray,
            gamma: np.ndarray, gamma_noise: float, resolution_mm: float = 0.0) -> tuple[FailureZoneGeometry | None, str]:
    """Geometry of one zone, or (None, reason) when it does not run from a side to the top surface.

    gamma (the max shear strain of that photo) and its noise are used to follow the band's ridge
    where it is too faint for the band detector. resolution_mm is how far one strain value reaches
    (half the DIC subset plus half the strain-fit window, in mm); 0 for an exact field.
    """
    width = band.width_mm
    mirror, outline, line, own = _orient(band, x, z, inside)
    if _side_gap(outline, line[0]) > max(SIDE_ATTACH_WIDTHS * width, 2.0 * outline.spacing):
        return None, "the main zone does not start at a side of the measured area"
    # The side runs up from the zone's start to the top corner; the free surface starts there. Data
    # beside the side (e.g. soil under a raised wall's base) has a "top" that is not the surface.
    above = (outline.zr > line[0, 1]) & np.isfinite(outline.left)
    if not above.any():
        return None, "the main zone starts at the top of the measured area"
    corner = np.array([outline.left[above][-1], outline.zr[above][-1]])
    outline.top[outline.xc < corner[0] - 1e-9] = np.nan

    # Where the ridge meets the surface it can curl along it: trim curled ends, stop at the surface.
    kept = _trim_hooks(line, width)
    line, own = line[kept], own[kept]
    traced = _cut_at_surface(outline, line)
    own = own[:len(traced)]
    flags: list[str] = []
    sample = _sampler(gamma, x, z, inside, mirror)
    resolved_depth = RESOLVED_DEPTH_WIDTHS * width + resolution_mm
    if _top_gap(outline, traced[-1]) > resolved_depth:
        more = _follow_ridge(traced, sample, outline, width, MIN_SNR * gamma_noise, resolved_depth)
        traced = _cut_at_surface(outline, np.vstack([traced, more]))
        own = np.concatenate([own, np.zeros(len(traced) - len(own), dtype=bool)])
    # Within the unresolved layer below the surface the strain profile is cut off on one side, so
    # the ridge drifts towards the surface: the line is kept only down to that layer's top, and
    # the rest of the way it continues straight in the band's resolved direction.
    deep = np.array([_top_gap(outline, p) for p in traced]) > resolved_depth
    if not deep[-1] and deep.any():
        enter = int(np.flatnonzero(deep)[-1]) + 1
        traced, own = traced[:enter + 1], own[:enter + 1]
    elif deep[-1] and _top_gap(outline, traced[-1]) > resolved_depth + 0.5 * width:
        flags.append("exit-extrapolated")   # the band faded into noise before the surface
    fit = END_FIT_WIDTHS * width
    end_direction = _direction(traced, fit)
    end = _bridge(outline, traced[-1], end_direction, MAX_EXIT_GAP_WIDTHS * width)
    if end is None:
        return None, f"the main zone stops more than {MAX_EXIT_GAP_WIDTHS:g} band widths short of the top surface"
    exit_gap = float(np.hypot(*(end - traced[-1])))
    measured = np.vstack([traced, end])
    # Traced length outside the band's own (sharp) points: segments with a faint end.
    seg = np.hypot(*np.diff(traced, axis=0).T)
    faint = float(seg[~(own[:-1] & own[1:])].sum()) if len(seg) else 0.0
    start = np.array([outline.side_at(measured[0, 1]), measured[0, 1]])
    measured = np.vstack([start, measured])   # from the side itself
    exit_point = measured[-1]

    alpha1, u95_1, straight = _start_angle(measured, fit, width)
    sigma1 = u95_1 / COVERAGE_95
    # alpha2: the band's resolved direction where it reaches the surface layer (the straight
    # continuation adds no information). Travelling back, mirrored, the zone descends: hence minus.
    back, sigma2 = lift_off_angle(traced[::-1] * [-1.0, 1.0], fit, width)
    alpha2 = -back
    for name, sigma in (("alpha1", sigma1), ("alpha2", sigma2)):
        if not np.isfinite(sigma) or sigma > LIFT_OFF_SIGMA_LIMIT_DEG:
            flags.append(f"{name}-uncertain")

    # Top surface from the side's top corner to the exit; then the side back down to the start.
    length, area, surface = _zone_area(outline, corner, measured)
    horizontal = float(exit_point[0] - corner[0])
    slope = float(np.degrees(np.arctan2(surface[-1, 1] - surface[0, 1], horizontal))) if horizontal > 0 else np.nan

    # The exit lies somewhere across the band's width; a bridged exit also moves with the bridge's
    # direction, so the bridge is redrawn at the 95% limits of alpha2 and the exits compared.
    spread = 0.0
    if exit_gap > 0 and np.isfinite(sigma2):
        for turn in (-COVERAGE_95 * sigma2, COVERAGE_95 * sigma2):
            other = _bridge(outline, traced[-1], _rotate(end_direction, turn), 2.0 * MAX_EXIT_GAP_WIDTHS * width)
            moved = (abs(float(_arc(_surface_path(outline, float(corner[0]), float(other[0])))[-1]) - length)
                     if other is not None else np.inf)
            spread = max(spread, moved)
    exit_u = float(np.hypot(0.5 * width, spread))
    if not np.isfinite(exit_u):
        flags.append("exit-unbounded")
    # The failure surface may lie anywhere within the band: the boundary moves by up to half a
    # band width along the whole line.
    area_u = 0.5 * width * float(_arc(measured)[-1])

    # The affected zone, to the band's outer edge. Its uncertainty: where the edge is drawn (half vs
    # quarter maximum), the exit's dependence on the continuation's direction (as for L above), and
    # the edge's position to within one grid step along the whole boundary.
    affected = _affected_zone(outline, corner, traced, end_direction, sample, width, EDGE_LEVEL)
    check = _affected_zone(outline, corner, traced, end_direction, sample, width, EDGE_LEVEL_CHECK)
    if affected is None:
        return None, "the outer edge of the main zone does not reach the top surface"
    a_length, a_area, a_edge, edge_offset, edge_measured = affected
    if not edge_measured:
        flags.append("edge-assumed")
    d_length = abs(check[0] - a_length) if check is not None else np.inf
    d_area = abs(check[1] - a_area) if check is not None else np.inf
    a_length_u = float(np.hypot(d_length, spread))
    a_area_u = float(np.hypot(d_area, outline.spacing * float(_arc(a_edge)[-1])))
    unmirror = np.array([-1.0, 1.0]) if mirror else np.ones(2)
    return FailureZoneGeometry(
        zone=zone, photo=photo, side="right" if mirror else "left",
        alpha1_deg=float(alpha1), alpha1_u95_deg=float(u95_1), alpha1_span_mm=float(straight),
        alpha2_deg=float(alpha2), alpha2_u95_deg=float(COVERAGE_95 * sigma2),
        length_mm=length, length_u95_mm=exit_u, horizontal_mm=horizontal,
        area_mm2=float(area), area_u95_mm2=float(area_u), surface_slope_deg=slope,
        exit_gap_mm=exit_gap, faint_mm=faint, band_width_mm=width,
        start_mm=(start * unmirror).tolist(), exit_mm=(exit_point * unmirror).tolist(),
        line_mm=np.round(measured * unmirror, 2).tolist(),
        affected_length_mm=a_length, affected_length_u95_mm=a_length_u, affected_area_mm2=a_area,
        affected_area_u95_mm2=a_area_u, edge_offset_mm=edge_offset,
        affected_exit_mm=(a_edge[-1] * unmirror).tolist(),
        affected_edge_mm=np.round(a_edge * unmirror, 2).tolist(), flags=flags), ""
