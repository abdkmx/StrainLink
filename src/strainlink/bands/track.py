"""Following shear bands through a whole test.

Per-frame detections become band *tracks*: the same physical band
identified in every frame, with its measurements as series against wall
displacement. The primary band (band-1) is unique per frame. Other bands
are matched frame to frame by label and position: the shorter of the two
centrelines must lie along the longer one, so a band that grows (or is
only partly detected in one frame) is still the same band. A band missed
in a few frames (it hovered at the detection threshold) resumes its
track, and tracks of one band seen in separate stretches of the test are
joined. A band's onset is the first wall displacement from which it is
detected in ONSET_CONFIRM_FRAMES consecutive frames, so a single
spurious detection cannot set an onset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .detect import DetectedBand, FrameBands, _polyline_length

# Consecutive frames a band must be seen in before its onset is confirmed.
ONSET_CONFIRM_FRAMES = 2
# Bands in two frames are the same band if the shorter centreline lies within
# this many band widths of the longer one (median distance).
MATCH_WIDTHS = 2.0
# A band missed in up to this many frames in a row continues its track. On real
# photos a band near the detection threshold flickers in and out; without this
# every miss started a "new" zone (67 zones for one band on an 801-photo test).
MAX_GAP_FRAMES = 5


@dataclass
class BandTrack:
    name: str
    label: str
    frames: list[int] = field(default_factory=list)          # frame indices where seen
    delta_mm: list[float] = field(default_factory=list)
    bands: list[DetectedBand] = field(default_factory=list)

    @property
    def onset_mm(self) -> float:
        """First wall displacement of a confirmed (consecutive) detection run; NaN if none."""
        run = 1
        for k in range(1, len(self.frames)):
            run = run + 1 if self.frames[k] == self.frames[k - 1] + 1 else 1
            if run >= ONSET_CONFIRM_FRAMES:
                return self.delta_mm[k - ONSET_CONFIRM_FRAMES + 1]
        return self.delta_mm[0] if ONSET_CONFIRM_FRAMES <= 1 and self.delta_mm else float("nan")

    def series(self, attribute: str) -> np.ndarray:
        return np.array([getattr(b, attribute) for b in self.bands], dtype=float)


@dataclass
class PrimaryHistory:
    """band-1 measurements against wall displacement (NaN where not measurable)."""

    delta_mm: np.ndarray
    detected: np.ndarray
    developed_length_mm: np.ndarray
    tip_x_mm: np.ndarray
    tip_z_mm: np.ndarray
    lift_off_deg: np.ndarray
    lift_off_sigma_deg: np.ndarray
    length_mm: np.ndarray
    area_mm2: np.ndarray
    heave_mm: np.ndarray
    width_mm: np.ndarray
    reached_surface: np.ndarray
    surface_confirmed: np.ndarray   # reached, with the band traced right up to the top of the data
    shape: list[str]
    needs_review: np.ndarray

    @property
    def onset_mm(self) -> float:
        return _confirmed_onset(self.delta_mm, self.detected)

    @property
    def surface_reached_mm(self) -> float:
        return _confirmed_onset(self.delta_mm, self.reached_surface)

    @property
    def surface_reached_range_mm(self) -> tuple[float, float]:
        """Earliest and latest push at which band-1 can have reached the surface.

        From the first photo where the tip enters the unresolvable top zone,
        to the first photo where it is confirmed at the top of the data (or
        the end of the test, if it never is).
        """
        first = self.surface_reached_mm
        if not np.isfinite(first):
            return float("nan"), float("nan")
        confirmed = _confirmed_onset(self.delta_mm, self.surface_confirmed)
        return first, confirmed if np.isfinite(confirmed) else float(self.delta_mm[-1])


@dataclass
class TestBands:
    primary: PrimaryHistory
    tracks: list[BandTrack]

    def by_label(self, label: str) -> list[BandTrack]:
        return [t for t in self.tracks if t.label == label]


def _confirmed_onset(delta: np.ndarray, flags: np.ndarray) -> float:
    run = 0
    for k, ok in enumerate(flags):
        run = run + 1 if ok else 0
        if run >= ONSET_CONFIRM_FRAMES:
            return float(delta[k - ONSET_CONFIRM_FRAMES + 1])
    return float("nan")


def overlap_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Median distance (mm) from the shorter centreline to the longer one.

    Measured from the shorter line because a growing band's new part lies
    beyond its old one: the old line lies along the new, not the reverse.
    """
    short, long_ = (a, b) if _polyline_length(a) <= _polyline_length(b) else (b, a)
    return float(np.median(cKDTree(long_).query(short)[0]))


def _same_band(a: DetectedBand, b: DetectedBand) -> bool:
    return overlap_distance(a.points, b.points) <= MATCH_WIDTHS * max(a.width_mm, b.width_mm)


def track(frames: list[FrameBands], delta_mm: list[float] | np.ndarray) -> TestBands:
    """Link per-frame detections (ordered by wall displacement) into band tracks."""
    delta = np.asarray(delta_mm, dtype=float)
    if len(frames) != len(delta):
        raise ValueError("one wall displacement per frame is required")
    return TestBands(primary=_primary_history(frames, delta), tracks=_secondary_tracks(frames, delta))


def _primary_history(frames: list[FrameBands], delta: np.ndarray) -> PrimaryHistory:
    n = len(frames)
    nan = np.full(n, np.nan)
    columns = {k: nan.copy() for k in (
        "developed_length_mm", "tip_x_mm", "tip_z_mm", "lift_off_deg", "lift_off_sigma_deg",
        "length_mm", "area_mm2", "heave_mm", "width_mm")}
    detected = np.zeros(n, dtype=bool)
    reached = np.zeros(n, dtype=bool)
    confirmed = np.zeros(n, dtype=bool)
    review = np.zeros(n, dtype=bool)
    shapes = [""] * n
    for k, frame in enumerate(frames):
        review[k] = frame.needs_review
        band = next((b for b in frame.bands if b.label == "primary"), None)
        if band is None or frame.primary is None:
            continue
        p = frame.primary
        detected[k] = True
        reached[k] = band.reached_end
        confirmed[k] = band.reached_end and "surface-reach-unconfirmed" not in p.flags
        shapes[k] = p.shape.label + ("?" if p.shape.ambiguous else "")
        columns["developed_length_mm"][k] = p.developed_length_mm
        columns["tip_x_mm"][k], columns["tip_z_mm"][k] = band.tip
        columns["lift_off_deg"][k] = p.lift_off_deg
        columns["lift_off_sigma_deg"][k] = p.lift_off_sigma_deg
        columns["length_mm"][k] = p.length_mm
        columns["area_mm2"][k] = p.area_mm2
        columns["heave_mm"][k] = p.heave_mm
        columns["width_mm"][k] = band.width_mm
    return PrimaryHistory(delta_mm=delta, detected=detected, reached_surface=reached, surface_confirmed=confirmed,
                          shape=shapes, needs_review=review, **columns)


def _secondary_tracks(frames: list[FrameBands], delta: np.ndarray) -> list[BandTrack]:
    tracks = _merge_split_tracks(_link(frames, delta))
    prefixes = {"radial": "R", "intermediate": "I", "wall-interface": "W", "unattached": "U", "zone": "Z"}
    counters: dict[str, int] = {}
    for t in sorted(tracks, key=lambda t: t.frames[0]):
        counters[t.label] = counters.get(t.label, 0) + 1
        t.name = f"{prefixes[t.label]}{counters[t.label]}"
    return sorted(tracks, key=lambda t: t.frames[0])


def _link(frames: list[FrameBands], delta: np.ndarray) -> list[BandTrack]:
    """Frame-to-frame linking: each band joins the nearest open track of its label (longest bands first)."""
    tracks: list[BandTrack] = []
    for k, frame in enumerate(frames):
        claimed: set[int] = set()
        for band in sorted((b for b in frame.bands if b.label != "primary"), key=lambda b: -b.length_mm):
            best = None
            for t_index, t in enumerate(tracks):
                if t_index in claimed or t.label != band.label or t.frames[-1] < k - 1 - MAX_GAP_FRAMES:
                    continue
                last = t.bands[-1]
                if _same_band(band, last):
                    d = overlap_distance(band.points, last.points)
                    if best is None or d < best[0]:
                        best = (d, t_index)
            if best is None:
                tracks.append(BandTrack(name="", label=band.label))
                t_index = len(tracks) - 1
            else:
                t_index = best[1]
            claimed.add(t_index)
            t = tracks[t_index]
            t.frames.append(k)
            t.delta_mm.append(float(delta[k]))
            t.bands.append(band)
    return tracks


def _merge_split_tracks(tracks: list[BandTrack]) -> list[BandTrack]:
    """Join tracks that are one band seen in separate stretches of the test.

    Two tracks are one band when they never appear in the same frame and their
    longest centrelines lie along each other. Tracks that coexist are distinct
    bands (or distinct pieces of one), so they are never joined.
    """
    tracks = list(tracks)
    joined = True
    while joined:
        joined = False
        for i, a in enumerate(tracks):
            for j in range(i + 1, len(tracks)):
                b = tracks[j]
                if a.label != b.label or set(a.frames) & set(b.frames):
                    continue
                if _same_band(max(a.bands, key=lambda x: x.length_mm), max(b.bands, key=lambda x: x.length_mm)):
                    order = np.argsort(a.frames + b.frames, kind="stable")
                    a.frames = [(a.frames + b.frames)[m] for m in order]
                    a.delta_mm = [(a.delta_mm + b.delta_mm)[m] for m in order]
                    a.bands = [(a.bands + b.bands)[m] for m in order]
                    del tracks[j]
                    joined = True
                    break
            if joined:
                break
    return tracks
