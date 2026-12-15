"""Zone tracking through a test and failure-zone geometry (alpha1, alpha2, L, A), on SYNTHETIC fields with known answers."""

import numpy as np
import pytest

from strainlink.bands import DetectionSettings, detect_bands
from strainlink.bands.detect import DetectedBand, FrameBands
from strainlink.bands.track import _secondary_tracks
from strainlink.general.geometry import combine, measure
from strainlink.general.pipeline import _confirmed_zones

SPACING = 5.0
SLOPE_DEG = -15.0          # top surface falls away from the side, as in a -15 deg backfill
SURFACE_AT_SIDE = 600.0
START = (0.0, 200.0)       # the zone leaves the side (the wall base) here
BAND_DEG = 20.0
BAND_SIGMA = 8.0           # Gaussian half-width of the strain band (mm)


def _band(points, width=20.0):
    points = np.asarray(points, float)
    return DetectedBand(name="", label="zone", points=points, width_mm=width, width_profile_mm=np.full(len(points), width),
                        peak_gamma=0.1, snr=50, reached_end=False)


def _frame(*bands):
    return FrameBands(bands=list(bands), primary=None, gamma_noise=1e-3, ridge_threshold=1.0)


def _line(x0, z0, x1, z1, n=40):
    return np.column_stack([np.linspace(x0, x1, n), np.linspace(z0, z1, n)])


# --- tracking ------------------------------------------------------------------

def test_a_growing_flickering_band_is_one_zone():
    """One band that grows and is missed in some photos (as on real photos near the threshold)."""
    frames, axis = [], []
    for k in range(40):
        seen = k % 4 != 3                     # missed in every fourth photo
        frames.append(_frame(_band(_line(0, 100, 100 + 10 * k, 140 + 4 * k))) if seen else _frame())
        axis.append(float(k))
    tracks = _confirmed_zones(_secondary_tracks(frames, np.array(axis)))
    assert len(tracks) == 1
    assert tracks[0].name == "Z1" and tracks[0].onset_mm == 0.0
    assert len(tracks[0].frames) == 30


def test_one_band_seen_in_two_stretches_is_joined_and_distinct_bands_stay_apart():
    a, b = _line(0, 100, 300, 200), _line(0, 400, 300, 300)    # two bands, far apart, coexisting
    frames = [_frame(_band(a), _band(b)) for _ in range(5)] + [_frame(_band(b)) for _ in range(10)] \
        + [_frame(_band(a), _band(b)) for _ in range(5)]
    tracks = _confirmed_zones(_secondary_tracks(frames, np.arange(len(frames), dtype=float)))
    assert len(tracks) == 2
    assert sorted(len(t.frames) for t in tracks) == [10, 20]


def test_single_photo_detections_are_not_zones():
    frames = [_frame(_band(_line(0, 100 + 50 * k, 200, 150 + 50 * k))) for k in range(6)]   # a new place each photo
    detections = _secondary_tracks(frames, np.arange(6, dtype=float))
    assert len(detections) == 6
    assert _confirmed_zones(detections) == []


# --- geometry ------------------------------------------------------------------

def _wedge_test(fade: bool):
    """A straight band at BAND_DEG from the side, in an object with a sloping top. Known alpha1, alpha2, L, A."""
    x, z = np.meshgrid(np.arange(0, 1000.1, SPACING), np.arange(800, -0.1, -SPACING))
    tan_s, tan_b = np.tan(np.radians(SLOPE_DEG)), np.tan(np.radians(BAND_DEG))
    top = SURFACE_AT_SIDE + tan_s * x
    inside = z <= top
    # Distance from the band's line z = z0 + tan_b * x.
    distance = (z - START[1] - tan_b * x) * np.cos(np.radians(BAND_DEG))
    exit_x = (SURFACE_AT_SIDE - START[1]) / (tan_b - tan_s)
    # The band fades over its last stretch before the surface (as real bands do near a free surface).
    strength = np.clip((exit_x - x) / (0.45 * exit_x), 0.25, 1.0) if fade else np.ones_like(x)
    gamma = np.where(inside, 0.002 + 0.3 * strength * np.exp(-0.5 * (distance / BAND_SIGMA) ** 2), np.nan)
    gamma += np.random.default_rng(3).normal(0, 2e-4, gamma.shape)
    exit_z = START[1] + tan_b * exit_x
    # The affected zone reaches the band's outer edge: half maximum of the Gaussian profile, i.e. the
    # same line moved away from the wedge by sigma * sqrt(2 ln 2), normal to the band.
    edge = BAND_SIGMA * np.sqrt(2 * np.log(2))
    z_side = START[1] - edge / np.cos(np.radians(BAND_DEG))
    edge_x = (SURFACE_AT_SIDE - z_side) / (tan_b - tan_s)
    answers = {"alpha": BAND_DEG, "length": exit_x / np.cos(np.radians(SLOPE_DEG)),
               "area": 0.5 * (SURFACE_AT_SIDE - START[1]) * exit_x, "exit": (exit_x, exit_z),
               "edge": edge, "affected_length": edge_x / np.cos(np.radians(SLOPE_DEG)),
               "affected_area": 0.5 * (SURFACE_AT_SIDE - z_side) * edge_x}
    return x, z, gamma, inside, answers


def _measure(fade: bool):
    x, z, gamma, inside, answers = _wedge_test(fade)
    size = min(np.ptp(x[inside]), np.ptp(z[inside]))
    det = DetectionSettings(min_width_mm=2 * SPACING, max_width_mm=0.25 * size, min_length_mm=0.1 * size,
                            attach_tolerance_mm=0.0)
    found = detect_bands(gamma, x, z, None, det)
    band = max(found.bands, key=lambda b: b.length_mm)
    geometry, reason = measure(band, "Z1", 1, x, z, inside, gamma, found.gamma_noise)
    assert geometry is not None, reason
    return geometry, answers


@pytest.mark.parametrize("fade", [False, True])
def test_failure_zone_geometry_matches_the_known_wedge(fade):
    g, truth = _measure(fade)
    assert g.side == "left"
    assert g.surface_slope_deg == pytest.approx(SLOPE_DEG, abs=1.0)
    for value, u95 in ((g.alpha1_deg, g.alpha1_u95_deg), (g.alpha2_deg, g.alpha2_u95_deg)):
        assert value == pytest.approx(truth["alpha"], abs=max(u95, 1.0) + 0.5)
    assert g.length_mm == pytest.approx(truth["length"], abs=g.length_u95_mm + SPACING)
    assert g.area_mm2 == pytest.approx(truth["area"], abs=g.area_u95_mm2)
    assert np.hypot(*(np.array(g.exit_mm) - truth["exit"])) < g.band_width_mm
    # the affected zone, to the band's outer edge
    assert g.edge_offset_mm == pytest.approx(truth["edge"], abs=0.5 * SPACING)
    assert g.affected_length_mm == pytest.approx(truth["affected_length"], abs=g.affected_length_u95_mm + SPACING)
    assert g.affected_area_mm2 == pytest.approx(truth["affected_area"], abs=g.affected_area_u95_mm2)
    assert g.affected_area_mm2 > g.area_mm2 and g.affected_length_mm > g.length_mm


def test_a_mirrored_wedge_is_measured_from_the_right_side():
    x, z, gamma, inside, truth = _wedge_test(fade=False)
    flip = lambda a: a[:, ::-1]  # noqa: E731  (the same test, with the wall on the right)
    size = min(np.ptp(x[inside]), np.ptp(z[inside]))
    det = DetectionSettings(min_width_mm=2 * SPACING, max_width_mm=0.25 * size, min_length_mm=0.1 * size,
                            attach_tolerance_mm=0.0)
    found = detect_bands(flip(gamma), x, z, None, det)
    band = max(found.bands, key=lambda b: b.length_mm)
    g, reason = measure(band, "Z1", 1, x, z, flip(inside), flip(gamma), found.gamma_noise)
    assert g is not None, reason
    assert g.side == "right"
    assert g.alpha1_deg == pytest.approx(truth["alpha"], abs=max(g.alpha1_u95_deg, 1.0) + 0.5)
    assert g.area_mm2 == pytest.approx(truth["area"], abs=g.area_u95_mm2)


def test_a_zone_inside_the_object_is_not_given_a_wedge_geometry():
    x, z, gamma, inside, _ = _wedge_test(fade=False)
    band = _band(_line(300, 150, 500, 250))
    g, reason = measure(band, "Z1", 1, x, z, inside, gamma, 1e-3)
    assert g is None and "side" in reason


# --- alpha1 on curved bands (the band's first straight stretch) ------------------

def _curve(start_deg, bends, length=1400.0, step=1.0):
    """Centreline from START: direction start_deg, then (arc length, turn in deg over BEND_MM) bends."""
    s = np.arange(0.0, length, step)
    theta = np.full_like(s, np.radians(start_deg))
    for at, turn_deg, over in bends:
        theta += np.radians(turn_deg) * np.clip((s - at) / over, 0.0, 1.0)
    pts = np.column_stack([np.cumsum(np.cos(theta)) * step, np.cumsum(np.sin(theta)) * step]) + START
    return pts


def _curved_measure(points):
    from scipy.spatial import cKDTree
    x, z = np.meshgrid(np.arange(0, 1000.1, SPACING), np.arange(800, -0.1, -SPACING))
    top = SURFACE_AT_SIDE + np.tan(np.radians(SLOPE_DEG)) * x
    inside = z <= top
    keep = points[:, 1] <= SURFACE_AT_SIDE + np.tan(np.radians(SLOPE_DEG)) * points[:, 0]
    distance = cKDTree(points[keep]).query(np.column_stack([x.ravel(), z.ravel()]))[0].reshape(x.shape)
    gamma = np.where(inside, 0.002 + 0.3 * np.exp(-0.5 * (distance / BAND_SIGMA) ** 2), np.nan)
    gamma += np.random.default_rng(5).normal(0, 2e-4, gamma.shape)
    size = min(np.ptp(x[inside]), np.ptp(z[inside]))
    det = DetectionSettings(min_width_mm=2 * SPACING, max_width_mm=0.25 * size, min_length_mm=0.1 * size,
                            attach_tolerance_mm=0.0)
    found = detect_bands(gamma, x, z, None, det)
    g, reason = measure(max(found.bands, key=lambda b: b.length_mm), "Z1", 1, x, z, inside, gamma, found.gamma_noise)
    assert g is not None, reason
    return g


@pytest.mark.parametrize("name, start_deg, bends", [
    # flat from the wall, then curving up to the surface (the gravel RW-15 shape)
    ("flat then curved", 2.0, [(300.0, 30.0, 250.0)]),
    # rising band that steepens late
    ("straight then curved", 15.0, [(350.0, 20.0, 200.0)]),
    # curving all the way from the wall (radius ~1.4 m): the hardest case for a "straight stretch"
    ("curved from the wall", 10.0, [(0.0, 25.0, 600.0)]),
])
def test_alpha1_is_the_tangent_at_the_side_within_its_range(name, start_deg, bends):
    g = _curved_measure(_curve(start_deg, bends))
    error = abs(g.alpha1_deg - start_deg)
    assert error <= g.alpha1_u95_deg, (name, g.alpha1_deg, g.alpha1_u95_deg)
    if bends[0][0] > 0:                      # a genuinely straight first stretch: tight and close
        assert error < 1.0 and g.alpha1_u95_deg < 2.0, (name, g.alpha1_deg, g.alpha1_u95_deg)
    else:                                    # curving evenly from the side: the tangent at the side
        assert error < 0.5 and g.alpha1_u95_deg < 1.0, (name, g.alpha1_deg, g.alpha1_u95_deg)


# --- several photos of the final state -------------------------------------------

def test_photos_are_combined_by_median_with_their_scatter_in_the_range():
    """One photo can look precise and still differ from the next: the photo-to-photo scatter must widen the range."""
    g, _ = _measure(fade=False)
    photos = []
    for k, a2 in enumerate((18.0, 25.0, 19.0, 25.5, 18.5)):
        photos.append(type(g)(**{**g.as_dict(), "photo": 10 + k, "alpha2_deg": a2, "alpha2_u95_deg": 0.8}))
    c = combine(photos)
    assert c.photo == 14 and c.photos_used == [10, 11, 12, 13, 14]
    assert c.alpha2_deg == 19.0
    spread = 1.96 * np.std([18.0, 25.0, 19.0, 25.5, 18.5], ddof=1)
    assert c.alpha2_u95_deg == pytest.approx(np.hypot(0.8, spread))
    assert "alpha2-uncertain" in c.flags                 # sigma ~3.8 deg is above the review limit
    assert c.length_mm == pytest.approx(g.length_mm) and c.length_u95_mm == pytest.approx(g.length_u95_mm)
    assert combine([g]).photos_used == [g.photo]


# --- near a free surface, the measurement window smears the band ------------------

def test_alpha2_below_the_layer_the_measurement_window_cannot_resolve():
    """A band smeared by a +-20 mm window that is cut off at the surface, with the soil above it near the
    surface strained too (as a heaving wedge is): its ridge drifts towards the surface. Measured below
    the band width plus the window, alpha2 and L stay close to the truth."""
    from scipy.ndimage import uniform_filter
    x, z, gamma, inside, truth = _wedge_test(fade=True)
    depth = SURFACE_AT_SIDE + np.tan(np.radians(SLOPE_DEG)) * x - z
    above = z > START[1] + np.tan(np.radians(BAND_DEG)) * x
    g = np.where(inside, gamma + 0.03 * above * np.exp(-np.clip(depth, 0, None) / 40.0), 0.0)
    window, n = 20.0, 2 * int(20.0 / SPACING) + 1
    smeared = uniform_filter(g, n, mode="constant") / np.maximum(uniform_filter(inside.astype(float), n, mode="constant"), 1e-9)
    smeared = np.where(inside, smeared, np.nan)
    size = min(np.ptp(x[inside]), np.ptp(z[inside]))
    det = DetectionSettings(min_width_mm=2 * SPACING, max_width_mm=0.25 * size, min_length_mm=0.1 * size,
                            attach_tolerance_mm=0.0)
    found = detect_bands(smeared, x, z, None, det)
    band = max(found.bands, key=lambda b: b.length_mm)
    naive, _ = measure(band, "Z1", 1, x, z, inside, smeared, found.gamma_noise)
    aware, _ = measure(band, "Z1", 1, x, z, inside, smeared, found.gamma_noise, resolution_mm=window)
    assert abs(aware.alpha2_deg - BAND_DEG) < abs(naive.alpha2_deg - BAND_DEG)
    assert aware.alpha2_deg == pytest.approx(BAND_DEG, abs=1.5)
    assert aware.length_mm == pytest.approx(truth["length"], abs=aware.length_u95_mm + SPACING)
