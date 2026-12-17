# StrainLink

Free, open-source digital image correlation (DIC) for laboratory model tests, with automatic
shear-band measurement and sensor fusion. macOS and Windows. MIT licence.

**Download:** https://abdkmx.github.io/StrainLink/ · **How it works:** [Methods](https://abdkmx.github.io/StrainLink/methods.html)

## What is standard and what is new

The displacement measurement is standard subset DIC: IC-GN with the ZNSSD criterion, quintic
B-spline interpolation and incremental tracking. What StrainLink adds is the analysis after the
strain map, which general DIC programs leave to the user:

- **Band finding:** a multi-scale Hessian ridge filter on the strain map, thresholded against the
  map's own noise (not a strain cutoff chosen by hand).
- **Band separation:** a skeleton junction graph splits crossing and touching bands into whole,
  labelled bands.
- **Band shape:** straight, log-spiral or composite, chosen by BIC.
- **Mechanism:** shear band or crack, from the displacement jump across the zone.
- **Tracking:** each band followed through the test, with a confirmed onset.
- **Failure-zone geometry:** angles, length, area and width, each with a 95% range.
- **Profiles across every band:** strain, slip and opening against distance from the centreline,
  exported with the DIC window so numerical models of localisation can be compared directly.
- **Dilation angle:** how much each band dilates or contracts as it slides, through the test, with a 95% range.
- **Review flags** on doubtful results, and an uncertainty on every displacement and strain.
- **Sensor fusion:** logger clocks matched to the photos; soil-sensor links tested statistically.

Validation on synthetic tests with known answers: 408 of 412 whole-test checks within tolerance,
with the 4 misses all flagged. See the [Methods page](https://abdkmx.github.io/StrainLink/methods.html)
for details and limits.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/python scripts/validate_dic_challenge.py    # needs data/external/dic_challenge_1
.venv/bin/python scripts/validate_band_detection.py   # synthetic band-detection sweep
.venv/bin/python scripts/make_mac_app.py              # builds StrainLink.app (development build)
.venv/bin/strainlink app                              # or open the app from the command line
```

How each step works, its validation and its limits: [Methods](https://abdkmx.github.io/StrainLink/methods.html).
Questions, corrections and test data are welcome as GitHub issues.
