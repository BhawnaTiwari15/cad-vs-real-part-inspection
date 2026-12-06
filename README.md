# CAD vs Real — Part Presence Inspection
**VizExperts · AI Developer Intern assignment** · Bhawna Tiwari

> **Problem 1:** for every part listed in the JSON, decide whether it is **present or absent in the real photo**, and highlight present parts on both the CAD and real images and absent parts on the real image.
> **Problem 2:** high-level architecture for also checking **location and dimensions** → [`docs/PROBLEM2_ARCHITECTURE.md`](docs/PROBLEM2_ARCHITECTURE.md)

![overview](results/OVERVIEW_all_results.png)

## Results (all photos provided)

| Case · photo | What is actually in the photo | Verdict from the code |
|---|---|---|
| TestCase1 · `BG_00.png` | intact assembly | **PASS**: 13 present, 0 absent |
| TestCase1 · `BG_00_TestImage.png` | top-right bolt + washer erased | **FAIL**: `#24` bolt and `#10` washer missing |
| TestCase1 · `BG_00_TestImage2.png` | the same bolt + washer pasted back, shifted and rotated | **PASS**: present (the shift is a Problem 2 location defect) |
| TestCase1 · `BG_00_TestImage3.png` | top-left bolt head scribbled over (washer still visible) | **FAIL**: `#25` bolt missing; washer `#7` present |
| TestCase2 · `BG_00.png` | the two top bolts of the plate are missing (empty holes) | **FAIL**: `#30`, `#31` missing; `#28`, `#29` present |

All five photos give the expected verdict, and there are no false alarms on intact parts. The small side nut `#27`, which sits against a busy bedsheet background, is reported as **UNCERTAIN** in every photo rather than guessed (see *Honest limits*).

Each photo produces the following files in `results/<case>/`:
- `*_DASHBOARD.png`: one-page report with the CAD and real images annotated, a verdict, a per-part table with reasons, and close-ups of flagged parts.
- `*_CAD_highlighted.jpg` and `*_REAL_highlighted.jpg`: full-resolution highlighted images. Green means present, red/dashed means expected but missing, amber means uncertain.
- `*_report.json` and `*_report.csv`: a machine-readable verdict, confidence, scores, matched shift/rotation/scale and reason for **every** part in the JSON.

## How it works

### 1. Understanding the data (things that break naive approaches)
- **The mask is a stencil render of the CAD view.** Each pixel stores the part's `StencilValue` in a single channel; the loader auto-detects which one. Anti-aliasing leaves single-pixel speckles of many labels along edges, so each part's region is cleaned by opening plus a component-size filter.
- **Many JSON parts are not really visible from this camera.** In TestCase1, 15 of the listed parts appear only as anti-aliasing speckle along other parts' edges, and 3 do not appear at all. Instead of guessing, they are reported as `NOT_VERIFIABLE` or `NOT_IN_VIEW`.
- **The CAD and photo look completely different.** Colour, texture and lighting all differ (the TestCase2 bolts are yellow in the CAD and zinc-grey in the photo). So colour, histogram or SSIM comparison between CAD and photo is meaningless; only **geometry** carries across.
- **Real bolt heads sit at arbitrary rotation** compared with the CAD hexagon, and the CAD-to-photo registration is off by **10–40 px** even on intact parts. A hex bolt turned 20° is not a defect, so the matching has to tolerate both rotation and shift.
- **TestCase2's JSON key is `0000_00.bmp`** while the file is `Mask_00_00.bmp`. With a single entry the mapping is unambiguous, so it is resolved automatically.

### 2. Per-part evidence (`partinspect/`)
1. **Discriminative outline.** From the mask, take the part's outline but keep **only the edges that would disappear if the part were removed**. Outline points lying on the silhouette of everything else (with holes filled) are dropped. Example: the box edge behind a protruding nut says nothing about the nut.
2. **Oriented-edge matching** (`matcher.py`). The photo's gradients are split into 8 orientation channels, independent of polarity and normalised by the image's own contrast. The outline points are matched against them with an exhaustive search over **rotation (±30°, which covers hex symmetry)**, **scale (0.9–1.1)** and **shift (±40 px)**. The score is the fraction of the CAD outline backed by real edges with the right orientation.
3. **Local null hypothesis** (`features.py`). The same search is repeated at 8 decoy locations around the part. This gives evidence = (score − decoy score) / (1 − decoy score), so a part only counts as present if its outline is found *here* and not just anywhere in the texture.
4. **Sibling consistency.** Identical parts (same class name after stripping indices, similar visible size) are compared with each other:
   - **Outline support** must reach ≥ 75% of the best sibling's. This is what catches TestCase2's empty bolt holes, where the hole rim partly mimics a hexagon.
   - **Interior appearance** (Lab mean/std at the matched pose) must not be an outlier against siblings (robust z ≤ 4). This is what catches the scribbled bolt head.
5. **Decision:**
   - `PRESENT` if evidence ≥ 0.30, sibling ratio ≥ 0.75 and appearance z ≤ 4.
   - `ABSENT` otherwise, with the failed tests written out as the reason.
   - `UNCERTAIN` when the decoys themselves score above 0.60 (background too cluttered to tell).
   - Confidence comes from the margin to the thresholds.

No training data, no deep-learning weights and no use of `BG_00.png` as a "golden" reference: every photo is judged **only against the CAD/mask/JSON**, which is what the problem asks for.

## Run it

```bash
pip install -r requirements.txt            # opencv-python, numpy, pillow
# put the Drive data under data/TestCase1 and data/TestCase2 (FG_00.png, BG_*.png, Mask_00_00.bmp, 0000.json)
python inspect_parts.py --case-dir data/TestCase1 --out results/TestCase1   # every BG_*.png in the folder
python inspect_parts.py --case-dir data/TestCase2 --out results/TestCase2
# or a single image
python inspect_parts.py --cad FG_00.png --real BG_00.png --mask Mask_00_00.bmp --json 0000.json --out out/
python make_overview.py                    # rebuild the overview figure
python docs/make_architecture.py           # rebuild the Problem 2 diagram
```
Runtime is about 40–50 s per 12-MP photo on a CPU, dominated by the exhaustive pose search. That search is embarrassingly parallel per part.

## Honest limits and next steps
- Thresholds (0.30 / 0.75 / 4.0 / 0.60) were set by reasoning about the score definitions and then checked on the 5 available photos. That is too few to call them validated. A production version would tune them on a labelled set with seeded defects and report precision/recall (see the Problem 2 architecture).
- The sibling test needs at least 2 identical parts, and the appearance test at least 3 that look intact. A unique part relies on the outline evidence alone.
- Part `#27` is reported UNCERTAIN on purpose: its outline lies against a busy bedsheet, where decoy locations match almost as well as the true one.
- Matched shifts for **hex** parts are less precise than for round or flat parts, because rotation and shift trade off. Precise location and size checks need the calibrated registration described in Problem 2.

## Repository layout
```
inspect_parts.py           CLI: runs inspection, writes dashboards / highlights / reports
partinspect/geometry.py    mask loading, cleaning, discriminative outline
partinspect/matcher.py     oriented edge maps + rotation/scale/shift template search
partinspect/features.py    local-null evidence, part classes, interior descriptors
partinspect/pipeline.py    per-part decisions (visibility, evidence, siblings, uncertainty)
partinspect/viz.py         highlighted images and the dashboard
rerender.py                re-draw outputs from cached results without recomputing
make_overview.py           overview figure
docs/                      Problem 2 architecture (markdown + diagram + generator)
results/                   all outputs for the provided data
```
