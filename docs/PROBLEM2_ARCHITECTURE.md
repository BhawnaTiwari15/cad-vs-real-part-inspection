# Problem 2 — Are the present parts at the correct location and with the correct dimensions?

![architecture](architecture_problem2.png)

## Goal
For every part that Problem 1 finds **present**, decide whether it is:
- **OK**,
- **MISPLACED** (position or orientation outside tolerance),
- **WRONG SIZE** (dimension outside tolerance), or
- **NEEDS REVIEW** (measurement not reliable enough).

Missing and extra parts come out of the same pipeline.

## Key design decision: measure in millimetres after registration, not in pixels
Pixel offsets mix three things: real misplacement, camera pose and perspective, and the CAD-to-photo misregistration. Problem 1 already measures 10–40 px of misregistration on *intact* parts. A tolerance like "±1 mm" can therefore only be checked after (a) the assembly's pose relative to the camera is known precisely and (b) every measurement is expressed in the part's own CAD coordinate frame.

## Pipeline
1. **Inputs and calibration**
   - CAD assembly (e.g. STEP), giving each part's nominal 6-DoF pose and dimensions, plus a tolerance/GD&T table.
   - Camera intrinsics and lens distortion from a ChArUco calibration, with fixed lighting.
   - Optionally depth/stereo, or fiducial markers on the fixture, for metric scale and robustness.
2. **Assembly registration**
   - Coarse 6-DoF pose from fiducials or learned 2D–3D keypoints, then PnP + RANSAC.
   - Refinement by **render-and-compare**: re-render the CAD and align its edges and silhouette to the photo (edge ICP or differentiable rendering) until the pose is sub-pixel.
   - Output: exact expected masks and projected keypoints for every part. These are a camera-accurate version of the provided mask.
3. **Part perception**
   - Instance segmentation plus keypoints (bolt centre, hex corners, washer rim) with YOLOv8-seg or Mask R-CNN, or SAM prompted with the projected CAD boxes.
   - Trained mostly on **synthetic renders of the CAD** with domain randomisation (materials, lighting, backgrounds, missing/shifted/wrong-size parts), so the labels come for free, plus a small set of real labelled images.
   - The Problem 1 matcher stays as a training-free fallback.
4. **Expected ↔ observed association**
   - Hungarian matching per part class, with cost = IoU + centre distance.
   - Unmatched expected parts → **MISSING**. Unmatched detections → **EXTRA / foreign object**.
   - The cost handles part symmetry (hex heads 60°, washers fully rotation-invariant).
5. **Per-part metrology**
   - Back-project measurements onto the part's CAD face plane (a homography for planar faces) or into 3D (depth/stereo) to get mm.
   - **Position:** centroid or axis deviation (Δx, Δy, Δz) from nominal.
   - **Orientation:** Δθ modulo the part's symmetry (bolt rotation is not a defect unless specified).
   - **Dimensions:** sub-pixel edge fitting compared with CAD nominal: circle fit for washer OD/ID, hexagon fit for across-flats, rectangle fit for plates.
   - Every value comes with a measurement uncertainty, propagated from calibration and registration error.
6. **Tolerance decision**
   - Compare the deviation with the tolerance, using guard bands that account for uncertainty.
   - Verdict per part: OK / MISPLACED / WRONG SIZE / MISSING / EXTRA / NEEDS REVIEW.
   - Thresholds are validated on golden assemblies and seeded-defect sets (ROC curves, gauge R&R).
7. **Reporting and integration**
   - Overlay showing nominal vs measured outlines with deviation arrows.
   - Per-part JSON/CSV and an overall PASS/FAIL.
   - Push to MES/QMS and archive images and data; trend dashboards by part and station.
   - Delivered as a REST/gRPC service on a GPU or edge device.
8. **Offline loop**
   - Synthetic data engine, active learning from human-reviewed cases, a regression suite run before every release, and drift monitoring on live images.

## Link to the Problem 1 prototype and this dataset
- Problem 1 already returns, for every part, the best-matching **shift, rotation and scale** of its CAD outline in the photo. These are the raw signals that steps 5–6 turn into calibrated deviations.
- `BG_00_TestImage2.png` is exactly the Problem 2 case. The top-right bolt and washer were pasted back shifted and rotated, so Problem 1 correctly says **present**. The matched washer outline moves by about **(27, 25) px** compared with `BG_00.png`.
- Converted to mm in the washer's plane and compared with its position tolerance, that shift would be flagged **MISPLACED**. Without registration and metric scale, the same pixel shift cannot be told apart from ordinary misregistration, which is why steps 1–2 come first.
