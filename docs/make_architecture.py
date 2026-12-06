"""Renders docs/architecture_problem2.png (high-level design for location/dimension verification)."""
from PIL import Image, ImageDraw, ImageFont

W, H = 3400, 1600
img = Image.new('RGB', (W, H), (250, 251, 253))
d = ImageDraw.Draw(img)
F = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
f = lambda s, b=False: ImageFont.truetype(FB if b else F, s)

NAVY = (22, 33, 62)
C = {'in': (225, 236, 252), 'reg': (229, 245, 233), 'per': (252, 239, 222), 'met': (243, 230, 250),
     'dec': (252, 228, 230), 'off': (236, 238, 242)}
E = {'in': (66, 118, 200), 'reg': (46, 140, 80), 'per': (210, 130, 30), 'met': (140, 80, 180),
     'dec': (200, 50, 70), 'off': (120, 125, 140)}

d.rectangle([0, 0, W, 150], fill=NAVY)
d.text((50, 28), 'Problem 2 — Architecture: are present parts at the right location, with the right dimensions?',
       font=f(50, True), fill='white')
d.text((50, 95), 'Extends the Problem 1 presence check into a calibrated, CAD-driven metrology pipeline',
       font=f(32), fill=(185, 197, 222))


def box(x, y, w, h, kind, title, lines, num=None):
    d.rounded_rectangle([x, y, x + w, y + h], radius=26, fill=C[kind], outline=E[kind], width=5)
    tx = x + 28
    if num is not None:
        d.ellipse([x + 22, y + 22, x + 82, y + 82], fill=E[kind])
        d.text((x + 52, y + 52), str(num), font=f(34, True), fill='white', anchor='mm')
        tx = x + 100
    d.text((tx, y + 30), title, font=f(34, True), fill=(25, 25, 25))
    yy = y + 100
    for ln in lines:
        cont = ln.startswith('  ')
        d.text((x + 30, yy), ('   ' + ln.strip()) if cont else ('• ' + ln), font=f(26), fill=(45, 45, 45))
        yy += 40
    return (x, y, w, h)


def arrow(p, q, col=(70, 70, 70), width=6, label=None):
    d.line([p, q], fill=col, width=width)
    import math
    a = math.atan2(q[1] - p[1], q[0] - p[0])
    L = 26
    pts = [q, (q[0] - L * math.cos(a - 0.45), q[1] - L * math.sin(a - 0.45)),
           (q[0] - L * math.cos(a + 0.45), q[1] - L * math.sin(a + 0.45))]
    d.polygon(pts, fill=col)
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        tw = d.textlength(label, font=f(24))
        d.rectangle([mx - tw / 2 - 8, my - 34, mx + tw / 2 + 8, my - 4], fill=(250, 251, 253))
        d.text((mx - tw / 2, my - 34), label, font=f(24), fill=(90, 90, 90))


bw, bh = 760, 380
y1 = 210
x = [60, 900, 1740, 2580]
b1 = box(x[0], y1, bw, bh, 'in', 'Inputs & calibration', [
    'CAD assembly (STEP): part tree, nominal', '  6-DoF pose + dimensions of every part',
    'GD&T / tolerance table per part', 'Camera(s): intrinsics + lens distortion',
    '  (ChArUco calibration), fixed lighting', 'Optional: depth / stereo / fixture markers'], 1)
b2 = box(x[1], y1, bw, bh, 'reg', 'Assembly registration', [
    'Undistort; coarse pose from fiducials or', '  learned 2D-3D keypoints  ->  PnP + RANSAC',
    'Refine by render-and-compare: align CAD', '  edges/silhouette to photo (ICP / diff.',
    '  rendering)  ->  sub-pixel camera pose', 'Output: exact per-part expected masks'], 2)
b3 = box(x[2], y1, bw, bh, 'per', 'Part perception', [
    'Instance segmentation + keypoints', '  (YOLOv8-seg / Mask R-CNN; SAM prompted',
    '  by projected CAD boxes)', 'Trained on synthetic CAD renders with', '  domain randomisation + few real labels',
    'Problem-1 matcher = training-free fallback'], 3)
b4 = box(x[3], y1, bw, bh, 'per', 'Expected  ↔  observed', [
    'Hungarian matching per part class', '  (cost = IoU + centre distance)',
    'Unmatched expected  ->  MISSING', 'Unmatched observed  ->  EXTRA / foreign',
    'Symmetric parts (hex 60°, washers ∞)', '  handled in the matching cost'], 4)

y2 = 690
b5 = box(x[3], y2, bw, 430, 'met', 'Per-part metrology', [
    'Back-project into the part\'s CAD face plane', '  (homography) or 3D (depth/stereo)  ->  mm',
    'Position: centroid / axis vs nominal (Δx,Δy,Δz)', 'Orientation: Δθ modulo part symmetry',
    'Dimensions: sub-pixel edge fits — circle (washer', '  OD/ID), hexagon (across-flats), rectangle',
    '  (plates) — vs CAD nominal', 'Every value with its measurement uncertainty'], 5)
b6 = box(x[2], y2, bw, 430, 'dec', 'Tolerance decision', [
    'Compare deviation to tolerance (GD&T)', '  accounting for uncertainty (guard bands)',
    'Per part: OK  /  MISPLACED  /  WRONG SIZE', '  /  MISSING  /  EXTRA  /  NEEDS REVIEW',
    'Thresholds validated on golden + seeded-', '  defect sets (ROC, gauge R&R)',
    'Low confidence  ->  human review queue'], 6)
b7 = box(x[1], y2, bw, 430, 'dec', 'Report & integration', [
    'Overlay: nominal vs measured outlines,', '  deviation arrows, colour by verdict',
    'Per-part table (JSON/CSV) + PASS/FAIL', 'Push to MES / QMS; image + data archived',
    'Dashboard: defect trends by part / station', 'REST/gRPC service, GPU or edge device'], 7)
b8 = box(x[0], y2, bw, 430, 'off', 'Offline loop (training & QA)', [
    'Synthetic data engine: render CAD with', '  random pose, lighting, textures, missing',
    '  / shifted / wrong-size parts  -> labels free', 'Active learning from reviewed cases',
    'Regression suite: golden assemblies +', '  seeded defects before each release',
    'Drift monitoring on live images'], None)

# flow arrows
for a, b in [(b1, b2), (b2, b3), (b3, b4)]:
    arrow((a[0] + a[2] + 6, a[1] + a[3] / 2), (b[0] - 6, b[1] + b[3] / 2))
arrow((b4[0] + bw / 2, b4[1] + bh + 6), (b5[0] + bw / 2, b5[1] - 6))
arrow((b5[0] - 6, b5[1] + 215), (b6[0] + bw + 6, b6[1] + 215))
arrow((b6[0] - 6, b6[1] + 215), (b7[0] + bw + 6, b7[1] + 215))
arrow((b8[0] + bw / 2, b8[1] - 6), (b3[0] + 200, b3[1] + bh + 6), col=(140, 145, 160), width=4)
d.text((b8[0] + bw / 2 + 140, b8[1] - 95), 'trained models', font=f(24), fill=(120, 125, 140))
arrow((b7[0] - 6, b7[1] + 360), (b8[0] + bw + 6, b8[1] + 360), col=(140, 145, 160), width=4)
d.text((b8[0] + bw - 200, b8[1] + 380), 'reviewed cases', font=f(24), fill=(120, 125, 140))

# bottom: what problem 1 already provides + example
yb = 1170
d.rounded_rectangle([60, yb, W - 60, H - 50], radius=26, fill=(255, 255, 255), outline=(200, 205, 215), width=3)
d.text((100, yb + 30), 'How this builds on the Problem 1 prototype', font=f(36, True), fill=NAVY)
pts = [
    'Problem 1 already outputs, for every verified part, the best-matching in-plane shift (px), rotation and scale of its CAD outline — '
    'the raw signals that steps 5–6 turn into calibrated mm / degree deviations.',
    'Example from the data: BG_00_TestImage2 has the top-right bolt and washer pasted back slightly shifted and rotated. Problem 1 correctly '
    'reports them PRESENT; the matched washer outline moves by ≈ (27, 25) px compared with',
    'BG_00 — exactly the defect class (MISPLACED) this architecture is built to catch, once pixels are converted to mm and compared with the tolerance.',
    'Why calibration first: pixel offsets mix true misplacement with camera pose / perspective error (Problem 1 sees 10–40 px CAD-to-photo',
    'misregistration even on intact parts), so tolerancing must happen after registration, in part-plane millimetres.',
]
yy = yb + 95
for p in pts:
    cont = p.startswith('BG_00 —') or p.startswith('misregistration')
    d.text((110, yy), ('   ' if cont else '• ') + p, font=f(27), fill=(50, 50, 50))
    yy += 40 if (p.endswith('with') or p.endswith('CAD-to-photo')) else 52
img.save('docs/architecture_problem2.png', optimize=True)
print('saved')
