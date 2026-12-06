"""Rendering of inspection results: annotated CAD/real images and a one-page dashboard."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COL = {  # BGR
    'PRESENT': (80, 200, 60),
    'ABSENT': (40, 40, 235),
    'UNCERTAIN': (0, 180, 255),
}
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def _font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def short_name(name, n=34):
    return name if len(name) <= n else name[: n - 1] + '…'


def _shift(mask, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(mask.astype(np.uint8), M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST) > 0


def _dashed_contours(img, cnts, color, thick, dash=18):
    for c in cnts:
        pts = c[:, 0, :]
        for i in range(0, len(pts), dash * 2):
            seg = pts[i:i + dash]
            if len(seg) > 1:
                cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)


def annotate(img, results, regions, use_offsets, large_px=200_000, mark_absent_dashed=False):
    """Highlight parts on an image (full resolution)."""
    out = img.copy()
    overlay = img.copy()
    th = max(3, img.shape[1] // 700)
    tags = []
    for r in results:
        if r.status not in COL:
            continue
        R = regions[r.stencil]
        dx, dy = (r.offset_px if (use_offsets and r.status == 'PRESENT') else (0, 0))
        R = _shift(R, dx, dy) if (dx or dy) else R
        col = COL[r.status]
        large = r.visible_px >= large_px
        if not large:
            overlay[R] = col
        cnts, _ = cv2.findContours(R.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if r.status != 'PRESENT' and mark_absent_dashed:
            _dashed_contours(out, cnts, col, th + 2)
        else:
            cv2.drawContours(out, cnts, -1, col, th if not large else max(2, th - 1), cv2.LINE_AA)
        if not large:
            ys, xs = np.nonzero(R)
            tags.append((r, int(xs.max()), int(ys.min()), col))
    out = cv2.addWeighted(overlay, 0.33, out, 0.67, 0) if True else out
    # re-draw crisp contours over the blended fill
    for r in results:
        if r.status not in COL or r.visible_px >= large_px:
            continue
        R = regions[r.stencil]
        dx, dy = (r.offset_px if (use_offsets and r.status == 'PRESENT') else (0, 0))
        R = _shift(R, dx, dy) if (dx or dy) else R
        cnts, _ = cv2.findContours(R.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if r.status != 'PRESENT' and mark_absent_dashed:
            _dashed_contours(out, cnts, COL[r.status], th + 2)
        else:
            cv2.drawContours(out, cnts, -1, COL[r.status], th, cv2.LINE_AA)
    # ID tags
    fs = max(1.1, img.shape[1] / 2300)
    placed = []
    for r, x, y, col in sorted(tags, key=lambda t: (t[2], t[1])):
        label = f'#{r.stencil}' + (' MISSING' if r.status == 'ABSENT' else (' ?' if r.status == 'UNCERTAIN' else ''))
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        x0, y0 = min(x + 6, out.shape[1] - tw - 12), max(y - 6, tht + 12)
        # stack tags that would collide with an already placed one
        moved = True
        while moved:
            moved = False
            for (px0, py0, px1, py1) in placed:
                if x0 - 6 < px1 and x0 + tw + 6 > px0 and y0 - tht - 10 < py1 and y0 + 8 > py0:
                    y0 = py1 + tht + 14
                    moved = True
        placed.append((x0 - 6, y0 - tht - 10, x0 + tw + 6, y0 + 8))
        cv2.rectangle(out, (x0 - 6, y0 - tht - 10), (x0 + tw + 6, y0 + 8), col, -1)
        cv2.putText(out, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _fit(bgr, w):
    s = w / bgr.shape[1]
    return cv2.resize(bgr, (w, int(round(bgr.shape[0] * s))), interpolation=cv2.INTER_AREA)


def _crop_pair(cad, real, region, r, size=330):
    ys, xs = np.nonzero(region)
    cx, cy = int(xs.mean()), int(ys.mean())
    h = int(max(np.ptp(xs), np.ptp(ys)) * 0.9) + 40
    def crop(img, draw_dashed):
        H, W = img.shape[:2]
        x0, y0, x1, y1 = max(0, cx - h), max(0, cy - h), min(W, cx + h), min(H, cy + h)
        c = img[y0:y1, x0:x1].copy()
        sub = region[y0:y1, x0:x1].astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        col = COL.get(r.status, (200, 200, 200))
        if draw_dashed:
            _dashed_contours(c, cnts, col, 3, dash=10)
        else:
            cv2.drawContours(c, cnts, -1, col, 3, cv2.LINE_AA)
        return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
    return crop(cad, False), crop(real, True)


STATUS_TEXT = {'PRESENT': 'PRESENT', 'ABSENT': 'ABSENT', 'UNCERTAIN': 'UNCERTAIN'}
CHIP = {'PRESENT': (46, 160, 67), 'ABSENT': (220, 53, 69), 'UNCERTAIN': (230, 150, 0),
        'NOT_VERIFIABLE': (130, 130, 130), 'NOT_IN_VIEW': (170, 170, 170)}  # RGB


def dashboard(case_name, image_name, cad, real, results, regions, out_path, runtime_s=None):
    W = 3400
    pad = 40
    panel_w = (W - 3 * pad) // 2
    cad_a = _fit(annotate(cad, results, regions, use_offsets=False), panel_w)
    real_a = _fit(annotate(real, results, regions, use_offsets=True, mark_absent_dashed=True), panel_w)
    panel_h = max(cad_a.shape[0], real_a.shape[0])

    judged = [r for r in results if r.status in ('PRESENT', 'ABSENT', 'UNCERTAIN')]
    absent = [r for r in judged if r.status == 'ABSENT']
    unc = [r for r in judged if r.status == 'UNCERTAIN']
    present = [r for r in judged if r.status == 'PRESENT']
    others = [r for r in results if r.status in ('NOT_VERIFIABLE', 'NOT_IN_VIEW')]

    row_h = 54
    table_rows = len(judged)
    table_h = 90 + row_h * table_rows
    closeups = absent + unc
    close_h = (60 + 420) if closeups else 0
    H = 210 + panel_h + 90 + max(table_h, 560) + close_h + 160
    canvas = Image.new('RGB', (W, H), (247, 248, 250))
    d = ImageDraw.Draw(canvas)

    # header
    d.rectangle([0, 0, W, 170], fill=(22, 33, 62))
    d.text((pad, 28), 'CAD vs Real  —  Part Presence Inspection', font=_font(58, True), fill=(255, 255, 255))
    d.text((pad, 104), f'{case_name}  ·  photo: {image_name}', font=_font(34), fill=(185, 197, 222))
    if absent:
        verdict, vcol = f'FAIL  ·  {len(absent)} part{"s" if len(absent) > 1 else ""} missing', (220, 53, 69)
    elif unc:
        verdict, vcol = f'REVIEW  ·  {len(unc)} part(s) uncertain', (230, 150, 0)
    else:
        verdict, vcol = 'PASS  ·  all verifiable parts present', (46, 160, 67)
    f = _font(46, True)
    tw = d.textlength(verdict, font=f)
    d.rounded_rectangle([W - pad - tw - 60, 45, W - pad, 125], radius=40, fill=vcol)
    d.text((W - pad - tw - 30, 58), verdict, font=f, fill=(255, 255, 255))

    # panels
    y = 200
    d.text((pad, y), 'CAD model (expected) — parts colour-coded by verdict', font=_font(34, True), fill=(30, 30, 30))
    d.text((2 * pad + panel_w, y), 'Real photo — matched parts; dashed = expected but not found', font=_font(34, True), fill=(30, 30, 30))
    y += 60
    canvas.paste(_to_pil(cad_a), (pad, y))
    canvas.paste(_to_pil(real_a), (2 * pad + panel_w, y))
    y += panel_h + 40

    # legend + stats
    lx = pad
    for st, txt in [('PRESENT', f'Present ({len(present)})'), ('ABSENT', f'Absent ({len(absent)})'),
                    ('UNCERTAIN', f'Uncertain ({len(unc)})'), ('NOT_VERIFIABLE', f'Not verifiable from this view ({len(others)})')]:
        d.rounded_rectangle([lx, y, lx + 36, y + 36], radius=8, fill=CHIP[st])
        d.text((lx + 50, y - 2), txt, font=_font(32), fill=(40, 40, 40))
        lx += 70 + d.textlength(txt, font=_font(32)) + 40
    y += 70

    # table
    cols = [('ID', 80), ('Part name (from JSON)', 820), ('Verdict', 260), ('Conf.', 140), ('Outline', 150),
            ('Evidence', 170), ('Siblings', 170), ('Why', 1460)]
    x = pad
    d.rectangle([pad, y, W - pad, y + 60], fill=(226, 230, 238))
    for c, w in cols:
        d.text((x + 12, y + 12), c, font=_font(30, True), fill=(40, 40, 40))
        x += w
    y += 60
    fr = _font(28)
    for i, r in enumerate(sorted(judged, key=lambda r: ({'ABSENT': 0, 'UNCERTAIN': 1, 'PRESENT': 2}[r.status], r.stencil))):
        if i % 2:
            d.rectangle([pad, y, W - pad, y + row_h], fill=(239, 241, 245))
        x = pad
        vals = [str(r.stencil), short_name(r.name, 48), None, f'{r.confidence:.2f}', f'{r.outline_score:.2f}',
                f'{r.evidence:+.2f}', f'{r.peer_ratio:.0%}' if (r.peers and r.status != 'UNCERTAIN') else '—', short_name(r.reason, 92)]
        for (c, w), v in zip(cols, vals):
            if v is None:
                d.rounded_rectangle([x + 10, y + 8, x + 230, y + row_h - 8], radius=18, fill=CHIP[r.status])
                d.text((x + 28, y + 12), r.status, font=_font(26, True), fill=(255, 255, 255))
            else:
                d.text((x + 12, y + 12), v, font=fr, fill=(30, 30, 30))
            x += w
        y += row_h
    y += 30
    if others:
        txt = 'Not judged (too little of the part is visible in this CAD view to verify it): ' + \
              ', '.join(f'#{r.stencil}' for r in others)
        d.text((pad, y), txt, font=_font(26), fill=(110, 110, 110))
        y += 50

    # close-ups
    if closeups:
        y += 10
        d.text((pad, y), 'Close-ups of flagged parts  (left: CAD · right: real photo, dashed = expected outline)',
               font=_font(34, True), fill=(30, 30, 30))
        y += 60
        x = pad
        for r in closeups:
            a, b = _crop_pair(cad, real, regions[r.stencil], r)
            if x + 700 > W:
                break
            canvas.paste(_to_pil(a), (x, y))
            canvas.paste(_to_pil(b), (x + 340, y))
            d.text((x, y + 340), f'#{r.stencil}  {short_name(r.name, 30)}', font=_font(26, True), fill=CHIP[r.status])
            x += 720
        y += 420

    foot = 'Method: CAD-outline oriented-edge matching (rotation/scale/shift tolerant) vs local decoys + identical-sibling consistency.'
    if runtime_s is not None:
        foot += f'  Runtime {runtime_s:.0f}s.'
    d.text((pad, H - 70), foot, font=_font(26), fill=(120, 120, 120))
    canvas.save(out_path, optimize=True)
    return out_path
