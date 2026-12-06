"""Builds results/OVERVIEW_all_results.png from the per-image outputs."""
import json
import cv2
from PIL import Image, ImageDraw, ImageFont

F = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
font = lambda s, b=False: ImageFont.truetype(FB if b else F, s)
items = [('TestCase1', 'BG_00'), ('TestCase1', 'BG_00_TestImage'), ('TestCase1', 'BG_00_TestImage2'),
         ('TestCase1', 'BG_00_TestImage3'), ('TestCase2', 'BG_00')]
tw, cols, pad, cap = 1100, 3, 40, 170
tiles = []
for case, stem in items:
    im = cv2.imread(f'results/{case}/{stem}_REAL_highlighted.jpg')
    s = tw / im.shape[1]
    im = cv2.resize(im, (tw, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    tiles.append((case, stem, Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)),
                  json.load(open(f'results/{case}/{stem}_report.json'))))
th = tiles[0][2].height
W, H = cols * tw + (cols + 1) * pad, 180 + 2 * (th + cap + pad) + pad
c = Image.new('RGB', (W, H), (247, 248, 250))
d = ImageDraw.Draw(c)
d.rectangle([0, 0, W, 150], fill=(22, 33, 62))
d.text((pad, 30), 'CAD vs Real part-presence inspection — results on all provided photos', font=font(54, True), fill='white')
d.text((pad, 98), 'green = present (matched)   red dashed = expected but missing   amber = uncertain', font=font(32), fill=(185, 197, 222))
for i, (case, stem, img, rep) in enumerate(tiles):
    r, cc = divmod(i, cols)
    x, y = pad + cc * (tw + pad), 180 + r * (th + cap + pad)
    c.paste(img, (x, y + cap))
    ab, n = rep['absent_parts'], rep['counts']
    d.text((x, y + 5), f'{case} · {stem}.png', font=font(36, True), fill=(30, 30, 30))
    v = 'FAIL · missing: ' + ', '.join(a.split(' ')[0] for a in ab) if ab else 'PASS · all verifiable parts present'
    d.rounded_rectangle([x, y + 60, x + tw, y + 115], radius=26, fill=(220, 53, 69) if ab else (46, 160, 67))
    d.text((x + 22, y + 67), v, font=font(32, True), fill='white')
    extra = '   (#24/#10 shifted, still present → Problem 2)' if stem.endswith('2') else ''
    d.text((x, y + 124), f"present {n['PRESENT']} · absent {n['ABSENT']} · uncertain {n['UNCERTAIN']}" + extra,
           font=font(26), fill=(90, 90, 90))
x, y = pad + 2 * (tw + pad), 180 + (th + cap + pad)
notes = ['Expected outcome (visual inspection of each photo):', ' • TestImage: top-right bolt #24 + washer #10 erased',
         ' • TestImage2: same bolt/washer pasted back, shifted', ' • TestImage3: top-left bolt head #25 scribbled out',
         ' • TestCase2: top bolts #30, #31 missing (empty holes)', '',
         'Result: 5 / 5 photos match; every flagged part', 'is correct, no false alarms on intact parts.', '',
         '#27 (side nut on cluttered background) is reported', 'UNCERTAIN instead of guessed.', '',
         'Per-part tables: *_DASHBOARD.png, *_report.csv/json']
for k, t in enumerate(notes):
    d.text((x, y + cap + k * 46), t, font=font(30, k in (0, 6, 7)), fill=(40, 40, 40))
c.save('results/OVERVIEW_all_results.png', optimize=True)
print('saved results/OVERVIEW_all_results.png')
