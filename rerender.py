"""Re-draw dashboards/highlights from cached results (no recomputation)."""
import pickle, sys
from pathlib import Path
import cv2
from partinspect.viz import annotate, dashboard
from partinspect.pipeline import load_parts  # noqa: F401
for case in ['TestCase1', 'TestCase2']:
    d = Path('data') / case
    cad = cv2.imread(str(d / 'FG_00.png'))
    for pk in sorted((Path('results') / case).glob('.*.cache.pkl')):
        stem = pk.name[1:].replace('.cache.pkl', '')
        results, regions, dt = pickle.load(open(pk, 'rb'))
        real = cv2.imread(str(d / f'{stem}.png'))
        out = Path('results') / case
        cv2.imwrite(str(out / f'{stem}_CAD_highlighted.jpg'), annotate(cad, results, regions, False), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / f'{stem}_REAL_highlighted.jpg'), annotate(real, results, regions, True, mark_absent_dashed=True), [cv2.IMWRITE_JPEG_QUALITY, 92])
        dashboard(case, f'{stem}.png', cad, real, results, regions, out / f'{stem}_DASHBOARD.png', dt)
        print('rendered', case, stem)
