#!/usr/bin/env python3
"""CAD-vs-real part presence inspection (VizExperts AI Developer Intern assignment, Problem 1).

Usage:
  python inspect_parts.py --cad FG_00.png --real BG_00.png --mask Mask_00_00.bmp --json 0000.json --out results/
  python inspect_parts.py --case-dir data/TestCase1 --out results/TestCase1      # every BG_*.png in the folder
"""
import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import pickle

import cv2

from partinspect.pipeline import inspect
from partinspect.viz import annotate, dashboard


def run_one(cad, real, mask, js, out_dir, case_name):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f'\n== {case_name} :: {real.name}')
    results, real_img, cad_img, labels, regions = inspect(cad, real, mask, js)
    dt = time.time() - t0
    stem = real.stem
    with open(out_dir / f'.{stem}.cache.pkl', 'wb') as f:
        pickle.dump((results, regions, dt), f)
    cv2.imwrite(str(out_dir / f'{stem}_CAD_highlighted.jpg'),
                annotate(cad_img, results, regions, use_offsets=False), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out_dir / f'{stem}_REAL_highlighted.jpg'),
                annotate(real_img, results, regions, use_offsets=True, mark_absent_dashed=True),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    dashboard(case_name, real.name, cad_img, real_img, results, regions, out_dir / f'{stem}_DASHBOARD.png', dt)
    rows = [asdict(r) for r in results]
    summary = {
        'case': case_name, 'cad': cad.name, 'real': real.name, 'mask': mask.name, 'json': js.name,
        'runtime_s': round(dt, 1),
        'counts': {s: sum(r.status == s for r in results)
                   for s in ('PRESENT', 'ABSENT', 'UNCERTAIN', 'NOT_VERIFIABLE', 'NOT_IN_VIEW')},
        'absent_parts': [f'#{r.stencil} {r.name}' for r in results if r.status == 'ABSENT'],
        'parts': rows,
    }
    (out_dir / f'{stem}_report.json').write_text(json.dumps(summary, indent=2, default=str))
    with open(out_dir / f'{stem}_report.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['stencil', 'name', 'status', 'confidence', 'outline_score', 'null_score', 'evidence',
                    'peer_ratio', 'appearance_z', 'offset_dx_px', 'offset_dy_px', 'rotation_deg', 'scale',
                    'visible_px', 'reason'])
        for r in results:
            w.writerow([r.stencil, r.name, r.status, r.confidence, r.outline_score, r.null_score, r.evidence,
                        r.peer_ratio, r.appearance_z, r.offset_px[0], r.offset_px[1], r.rotation_deg, r.scale,
                        r.visible_px, r.reason])
    c = summary['counts']
    print(f'   present={c["PRESENT"]} absent={c["ABSENT"]} uncertain={c["UNCERTAIN"]} '
          f'not-verifiable={c["NOT_VERIFIABLE"]} not-in-view={c["NOT_IN_VIEW"]}  ({dt:.0f}s)')
    for a in summary['absent_parts']:
        print('   MISSING:', a)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cad'); ap.add_argument('--real'); ap.add_argument('--mask'); ap.add_argument('--json')
    ap.add_argument('--case-dir', help='folder with FG_*.png (CAD), BG_*.png (real), Mask_*.bmp, *.json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.case_dir:
        d = Path(a.case_dir)
        cad = sorted(d.glob('FG_*.png'))[0]
        mask = sorted(d.glob('Mask_*.bmp'))[0]
        js = sorted(d.glob('*.json'))[0]
        sums = [run_one(cad, real, mask, js, out, d.name) for real in sorted(d.glob('BG_*.png'))]
        (out / 'summary.json').write_text(json.dumps(
            [{k: s[k] for k in ('case', 'real', 'counts', 'absent_parts', 'runtime_s')} for s in sums], indent=2))
    else:
        run_one(Path(a.cad), Path(a.real), Path(a.mask), Path(a.json), out, Path(a.real).parent.name)


if __name__ == '__main__':
    main()
