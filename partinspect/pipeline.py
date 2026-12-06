"""End-to-end inspection of one real image against the CAD render, mask and part list."""
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

from .geometry import load_label_map, clean_region, discriminative_contour
from .matcher import oriented_edge_maps, gradient_tau
from .features import part_class, is_rotationally_free, outline_evidence, interior_descriptor

MIN_VISIBLE_PX = 1500       # below this the CAD view shows too little of the part to judge
LARGE_PART_PX = 200_000     # structural parts (box / covers): translation-only matching
EV_MIN = 0.30               # outline evidence must clearly beat the local decoys
PEER_RATIO_MIN = 0.75       # and reach >= 75% of the best identical sibling's outline support
APPEARANCE_Z_MAX = 4.0      # robust z-score vs siblings above which the part looks foreign
NULL_MAX = 0.60             # decoys this strong = background too cluttered to judge reliably


@dataclass
class PartResult:
    stencil: int
    name: str
    part_class: str
    visible_px: int
    status: str                      # PRESENT | ABSENT | UNCERTAIN | NOT_VERIFIABLE | NOT_IN_VIEW
    reason: str = ''
    confidence: float = 0.0
    outline_score: float = 0.0
    null_score: float = 0.0
    evidence: float = 0.0
    peer_ratio: float = 1.0
    appearance_z: float = 0.0
    offset_px: tuple = (0, 0)        # matched position relative to CAD/mask position
    rotation_deg: float = 0.0
    scale: float = 1.0
    centroid: tuple = (0.0, 0.0)
    bbox: tuple = (0, 0, 0, 0)
    peers: list = field(default_factory=list)


def load_parts(json_path, mask_path):
    data = json.loads(Path(json_path).read_text())
    mask_name = Path(mask_path).name
    if mask_name in data:
        return data[mask_name]
    # The provided JSON keys do not always match the mask file name (e.g. '0000_00.bmp'
    # vs 'Mask_00_00.bmp'); with a single entry the mapping is unambiguous.
    if len(data) == 1:
        return next(iter(data.values()))
    raise KeyError(f'{mask_name} not found in {json_path}: keys={list(data)}')


def inspect(cad_path, real_path, mask_path, json_path, log=print):
    real = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
    cad = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    labels = load_label_map(mask_path)
    if real.shape[:2] != labels.shape:
        # mask is rendered in the CAD camera; bring the photo onto that grid
        real = cv2.resize(real, (labels.shape[1], labels.shape[0]), interpolation=cv2.INTER_AREA)
    parts = load_parts(json_path, mask_path)
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB)
    maps = oriented_edge_maps(gray, gradient_tau(gray, labels > 0))

    regions = {p['StencilValue']: clean_region(labels, p['StencilValue']) for p in parts}
    union = np.zeros(labels.shape, bool)
    for r in regions.values():
        union |= r

    results = []
    for p in parts:
        v, name = p['StencilValue'], p['Name']
        R = regions[v]
        area = int(R.sum())
        res = PartResult(v, name, part_class(name), area, 'NOT_VERIFIABLE')
        if (labels == v).sum() == 0:
            res.status, res.reason = 'NOT_IN_VIEW', 'part is fully hidden in this CAD view'
            results.append(res)
            continue
        if area < MIN_VISIBLE_PX:
            raw = int((labels == v).sum())
            res.reason = (f'too little visible in CAD view: {raw}px raw, {area}px after removing '
                          f'anti-aliasing speckle (<{MIN_VISIBLE_PX})')
            results.append(res)
            continue
        ys, xs = np.nonzero(R)
        cx, cy = float(xs.mean()), float(ys.mean())
        res.centroid = (round(cx, 1), round(cy, 1))
        res.bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        perim = int(np.count_nonzero(R ^ cv2.erode(R.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)))
        pts = discriminative_contour(R, union & ~R, step=max(2, int(np.ceil(perim / 600))))
        if pts is None:
            res.reason = 'outline coincides with other parts; no independent evidence'
            results.append(res)
            continue
        large = area >= LARGE_PART_PX
        radius = 0.5 * max(np.ptp(xs), np.ptp(ys))
        search = 60 if large else 40
        best, null, ev = outline_evidence(maps, pts, (cx, cy), radius, gray.shape, search,
                                          rotational=is_rotationally_free(name) and not large)
        res.outline_score, res.null_score, res.evidence = round(best[0], 3), round(null, 3), round(ev, 3)
        res.offset_px, res.rotation_deg, res.scale = (int(best[1]), int(best[2])), best[3], best[4]
        res._desc = interior_descriptor(lab, R, best[1], best[2])
        res.status = 'PENDING'
        results.append(res)
        log(f'  [{v:2d}] {name[:40]:40s} s={best[0]:.2f} null={null:.2f} ev={ev:+.2f}')

    _peer_decision(results)
    for r in results:
        if hasattr(r, '_desc'):
            del r._desc
    return results, real, cad, labels, regions


def _peer_groups(results):
    """Identical parts (same class name, similar visible size) seen in the same image."""
    cand = [r for r in results if r.status == 'PENDING']
    groups = []
    for r in cand:
        for g in groups:
            ref = g[0]
            if ref.part_class == r.part_class and 0.4 <= r.visible_px / ref.visible_px <= 2.5:
                g.append(r)
                break
        else:
            groups.append([r])
    return groups


def _peer_decision(results):
    for g in _peer_groups(results):
        refs = [r.outline_score for r in g if r.null_score <= NULL_MAX]
        s_ref = max(refs) if refs else max(r.outline_score for r in g)
        names = [r.stencil for r in g]
        good = [r for r in g if r.evidence >= EV_MIN and r.outline_score >= PEER_RATIO_MIN * s_ref
                and r._desc is not None]
        if len(good) >= 3:
            D = np.array([r._desc for r in good])
            med = np.median(D, 0)
            mad = 1.4826 * np.median(np.abs(D - med), 0)
            floor = np.array([6, 3, 3, 4, 3, 3], np.float32)
            scale = np.maximum(mad, floor)
        for r in g:
            r.peers = [n for n in names if n != r.stencil]
            r.peer_ratio = round(r.outline_score / s_ref, 3) if len(g) > 1 else 1.0
            if len(good) >= 3 and r._desc is not None:
                r.appearance_z = round(float(np.max(np.abs(r._desc - med) / scale)), 2)
            reasons = []
            if r.evidence < EV_MIN:
                reasons.append(f'CAD outline not found in photo (evidence {r.evidence:+.2f} < {EV_MIN})')
            if r.peer_ratio < PEER_RATIO_MIN:
                reasons.append(f'outline support only {r.peer_ratio:.0%} of identical sibling parts')
            if r.appearance_z > APPEARANCE_Z_MAX:
                reasons.append(f'appearance unlike its sibling parts (z={r.appearance_z:.1f})')
            # margins -> confidence
            m = min((r.evidence - EV_MIN) / 0.3, (r.peer_ratio - PEER_RATIO_MIN) / 0.25,
                    (APPEARANCE_Z_MAX - r.appearance_z) / APPEARANCE_Z_MAX)
            if r.null_score > NULL_MAX:
                r.status = 'UNCERTAIN'
                r.reason = (f'cluttered surroundings: decoy locations already score {r.null_score:.2f}, '
                            f'so the outline match ({r.outline_score:.2f}) is not conclusive')
                m = 0.0
            elif reasons:
                r.status, r.reason = 'ABSENT', '; '.join(reasons)
            else:
                r.status = 'PRESENT'
                r.reason = f'CAD outline matched (evidence {r.evidence:+.2f}, {r.peer_ratio:.0%} of best sibling)'
            r.confidence = round(float(1 / (1 + np.exp(-4 * abs(m)))), 2) if r.status != 'UNCERTAIN' else 0.5
