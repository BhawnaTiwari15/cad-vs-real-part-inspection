"""Per-part evidence: CAD-outline support vs a local null, and peer appearance consistency."""
import re
import cv2
import numpy as np

from .matcher import match


def part_class(name):
    """'large_washer_4' -> 'large_washer', 'Bolts_M8_3' -> 'bolts_m8', 'hex nut ... 1.019' -> 'hex nut ...'."""
    s = name.strip().lower()
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r'[\s_\-\.]*\d+$', '', s)
    return s or name.lower()


def is_rotationally_free(name):
    n = name.lower()
    return any(k in n for k in ('nut', 'bolt', 'hex', 'screw'))


def outline_evidence(maps, pts, center, radius, img_shape, search, rotational):
    """Best outline support at the expected place, and the same search at nearby decoy
    places (the local null). evidence = (s - null) / (1 - null)."""
    cx, cy = center
    H, W = img_shape
    thetas = list(range(-30, 30, 3)) if rotational else [0]
    scales = [0.9, 1.0, 1.1]
    rr = int(radius * 1.15) + search + 4

    def roi_at(x, y):
        return (max(0, int(x - rr)), max(0, int(y - rr)), min(W, int(x + rr)), min(H, int(y + rr)))

    best = match(maps, roi_at(cx, cy), pts, (cx, cy), search, thetas, scales)
    # decoys: same template shifted to 8 neighbouring places outside the search window
    nulls = []
    d = 2.0 * radius + search
    for k in range(8):
        a = 2 * np.pi * k / 8
        x, y = cx + d * np.cos(a), cy + d * np.sin(a)
        if not (rr <= x < W - rr and rr <= y < H - rr):
            continue
        xs, ys, nx, ny = pts
        shifted = (xs + (x - cx), ys + (y - cy), nx, ny)
        nulls.append(match(maps, roi_at(x, y), shifted, (x, y), search, thetas[::2], scales)[0])
    null = float(np.median(nulls)) if nulls else 0.3
    ev = (best[0] - null) / max(1e-3, 1.0 - null)
    return best, null, float(ev)


def interior_descriptor(img_lab, region, dx, dy):
    """Rotation-invariant appearance of the part interior at its matched position."""
    R = cv2.erode(region.astype(np.uint8), np.ones((7, 7), np.uint8))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    R = cv2.warpAffine(R, M, (R.shape[1], R.shape[0]), flags=cv2.INTER_NEAREST) > 0
    px = img_lab[R].astype(np.float32)
    if len(px) < 50:
        return None
    return np.concatenate([px.mean(0), px.std(0)])
