"""Rotation/scale/translation-tolerant oriented-edge matcher.

A part is evidenced in the real image when the *discriminative* part of its CAD
outline (edges that would vanish if the part were removed) is supported by real
image edges with consistent orientation. Search over in-plane rotation (bolt heads
can sit at any angle), small scale change and a translation window absorbs pose
tolerance and residual CAD->photo misregistration.
"""
import cv2
import numpy as np

N_BINS = 8  # orientation bins over [0, pi)


def oriented_edge_maps(gray, tau, sigma=1.5, tol=1):
    """Per-orientation-bin edge evidence maps in [0,1] (polarity invariant)."""
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    maps = []
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    for b in range(N_BINS):
        th = np.pi * b / N_BINS
        nx, ny = np.cos(th), np.sin(th)
        # projection of gradient on bin normal; soft orientation selectivity
        e = np.abs(gx * nx + gy * ny) - 1.0 * np.abs(-gx * ny + gy * nx)
        e = np.clip(e / tau, 0, 1).astype(np.float32)
        maps.append(cv2.dilate(e, k))  # positional tolerance
    return maps


def gradient_tau(gray, region, sigma=1.5, q=95):
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return float(max(np.percentile(m[region], q), 1e-3))


def template_points(xs, ys, nx, ny, cx, cy, theta_deg, scale):
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    px, py = xs - cx, ys - cy
    rx = scale * (c * px - s * py)
    ry = scale * (s * px + c * py)
    rnx, rny = c * nx - s * ny, s * nx + c * ny
    ang = np.mod(np.arctan2(rny, rnx), np.pi)
    bins = np.round(ang / (np.pi / N_BINS)).astype(int) % N_BINS
    return rx, ry, bins


def match(maps, roi, pts, center, search, thetas, scales):
    """Exhaustive search; returns best (score, dx, dy, theta, scale) and the score map at zero pose."""
    x0, y0, x1, y1 = roi
    xs, ys, nx, ny = pts
    cx, cy = center
    pad = 0
    xs_, ys_ = pts[0], pts[1]
    ext = int(np.ceil(max(np.abs(xs_ - center[0]).max(), np.abs(ys_ - center[1]).max()) * max(scales))) + 3
    need_w, need_h = 2 * ext + 1, 2 * ext + 1
    if (x1 - x0) < need_w + 2 * search or (y1 - y0) < need_h + 2 * search:
        pad = max(need_w, need_h) + search
    sub = [cv2.copyMakeBorder(m[y0:y1, x0:x1], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0) for m in maps]
    x0, y0 = x0 - pad, y0 - pad
    best = (-1.0, 0, 0, 0.0, 1.0)
    n = len(xs)
    for th in thetas:
        for sc in scales:
            rx, ry, bins = template_points(xs, ys, nx, ny, cx, cy, th, sc)
            # kernel centred on the nominal part centre
            r = int(np.ceil(max(np.abs(rx).max(), np.abs(ry).max()))) + 1
            K = np.zeros((N_BINS, 2 * r + 1, 2 * r + 1), np.float32)
            ix = np.round(rx).astype(int) + r
            iy = np.round(ry).astype(int) + r
            np.add.at(K, (bins, iy, ix), 1.0)
            acc = None
            for b in range(N_BINS):
                if K[b].sum() == 0:
                    continue
                res = cv2.matchTemplate(sub[b], K[b], cv2.TM_CCORR)
                acc = res if acc is None else acc + res
            acc /= n
            # acc[(j,i)] corresponds to kernel top-left at (x0+i, y0+j) -> centre (x0+i+r, y0+j+r)
            ox, oy = int(round(cx)) - r - x0, int(round(cy)) - r - y0
            j0, j1 = max(0, oy - search), min(acc.shape[0], oy + search + 1)
            i0, i1 = max(0, ox - search), min(acc.shape[1], ox + search + 1)
            win = acc[j0:j1, i0:i1]
            if win.size == 0:
                continue
            _, mx, _, loc = cv2.minMaxLoc(win)
            if mx > best[0]:
                best = (float(mx), loc[0] + i0 - ox, loc[1] + j0 - oy, float(th), float(sc))
    return best
