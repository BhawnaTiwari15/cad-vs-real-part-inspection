"""Mask parsing: clean per-part regions, visibility, discriminative contour points."""
import cv2
import numpy as np


def load_label_map(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 2:
        return m
    # Stencil value is written into a single channel; pick the channel that carries labels.
    chans = [m[..., c] for c in range(m.shape[2])]
    nz = [int((c > 0).sum()) for c in chans]
    return chans[int(np.argmax(nz))]


def clean_region(label_map, value, min_px=150, rel=0.15):
    """Remove anti-aliasing speckles: keep components that are a meaningful size."""
    r = (label_map == value).astype(np.uint8)
    r = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(r, 8)
    if n <= 1:
        return np.zeros(r.shape, bool)
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(min_px, rel * big)]
    return np.isin(lab, keep)


def fill_holes(mask):
    m = mask.astype(np.uint8)
    h, w = m.shape
    ff = np.pad(m, 1).copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    return (ff[1:-1, 1:-1] != 2)


def discriminative_contour(region, others, step=2):
    """Outline points of `region` that would disappear if the part were absent.

    The outline is compared with the silhouette of everything else after a morphological
    closing (which fills the hole the part leaves behind). Points lying on that silhouette
    (e.g. the box edge behind a protruding nut) carry no evidence and are dropped.
    Returns xs, ys, nx, ny (unit outward normals).
    """
    R = region.astype(np.uint8)
    cnts, _ = cv2.findContours(R, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    pts = np.vstack([c[:, 0, :] for c in cnts])
    others_c = fill_holes(others).astype(np.uint8)
    sil_edge = (others_c ^ cv2.erode(others_c, np.ones((3, 3), np.uint8))).astype(np.uint8)
    sil_edge = cv2.dilate(sil_edge, np.ones((7, 7), np.uint8)) > 0
    # outline points coincident with the background-vs-others silhouette are not discriminative
    keep = ~sil_edge[pts[:, 1], pts[:, 0]]
    pts = pts[keep][::step]
    if len(pts) < 20:
        return None
    Rf = cv2.GaussianBlur(R.astype(np.float32), (0, 0), 2.0)
    gx = cv2.Sobel(Rf, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(Rf, cv2.CV_32F, 0, 1)
    xs, ys = pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)
    nx, ny = gx[pts[:, 1], pts[:, 0]], gy[pts[:, 1], pts[:, 0]]
    nrm = np.hypot(nx, ny) + 1e-6
    return xs, ys, nx / nrm, ny / nrm
