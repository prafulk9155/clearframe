"""Automatic watermark mask suggestion.

Video  - Multi-frame consistency (idea from Dekel et al., CVPR 2017): a watermark is
         the one thing whose *edges* stay put while the content moves. The per-pixel
         median of the signed gradient over many frames cancels moving content and
         keeps static overlays; closed outlines and frozen areas are then filled.

Image  - Single image has no temporal cue, so the user draws a rough box and we separate
         the mark from the background inside it (top-hat morphology per colour channel).
         A mask that misses part of the mark leaves visible remains, one that is a bit
         too big costs nothing: when in doubt, this returns more, up to the whole box.
"""

from __future__ import annotations

import cv2
import numpy as np

EDGE_RATIO = 2.5  # video: steady gradient vs. its change over time
FROZEN_STD = 2.0  # video: grey levels
MAX_VIDEO_SHARE = 0.1
MIN_SCORE = 2.1   # below this the strokes are not trusted; tuned on 144 synthetic marks


def _fill_holes(mask: np.ndarray, max_hole_frac: float = 0.08) -> np.ndarray:
    """Fill enclosed holes (letter counters in O, P, A...) that would keep watermark edges."""
    h, w = mask.shape
    inv = cv2.bitwise_not(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    out = mask.copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_border and area <= max_hole_frac * h * w:
            out[labels == i] = 255
    return out


def _cleanup(mask: np.ndarray, min_area: int, max_area_frac: float, dilate: int) -> np.ndarray:
    h, w = mask.shape
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area_frac * h * w:
            out[labels == i] = 255
    out = _fill_holes(out)
    if dilate:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        out = cv2.dilate(out, k)
    return out


def sample_frames(path: str, n: int = 40, max_side: int = 960) -> tuple[list[np.ndarray], tuple[int, int]]:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_side / max(w, h, 1))
    idxs = np.linspace(0, max(total - 1, 0), num=min(n, max(total, 1))).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                          if scale < 1 else f)
    cap.release()
    return frames, (h, w)


def detect_video_mask(path: str) -> np.ndarray | None:
    frames, (h, w) = sample_frames(path)
    if len(frames) < 3:
        return None
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])
    # moving content => the image under the overlay changes => overall scene motion
    if np.abs(np.diff(grays, axis=0)).mean() < 0.3:  # practically static: no temporal signal
        return None

    # Median of the *signed* gradient: scene edges pass by with changing sign and strength and
    # cancel out, the overlay's edges point the same way in every frame. (The median of the
    # magnitude, used before, also kept any busy background.)
    mx = np.median([cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) for g in grays], axis=0)
    my = np.median([cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) for g in grays], axis=0)
    steady = cv2.magnitude(mx.astype(np.float32), my.astype(np.float32))
    # ... and how much the gradient deviates from that median over time
    spread = np.median([np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) - mx,
                                 cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) - my) for g in grays], axis=0)
    edge = (steady > 24) & (steady > EDGE_RATIO * spread)
    # opaque marks: pixels that never change although their surroundings do
    std = grays.std(axis=0)
    around = cv2.blur(std, (61, 61))
    frozen = (std < FROZEN_STD) & (around > 6 * std + 6)

    cand = edge.astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels = cv2.connectedComponents((frozen | (cand > 0)).astype(np.uint8))
    has_edge = np.zeros(n, bool)
    has_edge[np.unique(labels[cand > 0])] = True     # a frozen patch must have a steady outline
    has_edge[0] = False
    cand[has_edge[labels]] = 255
    small = _cleanup(cand, min_area=30, max_area_frac=0.15, dilate=4)
    # camera (almost) still: the scene itself looks like an overlay, so don't guess
    if not small.any() or (small > 0).mean() > MAX_VIDEO_SHARE:
        return None
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _strokes(crop: np.ndarray) -> tuple[np.ndarray, float]:
    """(mask of the strokes that stand out from the background, how clearly they do)."""
    short = min(crop.shape[:2])
    # The kernel must be wider than a stroke, or only the stroke's outline responds. A bold
    # letter's stroke is about a third of its height.
    k = max(9, int(short * 0.6) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    pad = [k] * 4                               # strokes touching the box edge count too
    img = cv2.copyMakeBorder(cv2.GaussianBlur(crop, (3, 3), 0), *pad, cv2.BORDER_REFLECT)
    best, best_score = np.zeros(crop.shape[:2], np.uint8), 0.0
    # light-on-dark and dark-on-light are tried separately: mixed, the gaps between
    # letters respond as strongly as the letters
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        resp = cv2.morphologyEx(img, op, se).max(axis=2)[k:-k, k:-k]
        thr, m = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg, bg = resp[m > 0], resp[m == 0]
        if len(fg) < 8 or len(bg) < 8:
            continue
        score = float(fg.mean() - bg.mean()) / float(fg.std() + bg.std() + 4)
        if score > best_score:
            # soft edges: grow into weaker pixels that are connected to strong ones
            weak = (resp > max(12.0, 0.5 * thr)).astype(np.uint8)
            near = cv2.dilate(m, np.ones((5, 5), np.uint8))
            best, best_score = np.where((m > 0) | ((weak > 0) & (near > 0)), 255, 0).astype(np.uint8), score
    return best, best_score


def detect_image_mask(image: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    h, w = image.shape[:2]
    x, y, rw, rh = roi
    x, y = min(max(0, x), w - 1), min(max(0, y), h - 1)
    rw, rh = min(rw, w - x), min(rh, h - y)
    crop = image[y:y + rh, x:x + rw]
    grow = int(np.clip(min(rw, rh) // 25, 2, 12))
    strokes, score = _strokes(crop)
    cand = _cleanup(strokes, min_area=8, max_area_frac=1.0, dilate=grow)
    share = float((cand > 0).mean())
    # not clearly separable (busy background, low contrast): take the user's box at its word
    if score < MIN_SCORE or not 0.02 < share < 0.8:
        cand[:] = 255
    mask = np.zeros((h, w), np.uint8)
    mask[y:y + rh, x:x + rw] = cand
    return mask
