"""Post-inpainting refinement and output filters.

Raw inpainting output has typical tells, which this module fixes *per mark* (each mark
sits on a different background, so global statistics would be wrong for all of them):

1. Brightness/colour step at the border -> smooth correction field extrapolated from the
   difference between fill and photo just outside the hole
2. "Plastic" smooth fill                -> add only the sensor noise that is missing
3. Hard edge                            -> short feather, outward from the hole

Then an optional global look ("preset") is applied to the whole frame.
"""

from __future__ import annotations

import cv2
import numpy as np

from .engines import mask_groups, pad_box

PRESETS = ("none", "natural", "crisp", "vivid", "matte")


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def ring(mask: np.ndarray, width: int) -> np.ndarray:
    """Pixels just outside the hole, skipping a 1px anti-aliased rim."""
    return _dilate(mask, width) & ~_dilate(mask, 1)


def _noise_sigma(gray: np.ndarray, sel: np.ndarray) -> float:
    """Sensor-noise level. Uses the calmest quarter of 8x8 blocks, so texture isn't counted."""
    hf = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
    f = sel.astype(np.float32)
    n = cv2.boxFilter(f, -1, (8, 8), normalize=False)
    var = cv2.boxFilter(hf * hf * f, -1, (8, 8), normalize=False) / np.maximum(n, 1)
    ok = sel & (n > 24)
    return float(np.sqrt(np.percentile(var[ok], 25))) if ok.sum() > 30 else 0.0


def _match_border(fill: np.ndarray, photo: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    """Remove a low-frequency offset between the fill's rim and the photo next to it."""
    inner = (mask > 0) & (cv2.erode(mask, np.ones((7, 7), np.uint8), borderValue=255) == 0)
    outer = ring(mask, 4) > 0
    if inner.sum() < 20 or outer.sum() < 20:
        return fill
    r = max(6.0, float(cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3).max()))
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), r)  # noqa: E731
    wo, wi = outer.astype(np.float32), inner.astype(np.float32)
    mean_o = blur(photo * wo[..., None]) / (blur(wo) + 1e-4)[..., None]
    mean_i = blur(fill * wi[..., None]) / (blur(wi) + 1e-4)[..., None]
    # capped: a large step is a real edge in the scene, not drift
    return fill + np.clip(mean_o - mean_i, -6, 6) * amount


def refine(original: np.ndarray, result: np.ndarray, mask: np.ndarray,
           strength: float = 0.6, seed: int = 0, inplace: bool = False) -> np.ndarray:
    """Blend ``result`` into ``original`` inside ``mask`` with border/grain/seam fixes.

    Only pixels *outside* the hole are used from ``original``, so it may be the same array
    as ``result`` (saves two full-size copies of a phone photo)."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength == 0 or not mask.any():
        return result
    out = result if inplace else result.copy()
    for box in mask_groups(mask, gap=48):
        x0, y0, x1, y1 = pad_box(box, 32, mask.shape)
        s = np.s_[y0:y1, x0:x1]
        m = mask[s]
        hole, near = m > 0, ring(m, 16) > 0
        photo = original[s].astype(np.float32)
        fill = _match_border(result[s].astype(np.float32), photo, m, strength)

        want = _noise_sigma(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), near)
        have = _noise_sigma(cv2.cvtColor(fill, cv2.COLOR_BGR2GRAY), hole)
        missing = np.sqrt(max(0.0, want ** 2 - have ** 2)) * strength
        if missing > 0.3:
            noise = np.random.default_rng(seed).normal(0, 1, m.shape).astype(np.float32)
            noise -= cv2.GaussianBlur(noise, (0, 0), 1.2)
            fill += (noise * missing / max(float(noise.std()), 1e-3))[..., None]

        # 2px feather. The rim outside the hole still holds a trace of the mark's soft edge.
        soft = cv2.GaussianBlur((_dilate(m, 1) > 0).astype(np.float32), (5, 5), 0)
        soft = np.maximum(soft, hole.astype(np.float32))[..., None]
        blend = fill * soft + photo * (1 - soft)
        touched = soft[..., 0] > 0
        out[s][touched] = np.clip(blend[touched] + 0.5, 0, 255).astype(np.uint8)
    return out


def _unsharp(img, amount, radius):
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def apply_preset(img: np.ndarray, preset: str, for_video: bool = False) -> np.ndarray:
    if preset in (None, "", "none"):
        return img
    if preset == "natural":
        # NL-means is too slow per-frame; video gets a light bilateral instead
        if for_video:
            img = cv2.bilateralFilter(img, 5, 12, 5)
        elif img.size < 4e6 * 3:
            img = cv2.fastNlMeansDenoisingColored(img, None, 2, 2, 5, 15)
        return _unsharp(img, 0.25, 1.0)
    if preset == "crisp":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(l)
        return _unsharp(cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR), 0.6, 1.2)
    if preset == "vivid":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.18, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return cv2.convertScaleAbs(img, alpha=1.06, beta=-4)
    if preset == "matte":
        lut = np.clip(np.arange(256) * 0.88 + 18, 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)
    return img
