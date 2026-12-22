"""Video pipeline: decode -> fill -> propagate along camera motion -> encode + remux audio.

Inpainting every frame on its own is slow and flickers, because each frame is invented
from scratch. Instead the previous *finished* frame is warped onto the current one, using
the camera motion measured around the mark, and the hole is filled from it:

* what the mark hides now was often visible a few frames ago -> real pixels, not invented
* invented pixels move with the scene -> no flicker
* the AI model runs only when the warp does not match (first frame, cut, fast change)

The match is checked on the visible ring around the hole for every frame.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Callable

import cv2
import numpy as np

from .engines import Engine, mask_groups, pad_box
from .refine import apply_preset, refine, ring

log = logging.getLogger(__name__)

# 0 = all cores. On a small server set 1: every codec thread holds several full frames in RAM.
CODEC_THREADS = int(os.getenv("CODEC_THREADS", "0"))
if CODEC_THREADS:
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", f"threads;{CODEC_THREADS}")


def probe(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    if info["fps"] > 240 or info["fps"] < 1:
        info["fps"] = 25.0
    return info


class Propagator:
    """Carries the filled area of one mark from frame to frame."""

    CONTEXT = 160    # px around the mark used to measure motion
    TRACK_SIDE = 640  # tracking runs on a copy no larger than this
    MAX_SMEAR = 0.15  # share of the hole

    def __init__(self, mask: np.ndarray, box: tuple[int, int, int, int]):
        x0, y0, x1, y1 = pad_box(box, self.CONTEXT, mask.shape)
        self.s = np.s_[y0:y1, x0:x1]
        self.mask = np.zeros_like(mask)
        self.mask[box[1]:box[3], box[0]:box[2]] = mask[box[1]:box[3], box[0]:box[2]]
        local = self.mask[self.s]
        self.hole = local > 0
        self.ring = ring(local, 14) > 0
        self.scale = min(1.0, self.TRACK_SIDE / max(local.shape))
        # track only on pixels that are really scene content: outside *every* mark
        trackable = cv2.bitwise_not(cv2.dilate(mask[self.s], np.ones((9, 9), np.uint8)))
        self.trackable = self._small(trackable, cv2.INTER_NEAREST)
        self.prev: np.ndarray | None = None      # last finished crop
        self.prev_gray: np.ndarray | None = None
        self.smear = np.zeros_like(self.hole)    # filled from beyond the frame edge: no real data

    def _small(self, img, interp=cv2.INTER_AREA):
        if self.scale == 1.0:
            return img
        return cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=interp)

    def _motion(self, gray: np.ndarray) -> np.ndarray | None:
        """2x3 transform previous -> current, or None when it cannot be measured."""
        if float(cv2.absdiff(gray, self.prev_gray)[self.trackable > 0].mean()) < 0.6:
            return np.eye(2, 3)
        pts = cv2.goodFeaturesToTrack(self.prev_gray, 200, 0.01, 7, mask=self.trackable)
        if pts is None or len(pts) < 8:
            return np.eye(2, 3)   # featureless: the ring check decides if standing still fits
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, nxt, None)
        good = (ok & ok2).ravel().astype(bool) & (np.abs(back - pts).max(axis=2).ravel() < 0.7)
        if good.sum() < 8:
            return None
        m, inliers = cv2.estimateAffinePartial2D(pts[good], nxt[good], ransacReprojThreshold=1.5)
        if m is None or inliers.mean() < 0.4:
            return None
        # undo the tracking scale (pixel centres are at +0.5)
        c = 0.5 / self.scale - 0.5
        m[:, 2] = m[:, 2] / self.scale + c - m[:, :2] @ np.array([c, c])
        if np.abs(m - np.eye(2, 3)).max() < 0.02:
            return np.eye(2, 3)   # resampling for nothing would only blur
        return m

    def step(self, frame: np.ndarray, out: np.ndarray, repaint, limit: float) -> bool:
        """Fill this mark in ``out``. ``repaint(img, mask)`` runs the engine. True if it was needed."""
        crop = frame[self.s]
        gray = self._small(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        warped, smear = None, np.zeros_like(self.hole)
        if self.prev is not None and limit > 0:
            m = self._motion(gray)
            if m is not None:
                h, w = crop.shape[:2]
                cand, smear = self.prev, self.smear
                if not np.array_equal(m, np.eye(2, 3)):
                    cand = cv2.warpAffine(self.prev, m, (w, h), flags=cv2.INTER_LANCZOS4,
                                          borderMode=cv2.BORDER_REPLICATE)
                    known = np.where(self.smear, 0, 255).astype(np.uint8)
                    smear = (cv2.warpAffine(known, m, (w, h)) < 250) & self.hole
                miss = float(np.abs(cand[self.ring].astype(np.int16) - crop[self.ring]).mean())
                if miss < limit:
                    warped = cand
        area = out[self.s]
        if warped is None:
            todo = self.hole
        else:
            area[self.hole] = warped[self.hole]
            # new scenery slid in under a mark that touches the frame edge: once enough of it
            # is a smear, repaint that part only and keep the real pixels next to it
            todo = smear if smear.sum() > self.MAX_SMEAR * self.hole.sum() else None
        if todo is not None:
            m = np.zeros_like(self.mask)
            m[self.s][todo] = 255
            area[todo] = repaint(out, m)[self.s][todo]
            smear = np.zeros_like(self.hole)
        self.prev, self.prev_gray, self.smear = area.copy(), gray, smear
        return todo is not None


def process_video(src: str, dst: str, mask: np.ndarray, engine: Engine, *,
                  refine_strength: float = 0.6, preset: str = "none",
                  temporal: float = 0.6, crf: int = 18,
                  progress: Callable[[float], None] | None = None) -> dict:
    info = probe(src)
    w, h = info["width"] & ~1, info["height"] & ~1  # yuv420p needs even dims
    mask = engine.prepare_mask(mask, (info["height"], info["width"]))[:h, :w]
    marks = [Propagator(mask, box) for box in mask_groups(mask, gap=48)]
    limit = 20.0 * float(np.clip(temporal, 0, 1))   # tolerated ring mismatch, in grey levels
    repaints = 0

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{info['fps']:.6f}", "-i", "-",
        "-i", src,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "veryfast", "-threads", str(CODEC_THREADS),
        *(["-rc-lookahead", "8"] if CODEC_THREADS == 1 else []), "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", dst,
    ]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cap = cv2.VideoCapture(src)
    total = max(info["frames"], 1)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = frame[:h, :w]
            out = frame.copy()
            for mark in marks:
                repaints += mark.step(
                    frame, out, limit=limit,
                    repaint=lambda img, m: refine(img, engine(img, m), m, refine_strength, seed=i))

            out = apply_preset(out, preset, for_video=True)
            enc.stdin.write(np.ascontiguousarray(out).tobytes())
            i += 1
            if progress and i % 5 == 0:
                progress(min(i / total, 0.99))
    finally:
        cap.release()
        if enc.stdin:
            enc.stdin.close()
        err = enc.stderr.read().decode(errors="ignore") if enc.stderr else ""
        rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-500:]}")
    if i == 0:
        raise RuntimeError("Could not decode any frames from the video")
    if progress:
        progress(1.0)
    log.info("video %dx%d: %d frames, engine ran %d times", w, h, i, repaints)
    return {"frames": i, "repaints": repaints}
