"""Inpainting engines.

All engines share one interface: ``engine(image_bgr, mask) -> image_bgr``.

* ``fast``  - OpenCV Telea. No model, but it smears texture. Fallback only.
* ``migan`` - MI-GAN (ICCV 2023, MIT). 13 MB, ships with the repo, fits a 512 MB server.
* ``lama``  - LaMa (WACV 2022, Apache-2.0). ~208 MB download, needs ~2 GB RAM.

The AI models only accept 512x512, so *how* the photo is cut up decides the quality.
Marks are grouped, and each group is covered with overlapping 512px tiles at native
resolution. A tile is only downscaled when the hole itself is too thick for the model
to see enough context around it. (Squashing one crop around *all* marks into 512px,
the obvious approach, blurs a 12 MP photo ~8x as soon as two corners are marked.)
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

TILE = 512
OVERLAP = 128            # tiles cross-fade over this many px
MAX_HOLE_RADIUS = 72     # px, in model space: thicker holes are downscaled to fit
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def normalize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Return a uint8 {0,255} single-channel mask matching ``shape`` (h, w)."""
    if mask.ndim == 3:
        if mask.shape[2] == 4:
            # works for both "white on opaque black" (canvas export) and
            # "white strokes on transparent": luminance weighted by alpha
            mask = cv2.multiply(cv2.cvtColor(mask, cv2.COLOR_BGRA2GRAY),
                                cv2.extractChannel(mask, 3), scale=1 / 255)
        else:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    h, w = shape
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]


def mask_groups(mask: np.ndarray, gap: int) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1) of marks; marks closer than ~2*gap px share a box."""
    # group on a reduced copy (full-size label images cost 100s of MB on a phone photo),
    # then tighten each box on the real mask
    h, w = mask.shape
    f = max(1, max(h, w) // 1000)
    sh, sw = -(-h // f), -(-w // f)
    small = np.zeros((sh, sw), np.uint8)
    for dy in range(f):
        for dx in range(f):
            part = mask[dy::f, dx::f]
            np.maximum(small[:part.shape[0], :part.shape[1]], part,
                       out=small[:part.shape[0], :part.shape[1]])
    k = 2 * max(1, gap // f) + 1
    n, labels = cv2.connectedComponents(cv2.dilate(small, np.ones((k, k), np.uint8)))
    boxes = []
    for i in range(1, n):
        x, y, bw, bh = cv2.boundingRect(((labels == i) & (small > 0)).astype(np.uint8))
        x, y = x * f, y * f
        dx, dy, bw, bh = cv2.boundingRect(mask[y:y + bh * f, x:x + bw * f])
        boxes.append((x + dx, y + dy, x + dx + bw, y + dy + bh))
    return boxes


def pad_box(box, pad: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = shape
    return max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad)


def _starts(lo: int, hi: int, size: int) -> list[int]:
    """Tile offsets covering [lo, hi) inside an axis of ``size`` px (size >= TILE)."""
    span = hi - lo
    inner = TILE - OVERLAP                   # keep some context on both sides of the hole
    if span <= inner:
        n = 1
    else:
        n = int(np.ceil((span - inner) / (TILE - OVERLAP))) + 1
    total = TILE + (n - 1) * (TILE - OVERLAP)
    first = (lo + hi) // 2 - total // 2
    return sorted({int(np.clip(first + i * (TILE - OVERLAP), 0, size - TILE)) for i in range(n)})


class Engine:
    name = "base"
    label = "base"
    ai = False
    grow = 1     # mask dilation: anti-aliased edges of a mark otherwise leave a halo

    def fill(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Inpaint one group; returns an image of the same shape (only the hole matters)."""
        raise NotImplementedError

    def prepare_mask(self, mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        mask = normalize_mask(mask, shape)
        return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=self.grow)

    def __call__(self, image: np.ndarray, mask: np.ndarray, inplace: bool = False) -> np.ndarray:
        mask = normalize_mask(mask, image.shape[:2])
        out = image if inplace else image.copy()
        for box in mask_groups(mask, gap=48):
            x0, y0, x1, y1 = self._context(box, image.shape[:2])
            m = mask[y0:y1, x0:x1]
            filled = self.fill(image[y0:y1, x0:x1], m)
            hole = np.zeros_like(m)          # neighbours are other groups' business
            bx0, by0, bx1, by1 = box
            hole[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] = m[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
            sel = hole > 0
            out[y0:y1, x0:x1][sel] = filled[sel]   # unmasked pixels stay bit-exact
        return out

    def _context(self, box, shape):
        return pad_box(box, 24, shape)


class OpenCVEngine(Engine):
    name = "fast"
    label = "Basic (no AI, smooth areas only)"

    def fill(self, image, mask):
        # radius ~ stroke thickness; thicker masks need a wider neighbourhood
        dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
        return cv2.inpaint(image, mask, int(np.clip(dist.max() * 1.5, 3, 15)), cv2.INPAINT_TELEA)


class TiledEngine(Engine):
    """Shared logic for models with a fixed 512x512 input."""
    ai = True

    def __init__(self, model_path: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        # container-aware: os.cpu_count() reports the host's cores
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "0")) or cores or 1
        # Hand buffers back to the OS straight away. Costs no measurable time and cuts the
        # peak by ~150 MB, which decides whether this fits on a 512 MB server.
        opts.enable_cpu_mem_arena = opts.enable_mem_pattern = opts.enable_mem_reuse = False
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), opts, providers=providers)
        self._lock = threading.Lock()  # ORT is thread-safe, but one run at a time caps RAM
        log.info("%s loaded from %s (%s)", self.name, model_path, providers)

    def predict(self, tile: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """512x512 BGR uint8 + {0,255} mask -> 512x512 BGR float32 in 0..255."""
        raise NotImplementedError

    def _context(self, box, shape):
        # room for a full tile around small marks, and proportional context around big ones
        pad = max(TILE // 2, (box[2] - box[0]) // 2, (box[3] - box[1]) // 2)
        x0, y0, x1, y1 = pad_box(box, pad, shape)
        # near the photo's edge, take the missing context from the other side
        h, w = shape
        x0, x1 = max(0, min(x0, x1 - TILE)), min(w, max(x1, x0 + TILE))
        y0, y1 = max(0, min(y0, y1 - TILE)), min(h, max(y1, y0 + TILE))
        return x0, y0, x1, y1

    def fill(self, image, mask):
        h, w = image.shape[:2]
        radius = float(cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5).max())
        scale = min(1.0, MAX_HOLE_RADIUS / max(radius, 1.0))
        if scale == 1.0:
            return self._tiles(image, mask)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        small_m = np.where(cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0, 255, 0)
        res = self._tiles(small, small_m.astype(np.uint8))
        return cv2.resize(res, (w, h), interpolation=cv2.INTER_CUBIC)

    def _tiles(self, image, mask):
        h, w = image.shape[:2]
        ph, pw = max(0, TILE - h), max(0, TILE - w)
        if ph or pw:  # photo smaller than a tile: mirror it, never upscale (that blurs)
            pads = (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2)
            image = cv2.copyMakeBorder(image, *pads, cv2.BORDER_REFLECT)
            mask = cv2.copyMakeBorder(mask, *pads, cv2.BORDER_REFLECT)
        ih, iw = image.shape[:2]
        x, y, bw, bh = cv2.boundingRect(mask)
        ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).astype(np.float32)
        ramp = np.clip(ramp / OVERLAP, 0.01, 1)
        window = np.outer(ramp, ramp)
        acc = np.zeros((ih, iw, 3), np.float32)
        weight = np.zeros((ih, iw), np.float32)
        for ty in _starts(y, y + bh, ih):
            for tx in _starts(x, x + bw, iw):
                s = np.s_[ty:ty + TILE, tx:tx + TILE]
                if not mask[s].any():
                    continue
                acc[s] += self.predict(image[s], mask[s]) * window[..., None]
                weight[s] += window
        done = weight > 0
        out = image.copy()
        out[done] = np.clip(acc[done] / weight[done][:, None] + 0.5, 0, 255).astype(np.uint8)
        return out[ph // 2:ph // 2 + h, pw // 2:pw // 2 + w]


class MiganEngine(TiledEngine):
    name = "migan"
    label = "AI (MI-GAN, quick)"

    def predict(self, tile, mask):
        rgb = tile[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
        m = (mask > 0).astype(np.float32)[..., None]
        x = np.concatenate([0.5 - m, rgb * (1 - m)], axis=2).transpose(2, 0, 1)[None]
        with self._lock:
            out = self.session.run(None, {"input": x})[0][0]
        return np.clip(out.transpose(1, 2, 0)[:, :, ::-1] * 127.5 + 127.5, 0, 255)


class LamaEngine(TiledEngine):
    name = "lama"
    label = "AI Pro (LaMa, best quality)"

    def __init__(self, model_path: str):
        super().__init__(model_path)
        names = [i.name for i in self.session.get_inputs()]
        self._img = next((n for n in names if "image" in n.lower()), names[0])
        self._mask = next((n for n in names if "mask" in n.lower()), names[1])

    def predict(self, tile, mask):
        img = (tile[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        m = (mask > 0).astype(np.float32)[None, None]
        with self._lock:
            out = self.session.run(None, {self._img: img, self._mask: m})[0][0]
        if out.max() <= 1.5:  # some exports return [0,1], others [0,255]
            out = out * 255.0
        return np.clip(out.transpose(1, 2, 0)[:, :, ::-1], 0, 255).astype(np.float32)


class EngineRegistry:
    def __init__(self):
        self.engines: dict[str, Engine] = {}
        for cls, env, default in ((LamaEngine, "LAMA_MODEL_PATH", "lama_fp32.onnx"),
                                  (MiganEngine, "MIGAN_MODEL_PATH", "migan_512.onnx")):
            path = Path(os.getenv(env) or MODELS_DIR / default)
            if not path.exists():
                log.warning("%s model not found at %s", cls.name, path)
                continue
            try:
                self.engines[cls.name] = cls(str(path))
            except Exception:  # noqa: BLE001 - a broken model must not take the app down
                log.exception("Failed to load %s", cls.name)
        self.engines["fast"] = OpenCVEngine()

    @property
    def default(self) -> str:
        return next(iter(self.engines))   # best available first

    def get(self, name: str | None) -> Engine:
        return self.engines.get(name or self.default) or self.engines[self.default]

    def describe(self) -> list[dict]:
        return [{"id": k, "label": e.label, "ai": e.ai, "default": k == self.default}
                for k, e in self.engines.items()]
