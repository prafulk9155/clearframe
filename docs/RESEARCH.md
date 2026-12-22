# How watermark removers actually work (research notes)

Every "AI watermark remover" on the web is the same two-stage pipeline:

```
input ──► 1. MASK (where is the mark?) ──► 2. INPAINT (fill the hole) ──► 3. REFINE ──► output
```

The differences between products are only in *how good* each stage is and
whether they run on GPU servers or in the browser.

## Stage 1 — Mask

| Approach | Used by | Notes |
|---|---|---|
| Manual brush / box | IOPaint, most web tools | Most reliable; always offered as fallback |
| Morphological top-hat | Classic CV | Finds thin bright/dark strokes (text). Good inside a user ROI |
| **Multi-frame consistency** | Dekel et al., CVPR 2017 (Google) | A watermark is identical across many images/frames while content changes. Median of gradients over the collection isolates it |
| Segmentation models (SAM, YOLO-seg, watermark detectors) | Commercial tools | Best automatic results; heavy |

ClearFrame implements the first three: brush/box, top-hat in ROI for images,
and signed-gradient median + frozen-pixel check for video (the multi-frame idea applied to
frames instead of a stock-photo collection).

## Stage 2 — Inpainting

| Model | Year | Quality | Cost |
|---|---|---|---|
| OpenCV Telea / Navier–Stokes | 2004 | OK for thin text on smooth areas; blurs texture | ~ms on CPU |
| **LaMa** (Fourier convolutions) | WACV 2022 | Excellent for watermarks; global receptive field handles big holes & repeated texture | ~0.5–2 s / 512² on CPU, ~50 ms GPU |
| **MI-GAN** | ICCV 2023 | Good on small and medium marks; artefacts on big holes | ~1 s / 512² on 1 CPU core, 13 MB |
| Stable Diffusion inpaint / SDXL | 2022+ | Can hallucinate new content; overkill & slower for watermarks | GPU required |
| ProPainter / E2FGVI (video) | 2022–23 | Flow-guided propagation — copies real pixels from other frames; temporally stable | GPU required |

LaMa is the de-facto engine behind IOPaint / lama-cleaner and most "remove
watermark" sites. ClearFrame can use it as an ONNX model (Apache-2.0,
~208 MB); MI-GAN (MIT) is included in the repo and is the default without LaMa.

**Tiling:** the models take 512×512 only. One crop around *all* marks resized to 512
blurs badly (two corners of a 12 MP photo: ~8×). Instead marks are grouped, and each
group is covered with overlapping, cross-faded 512 px tiles at native resolution. Only
holes thicker than ~144 px are downscaled. *Only masked pixels* are pasted back.

## Stage 3 — Refinement (what separates "pro" output from obvious edits)

1. **Feathered composite** — soft alpha at the mask border removes seams.
2. **Grain synthesis** — inpainted regions are unnaturally clean. Measure noise
   (MAD of high-pass) in a ring around the hole and re-inject it.
   Only the part that is missing, measured in the calmest blocks so texture is not counted.
3. **Border matching** — the difference between fill and photo along the border,
   extrapolated smoothly into the hole, removes brightness and colour drift.

All three are measured per mark: each one sits on a different background.

## Video specifics

Frame-by-frame image inpainting flickers. Options in order of quality:

1. Flow-guided video inpainting (ProPainter) — best; GPU only.
2. **Motion propagation** (ClearFrame, CPU) — track the camera motion around the mark,
   warp the previous finished frame, fill the hole from it. What slides under the mark
   is then real footage. The ring around the hole is checked in every frame; on a cut
   or mismatch the model repaints.
3. Plain per-frame — flickers.

## Semi-transparent marks: reverse alpha blending

A visible watermark is `I = α·W + (1−α)·B`. If `W` and `α` are known (estimated
from many frames/images, as in Dekel et al.), the original is recovered exactly:
`B = (I − α·W) / (1 − α)` — no hallucination at all. This is the best possible
result for semi-transparent overlays and is the main item on the roadmap.

## References

- Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions* (LaMa), WACV 2022
- Dekel, Rubinstein, Liu, Freeman, *On the Effectiveness of Visible Watermarks*, CVPR 2017
- Zhou et al., *ProPainter: Improving Propagation and Transformer for Video Inpainting*, ICCV 2023
- Telea, *An Image Inpainting Technique Based on the Fast Marching Method*, 2004
- IOPaint (formerly lama-cleaner) — open-source reference implementation of the crop strategy
