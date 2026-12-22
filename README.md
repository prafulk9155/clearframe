# ClearFrame

**Live demo:** https://clearframe-l1n9.onrender.com (free hosting: the first load can take about a minute)

Remove watermarks, logos, timestamps and unwanted objects from **images and videos** in the browser.
Paint over the mark (or let auto-detect find it), pick an engine, and download a refined, filtered result.

- **Three engines** — `migan` (MI-GAN AI, 13 MB, included, the default), `lama` (LaMa AI, 208 MB download, best quality) and `fast` (OpenCV, no AI, fallback)
- **Native-resolution tiles** — every mark is repaired at full resolution, however big the photo is or how far apart the marks are
- **Colour select** — click a colour (annotation pen, glow doodle, coloured logo) and every similar pixel is masked, glow halo included
- **Auto-detect** — multi-frame consistency for static video overlays; for images, draw a rough box and it tightens to the letters
- **Refinement** — per mark: border matching, missing grain, feathered seams. Everything else in the photo stays bit-exact, with its rotation and colour profile
- **Keep erasing** — continue on top of a result; several small passes beat one big mask
- **Output filters** — Natural / Crisp / Vivid / Matte
- **Video** — background jobs with progress, real pixels carried over from earlier frames along the camera motion (less flicker, AI runs only when needed), audio kept, H.264 + faststart
- **Before/after slider**, undo, brush/box/eraser, keyboard shortcuts (`B` `R` `E` `C` `[` `]` `Ctrl+Z`), paste from clipboard

How it works and why each piece was chosen: [docs/RESEARCH.md](docs/RESEARCH.md).

> Use only on media you own or are licensed to edit. Removing a rights holder's watermark can infringe copyright.

## Preview

| 1. Mark it | 2. Compare before and after |
| --- | --- |
| ![A box drawn over the text SAMPLE on a photo](docs/images/select.png) | ![Before and after slider with the text gone](docs/images/before-after.png) |

Made with the included `migan` engine. Sample photo: "coffee" from scikit-image, by Rachel Michetti (CC0).

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # also needs ffmpeg on PATH
bash scripts/download_model.sh           # optional: adds the larger LaMa engine (~208 MB)
uvicorn app.main:app --reload
# open http://localhost:8000
```

## Run with Docker

```bash
docker compose up -d --build                         # http://SERVER:8000
DOMAIN=erase.example.com docker compose --profile https up -d --build   # auto-HTTPS via Caddy
```

`docker build .` includes the MI-GAN engine; add `--build-arg WITH_LAMA=1` for LaMa too (compose does this).

### Deploy free on Render

`render.yaml` is a Blueprint: in Render choose **New → Blueprint**, pick this repo, deploy. The free plan (512 MB) runs MI-GAN: a 12 MP photo peaks around 430 MB. 720p video peaks around 500 MB and 1080p around 600 MB, so use a bigger instance for HD video. The free plan sleeps after ~15 min idle, so the first request takes ~1 min.

### Deploy on an Oracle Cloud Always-Free VM (Ampere ARM)

All dependencies have arm64 wheels, so build on the VM itself:

```bash
sudo apt-get install -y docker.io docker-compose-v2 git
git clone https://github.com/<you>/clearframe && cd clearframe
DOMAIN=erase.example.com sudo -E docker compose --profile https up -d --build
```

Open ports 80/443 in both the VCN security list and the VM firewall
(`sudo iptables -I INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT`).
If you front it with your own nginx instead, set `client_max_body_size 300m;` and `proxy_read_timeout 300s;`.

## API

| Method | Path | Body (multipart) | Returns |
|---|---|---|---|
| GET | `/api/health` | – | engines, presets, limits |
| POST | `/api/image/inpaint` | `image`, `mask` (PNG, white = remove), `engine`, `refine_strength` 0–1, `preset`, `fmt` png\|jpg | image bytes |
| POST | `/api/image/color-mask` | `image`, `colors` (#rrggbb,…), `tolerance`, `grow` | `{mask: dataURL}` |
| POST | `/api/image/detect` | `image`, box `x y w h` | `{mask: dataURL \| null}` |
| POST | `/api/video/detect` | `video` | `{mask: dataURL \| null}` |
| POST | `/api/video/inpaint` | `video`, `mask`, `engine`, `refine_strength`, `preset`, `temporal` 0–0.9 | `{job_id}` |
| GET | `/api/jobs/{id}` | – | status, progress |
| GET | `/api/jobs/{id}/result` | – | MP4 |

```bash
curl -F image=@photo.jpg -F mask=@mask.png -F engine=lama -F preset=natural \
     http://localhost:8000/api/image/inpaint -o clean.png
```

## Configuration (env vars)

| Var | Default | |
|---|---|---|
| `MIGAN_MODEL_PATH` | `models/migan_512.onnx` | MI-GAN model (in the repo; rebuilt with `scripts/export_migan.py`) |
| `LAMA_MODEL_PATH` | `models/lama_fp32.onnx` | LaMa model; used as the default when present |
| `CODEC_THREADS` | 0 (all cores) | video threads; set 1 to save RAM |
| `MAX_IMAGE_MB` / `MAX_IMAGE_SIDE` | 25 / 6000 | image limits |
| `MAX_VIDEO_MB` / `MAX_VIDEO_SECONDS` | 300 / 600 | video limits |
| `VIDEO_WORKERS` | 1 | concurrent video jobs |
| `JOB_TTL_SECONDS` | 3600 | finished jobs + temp files are purged after this |
| `ORT_THREADS` | all cores | ONNX Runtime intra-op threads |

## Architecture

```
static/ (vanilla JS, no build)      app/
  canvas mask editor  ──HTTP──►   main.py     FastAPI routes, limits, job queue
  compare slider                  engines.py  MI-GAN / LaMa / OpenCV, native-resolution tiles
  job polling                     detect.py   auto mask (video multi-frame / image strokes in a box)
                                  refine.py   seams, grain, colour, presets
                                  video.py    cv2 decode → propagate or inpaint → ffmpeg pipe (+audio)
```

## Tests

```bash
pip install pytest httpx && pytest -q
```
Synthetic watermark fixtures check: masked error drops >4×, unmasked pixels stay bit-exact,
video auto-detect hits >60% of the watermark, video jobs return MP4 with audio.

## Roadmap

1. **Reverse alpha-blending** for semi-transparent marks (exact recovery, no hallucination) — see research notes
2. ProPainter GPU worker for flow-guided video inpainting
3. Redis/RQ job queue + object storage for horizontal scaling
4. Moving-watermark tracking (per-frame masks)
5. Run MI-GAN in the browser (onnxruntime-web/WebGPU): no upload, no server CPU

## License

MIT for the code. MI-GAN model weights: MIT, (c) 2024 Picsart AI Research (`models/LICENSE-MIGAN`). LaMa model weights: Apache-2.0 (advimman/lama, ONNX export by Carve).
