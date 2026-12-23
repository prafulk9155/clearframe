import io
import os
import subprocess

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageCms

from app.detect import detect_image_mask, detect_video_mask
from app.engines import OpenCVEngine, TiledEngine, mask_groups
from app.main import app, engines
from app.refine import PRESETS, apply_preset, refine
from app.video import process_video

client = TestClient(app)


def scene(h=360, w=640, shift=0):
    """Smooth gradient + soft blobs: a stand-in for natural content."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = xx + shift
    img = np.dstack([
        120 + 60 * np.sin(xx / 70.0),
        110 + 50 * np.cos(yy / 55.0),
        130 + 40 * np.sin((xx + yy) / 90.0),
    ])
    return np.clip(img, 0, 255).astype(np.uint8)


def stamp(img, text="SAMPLE", org=(400, 330)):
    over = img.copy()
    cv2.putText(over, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4, cv2.LINE_AA)
    out = cv2.addWeighted(over, 0.6, img, 0.4, 0)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(m, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 4, cv2.LINE_AA)
    return out, cv2.dilate((m > 0).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))


def err(a, b, m):
    return float(np.abs(a.astype(int) - b.astype(int))[m > 0].mean())


def test_fast_engine_removes_watermark():
    clean = scene()
    marked, mask = stamp(clean)
    out = OpenCVEngine()(marked, mask)
    assert err(out, clean, mask) < err(marked, clean, mask) * 0.25
    # unmasked pixels must be untouched
    assert np.array_equal(out[mask == 0], marked[mask == 0])


def test_refine_keeps_outside_and_improves_seams():
    clean = scene()
    marked, mask = stamp(clean)
    raw = OpenCVEngine()(marked, mask)
    out = refine(marked, raw, mask, 0.7)
    far = cv2.dilate(mask, np.ones((31, 31), np.uint8)) == 0
    assert np.array_equal(out[far], marked[far])
    assert err(out, clean, mask) < err(marked, clean, mask) * 0.3


@pytest.mark.parametrize("preset", PRESETS)
def test_presets_run(preset):
    out = apply_preset(scene(), preset)
    assert out.shape == (360, 640, 3) and out.dtype == np.uint8


class SpyEngine(TiledEngine):
    """Tiling logic without a model: 'paints' the mean colour and records what it was given."""

    def __init__(self):
        self.tiles = []

    def predict(self, tile, mask):
        self.tiles.append((tile.copy(), mask.copy()))
        return np.full(tile.shape, tile[mask == 0].mean(axis=0), np.float32)


def test_far_apart_marks_are_separate_native_tiles():
    img = np.random.default_rng(0).integers(0, 255, (1500, 2000, 3), np.uint8)
    m = np.zeros(img.shape[:2], np.uint8)
    m[20:60, 20:200] = 255
    m[1420:1460, 1800:1960] = 255
    assert len(mask_groups(m, 48)) == 2
    spy = SpyEngine()
    out = spy(img, m)
    assert len(spy.tiles) == 2
    # native resolution: the tile is a verbatim cut of the photo, not a shrunken copy
    assert np.array_equal(spy.tiles[0][0], img[:512, :512])
    assert np.array_equal(out[m == 0], img[m == 0])
    assert (out[m > 0] != img[m > 0]).mean() > 0.9


def test_long_mark_is_fully_covered_by_tiles():
    img = np.full((700, 2400, 3), 90, np.uint8)
    m = np.zeros(img.shape[:2], np.uint8)
    m[300:340, 5:2395] = 255
    img[m > 0] = 255
    out = SpyEngine()(img, m)
    assert out.max() <= 91


@pytest.mark.parametrize("size", [(60, 80), (300, 2000), (513, 511)])
def test_odd_sizes(size):
    img = np.full((*size, 3), 90, np.uint8)
    m = np.zeros(size, np.uint8)
    m[10:30, 10:40] = 255
    img[m > 0] = 255
    out = SpyEngine()(img, m)
    assert out.shape == img.shape and out.max() <= 91


def test_bundled_ai_model_is_default_and_works():
    assert "migan" in engines.engines and engines.get(None).ai
    clean = scene()
    marked, mask = stamp(clean)
    out = engines.engines["migan"](marked, mask)
    assert err(out, clean, mask) < err(marked, clean, mask) * 0.25
    assert np.array_equal(out[mask == 0], marked[mask == 0])


def _post(img_bytes, mask, **data):
    return client.post("/api/image/inpaint", data={"engine": "fast", **data}, files={
        "image": ("a", img_bytes), "mask": ("m.png", cv2.imencode(".png", mask)[1].tobytes())})


def test_phone_photo_rotation_is_applied():
    """Camera JPEGs are stored sideways + an EXIF flag; the browser paints on the upright one."""
    ex = Image.Exif()
    ex[274] = 6
    buf = io.BytesIO()
    Image.fromarray(scene()).save(buf, "JPEG", exif=ex)        # 640x360 -> shown as 360x640
    m = np.zeros((640, 360), np.uint8)
    m[20:60, 20:120] = 255
    out = Image.open(io.BytesIO(_post(buf.getvalue(), m).content))
    assert out.size == (360, 640) and not out.getexif().get(274)


def test_output_keeps_colour_profile_and_untouched_pixels():
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buf = io.BytesIO()
    rgb = scene()
    Image.fromarray(rgb).save(buf, "PNG", icc_profile=icc)
    m = np.zeros(rgb.shape[:2], np.uint8)
    m[50:80, 50:120] = 255
    out = Image.open(io.BytesIO(_post(buf.getvalue(), m).content))
    assert out.info.get("icc_profile") == icc
    far = cv2.dilate(m, np.ones((15, 15), np.uint8)) == 0
    assert np.array_equal(np.array(out)[far], rgb[far])


def test_16_bit_image_keeps_brightness():
    img = np.full((200, 300, 3), 30000, np.uint16)
    m = np.zeros((200, 300), np.uint8)
    m[50:80, 50:120] = 255
    out = cv2.imdecode(np.frombuffer(_post(cv2.imencode(".png", img)[1].tobytes(), m).content,
                                     np.uint8), cv2.IMREAD_COLOR)
    assert abs(int(out[150, 200, 0]) - 117) <= 1


def test_video_reveals_real_pixels_instead_of_repainting(tmp_path):
    """Panning camera: what the logo hides now was visible a moment ago."""
    rng = np.random.default_rng(3)
    world = cv2.GaussianBlur(rng.integers(0, 255, (360, 1100, 3), np.uint8), (0, 0), 5)
    world = cv2.normalize(world, None, 20, 235, cv2.NORM_MINMAX)
    src, dst = str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4")
    vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    mask = np.zeros((360, 640), np.uint8)
    mask[290:330, 520:600] = 255
    for t in range(60):
        f = world[:, t * 5:t * 5 + 640].copy()
        f[mask > 0] = 255
        vw.write(f)
    vw.release()
    stats = process_video(src, dst, mask, OpenCVEngine())
    assert stats["frames"] == 60 and stats["repaints"] <= 4, stats
    cap = cv2.VideoCapture(dst)
    frames = [cap.read()[1] for _ in range(60)]
    assert err(frames[55], world[:, 275:915], mask) < 12


def test_image_detect_in_roi():
    marked, mask = stamp(scene())
    det = detect_image_mask(marked, (380, 290, 260, 60))
    inter = ((det > 0) & (mask > 0)).sum()
    assert inter / (mask > 0).sum() > 0.5


@pytest.fixture(scope="module")
def video_file(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("v") / "in.mp4")
    h, w = 360, 640
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
                             "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                             "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                             "-shortest", path], stdin=subprocess.PIPE)
    for t in range(50):
        frame, _ = stamp(scene(shift=t * 6))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    return path


def test_video_detect(video_file):
    _, truth = stamp(scene())
    det = detect_video_mask(video_file)
    assert det is not None
    hit = ((det > 0) & (truth > 0)).sum() / (truth > 0).sum()
    assert hit > 0.6, hit
    assert (det > 0).mean() < 0.1


def test_api_image_roundtrip():
    marked, mask = stamp(scene())
    r = client.post("/api/image/inpaint",
                    files={"image": ("a.png", cv2.imencode(".png", marked)[1].tobytes(), "image/png"),
                           "mask": ("m.png", cv2.imencode(".png", mask)[1].tobytes(), "image/png")},
                    data={"engine": "fast", "refine_strength": "0.6", "preset": "natural"})
    assert r.status_code == 200, r.text
    out = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape == marked.shape


def test_image_detect_covers_bold_letters_completely():
    img = scene()
    truth = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(truth, "BOLD", (150, 220), cv2.FONT_HERSHEY_DUPLEX, 3, 255, 14, cv2.LINE_AA)
    img[truth > 127] = 255
    det = detect_image_mask(img, (130, 130, 340, 110))
    assert (det[truth > 60] > 0).mean() > 0.99      # used to find only the outline


def test_video_detect_covers_solid_logo(tmp_path):
    rng = np.random.default_rng(5)
    world = cv2.GaussianBlur(rng.integers(0, 255, (360, 1100, 3), np.uint8), (0, 0), 3)
    world = cv2.normalize(world, None, 20, 235, cv2.NORM_MINMAX)
    path = str(tmp_path / "in.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 360))
    truth = np.zeros((360, 640), bool)
    truth[290:335, 470:620] = True
    for t in range(75):
        f = world[:, t * 5:t * 5 + 640].copy()
        f[truth] = (60, 200, 240)
        vw.write(f)
    vw.release()
    det = detect_video_mask(path) > 0
    assert det[truth].mean() > 0.97 and det.mean() < 0.12


def test_inplace_matches_copy():
    marked, mask = stamp(scene())
    eng = OpenCVEngine()
    a = refine(marked, eng(marked, mask), mask, 0.6)
    b = marked.copy()
    refine(b, eng(b, mask, inplace=True), mask, 0.6, inplace=True)
    assert np.abs(a.astype(int) - b).max() <= 2


def test_image_detect_needs_a_box():
    r = client.post("/api/image/detect", files={"image": ("a.png", cv2.imencode(".png", scene())[1].tobytes())})
    assert r.json()["mask"] is None and "box" in r.json()["message"]


def test_api_rejects_empty_mask():
    img = cv2.imencode(".png", scene())[1].tobytes()
    blank = cv2.imencode(".png", np.zeros((360, 640), np.uint8))[1].tobytes()
    r = client.post("/api/image/inpaint", files={"image": ("a.png", img), "mask": ("m.png", blank)})
    assert r.status_code == 400


def test_api_video_job(video_file):
    _, mask = stamp(scene())
    with open(video_file, "rb") as f:
        r = client.post("/api/video/inpaint",
                        files={"video": ("in.mp4", f.read(), "video/mp4"),
                               "mask": ("m.png", cv2.imencode(".png", mask)[1].tobytes())},
                        data={"engine": "fast"})
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    import time
    for _ in range(120):
        s = client.get(f"/api/jobs/{jid}").json()
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.25)
    assert s["status"] == "done", s
    res = client.get(f"/api/jobs/{jid}/result")
    assert res.status_code == 200 and len(res.content) > 1000
    out = os.path.join(os.path.dirname(video_file), "out.mp4")
    open(out, "wb").write(res.content)
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                              "-of", "csv=p=0", out], capture_output=True, text=True).stdout
    assert "video" in streams and "audio" in streams


def test_normalize_mask_rgba_variants():
    from app.engines import normalize_mask
    opaque = np.zeros((10, 10, 4), np.uint8); opaque[..., 3] = 255; opaque[2:4, 2:4, :3] = 255
    transp = np.zeros((10, 10, 4), np.uint8); transp[2:4, 2:4] = 255
    for m in (opaque, transp):
        out = normalize_mask(m, (10, 10))
        assert out.sum() == 4 * 255, out


def test_color_mask_selects_coloured_overlay():
    from app.colormask import color_mask
    img = scene()
    cv2.line(img, (50, 50), (500, 300), (60, 150, 250), 8)  # orange stroke (BGR)
    truth = np.zeros(img.shape[:2], np.uint8)
    cv2.line(truth, (50, 50), (500, 300), 255, 8)
    m = color_mask(img, [(250, 150, 60)], 30, 2)
    assert ((m > 0) & (truth > 0)).sum() / (truth > 0).sum() > 0.95
    assert (m > 0).mean() < 0.08
    r = client.post("/api/image/color-mask",
                    files={"image": ("a.png", cv2.imencode(".png", img)[1].tobytes())},
                    data={"colors": "#fa963c", "tolerance": "30"})
    assert r.status_code == 200 and r.json()["coverage"] > 0
