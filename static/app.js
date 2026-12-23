"use strict";
const $ = (id) => document.getElementById(id);

const S = {
  mode: "image", file: null, W: 0, H: 0, base: null, tool: "brush", size: 28,
  drawing: false, last: null, rectStart: null, rectNow: null, undo: [],
  objectURLs: [], pollTimer: null, original: null, name: "", video: null, job: 0,
};
const view = $("view"), vctx = view.getContext("2d");
const mask = document.createElement("canvas"), mctx = mask.getContext("2d");
const tint = document.createElement("canvas"), tctx = tint.getContext("2d");

// ---------- boot ----------
fetch("/api/health").then((r) => r.json()).then((h) => {
  const sel = $("engine");
  sel.innerHTML = h.engines.map((e) => `<option value="${e.id}" ${e.default ? "selected" : ""}>${e.label}</option>`).join("");
  $("engineStatus").textContent = h.engines.some((e) => e.ai) ? "AI ready" : "Basic mode (AI model missing)";
}).catch(() => { $("engineStatus").textContent = "API offline"; });

// ---------- mode tabs ----------
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setMode(t.dataset.mode)));
function setMode(mode) {
  S.mode = mode;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.mode === mode));
  document.querySelectorAll(".video-only").forEach((e) => e.classList.toggle("hidden", mode !== "video"));
  document.querySelectorAll(".image-only").forEach((e) => e.classList.toggle("hidden", mode !== "image"));
  $("fileInput").accept = mode === "image" ? "image/*" : "video/*";
  $("dropHint").textContent = mode === "image" ? "PNG, JPG, WEBP" : "MP4, MOV, WEBM — static watermark/logo";
  document.querySelector(".drop-inner strong").textContent = mode === "image" ? "Drop an image" : "Drop a video";
  $("runBtn").textContent = mode === "image" ? "Remove" : "Process video";
  reset();
}

// ---------- file loading ----------
const drop = $("drop");
$("fileInput").addEventListener("change", (e) => e.target.files[0] && load(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && load(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])][0];
  if (f && f.type.startsWith("image/")) { setMode("image"); load(f); }
});

function track(url) { S.objectURLs.push(url); return url; }

async function load(file) {
  const isVideo = file.type.startsWith("video/");
  if (isVideo !== (S.mode === "video")) setMode(isVideo ? "video" : "image");
  S.file = S.original = file;
  S.name = file.name.replace(/\.[^.]+$/, "") || (isVideo ? "video" : "image");
  showError("");
  try {
    S.base = isVideo ? await firstFrame(file) : await loadImage(track(URL.createObjectURL(file)));
  } catch (err) { return showError("Could not read this file: " + err.message); }
  S.W = S.base.naturalWidth || S.base.width;
  S.H = S.base.naturalHeight || S.base.height;
  for (const c of [view, mask, tint]) { c.width = S.W; c.height = S.H; }
  mctx.clearRect(0, 0, S.W, S.H);
  S.undo = [];
  drop.classList.add("hidden");
  $("editor").classList.remove("hidden");
  showEditor();
  render();
  updateRun();
}

function loadImage(src) {
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error("decode failed")); i.src = src; });
}

function firstFrame(file) {
  return new Promise((res, rej) => {
    const v = S.video = document.createElement("video");
    v.muted = true; v.playsInline = true; v.preload = "auto";
    v.src = track(URL.createObjectURL(file));
    v.onerror = () => rej(new Error("browser cannot decode this video"));
    const c = document.createElement("canvas");
    v.onloadeddata = () => {
      $("frameSeek").max = v.duration || 1;
      $("frameSeek").value = v.currentTime = Math.min(0.1, (v.duration || 1) / 2);
    };
    v.onseeked = () => {
      if (!c.width || c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
      c.getContext("2d").drawImage(v, 0, 0);
      if (S.base === c) render();
      res(c);
    };
  });
}
// the mark may only be visible later in the clip, so any frame can be painted on
$("frameSeek").addEventListener("input", (e) => { if (S.video) S.video.currentTime = +e.target.value; });

// ---------- rendering ----------
let raf = 0;
function render() {
  if (raf) return;
  raf = requestAnimationFrame(() => {
    raf = 0;
    vctx.globalAlpha = 1;
    vctx.drawImage(S.base, 0, 0);
    tctx.globalCompositeOperation = "source-over";
    tctx.clearRect(0, 0, S.W, S.H);
    tctx.drawImage(mask, 0, 0);
    tctx.globalCompositeOperation = "source-in";
    tctx.fillStyle = "#ff3d6e";
    tctx.fillRect(0, 0, S.W, S.H);
    vctx.globalAlpha = 0.55;
    vctx.drawImage(tint, 0, 0);
    vctx.globalAlpha = 1;
    if (S.rectStart && S.rectNow) {
      const r = rectOf(S.rectStart, S.rectNow);
      vctx.setLineDash([8 * scale(), 6 * scale()]);
      vctx.lineWidth = 2 * scale();
      vctx.strokeStyle = S.tool === "erase" ? "#fff" : "#ff3d6e";
      vctx.strokeRect(r.x, r.y, r.w, r.h);
      vctx.setLineDash([]);
    }
  });
}
const scale = () => S.W / (view.clientWidth || S.W);

// ---------- drawing ----------
document.querySelectorAll(".tool").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));
function setTool(t) { S.tool = t; document.querySelectorAll(".tool").forEach((b) => b.classList.toggle("active", b.dataset.tool === t)); }
$("brushSize").addEventListener("input", (e) => { S.size = +e.target.value; $("brushVal").textContent = S.size; });

function pt(e) {
  const r = view.getBoundingClientRect();
  return { x: (e.clientX - r.left) * (S.W / r.width), y: (e.clientY - r.top) * (S.H / r.height) };
}
function rectOf(a, b) { return { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(a.x - b.x), h: Math.abs(a.y - b.y) }; }
function pushUndo() {
  S.undo.push(mctx.getImageData(0, 0, S.W, S.H));
  // a 24 MP photo needs ~100 MB per step: cap by memory, not only by count
  const keep = Math.max(2, Math.min(20, Math.floor(300e6 / (S.W * S.H * 4))));
  while (S.undo.length > keep) S.undo.shift();
}
function stroke(a, b) {
  mctx.globalCompositeOperation = S.tool === "erase" ? "destination-out" : "source-over";
  mctx.strokeStyle = mctx.fillStyle = "#fff";
  mctx.lineCap = mctx.lineJoin = "round";
  mctx.lineWidth = S.size * scale();
  mctx.beginPath(); mctx.moveTo(a.x, a.y); mctx.lineTo(b.x, b.y); mctx.stroke();
}

$("tolerance").addEventListener("input", (e) => { $("tolVal").textContent = e.target.value; });

async function pickColor(p) {
  const c = document.createElement("canvas"); c.width = S.W; c.height = S.H;
  const x = c.getContext("2d"); x.drawImage(S.base, 0, 0);
  const d = x.getImageData(Math.floor(p.x), Math.floor(p.y), 1, 1).data;
  const hex = "#" + [d[0], d[1], d[2]].map((v) => v.toString(16).padStart(2, "0")).join("");
  $("hint").textContent = `Selecting everything close to ${hex}…`;
  const fd = new FormData();
  // photos: send the original file (a PNG re-encode of a phone photo can exceed the upload limit)
  fd.append("image", S.mode === "image" ? S.file : await new Promise((r) => c.toBlob(r, "image/png")), "frame.png");
  fd.append("colors", hex);
  fd.append("tolerance", $("tolerance").value);
  try {
    const j = await api("/api/image/color-mask", fd).then((r) => r.json());
    await applyMaskURL(j.mask, true);
    $("hint").textContent = `Added ${hex} (${(j.coverage * 100).toFixed(1)}% of image). Click more colours, erase mistakes, or brush what's left.`;
  } catch (err) { showError(err.message); }
}

view.addEventListener("pointerdown", (e) => {
  if (!S.base) return;
  if (S.tool === "color") { pickColor(pt(e)); return; }
  view.setPointerCapture(e.pointerId);
  pushUndo();
  S.drawing = true;
  const p = pt(e);
  if (S.tool === "rect" || (S.tool === "erase" && e.shiftKey)) { S.rectStart = p; S.rectNow = p; }
  else { S.last = p; stroke(p, p); }
  render();
});
view.addEventListener("pointermove", (e) => {
  if (!S.drawing) return;
  const p = pt(e);
  if (S.rectStart) S.rectNow = p;
  else { stroke(S.last, p); S.last = p; }
  render();
});
const endDraw = () => {
  if (!S.drawing) return;
  S.drawing = false;
  if (S.rectStart && S.rectNow) {
    const r = rectOf(S.rectStart, S.rectNow);
    mctx.globalCompositeOperation = S.tool === "erase" ? "destination-out" : "source-over";
    mctx.fillStyle = "#fff";
    if (r.w > 2 && r.h > 2) mctx.fillRect(r.x, r.y, r.w, r.h);
  }
  S.rectStart = S.rectNow = null;
  render(); updateRun();
};
view.addEventListener("pointerup", endDraw);
view.addEventListener("pointercancel", endDraw);

$("undoBtn").addEventListener("click", undo);
function undo() { const d = S.undo.pop(); if (d) { mctx.putImageData(d, 0, 0); render(); updateRun(); } }
$("clearBtn").addEventListener("click", () => { pushUndo(); mctx.clearRect(0, 0, S.W, S.H); render(); updateRun(); });
$("newBtn").addEventListener("click", reset);
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || !S.base || view.classList.contains("hidden")) return;
  if ((e.ctrlKey || e.metaKey) && e.key === "z") { e.preventDefault(); undo(); }
  else if (e.ctrlKey || e.metaKey || e.altKey) return;
  else if (e.key === "b") setTool("brush");
  else if (e.key === "r") setTool("rect");
  else if (e.key === "e") setTool("erase");
  else if (e.key === "c") setTool("color");
  else if (e.key === "[") { $("brushSize").value = S.size = Math.max(4, S.size - 4); $("brushVal").textContent = S.size; }
  else if (e.key === "]") { $("brushSize").value = S.size = Math.min(160, S.size + 4); $("brushVal").textContent = S.size; }
});

const probeCanvas = document.createElement("canvas");
function maskBBox() { // scanned on a small copy: a full 24 MP scan froze the page after every stroke
  const f = Math.min(1, 800 / Math.max(S.W, S.H)), w = Math.ceil(S.W * f), h = Math.ceil(S.H * f);
  probeCanvas.width = w; probeCanvas.height = h;
  const x2 = probeCanvas.getContext("2d", { willReadFrequently: true });
  x2.drawImage(mask, 0, 0, w, h);
  const d = x2.getImageData(0, 0, w, h).data;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (d[(y * w + x) * 4 + 3] > 0) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return null;
  const X = Math.floor(x0 / f), Y = Math.floor(y0 / f);
  return { x: X, y: Y, w: Math.min(S.W, Math.ceil((x1 + 1) / f)) - X, h: Math.min(S.H, Math.ceil((y1 + 1) / f)) - Y };
}
function hasMask() { return !!S.base && S.W > 0 && !!maskBBox(); }
function updateRun() { $("runBtn").disabled = !S.file || !hasMask(); }

function maskBlob() {
  const c = document.createElement("canvas"); c.width = S.W; c.height = S.H;
  const x = c.getContext("2d");
  x.fillStyle = "#000"; x.fillRect(0, 0, S.W, S.H); x.drawImage(mask, 0, 0);
  return new Promise((r) => c.toBlob(r, "image/png"));
}

async function applyMaskURL(url, merge = false) {
  const img = await loadImage(url);
  const c = document.createElement("canvas"); c.width = S.W; c.height = S.H;
  const x = c.getContext("2d"); x.drawImage(img, 0, 0, S.W, S.H);
  const id = x.getImageData(0, 0, S.W, S.H);
  for (let i = 0; i < id.data.length; i += 4) { const v = id.data[i]; id.data[i + 3] = v > 127 ? 255 : 0; id.data[i] = id.data[i + 1] = id.data[i + 2] = 255; }
  pushUndo();
  mctx.globalCompositeOperation = "source-over";
  if (merge) { x.putImageData(id, 0, 0); mctx.drawImage(c, 0, 0); } else mctx.putImageData(id, 0, 0);
  render(); updateRun();
}

// ---------- auto-detect ----------
$("autoBtn").addEventListener("click", async () => {
  if (!S.file) return;
  if (S.mode === "image" && !hasMask()) {
    setTool("rect");
    return showError("Draw a rough box around the mark first. Auto-detect then tightens it to the letters.");
  }
  const btn = $("autoBtn"); btn.disabled = true; btn.textContent = "Detecting…"; showError("");
  try {
    const fd = new FormData();
    let url;
    if (S.mode === "image") {
      fd.append("image", S.file);
      const box = maskBBox(); // a rough box/scribble = region to search in
      if (box) { fd.append("x", box.x); fd.append("y", box.y); fd.append("w", box.w); fd.append("h", box.h); }
      url = "/api/image/detect";
    } else { fd.append("video", S.file); url = "/api/video/detect"; }
    const j = await api(url, fd).then((r) => r.json());
    if (!j.mask) showError(j.message || "Nothing detected — paint the mask manually.");
    else await applyMaskURL(j.mask);
  } catch (e) { showError(e.message); }
  finally { btn.disabled = false; btn.textContent = "✨ Auto-detect"; }
});

// ---------- processing ----------
["refine", "temporal"].forEach((id) => $(id).addEventListener("input", (e) => { $(id + "Val").textContent = (+e.target.value).toFixed(2); }));

async function api(url, body) {
  const r = await fetch(url, { method: "POST", body });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
  return r;
}

$("runBtn").addEventListener("click", async () => {
  const job = ++S.job; // a result that arrives after "New file" must not be shown
  showError(""); setBusy(true);
  const fd = new FormData();
  fd.append(S.mode === "image" ? "image" : "video", S.file);
  fd.append("mask", await maskBlob(), "mask.png");
  fd.append("engine", $("engine").value);
  fd.append("refine_strength", $("refine").value);
  fd.append("preset", $("preset").value);
  try {
    if (S.mode === "image") {
      fd.append("fmt", $("fmt").value);
      progress(0.5, "Removing…");
      const r = await api("/api/image/inpaint", fd);
      const blob = await r.blob();
      if (job !== S.job) return;
      S.result = new File([blob], S.name, { type: blob.type });
      showImageResult(track(URL.createObjectURL(blob)), `${r.headers.get("X-Engine")} · ${r.headers.get("X-Process-Ms")} ms`);
    } else {
      fd.append("temporal", $("temporal").value);
      progress(0, "Uploading…");
      const { job_id } = await api("/api/video/inpaint", fd).then((r) => r.json());
      await pollJob(job_id);
    }
  } catch (e) { if (job === S.job) { showError(e.message); setBusy(false); } }
});

function pollJob(id) {
  return new Promise((resolve, reject) => {
    const tick = async () => {
      try {
        const j = await fetch(`/api/jobs/${id}`).then((r) => r.json());
        if (j.status === "error") return reject(new Error(j.error || "Processing failed"));
        if (j.status === "done") { showVideoResult(`/api/jobs/${id}/result`, j.seconds); return resolve(); }
        progress(j.progress, j.status === "queued" ? "Queued…" : `Processing ${Math.round(j.progress * 100)}%`);
        S.pollTimer = setTimeout(tick, 1000);
      } catch (e) { reject(e); }
    };
    tick();
  });
}

function showImageResult(url, meta) {
  setBusy(false);
  const beforeURL = track(URL.createObjectURL(S.original));
  $("beforeImg").src = beforeURL; $("afterImg").src = url;
  view.classList.add("hidden"); $("compare").classList.remove("hidden");
  setCompare(50);
  const ext = $("fmt").value;
  $("downloadBtn").href = url;
  $("downloadBtn").download = S.name + `-clean.${ext}`;
  $("resultActions").classList.remove("hidden"); $("continueBtn").classList.remove("hidden");
  $("hint").textContent = `Done (${meta}). Drag across the image to compare.`;
}
function showVideoResult(url, secs) {
  setBusy(false);
  const v = $("resultVideo"); v.src = url;
  view.classList.add("hidden"); v.classList.remove("hidden");
  $("downloadBtn").href = url;
  $("downloadBtn").download = S.name + "-clean.mp4";
  $("resultActions").classList.remove("hidden"); $("continueBtn").classList.add("hidden");
  $("hint").textContent = `Done in ${secs}s.`;
}
function showEditor() {
  view.classList.remove("hidden");
  $("compare").classList.add("hidden");
  $("resultVideo").classList.add("hidden"); $("resultVideo").removeAttribute("src");
  $("resultActions").classList.add("hidden");
  $("hint").textContent = S.mode === "image"
    ? "Paint over what you want to remove, a little past its edges. For text, draw a rough box, then Auto-detect tightens it to the letters."
    : "Paint over the logo. The mask applies to every frame. Not visible yet? Move the Frame slider. Auto-detect finds static logos.";
}
$("editAgainBtn").addEventListener("click", showEditor);
// keep erasing on top of the result: several small passes beat one big mask
$("continueBtn").addEventListener("click", async () => {
  S.base = await loadImage(track(URL.createObjectURL(S.result)));
  S.file = S.result;
  mctx.clearRect(0, 0, S.W, S.H); S.undo = [];
  showEditor(); render(); updateRun();
});

// ---------- brush cursor ----------
const ringEl = $("brushRing");
function moveRing(e) {
  const on = (S.tool === "brush" || S.tool === "erase") && e.pointerType !== "touch";
  ringEl.classList.toggle("hidden", !on);
  view.style.cursor = on ? "none" : "crosshair";
  const r = $("canvasWrap").getBoundingClientRect();
  ringEl.style.width = ringEl.style.height = S.size + "px";
  ringEl.style.transform = `translate(${e.clientX - r.left - S.size / 2}px, ${e.clientY - r.top - S.size / 2}px)`;
}
view.addEventListener("pointermove", moveRing);
view.addEventListener("pointerleave", () => ringEl.classList.add("hidden"));
$("compareSlider").addEventListener("input", (e) => setCompare(+e.target.value));
function setCompare(v) {
  $("compareSlider").value = v;
  $("afterClip").style.clipPath = `inset(0 0 0 ${v}%)`;
  $("compare").style.setProperty("--pos", v + "%");
}

function setBusy(b) {
  $("runBtn").disabled = b || !hasMask();
  $("progress").classList.toggle("hidden", !b);
  if (!b) progress(0, "");
}
function progress(p, text) { $("bar").style.width = Math.round(p * 100) + "%"; $("progressText").textContent = text; }
function showError(m) { $("error").textContent = m; $("error").classList.toggle("hidden", !m); }

function reset() {
  clearTimeout(S.pollTimer); S.job++; S.video = null; S.original = S.result = null;
  S.objectURLs.forEach(URL.revokeObjectURL); S.objectURLs = [];
  S.file = null; S.base = null; S.undo = [];
  $("fileInput").value = "";
  $("editor").classList.add("hidden"); drop.classList.remove("hidden");
  setBusy(false); showError(""); updateRun();
}

setMode("image");
