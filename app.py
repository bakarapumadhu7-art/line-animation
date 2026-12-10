import os
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(BASE_DIR, "radha.jpg")
DEFAULT_SIZE = 600


def extract_contours_from_image(img, preserve_aspect=False):
    """Extract colored Canny edge contours from a BGR OpenCV image."""
    orig_h, orig_w = img.shape[:2]
    if preserve_aspect and orig_w > 0 and orig_h > 0:
        scale = DEFAULT_SIZE / max(orig_w, orig_h)
        target_w = max(1, int(round(orig_w * scale)))
        target_h = max(1, int(round(orig_h * scale)))
    else:
        target_w, target_h = DEFAULT_SIZE, DEFAULT_SIZE

    resized = cv2.resize(img, (target_w, target_h))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    strokes = []
    for cnt in contours:
        if len(cnt) < 8:
            continue

        first_x, first_y = int(cnt[0][0][0]), int(cnt[0][0][1])
        b, g, r = [int(v) for v in resized[first_y, first_x]]

        if r < 40 and g < 40 and b < 40:
            color = "rgb(0, 200, 255)"
        else:
            color = (
                f"rgb({min(int(r * 1.3), 255)}, "
                f"{min(int(g * 1.3), 255)}, "
                f"{min(int(b * 1.3), 255)})"
            )

        points = [[int(pt[0][0]), int(pt[0][1])] for pt in cnt]
        strokes.append({"color": color, "points": points})

    return strokes, target_w, target_h


def load_default_sketch():
    """Load and extract contours for the default radha.jpg image."""
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {IMAGE_PATH}")
    return extract_contours_from_image(img, preserve_aspect=False)


DEFAULT_STROKES, DEFAULT_W, DEFAULT_H = load_default_sketch()

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Radha Krishna Python Color Sketch</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: #0b0d12;
      color: #e6edf3;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 20px;
      gap: 14px;
    }
    h1 {
      margin: 0;
      font-size: 1.25rem;
      font-weight: 600;
      letter-spacing: 0.02em;
    }
    .subtitle {
      margin: -6px 0 0;
      font-size: 0.85rem;
      color: #8b949e;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: center;
      gap: 10px;
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 10px;
      padding: 10px 16px;
      font-size: 0.9rem;
      max-width: 750px;
      width: 100%;
    }
    button, .file-btn {
      background: #1f6feb;
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 6px 14px;
      font-size: 0.88rem;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-family: inherit;
    }
    .file-btn {
      background: #238636;
    }
    button.secondary {
      background: #21262d;
      border: 1px solid #30363d;
    }
    button:hover, .file-btn:hover { opacity: 0.9; }
    input[type="file"] { display: none; }
    label.speed-label {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    #status {
      color: #8b949e;
      margin-left: auto;
      font-size: 0.85rem;
    }
    .canvas-wrap {
      position: relative;
      border-radius: 8px;
    }
    .canvas-wrap.drag-over::after {
      content: "Drop image here to sketch";
      position: absolute;
      inset: 0;
      background: rgba(31, 111, 235, 0.25);
      border: 2px dashed #58a6ff;
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.1rem;
      font-weight: 600;
      color: #ffffff;
      pointer-events: none;
    }
    canvas {
      display: block;
      background: #000000;
      border: 1px solid #30363d;
      border-radius: 8px;
      max-width: 100%;
      height: auto;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.6);
    }
  </style>
</head>
<body>
  <h1>Python Color Sketch Drawing</h1>
  <p class="subtitle">Click <strong>Insert Image</strong> or drag &amp; drop any photo onto the canvas</p>
  <div class="controls">
    <label class="file-btn" for="imageInput">
      Insert Image
      <input id="imageInput" type="file" accept="image/*" />
    </label>
    <button id="defaultBtn" class="secondary">Default (radha.jpg)</button>
    <button id="replayBtn">Replay</button>
    <button id="toggleBtn" class="secondary">Pause</button>
    <button id="instantBtn" class="secondary">Draw All</button>
    <label class="speed-label">
      Speed
      <input id="speedSlider" type="range" min="10" max="300" value="60" />
    </label>
    <span id="status">Loading contours...</span>
  </div>
  <div id="canvasWrap" class="canvas-wrap">
    <canvas id="sketchCanvas" width="750" height="750"></canvas>
  </div>

  <script>
    const canvas = document.getElementById("sketchCanvas");
    const canvasWrap = document.getElementById("canvasWrap");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const imageInput = document.getElementById("imageInput");
    const defaultBtn = document.getElementById("defaultBtn");
    const replayBtn = document.getElementById("replayBtn");
    const toggleBtn = document.getElementById("toggleBtn");
    const instantBtn = document.getElementById("instantBtn");
    const speedSlider = document.getElementById("speedSlider");

    let strokes = [];
    let imageWidth = 600;
    let imageHeight = 600;
    let activeName = "radha.jpg";
    let offsetX = 75;
    let offsetY = 75;
    let strokeIdx = 0;
    let pointIdx = 0;
    let paused = false;
    let animId = null;

    function resetCanvas() {
      offsetX = (canvas.width - imageWidth) / 2;
      offsetY = (canvas.height - imageHeight) / 2;
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      strokeIdx = 0;
      pointIdx = 0;
    }

    function drawAll() {
      if (animId) cancelAnimationFrame(animId);
      resetCanvas();
      for (const stroke of strokes) {
        const pts = stroke.points;
        if (pts.length < 2) continue;
        ctx.strokeStyle = stroke.color;
        ctx.beginPath();
        ctx.moveTo(pts[0][0] + offsetX, pts[0][1] + offsetY);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i][0] + offsetX, pts[i][1] + offsetY);
        }
        ctx.stroke();
      }
      strokeIdx = strokes.length;
      paused = false;
      toggleBtn.textContent = "Pause";
      statusEl.textContent = `${activeName}: Complete (${strokes.length} contours)`;
    }

    function step() {
      if (paused) return;

      let budget = Number(speedSlider.value);
      while (budget > 0 && strokeIdx < strokes.length) {
        const stroke = strokes[strokeIdx];
        const pts = stroke.points;

        if (pointIdx === 0) {
          pointIdx = 1;
        }

        ctx.strokeStyle = stroke.color;
        ctx.beginPath();
        const startPt = pts[pointIdx - 1];
        ctx.moveTo(startPt[0] + offsetX, startPt[1] + offsetY);

        while (budget > 0 && pointIdx < pts.length) {
          const pt = pts[pointIdx];
          ctx.lineTo(pt[0] + offsetX, pt[1] + offsetY);
          pointIdx++;
          budget--;
        }
        ctx.stroke();

        if (pointIdx >= pts.length) {
          strokeIdx++;
          pointIdx = 0;
        }
      }

      if (strokeIdx < strokes.length) {
        statusEl.textContent = `${activeName}: ${strokeIdx} / ${strokes.length}`;
        animId = requestAnimationFrame(step);
      } else {
        statusEl.textContent = `${activeName}: Complete (${strokes.length} contours)`;
      }
    }

    function startAnimation() {
      if (animId) cancelAnimationFrame(animId);
      resetCanvas();
      paused = false;
      toggleBtn.textContent = "Pause";
      animId = requestAnimationFrame(step);
    }

    function applySketchData(data) {
      strokes = data.strokes || [];
      imageWidth = data.width || 600;
      imageHeight = data.height || 600;
      activeName = data.name || "image";
      startAnimation();
    }

    async function loadDefault() {
      statusEl.textContent = "Loading radha.jpg...";
      try {
        const res = await fetch("/api/contours");
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to load");
        applySketchData(data);
      } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
      }
    }

    async function uploadImage(file) {
      if (!file) return;
      statusEl.textContent = `Processing ${file.name}...`;
      const formData = new FormData();
      formData.append("image", file);
      try {
        const res = await fetch("/api/contours", {
          method: "POST",
          body: formData,
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to process image");
        applySketchData(data);
      } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
      } finally {
        imageInput.value = "";
      }
    }

    imageInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        uploadImage(e.target.files[0]);
      }
    });

    canvasWrap.addEventListener("dragover", (e) => {
      e.preventDefault();
      canvasWrap.classList.add("drag-over");
    });
    canvasWrap.addEventListener("dragleave", () => {
      canvasWrap.classList.remove("drag-over");
    });
    canvasWrap.addEventListener("drop", (e) => {
      e.preventDefault();
      canvasWrap.classList.remove("drag-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) uploadImage(file);
    });

    defaultBtn.addEventListener("click", loadDefault);
    replayBtn.addEventListener("click", startAnimation);
    instantBtn.addEventListener("click", drawAll);
    toggleBtn.addEventListener("click", () => {
      if (strokeIdx >= strokes.length) return;
      paused = !paused;
      toggleBtn.textContent = paused ? "Resume" : "Pause";
      if (!paused) animId = requestAnimationFrame(step);
    });

    loadDefault();
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")


@app.route("/api/contours", methods=["GET"])
def get_default_contours():
    return jsonify(
        {
            "name": "radha.jpg",
            "width": DEFAULT_W,
            "height": DEFAULT_H,
            "strokes": DEFAULT_STROKES,
        }
    )


@app.route("/api/contours", methods=["POST"])
def upload_contours():
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify({"error": "No image file provided."}), 400

    raw = file.read()
    if not raw:
        return jsonify({"error": "Uploaded file is empty."}), 400

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Unsupported or invalid image file."}), 400

    strokes, width, height = extract_contours_from_image(img, preserve_aspect=True)
    return jsonify(
        {
            "name": file.filename,
            "width": width,
            "height": height,
            "strokes": strokes,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
