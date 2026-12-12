"""SignBridge: Real-Time Cloud Sign Language Bridge.

The browser sends camera frames; all recognition runs here. Speech runs in the browser.
"""

import base64
import json
import math
import os

from flask import Flask, jsonify, render_template, request

import recognizer
from signs import MODES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.config["MAX_FORM_MEMORY_SIZE"] = 1024 * 1024
MAX_CUSTOM = 20
SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "samples")


def sample_url(sign):
    for ext in ("jpg", "png"):
        if os.path.exists(os.path.join(SAMPLES, f"{sign}.{ext}")):
            return f"/static/samples/{sign}.{ext}"
    return None


def custom_templates(raw):
    """Validate client-taught signs: a list of {name, vector of 63 finite numbers}."""
    if not isinstance(raw, list):
        return []
    templates = []
    for item in raw[:MAX_CUSTOM]:
        if not isinstance(item, dict):
            continue
        name, vector = item.get("name"), item.get("vector")
        if (isinstance(name, str) and 0 < len(name.strip()) <= 60 and isinstance(vector, list) and len(vector) == 63
                and all(isinstance(v, (int, float)) and abs(v) < 100 and math.isfinite(v) for v in vector)):
            templates.append((name.strip(), vector))
    return templates


def answer(image_bytes, error, mode, custom):
    mode = mode or "phrases"
    if not isinstance(mode, str) or mode not in MODES:
        return jsonify({"success": False, "error": "Unknown mode"}), 400
    rgb = recognizer.decode(image_bytes) if image_bytes else None
    if rgb is None:
        return jsonify({"success": False, "error": error}), 400
    return jsonify({"success": True, **recognizer.recognize(rgb, mode, custom_templates(custom))})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "app": "SignBridge"})


@app.route("/api/gestures")
def api_gestures():
    modes = [
        {"mode": key, "title": title, "count": len(catalog), "gestures": [
            {"gesture": g, "display_name": name, "hands": hands, "hand": how,
             "phrase": en, "phrase_hi": hi, "phrase_te": te, "sample": sample_url(g)}
            for g, (name, hands, how, en, hi, te) in catalog.items()]}
        for key, (title, catalog) in MODES.items()
    ]
    return jsonify({"app": "SignBridge", "count": sum(m["count"] for m in modes), "modes": modes})


@app.route("/predict", methods=["POST"])
@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    """Recognize a Base64 frame captured in the browser."""
    data = request.get_json(silent=True)
    data = data if isinstance(data, dict) else {}
    image_b64 = data.get("image")
    if not isinstance(image_b64, str) or not image_b64:
        return jsonify({"success": False, "error": "No image payload provided"}), 400
    try:
        image_bytes = base64.b64decode(image_b64.split(",")[-1])
    except ValueError:
        image_bytes = None
    return answer(image_bytes, "Could not decode frame", data.get("mode"), data.get("custom_signs"))


@app.route("/predict_image", methods=["POST"])
def predict_image():
    """Recognize an uploaded image. Uploads are never written to disk."""
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify({"success": False, "error": "No image file uploaded"}), 400
    try:
        custom = json.loads(request.form.get("custom_signs", "[]"))
    except (ValueError, RecursionError):
        custom = []
    return answer(file.read(), "Unable to read uploaded image", request.form.get("mode"), custom)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), threaded=True)
