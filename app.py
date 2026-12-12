"""SignBridge: Real-Time Cloud Sign Language Bridge.

Flask API with a PyTorch CNN that classifies hand-gesture frames. Translation and
speech happen in the browser; the server only returns class keys and confidences.
"""

import base64
import os
import time
from typing import Dict

# Refuse decompression bombs before OpenCV reads this setting (512 MB host).
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(25_000_000))

import cv2
from flask import Flask, jsonify, render_template, request
import numpy as np
import torch
import torch.nn as nn

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Order must match the output layer of the trained weights.
GESTURE_CLASSES = [
    "Crossed Fingers",
    "Finger Gun",
    "Finger Snap",
    "Okay",
    "Salute",
    "Thumbs Down",
    "Thumbs Up",
    "Victory",
    "Waving",
]


def gesture_key(label: str) -> str:
    return label.lower().replace(" ", "_")


# --------------------------------------------------------------------------
# PyTorch Deep CNN Model Architecture
# --------------------------------------------------------------------------

class GestureCNN(nn.Module):
    def __init__(self, num_classes=9):
        super(GestureCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1: 64x64 -> 32x32
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            # Block 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),

            # Block 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),

            # Block 4: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# Load PyTorch Model. A missing or bad weights file must fail the deploy,
# not serve random predictions.
model = GestureCNN(num_classes=len(GESTURE_CLASSES))
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gesture_model.pt")
model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
model.eval()
assert model.classifier[-1].out_features == len(GESTURE_CLASSES)
print("SignBridge: model loaded", flush=True)


# --------------------------------------------------------------------------
# Preprocessing & Inference
# --------------------------------------------------------------------------

def preprocess_image(img: np.ndarray) -> torch.Tensor:
    """Convert input OpenCV image (BGR or Grayscale) to (1, 1, 64, 64) float32 tensor."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    # Match the brightness and contrast of the training images (mean 139, std 36).
    # Without this, dim webcam frames are all classified as Thumbs Up.
    pixels = resized.astype(np.float32)
    pixels = (pixels - pixels.mean()) / max(float(pixels.std()), 1.0) * 36.0 + 139.0
    normalized = np.clip(pixels, 0, 255).astype(np.float32) / 255.0
    tensor = torch.tensor(normalized).unsqueeze(0).unsqueeze(0)  # (1, 1, 64, 64)
    return tensor


def predict_tensor(tensor: torch.Tensor) -> Dict:
    """Run one forward pass and return the top-3 classes and timing."""
    start = time.perf_counter()
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    inference_ms = (time.perf_counter() - start) * 1000

    values, indices = torch.topk(probabilities, 3)
    top_k = [
        {
            "key": gesture_key(GESTURE_CLASSES[i]),
            "gesture": GESTURE_CLASSES[i],
            "confidence": round(v * 100, 1),
        }
        for v, i in zip(values.tolist(), indices.tolist())
    ]
    return {**top_k[0], "top_k": top_k, "inference_ms": round(inference_ms, 1)}


def predict_bytes(image_bytes: bytes):
    """Decode an encoded image in memory and classify it. None if not an image."""
    data = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if img is None:
        return None
    return predict_tensor(preprocess_image(img))


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "app": "SignBridge"})


@app.route("/api/gestures")
def api_gestures():
    gestures = [{"key": gesture_key(c), "label": c} for c in GESTURE_CLASSES]
    return jsonify({"app": "SignBridge", "count": len(gestures), "gestures": gestures})


@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    """Classify a Base64 frame captured in the browser."""
    data = request.get_json(silent=True)
    image_b64 = data.get("image") if isinstance(data, dict) else None
    if not isinstance(image_b64, str) or not image_b64:
        return jsonify({"success": False, "error": "No image payload provided"}), 400

    try:
        result = predict_bytes(base64.b64decode(image_b64.split(",")[-1]))
    except (ValueError, cv2.error):
        result = None
    if result is None:
        return jsonify({"success": False, "error": "Could not decode frame"}), 400
    return jsonify({"success": True, **result})


@app.route("/predict_image", methods=["POST"])
def predict_image():
    """Classify an uploaded image. Uploads are never written to disk."""
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify({"success": False, "error": "No image file uploaded"}), 400

    try:
        result = predict_bytes(file.read())
    except cv2.error:
        result = None
    if result is None:
        return jsonify({"success": False, "error": "Unable to read uploaded image"}), 400
    return jsonify({"success": True, **result})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), threaded=True)
