import base64
import io
import os
import cv2
import numpy as np
import pytest
import torch

from app import (
    app,
    GestureCNN,
    GESTURE_CLASSES,
    gesture_key,
    preprocess_image,
    predict_tensor,
    model,
)


# --------------------------------------------------------------------------
# 1. PyTorch Model Unit Tests
# --------------------------------------------------------------------------

def test_model_architecture():
    net = GestureCNN(num_classes=9)
    dummy_input = torch.zeros(2, 1, 64, 64)
    out = net(dummy_input)
    assert out.shape == (2, 9), f"Expected shape (2, 9), got {out.shape}"


def test_preprocess_image():
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    tensor = preprocess_image(dummy_img)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 1, 64, 64)
    assert tensor.dtype == torch.float32
    assert tensor.max() <= 1.0
    assert tensor.min() >= 0.0


def test_predict_tensor():
    res = predict_tensor(torch.zeros(1, 1, 64, 64))
    assert res["gesture"] in GESTURE_CLASSES
    assert res["key"] == gesture_key(res["gesture"])
    scores = [item["confidence"] for item in res["top_k"]]
    assert len(scores) == 3 and scores == sorted(scores, reverse=True)
    assert 0 <= sum(scores) <= 100.3
    assert res["inference_ms"] >= 0


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_index_and_health(client):
    assert client.get("/").status_code == 200
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json() == {"status": "ok", "app": "SignBridge"}


def test_api_gestures(client):
    data = client.get("/api/gestures").get_json()
    assert data["count"] == 9
    assert [g["label"] for g in data["gestures"]] == GESTURE_CLASSES


def test_predict_frame_base64(client):
    _, buffer = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
    b64_str = base64.b64encode(buffer).decode("utf-8")
    data = client.post("/predict_frame", json={"image": f"data:image/jpeg;base64,{b64_str}"}).get_json()
    assert data["success"] is True
    assert len(data["top_k"]) == 3 and "inference_ms" in data


@pytest.mark.parametrize("payload", [{}, {"image": 5}, {"image": "abc"}, ["x"]])
def test_predict_frame_bad_payload(client, payload):
    assert client.post("/predict_frame", json=payload).status_code == 400


@pytest.mark.parametrize("label", GESTURE_CLASSES)
def test_predict_sample_image(client, label):
    key = gesture_key(label)
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "samples", f"{key}.png")
    with open(path, "rb") as f:
        data = client.post("/predict_image", data={"image": (f, f"{key}.png")}).get_json()
    assert data["key"] == key


def test_predict_image_rejects_junk(client):
    data = {"image": (io.BytesIO(b"<script>"), "x.html")}
    assert client.post("/predict_image", data=data).status_code == 400


@pytest.mark.parametrize("light", [0.3, 0.5, 1.5])
def test_lighting_does_not_change_the_prediction(light):
    """Dim webcam frames used to collapse to Thumbs Up for every sign."""
    samples = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "samples")
    for label in GESTURE_CLASSES:
        img = cv2.imread(os.path.join(samples, f"{gesture_key(label)}.png"), cv2.IMREAD_GRAYSCALE)
        lit = np.clip(img * light, 0, 255).astype(np.uint8)
        assert predict_tensor(preprocess_image(lit))["gesture"] == label
