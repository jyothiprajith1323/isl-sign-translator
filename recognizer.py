"""MediaPipe Gesture Recognizer wrapper: image in, sign out."""

import io
import os
import threading
import time

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps

import geometry
from signs import MODES

ENGINE = "MediaPipe Cloud Engine"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gesture_recognizer.task")
MAX_SIDE = 640
MAX_PIXELS = 25_000_000  # refuse decompression bombs (512 MB host)

_recognizer = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.45,
    min_hand_presence_confidence=0.45,
    min_tracking_confidence=0.45,
))
_lock = threading.Lock()  # one task object, several gunicorn threads


def decode(image_bytes: bytes):
    """RGB uint8 array, EXIF-rotated, aspect ratio kept. None if not a usable image."""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.width * image.height > MAX_PIXELS:
            return None
        image.draft("RGB", (MAX_SIDE, MAX_SIDE))  # cheap JPEG downscale while decoding
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None
    image.thumbnail((MAX_SIDE, MAX_SIDE))  # only ever shrinks
    return np.ascontiguousarray(image, dtype=np.uint8)


def _entry(mode, sign, confidence):
    name = MODES[mode][1][sign][0]
    return {"gesture": sign, "display_name": name, "confidence": round(float(confidence), 3)}


def _phrase(scores, worlds, screens, width):
    both = geometry.two_hand_phrase(scores, screens, width)
    if both:
        return (*both, 0)
    picks = [(*geometry.choose_phrase(c, w, s), i) for i, (c, w, s) in enumerate(zip(scores, worlds, screens))]
    return max(picks, key=lambda pick: pick[1])


def recognize(rgb, mode="phrases", custom_signs=()):
    start = time.perf_counter()
    with _lock:
        result = _recognizer.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    elapsed = round((time.perf_counter() - start) * 1000, 1)

    response = {
        "mode": mode, "hand_detected": False, "hands": 0, "gesture": None, "label": None,
        "display_name": None, "phrase": None, "confidence": 0.0, "top_k": [], "landmarks": [],
        "normalized_landmarks": [], "inference_ms": elapsed, "engine": ENGINE,
    }
    if not result.hand_landmarks:
        return response

    height, width = rgb.shape[:2]
    screens = [[(p.x * width, p.y * height, p.z * width) for p in hand] for hand in result.hand_landmarks]
    worlds = [[(p.x, p.y, p.z) for p in hand] for hand in result.hand_world_landmarks]
    scores = [{c.category_name: c.score for c in categories} for categories in result.gestures]
    vectors = [geometry.normalized_vector(world) for world in worlds]
    response.update(
        hand_detected=True,
        hands=len(screens),
        normalized_landmarks=vectors,
        landmarks=[[round(p.x, 4), round(p.y, 4)] for hand in result.hand_landmarks for p in hand],
    )

    sign, confidence, best = None, 0.0, 0
    if mode == "numbers":
        sign, confidence = geometry.number(worlds)
    elif mode == "alphabet":
        for i, world in enumerate(worlds):
            found = geometry.letter(world)
            if found:
                sign, confidence, best = f"Letter_{found}", 0.85, i
                break
    else:
        for vector in vectors:
            match = geometry.match_custom(vector, custom_signs)
            if match:
                name, confidence = match
                entry = {"gesture": f"Custom:{name}", "display_name": name, "confidence": confidence}
                response.update(entry, label=name, phrase=name, top_k=[entry])
                return response
        sign, confidence, best = _phrase(scores, worlds, screens, width)

    # MediaPipe reports only its winning category, so top_k holds real candidates only.
    ranked = []
    if mode == "phrases":
        ranked = sorted(((n, s) for n, s in scores[best].items() if n in MODES[mode][1] and n != sign),
                        key=lambda item: -item[1])
    if sign:
        ranked.insert(0, (sign, confidence))
        response.update(_entry(mode, sign, confidence), label=MODES[mode][1][sign][0],
                        phrase=MODES[mode][1][sign][3])
    response["top_k"] = [_entry(mode, n, s) for n, s in ranked[:3]]
    return response
