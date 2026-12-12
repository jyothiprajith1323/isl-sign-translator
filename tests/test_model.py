import base64
import io
import math

import numpy as np
import pytest
from PIL import Image

import geometry
import recognizer
from app import app
from signs import MODES, PHRASES

# ---------- synthetic hands: wrist at origin, fingers pointing to negative y ----------
BASES = {"index": (-0.3, -1.0), "middle": (0.0, -1.05), "ring": (0.3, -1.0), "pinky": (0.55, -0.9)}
THUMBS = {
    "out": [(-0.35, -0.25), (-0.6, -0.5), (-0.8, -0.7), (-1.05, -0.9)],
    "tucked": [(-0.35, -0.25), (-0.5, -0.55), (-0.3, -0.75), (-0.05, -0.8)],
    "ell": [(-0.35, -0.25), (-0.6, -0.4), (-0.85, -0.45), (-1.1, -0.5)],
    "side": [(-0.35, -0.25), (-0.45, -0.55), (-0.45, -0.8), (-0.42, -1.1)],
}


def finger(name, shape, lean=0.0):
    x, y = BASES[name]
    if shape == "up":
        return [(x + lean * k, y - d, 0.0) for k, d in enumerate((0, 0.45, 0.75, 1.0))]
    if shape == "curve":  # bent about 45 degrees at each joint, toward the camera
        return [(x, y, 0.0), (x, y - 0.4, 0.0), (x, y - 0.6, -0.22), (x, y - 0.55, -0.48)]
    return [(x, y - d, 0.0) for d in (0, 0.35, 0.1, -0.2)]


def hand(up="", thumb="tucked", curve="", leans=None, tip=None, index_tip=None):
    """up/curve list finger initials: i, m, r, p."""
    points = [(0.0, 0.0, 0.0)] + [(x, y, 0.0) for x, y in THUMBS[thumb]]
    for name in BASES:
        shape = "up" if name[0] in up else "curve" if name[0] in curve else "down"
        points += finger(name, shape, (leans or {}).get(name, 0.0))
    if index_tip:
        points[8] = index_tip
    if tip:
        points[4] = tip
    return points


def turned(points, degrees, mirror=False):
    a = np.radians(degrees)
    out = []
    for x, y, z in points:
        x = -x if mirror else x
        out.append((x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z))
    return out


def on_screen(points, x=240.0, y=400.0, size=60.0):
    return [(px * size + x, py * size + y, pz * size) for px, py, pz in points]


POSES = {
    "Okay": hand("mrp", tip=(-0.55, -1.1, 0.0), index_tip=(-0.55, -1.1, 0.0)),
    "Water": hand("imr"),
    "More": hand("imrp"),
    "Call_Me": hand("p", thumb="out"),
    "Me": hand("p"),
    "Rock_On": hand("ip"),
    "Later": hand("i", thumb="ell"),
}


@pytest.mark.parametrize("sign", POSES)
@pytest.mark.parametrize("mirror", [False, True])
def test_phrase_rules_work_with_either_hand(sign, mirror):
    pose = turned(POSES[sign], 0, mirror)
    assert geometry.rule_phrase(pose, on_screen(pose)) == sign
    assert geometry.choose_phrase({"None": 0.9}, pose, on_screen(pose)) == (sign, 0.85)


def test_sideways_index_is_left_or_right():
    left = turned(hand("i"), 90)   # fingers now point to image right
    right = turned(hand("i"), -90)
    assert geometry.rule_phrase(left, on_screen(left)) == "Point_Left"
    assert geometry.rule_phrase(right, on_screen(right)) == "Point_Right"
    assert geometry.rule_phrase(hand("i"), on_screen(hand("i"))) is None  # upright is Pointing_Up
    assert geometry.choose_phrase({"Pointing_Up": 0.9}, left, on_screen(left))[0] == "Point_Left"


def test_confident_builtin_gesture_is_not_overridden():
    pose = POSES["More"]
    assert geometry.choose_phrase({"Open_Palm": 0.65}, pose, on_screen(pose)) == ("Open_Palm", 0.65)
    assert geometry.choose_phrase({"Open_Palm": 0.5}, pose, on_screen(pose)) == ("More", 0.85)
    assert geometry.choose_phrase({"None": 0.9}, hand(), on_screen(hand())) == (None, 0.0)


def pair(gap, pose=None):
    pose = pose or hand("imrp", thumb="out")
    return [on_screen(pose, 240 - gap / 2), on_screen(turned(pose, 0, True), 240 + gap / 2)]


def test_two_hand_signs():
    palms = [{"Open_Palm": 0.8}] * 2
    assert geometry.two_hand_phrase(palms, pair(30, hand("imrp")), 480) == ("Namaste", 0.9)
    assert geometry.two_hand_phrase(palms, pair(260), 480) == ("Hold_On", 0.8)
    for canned, sign in geometry.BOTH.items():
        assert geometry.two_hand_phrase([{canned: 0.8}] * 2, pair(260, hand()), 480) == (sign, 0.8)
    assert geometry.two_hand_phrase([{"Victory": 0.8}, {"Thumb_Up": 0.8}], pair(260, hand()), 480) is None
    assert geometry.two_hand_phrase(palms, pair(260)[:1], 480) is None


@pytest.mark.parametrize("n", range(11))
def test_numbers(n):
    shapes = [hand(), hand("i"), hand("im"), hand("imr"), hand("imrp"), hand("imrp", thumb="out")]
    hands = [shapes[n]] if n <= 5 else [shapes[5], shapes[n - 5]]
    for mirror in (False, True):
        assert geometry.number([turned(h, 0, mirror) for h in hands])[0] == f"Num_{n}"


LETTERS = {
    "A": hand(thumb="side"),
    "B": hand("imrp"),
    "C": hand(curve="imrp", thumb="out"),
    "D": hand("i", tip=(0.0, -1.0, 0.0)),
    "F": hand("mrp", tip=(-0.55, -1.1, 0.0), index_tip=(-0.55, -1.1, 0.0)),
    "I": hand("p"),
    "L": hand("i", thumb="ell"),
    "O": hand(curve="imrp", tip=(-0.3, -1.45, -0.48)),
    "U": hand("im", leans={"index": 0.03, "middle": -0.03}),
    "V": hand("im", leans={"index": -0.12, "middle": 0.12}),
    "W": hand("imr"),
    "Y": hand("p", thumb="out"),
}


@pytest.mark.parametrize("name", LETTERS)
@pytest.mark.parametrize("mirror", [False, True])
def test_letters(name, mirror):
    assert geometry.letter(turned(LETTERS[name], 0, mirror)) == name


def test_custom_sign_matching():
    taught = geometry.normalized_vector(hand("ip", thumb="side"))
    assert len(taught) == 63
    moved = [(x * 3 + 5, y * 3 - 2, z * 3) for x, y, z in hand("ip", thumb="side")]
    for pose in (moved, turned(moved, 0, True)):  # other distance, place and hand
        name, score = geometry.match_custom(geometry.normalized_vector(pose), [("Welcome", taught)])
        assert name == "Welcome" and score > 0.86
    assert geometry.match_custom(geometry.normalized_vector(hand("imrp")), [("Welcome", taught)]) is None


# ---------- API ----------
@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def post_frame(client, data):
    return client.post("/predict_frame", json={"image": base64.b64encode(data).decode()})


EMPTY = {
    "black": np.zeros((480, 360, 3)),
    "noise": np.random.default_rng(0).integers(0, 255, (480, 360, 3)),
    "stripes": np.tile((np.arange(360) // 20 % 2 * 200).reshape(1, 360, 1), (480, 1, 3)),
}


@pytest.mark.parametrize("mode", ["phrases", "numbers", "alphabet"])
@pytest.mark.parametrize("name", EMPTY)
def test_no_hand_means_no_sign(client, name, mode):
    body = {"image": base64.b64encode(png(EMPTY[name])).decode(), "mode": mode}
    data = client.post("/predict", json=body).get_json()
    assert data["hand_detected"] is False
    assert data["gesture"] is None and data["label"] is None
    assert data["confidence"] == 0.0 and data["top_k"] == [] and data["landmarks"] == []
    assert data["engine"] == "MediaPipe Cloud Engine" and data["inference_ms"] >= 0


@pytest.mark.parametrize("sign", ["Thumb_Up", "Thumb_Down", "Victory", "Pointing_Up", "Open_Palm", "Okay"])
def test_sample_photo(client, sign):
    from app import sample_url
    with open("." + sample_url(sign), "rb") as photo:
        data = client.post("/predict_image", data={"image": (photo, "x.jpg")}).get_json()
    assert data["gesture"] == sign and data["phrase"] == PHRASES[sign][3]
    assert 0 < data["confidence"] <= 1 and len(data["landmarks"]) == 21 and 1 <= len(data["top_k"]) <= 3
    assert data["top_k"][0]["gesture"] == sign


def test_real_ok_photo_reads_as_f_in_alphabet_mode(client):
    with open("static/samples/Okay.png", "rb") as photo:
        data = client.post("/predict_image", data={"image": (photo, "x.png"), "mode": "alphabet"}).get_json()
    assert data["gesture"] == "Letter_F"


def test_decode_keeps_aspect_ratio_and_exif_rotation():
    assert recognizer.decode(png(np.zeros((1280, 720, 3)))).shape == (640, 360, 3)
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees
    Image.new("RGB", (400, 200)).save(buffer, "JPEG", exif=exif)
    assert recognizer.decode(buffer.getvalue()).shape == (400, 200, 3)


@pytest.mark.parametrize("payload", [{}, {"image": 5}, {"image": "abc"}, ["x"]])
def test_bad_frame_payload(client, payload):
    assert client.post("/predict_frame", json=payload).status_code == 400


def test_junk_upload_is_rejected(client):
    data = {"image": (io.BytesIO(b"<script>"), "x.html")}
    assert client.post("/predict_image", data=data).status_code == 400


def test_health_and_gesture_list(client):
    assert client.get("/health").get_json() == {"status": "ok", "app": "SignBridge"}
    assert client.get("/").status_code == 200
    data = client.get("/api/gestures").get_json()
    assert [(m["mode"], m["count"]) for m in data["modes"]] == [("phrases", 22), ("numbers", 11), ("alphabet", 12)]
    assert data["count"] == 45
    for entry in (g for m in data["modes"] for g in m["gestures"]):
        assert entry["hands"] in (1, 2) and all(entry[k] for k in ("hand", "phrase", "phrase_hi", "phrase_te"))


def test_mode_and_custom_signs_are_validated(client):
    with open("static/samples/Victory.jpg", "rb") as photo:
        image = base64.b64encode(photo.read()).decode()
    assert client.post("/predict", json={"image": image, "mode": "x"}).status_code == 400
    assert client.post("/predict", json={"image": image, "mode": ["phrases"]}).status_code == 400
    numbers = client.post("/predict", json={"image": image, "mode": "numbers"}).get_json()
    assert numbers["gesture"] == "Num_2" and numbers["phrase"] == "Two"
    vector = client.post("/predict", json={"image": image}).get_json()["normalized_landmarks"][0]
    assert len(vector) == 63
    bad = [{"name": "x", "vector": [1]}, {"name": 5, "vector": vector}, "junk", {"name": "n", "vector": [None] * 63}]
    custom = bad + [{"name": "Welcome Judges", "vector": vector}]
    data = client.post("/predict", json={"image": image, "custom_signs": custom}).get_json()
    assert data["gesture"] == "Custom:Welcome Judges" and data["phrase"] == "Welcome Judges"
