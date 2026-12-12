"""Pure sign classification from 21 hand landmarks. No model or image code here.

Two point sets describe each hand:
  world  - metric 3D, so finger shape does not depend on camera distance or angle
  screen - image pixels, used where direction or position in the frame matters
"""

import math

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
JOINTS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
CUSTOM_DISTANCE = 0.14


def palm_size(points):
    return math.dist(points[0], points[9]) or 1e-6


def fingers(hand):
    """Which fingers are extended. Independent of rotation and left or right hand."""
    palm = palm_size(hand)
    up = {name: math.dist(hand[0], hand[tip]) > math.dist(hand[0], hand[pip]) * 1.1
          for name, (_, pip, _, tip) in JOINTS.items()}
    # The thumb moves sideways: measure it away from the little-finger knuckle.
    up["thumb"] = (math.dist(hand[4], hand[17]) > math.dist(hand[3], hand[17]) * 1.1
                   and math.dist(hand[4], hand[5]) / palm > 0.45)
    return up


def straightness(hand, name):
    """1.0 for a straight finger, about 0.3 for a fully curled one."""
    a, b, c, d = JOINTS[name]
    length = math.dist(hand[a], hand[b]) + math.dist(hand[b], hand[c]) + math.dist(hand[c], hand[d])
    return math.dist(hand[a], hand[d]) / (length or 1e-6)


def pinch(hand):
    return math.dist(hand[4], hand[8]) / palm_size(hand)


def spread(hand):
    return math.dist(hand[8], hand[12]) / palm_size(hand)


def angle_between(hand, a, b, c, d):
    u = [hand[b][i] - hand[a][i] for i in range(3)]
    v = [hand[d][i] - hand[c][i] for i in range(3)]
    cos = sum(x * y for x, y in zip(u, v)) / ((math.hypot(*u) * math.hypot(*v)) or 1e-6)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def normalized_vector(hand):
    """63 floats: wrist-relative, divided by palm size."""
    palm, wrist = palm_size(hand), hand[0]
    return [round((p[i] - wrist[i]) / palm, 4) for p in hand for i in range(3)]


def match_custom(vector, templates):
    """(name, confidence) of the closest taught pose, or None. Either hand may be used."""
    best = None
    for name, template in templates:
        for flip in (1, -1):  # -1 mirrors x, so a pose taught right-handed also works left-handed
            total = sum(math.dist((vector[i] * flip, vector[i + 1], vector[i + 2]), template[i:i + 3])
                        for i in range(0, 63, 3))
            distance = total / 21
            if distance < CUSTOM_DISTANCE and (best is None or distance < best[1]):
                best = (name, distance)
    return (best[0], round(1 - best[1], 3)) if best else None


# ---------- phrases ----------
def rule_phrase(world, screen):
    """Geometry-only phrase for one hand, else None."""
    up = fingers(world)
    state = tuple(up[f] for f in FINGERS)
    _, index, middle, ring, pinky = state
    # 0.5, not tighter: a real photographed OK sign measures 0.45.
    if pinch(world) < 0.5 and middle and ring and pinky:
        return "Okay"
    if index and not (middle or ring or pinky):
        dx, dy = screen[8][0] - screen[5][0], screen[8][1] - screen[5][1]
        if up["thumb"] and 50 <= angle_between(world, 2, 4, 5, 8) <= 130:
            return "Later"
        if not up["thumb"] and abs(dx) > 1.4 * abs(dy):
            # Frames are not mirrored: image right is the signer's left.
            return "Point_Left" if dx > 0 else "Point_Right"
        return None
    return {
        (False, True, True, True, False): "Water",
        (False, True, True, True, True): "More",
        (True, False, False, False, True): "Call_Me",
        (False, False, False, False, True): "Me",
        (False, True, False, False, True): "Rock_On",
    }.get(state)


def choose_phrase(canned, world, screen):
    """(sign, confidence) for one hand. canned maps MediaPipe category to score."""
    name, score = max(canned.items(), key=lambda item: item[1], default=("None", 0.0))
    known = name != "None"
    rule = rule_phrase(world, screen)
    # A thumb held out or a sideways index is a refinement of MediaPipe's "Pointing_Up".
    refines = name == "Pointing_Up" and rule in ("Later", "Point_Left", "Point_Right")
    if known and score >= 0.65 and not refines:
        return name, score
    if rule:
        return rule, 0.85
    if known and score >= 0.45:
        return name, score
    return None, 0.0


def is_namaste(hands, width):
    """Two upright open hands held together near the middle of the frame."""
    (a, b) = hands
    for hand in (a, b):
        up = fingers(hand)
        upright = hand[12][1] < hand[0][1] and abs(hand[12][0] - hand[0][0]) < hand[0][1] - hand[12][1]
        if not upright or sum(up[f] for f in FINGERS[1:]) < 3:
            return False
    palm = (palm_size(a) + palm_size(b)) / 2
    middle = (a[9][0] + b[9][0]) / 2 / width
    return math.dist(a[0], b[0]) < palm * 1.3 and math.dist(a[9], b[9]) < palm * 1.3 and 0.2 < middle < 0.8


BOTH = {"Thumb_Up": "Double_Thumbs_Up", "Closed_Fist": "Emergency", "Victory": "Celebrate",
        "ILoveYou": "Love_All", "Open_Palm": "Hold_On"}


def two_hand_phrase(canned, screens, width):
    """Two-hand sign or None. canned: two category maps; screens: two point lists."""
    if len(screens) != 2:
        return None
    if is_namaste(screens, width):
        return "Namaste", 0.9
    tops = [max(c.items(), key=lambda item: item[1], default=("None", 0.0)) for c in canned]
    (first, a), (second, b) = tops
    if first != second or first not in BOTH or min(a, b) < 0.5:
        return None
    palm = (palm_size(screens[0]) + palm_size(screens[1])) / 2
    if first == "Open_Palm" and math.dist(screens[0][0], screens[1][0]) < palm * 2:
        return None
    return BOTH[first], min(a, b)


# ---------- numbers ----------
def count_fingers(world):
    return sum(fingers(world).values())


def number(worlds):
    """("Num_n", confidence) from one or two hands. Borderline fingers lower the confidence."""
    total = sum(count_fingers(hand) for hand in worlds[:2])
    clear = all(abs(math.dist(h[0], h[tip]) / math.dist(h[0], h[pip]) - 1.1) > 0.08
                for h in worlds[:2] for (_, pip, _, tip) in JOINTS.values())
    return f"Num_{total}", 0.95 if clear else 0.7


# ---------- alphabet ----------
def letter(world):
    """One of 12 static fingerspelled letters, else None."""
    up = fingers(world)
    thumb, index, middle, ring, pinky = (up[f] for f in FINGERS)
    straight = {name: straightness(world, name) for name in JOINTS}
    palm = palm_size(world)
    touch = pinch(world)
    others_straight = middle and ring and pinky and min(straight["middle"], straight["ring"], straight["pinky"]) > 0.9

    if touch < 0.5 and others_straight:  # same real-hand tolerance as Okay
        return "F"
    if straight["index"] > 0.9 and index and not (middle or ring or pinky) \
            and math.dist(world[4], world[12]) / palm < 0.45:
        return "D"
    curved = max(straight["middle"], straight["ring"], straight["pinky"]) <= 0.92
    reach = math.dist(world[0], world[8]) / palm
    if curved and straight["index"] > 0.45 and reach > 1.1:
        if touch < 0.3:
            return "O"
        if touch >= 0.5 and all(0.55 <= s <= 0.92 for s in straight.values()):
            return "C"
    four = (index, middle, ring, pinky)
    if four == (True, True, True, True):
        return "B" if not thumb else None
    if four == (True, True, True, False):
        return "W" if not thumb else None
    if four == (True, False, False, False):
        return "L" if thumb and 50 <= angle_between(world, 2, 4, 5, 8) <= 130 else None
    if four == (True, True, False, False):
        return "U" if spread(world) < 0.35 else "V"
    if four == (False, False, False, True):
        return "Y" if thumb else "I"
    if four == (False, False, False, False) and math.dist(world[4], world[5]) / palm < 0.75 and reach < 1.3:
        return "A"
    return None
