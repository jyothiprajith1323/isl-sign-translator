"""Every supported sign: names, how to sign it, and English, Hindi, Telugu text.

gesture: (display name, hands, instruction, English, Hindi, Telugu)
"""

PHRASES = {
    "Open_Palm": ("Hello", 1, "Open palm, fingers and thumb spread, facing the camera.", "Hello", "नमस्ते", "హలో"),
    "Thumb_Up": ("Yes / Good", 1, "Fist with the thumb pointing up.", "Yes, good", "हाँ, अच्छा", "అవును, బాగుంది"),
    "Thumb_Down": ("No / Bad", 1, "Fist with the thumb pointing down.", "No, bad", "नहीं, बुरा", "లేదు, బాగాలేదు"),
    "Victory": ("Peace", 1, "Index and middle fingers raised in a V.", "Peace", "शांति", "శాంతి"),
    "Pointing_Up": ("Attention / Excuse Me", 1, "Index finger straight up, thumb tucked.", "Excuse me", "सुनिए", "క్షమించండి, వినండి"),
    "Closed_Fist": ("Stop", 1, "Closed fist facing the camera.", "Stop", "रुकिए", "ఆగండి"),
    "ILoveYou": ("I Love You", 1, "Thumb, index and little finger out; middle and ring folded.", "I love you", "मैं आपसे प्यार करता हूँ", "నేను మిమ్మల్ని ప్రేమిస్తున్నాను"),
    "Okay": ("Okay / Fine", 1, "Thumb and index tips touching; other three fingers raised.", "Okay, fine", "ठीक है", "సరే, బాగుంది"),
    "Water": ("Need Water", 1, "Index, middle and ring raised; thumb holds the little finger.", "I need water", "मुझे पानी चाहिए", "నాకు నీళ్ళు కావాలి"),
    "More": ("More", 1, "Four fingers raised, thumb folded across the palm.", "More, please", "और चाहिए", "ఇంకా కావాలి"),
    "Call_Me": ("Call Me / Phone", 1, "Thumb and little finger out; other fingers folded.", "Call me", "मुझे फ़ोन कीजिए", "నాకు ఫోన్ చేయండి"),
    "Me": ("Me / I", 1, "Only the little finger raised.", "Me", "मैं", "నేను"),
    "Later": ("Later / Wait a Moment", 1, "L shape: thumb and index out at a right angle.", "Wait a moment", "एक पल रुकिए", "ఒక్క క్షణం ఆగండి"),
    "Rock_On": ("Awesome", 1, "Index and little finger up, thumb tucked in.", "Awesome", "बहुत बढ़िया", "అద్భుతం"),
    "Point_Left": ("Left", 1, "Index finger pointing sideways to your left.", "Left", "बाईं ओर", "ఎడమ వైపు"),
    "Point_Right": ("Right", 1, "Index finger pointing sideways to your right.", "Right", "दाईं ओर", "కుడి వైపు"),
    "Namaste": ("Thank You / Namaste", 2, "Both open hands upright, close together in the middle.", "Thank you, namaste", "धन्यवाद, नमस्ते", "ధన్యవాదాలు, నమస్తే"),
    "Double_Thumbs_Up": ("Excellent / Approved", 2, "Thumbs up with both hands.", "Excellent, approved", "शानदार, मंज़ूर है", "అద్భుతం, ఆమోదం"),
    "Emergency": ("Emergency / Urgent Help", 2, "Both hands in closed fists.", "Emergency, I need help", "आपातकाल, मदद कीजिए", "అత్యవసరం, సహాయం చేయండి"),
    "Celebrate": ("Congratulations / Happy", 2, "V sign with both hands.", "Congratulations", "बधाई हो", "అభినందనలు"),
    "Hold_On": ("Please Wait / Hold On", 2, "Both open palms, held well apart.", "Please wait", "कृपया रुकिए", "దయచేసి వేచి ఉండండి"),
    "Love_All": ("Love You All", 2, "I Love You sign with both hands.", "Love you all", "आप सभी से प्यार", "మీ అందరికీ ప్రేమతో"),
}

_NUMBERS = [
    ("Zero", "शून्य", "సున్న"), ("One", "एक", "ఒకటి"), ("Two", "दो", "రెండు"), ("Three", "तीन", "మూడు"),
    ("Four", "चार", "నాలుగు"), ("Five", "पाँच", "ఐదు"), ("Six", "छह", "ఆరు"), ("Seven", "सात", "ఏడు"),
    ("Eight", "आठ", "ఎనిమిది"), ("Nine", "नौ", "తొమ్మిది"), ("Ten", "दस", "పది"),
]


def _how(n):
    if n == 0:
        return "Closed fist."
    if n <= 5:
        return f"Raise {n} finger{'s' if n > 1 else ''} on one hand."
    return f"Five fingers on one hand and {n - 5} on the other."


NUMBERS = {f"Num_{n}": (str(n), 1 if n <= 5 else 2, _how(n), *words) for n, words in enumerate(_NUMBERS)}

_LETTERS = {
    "A": "Fist with the thumb upright against the side of the index finger.",
    "B": "Four fingers straight up together, thumb folded across the palm.",
    "C": "All fingers and thumb curved into an open C.",
    "D": "Index straight up; thumb touches the curled middle finger.",
    "F": "Thumb and index pinched; other three fingers up.",
    "I": "Only the little finger raised.",
    "L": "Thumb and index at a right angle, others curled.",
    "O": "Fingertips curved round to meet the thumb.",
    "U": "Index and middle up and touching.",
    "V": "Index and middle up and spread apart.",
    "W": "Index, middle and ring up; thumb holds the little finger.",
    "Y": "Thumb and little finger out, middle three curled.",
}
ALPHABET = {f"Letter_{c}": (c, 1, how, c, c, c) for c, how in _LETTERS.items()}

MODES = {
    "phrases": ("Phrases", PHRASES),
    "numbers": ("Numbers (0-10)", NUMBERS),
    "alphabet": ("Alphabet (12 letters)", ALPHABET),
}
