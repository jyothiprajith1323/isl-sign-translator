# SignBridge

Real-Time Cloud Sign Language Bridge.

Camera frames are sent to a cloud MediaPipe engine that tracks 21 landmarks per
hand and returns the sign. Text and speech are in English, Hindi and Telugu.

## Modes

- **Phrases (22):** 16 one-hand and 6 two-hand signs
- **Numbers:** 0 to 10, using one or two hands
- **Alphabet (12):** static fingerspelled letters A B C D F I L O U V W Y
- **Teach Sign:** record your own one-hand pose; it is saved in the browser

This is a fixed set of hand poses, not a full sign language.

## Run

```bash
pip install -r requirements.txt pytest
python app.py          # http://localhost:5000
pytest tests && node tests/test_stability.js
```

## API

| Route | Returns |
|---|---|
| `GET /health` | `{"status":"ok","app":"SignBridge"}` |
| `GET /api/gestures` | every sign per mode, with instructions and translations |
| `POST /predict` | JSON `{"image", "mode", "custom_signs"}`; sign, landmarks, `inference_ms` |
| `POST /predict_image` | multipart `image`; same response |

## Deploy

- Backend: Render free web service, configured as in `render.yaml`.
- Frontend (optional): Vercel; `vercel.json` serves the static files and forwards
  API calls to the Render backend.

Keyboard: `Space` pauses capture, `Enter` speaks, `Esc` clears.

On Linux, MediaPipe needs `libgl1`, `libegl1` and `libgles2`. Model notices: see `NOTICE`.
