# SignBridge

Real-Time Cloud Sign Language Bridge.

Hand signs from a browser camera are classified by a PyTorch CNN in the cloud and
turned into text and speech in English, Hindi and Telugu.

## Features

- Live camera with hold-to-commit filter, confidence threshold and top-3 scores
- Sentence builder, transcript download, auto-speak
- Two-way bridge: signed messages and typed or spoken replies
- Sign guide and sample gallery for demos without a camera
- Light and dark themes

## Supported signs

The model recognizes nine hand gestures. It is not a full sign language vocabulary.

Crossed Fingers, Finger Gun, Finger Snap, Okay, Salute, Thumbs Down, Thumbs Up,
Victory, Waving.

## Run

```bash
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest
python app.py          # http://localhost:5000
pytest tests && node tests/test_stability.js
```

## API

| Route | Returns |
|---|---|
| `GET /health` | `{"status":"ok","app":"SignBridge"}` |
| `GET /api/gestures` | keys and labels of the loaded model |
| `POST /predict_frame` | JSON `{"image": "<base64>"}`; prediction, `top_k`, `inference_ms` |
| `POST /predict_image` | multipart `image`; same response |

## Deploy

- Backend: Render free web service, configured as in `render.yaml`.
- Frontend (optional): Vercel; `vercel.json` serves the static files and forwards
  API calls to the Render backend.

Keyboard: `Space` pauses capture, `Enter` speaks, `Esc` clears.
