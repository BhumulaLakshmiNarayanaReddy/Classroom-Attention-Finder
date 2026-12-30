# AI Classroom Attention Analyzer

A Flask and MediaPipe computer-vision application that estimates classroom attention from webcam frames using eye openness and approximate head direction.

## Features

- Browser webcam capture
- Multiple-face detection with MediaPipe Face Landmarker
- Eye Aspect Ratio (EAR) estimation
- Approximate face/head direction estimation
- Face bounding boxes and attention percentage
- Responsive HTML, CSS, and JavaScript frontend

## Technology

- Python 3.12
- Flask and Gunicorn
- MediaPipe Tasks
- OpenCV and NumPy
- HTML, CSS, and JavaScript

## Deploy on Render

This repository is configured for a Render Web Service.

1. Push the repository to GitHub.
2. In Render, choose New → Web Service and connect this repository.
3. Select the main branch (or the branch you use).
4. Choose Python 3 as the runtime.
5. Use these settings:

| Setting | Value |
|---|---|
| Root Directory | Leave blank |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120` |
| Health Check Path | `/health` |

The included render.yaml can also configure these settings as a Render Blueprint.

### Model download

The Face Landmarker model is downloaded automatically the first time an analysis request reaches a running process. It is stored in the system temporary directory and reused while that process remains alive. A restart or a new instance may download it again.

### Render free-instance notes

- Free web services spin down after 15 minutes without traffic and can take about a minute to wake up.
- The first analysis request after a restart may take longer because the model must download and initialize.
- MediaPipe inference uses CPU and memory. If the service repeatedly restarts or returns memory errors, use a larger Render instance.
- The app uses one Gunicorn worker to avoid loading multiple copies of the MediaPipe model into memory.

## Run locally

Use Python 3.12. Create and activate a virtual environment, then run:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

To download the model before testing locally, run `python download_model.py`.

## API

### Health check

`GET /health` returns a small JSON response confirming that the Flask service is running.

### Analyze a frame

`POST /analyze_attention` accepts a JSON body containing an `image` field with a base64-encoded image data URL. It returns a `students` array containing each detected face's estimated attention status and normalized bounding box.

## Limitations

This is an experimental estimate based on visible eye openness and approximate head direction. It cannot reliably determine a student's understanding, engagement, or attention from facial appearance alone. Camera angle, lighting, occlusion, and distance can affect results.
