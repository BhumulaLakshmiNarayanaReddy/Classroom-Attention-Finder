# AI Classroom Attention Analyzer

A computer-vision project that estimates classroom attention from eye openness and head direction using MediaPipe Face Landmarker.

## Features
- Webcam-based face analysis
- Eye openness detection using Eye Aspect Ratio (EAR)
- Approximate head-direction detection
- Attention percentage and face bounding boxes
- Browser frontend built with HTML, CSS, and JavaScript

## Tech Stack
- Python, Flask
- MediaPipe, OpenCV, NumPy
- HTML, CSS, JavaScript

## Deploy on Vercel

1. Push this repository to GitHub.
2. In Vercel, choose **Add New → Project** and import this repository.
3. Keep the project root directory set to the repository root.
4. If prompted, select the Python/Flask framework preset.
5. Deploy. The Python version and function duration are configured in this repository.

The Face Landmarker model is downloaded into the function's writable `/tmp` directory the first time an analysis request reaches a new serverless instance. Vercel can recycle instances, so a later cold start may download it again.

### Vercel limitations
- Webcam access requires HTTPS and browser permission. Vercel provides HTTPS.
- The browser sends a reduced image frame approximately every 2.5 seconds; this is periodic frame analysis, not continuous video streaming.
- The first request on a new serverless instance can be slower while the model downloads and MediaPipe initializes.
- Vercel enforces function execution, memory, bundle-size, and request-body limits. If MediaPipe cannot initialize within the resources available to your Vercel plan, analysis can return a 503 error.
- The attention result is an estimate based on eye openness and face direction, not a definitive measure of student attention.

## Run locally

```bash
python -m pip install -r requirements.txt
python download_model.py
python app.py
```

For local development, run the Flask app on localhost and open http://127.0.0.1:5000.
