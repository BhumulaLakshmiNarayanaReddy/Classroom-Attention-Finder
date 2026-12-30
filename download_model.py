"""Download the MediaPipe Face Landmarker model for local development."""
import os
import urllib.request

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")


def download_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 100_000:
        print(f"Model already exists: {MODEL_PATH}")
        return MODEL_PATH

    temporary_path = MODEL_PATH + ".download"
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Classroom-Attention-Finder"})
    try:
        print("Downloading MediaPipe Face Landmarker model...")
        with urllib.request.urlopen(req, timeout=60) as response:
            content = response.read()
        if len(content) < 100_000:
            raise RuntimeError("Downloaded model is unexpectedly small.")
        with open(temporary_path, "wb") as model_file:
            model_file.write(content)
        os.replace(temporary_path, MODEL_PATH)
        print(f"Model downloaded: {MODEL_PATH}")
        return MODEL_PATH
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


if __name__ == "__main__":
    download_model()
