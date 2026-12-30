import base64
import binascii
import os
import tempfile
import threading
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
MAX_IMAGE_BYTES = 3 * 1024 * 1024
MAX_FRAME_DIMENSION = 960

LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
EAR_THRESHOLD = 0.22

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

_detector = None
_detector_lock = threading.Lock()
_detection_lock = threading.Lock()


def get_detector():
    """Download and initialize the face model once per running process."""
    global _detector
    if _detector is not None:
        return _detector

    with _detector_lock:
        if _detector is not None:
            return _detector

        if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 100_000:
            request_obj = urllib.request.Request(
                MODEL_URL,
                headers={"User-Agent": "Classroom-Attention-Finder"},
            )
            with urllib.request.urlopen(request_obj, timeout=60) as response:
                model_bytes = response.read()

            if len(model_bytes) < 100_000:
                raise RuntimeError("MediaPipe model download was incomplete.")

            temporary_path = MODEL_PATH + ".download"
            try:
                with open(temporary_path, "wb") as model_file:
                    model_file.write(model_bytes)
                os.replace(temporary_path, MODEL_PATH)
            finally:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=10)
        _detector = vision.FaceLandmarker.create_from_options(options)

    return _detector


def calculate_ear(points):
    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    return (vertical_1 + vertical_2) / (2.0 * horizontal) if horizontal else 0.0


def detect_eye_state(landmarks, width, height):
    left_eye = np.array([
        [landmarks[index].x * width, landmarks[index].y * height]
        for index in LEFT_EYE_INDICES
    ])
    right_eye = np.array([
        [landmarks[index].x * width, landmarks[index].y * height]
        for index in RIGHT_EYE_INDICES
    ])
    average_ear = (calculate_ear(left_eye) + calculate_ear(right_eye)) / 2.0
    return average_ear >= EAR_THRESHOLD


def detect_head_direction(landmarks):
    nose, left, right, top, bottom = (
        landmarks[1], landmarks[234], landmarks[454], landmarks[10], landmarks[152]
    )
    face_width = right.x - left.x
    face_height = bottom.y - top.y
    horizontal = (nose.x - left.x) / face_width if face_width else 0.5
    vertical = (nose.y - top.y) / face_height if face_height else 0.5
    return 0.35 <= horizontal <= 0.65 and vertical <= 0.65


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "Classroom Attention Analyzer"})


@app.post("/analyze_attention")
def analyze_attention():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("image"), str):
        return jsonify({"error": "Send a JSON body containing an image field."}), 400

    image_value = payload["image"].split(",", 1)[-1]
    try:
        image_bytes = base64.b64decode(image_value, validate=True)
    except (binascii.Error, ValueError):
        return jsonify({"error": "The image must be valid base64 data."}), 400

    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        return jsonify({"error": "Image is empty or exceeds the 3 MB limit."}), 413

    frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not decode the supplied image."}), 400

    height, width = frame.shape[:2]
    largest_dimension = max(width, height)
    if largest_dimension > MAX_FRAME_DIMENSION:
        scale = MAX_FRAME_DIMENSION / largest_dimension
        frame = cv2.resize(
            frame, (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    try:
        face_detector = get_detector()
        with _detection_lock:
            result = face_detector.detect(mp_image)
    except Exception:
        app.logger.exception("MediaPipe initialization or inference failed")
        return jsonify({
            "error": "Face analysis could not initialize or process this frame. Please retry."
        }), 503

    frame_height, frame_width = frame.shape[:2]
    students = []
    for face in result.face_landmarks:
        attentive = (
            detect_eye_state(face, frame_width, frame_height)
            and detect_head_direction(face)
        )
        x_values = [point.x for point in face]
        y_values = [point.y for point in face]
        students.append({
            "status": "paying_attention" if attentive else "not_paying_attention",
            "bbox": {
                "x": min(x_values), "y": min(y_values),
                "width": max(x_values) - min(x_values),
                "height": max(y_values) - min(y_values),
            },
        })

    return jsonify({"students": students})


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request is too large. Use a smaller webcam frame."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
