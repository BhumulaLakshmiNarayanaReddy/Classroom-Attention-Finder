import cv2
import mediapipe as mp
import numpy as np
import os
import base64
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# Configuration & Constants
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
EAR_THRESHOLD = 0.22 

app = Flask(__name__, static_folder=BASE_DIR)
CORS(app) # Enable CORS for frontend communication

# Serve Frontend
@app.route('/')
def index():
    print(f"Target file: {os.path.join(BASE_DIR, 'index.html')}")
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(BASE_DIR, path)

# Initialize MediaPipe Tasks Face Landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=10)
detector = vision.FaceLandmarker.create_from_options(options)

# ==========================================
# Detection Logic
# ==========================================

def calculate_EAR(eye_landmarks):
    p2_p6 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    p3_p5 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    p1_p4 = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    ear = (p2_p6 + p3_p5) / (2.0 * p1_p4)
    return ear

def detect_eye_state(landmarks, frame_w, frame_h):
    left_eye_pts = np.array([[landmarks[i].x * frame_w, landmarks[i].y * frame_h] for i in LEFT_EYE_INDICES])
    right_eye_pts = np.array([[landmarks[i].x * frame_w, landmarks[i].y * frame_h] for i in RIGHT_EYE_INDICES])
    left_ear = calculate_EAR(left_eye_pts)
    right_ear = calculate_EAR(right_eye_pts)
    avg_ear = (left_ear + right_ear) / 2.0
    return avg_ear >= EAR_THRESHOLD

def detect_head_direction(landmarks):
    nose = landmarks[1]
    left_edge = landmarks[234]
    right_edge = landmarks[454]
    top_edge = landmarks[10]
    bottom_edge = landmarks[152]
    
    face_width = right_edge.x - left_edge.x
    h_ratio = (nose.x - left_edge.x) / face_width if face_width != 0 else 0.5
    face_height = bottom_edge.y - top_edge.y
    v_ratio = (nose.y - top_edge.y) / face_height if face_height != 0 else 0.5
    
    is_forward = True
    if h_ratio < 0.35 or h_ratio > 0.65 or v_ratio > 0.65:
        is_forward = False
    return is_forward

# ==========================================
# API Endpoints
# ==========================================

@app.route('/analyze_attention', methods=['POST'])
def analyze():
    data = request.json
    if not data or 'image' not in data:
        return jsonify({"error": "No image data provided"}), 400

    # Decode base64 image
    img_data = base64.b64decode(data['image'].split(',')[1])
    nparr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Convert to MediaPipe image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Detect
    detection_result = detector.detect(mp_image)
    
    students = []
    frame_h, frame_w, _ = frame.shape

    if detection_result.face_landmarks:
        for face_landmarks in detection_result.face_landmarks:
            eyes_open = detect_eye_state(face_landmarks, frame_w, frame_h)
            face_forward = detect_head_direction(face_landmarks)
            
            # Logic: Paying Attention if eyes open AND face forward
            is_paying_attention = eyes_open and face_forward
            
            # Calculate a simple bounding box for the frontend to draw
            x_coords = [lm.x for lm in face_landmarks]
            y_coords = [lm.y for lm in face_landmarks]
            bbox = {
                "x": min(x_coords),
                "y": min(y_coords),
                "width": max(x_coords) - min(x_coords),
                "height": max(y_coords) - min(y_coords)
            }
            
            students.append({
                "status": "paying_attention" if is_paying_attention else "not_paying_attention",
                "bbox": bbox
            })

    return jsonify({"students": students})

if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        print("Model file missing. Run download_model.py first.")
    else:
        print("Server running on http://127.0.0.1:5000")
        app.run(host='0.0.0.0', port=5000)
