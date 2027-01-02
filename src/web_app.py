from collections import Counter, deque
from pathlib import Path
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from webcam_demo import (
    CONFIDENCE_THRESHOLD,
    GRUClassifier,
    WINDOW_FRAMES,
    normalize_sequence,
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = BASE_DIR / "models" / "gru_cpu.pt"
LANDMARKER_FILE = BASE_DIR / "models" / "hand_landmarker.task"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

if not MODEL_FILE.exists():
    raise SystemExit("GRU model missing. Run python src/train_gru.py first.")
if not LANDMARKER_FILE.exists():
    raise SystemExit("MediaPipe model missing. Download models/hand_landmarker.task first.")

checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
labels = checkpoint["labels"]
mean = np.asarray(checkpoint["mean"], dtype=np.float32)
scale = np.asarray(checkpoint["scale"], dtype=np.float32)
torch.set_num_threads(2)
model = GRUClassifier(input_size=132, class_count=len(labels))
model.load_state_dict(checkpoint["state_dict"])
model.eval()

landmarker_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_FILE)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)
landmarker = mp.tasks.vision.HandLandmarker.create_from_options(landmarker_options)
frame_buffer = deque(maxlen=WINDOW_FRAMES)
prediction_history = deque(maxlen=5)
state_lock = threading.Lock()
last_timestamp_ms = 0


@app.get("/")
def index():
    return render_template("index.html", word_count=len(labels), labels=labels)


@app.get("/reports/<filename>")
def report_image(filename):
    allowed_images = {
        "unseen_signer_baseline_confusion_matrix.png",
        "unseen_signer_gru_confusion_matrix.png",
    }
    if filename not in allowed_images:
        abort(404)
    return send_from_directory(BASE_DIR / "reports", filename)


@app.get("/api/health")
def health():
    return jsonify({"ready": True, "word_count": len(labels)})


@app.post("/api/reset")
def reset():
    with state_lock:
        frame_buffer.clear()
        prediction_history.clear()
    return jsonify({"ok": True})


@app.post("/api/frame")
def process_frame():
    global last_timestamp_ms
    upload = request.files.get("frame")
    if upload is None:
        return jsonify({"error": "No camera frame was received."}), 400

    encoded = np.frombuffer(upload.read(), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "The camera frame could not be decoded."}), 400

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    with state_lock:
        timestamp = max(int(time.perf_counter() * 1000), last_timestamp_ms + 1)
        last_timestamp_ms = timestamp
        result = landmarker.detect_for_video(image, timestamp)
        hands = sorted(result.hand_landmarks, key=lambda hand: hand[0].x)[:2]
        frame_data = np.zeros((2, 21, 3), dtype=np.float32)
        visible_hands = []

        for hand_index, hand in enumerate(hands):
            points = []
            for point_index, point in enumerate(hand):
                frame_data[hand_index, point_index] = [point.x, point.y, point.z]
                points.append([round(point.x, 5), round(point.y, 5)])
            visible_hands.append(points)

        if not hands:
            frame_buffer.clear()
            prediction_history.clear()
            return jsonify({
                "prediction": "unsure",
                "confidence": None,
                "message": "Show one or both hands in the camera view.",
                "progress": 0,
                "hands": [],
            })

        frame_buffer.append(frame_data)
        progress = len(frame_buffer) / WINDOW_FRAMES
        if len(frame_buffer) < WINDOW_FRAMES:
            return jsonify({
                "prediction": "warming up",
                "confidence": None,
                "message": f"Hold your sign in view ({len(frame_buffer)}/{WINDOW_FRAMES}).",
                "progress": progress,
                "hands": visible_hands,
            })

        sequence = np.asarray(frame_buffer, dtype=np.float32)
        features = normalize_sequence(sequence).reshape(1, WINDOW_FRAMES, 132)
        features = ((features - mean) / scale).astype(np.float32)
        with torch.no_grad():
            probabilities = torch.softmax(model(torch.from_numpy(features)), dim=1)[0]
            confidence, class_index = torch.max(probabilities, dim=0)

        confidence_value = float(confidence.item())
        raw_prediction = (
            labels[int(class_index.item())]
            if confidence_value >= CONFIDENCE_THRESHOLD
            else "unsure"
        )
        prediction_history.append(raw_prediction)
        prediction = Counter(prediction_history).most_common(1)[0][0]
        message = (
            "Sign recognized with low confidence. Try again in good light."
            if prediction == "unsure"
            else "Prediction is a best guess from this prototype."
        )
        return jsonify({
            "prediction": prediction,
            "confidence": confidence_value,
            "message": message,
            "progress": 1.0,
            "hands": visible_hands,
        })


if __name__ == "__main__":
    # Local development only: the camera and model run on this computer.
    print("Open http://127.0.0.1:5000 in your browser. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=5000, threaded=False, debug=False)
