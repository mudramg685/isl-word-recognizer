from collections import Counter, deque
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
from torch import nn


MODEL_FILE = Path("models/gru_cpu.pt")
WINDOW_FRAMES = 30
CONFIDENCE_THRESHOLD = 0.60
HISTORY_LENGTH = 5


class GRUClassifier(nn.Module):
    def __init__(self, input_size, class_count):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=48,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(48, class_count)

    def forward(self, sequence):
        _, hidden = self.gru(sequence)
        return self.classifier(self.dropout(hidden[-1]))


def normalize_sequence(sequence):
    normalized = np.zeros((sequence.shape[0], 2, 66), dtype=np.float32)

    for frame_index, frame in enumerate(sequence):
        for hand_index, hand in enumerate(frame):
            if not np.any(hand):
                continue

            wrist = hand[0].copy()
            scale = float(np.linalg.norm(hand[9, :2] - wrist[:2]))
            if scale < 1e-4:
                scale = float(np.linalg.norm(np.ptp(hand[:, :2], axis=0)))
            if scale < 1e-4:
                scale = 1.0

            local_shape = (hand - wrist) / scale
            normalized[frame_index, hand_index, :63] = local_shape.reshape(-1)
            normalized[frame_index, hand_index, 63:66] = wrist

    return normalized


def main():
    if not MODEL_FILE.exists():
        raise SystemExit(
            "GRU model not found. Run python src/train_gru.py first."
        )

    checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["scale"], dtype=np.float32)

    torch.set_num_threads(2)
    model = GRUClassifier(input_size=132, class_count=len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="models/hand_landmarker.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam.")

    frame_buffer = deque(maxlen=WINDOW_FRAMES)
    prediction_history = deque(maxlen=HISTORY_LENGTH)

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read from webcam.")
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int(time.perf_counter() * 1000)
                result = landmarker.detect_for_video(image, timestamp_ms)

                height, width = frame.shape[:2]
                hands = sorted(result.hand_landmarks, key=lambda hand: hand[0].x)
                frame_data = np.zeros((2, 21, 3), dtype=np.float32)

                for hand_index, hand in enumerate(hands[:2]):
                    for point_index, point in enumerate(hand):
                        frame_data[hand_index, point_index] = [
                            point.x, point.y, point.z
                        ]
                        cv2.circle(
                            frame,
                            (int(point.x * width), int(point.y * height)),
                            3,
                            (0, 255, 0),
                            -1,
                        )

                frame_buffer.append(frame_data)
                prediction = "warming up"
                confidence_text = ""

                if len(frame_buffer) == WINDOW_FRAMES:
                    if not hands:
                        prediction_history.clear()
                        prediction_history.extend(["unsure"] * HISTORY_LENGTH)
                        prediction = "unsure"
                        confidence_text = "no hand detected"
                    else:
                        sequence = np.asarray(frame_buffer, dtype=np.float32)
                        normalized = normalize_sequence(sequence)
                        features = normalized.reshape(1, WINDOW_FRAMES, 132)
                        features = ((features - mean) / scale).astype(np.float32)

                        with torch.no_grad():
                            logits = model(torch.from_numpy(features))
                            probabilities = torch.softmax(logits, dim=1)[0]
                            confidence, class_index = torch.max(probabilities, dim=0)

                        confidence_value = float(confidence.item())
                        raw_prediction = (
                            labels[int(class_index.item())]
                            if confidence_value >= CONFIDENCE_THRESHOLD
                            else "unsure"
                        )
                        prediction_history.append(raw_prediction)
                        prediction = Counter(prediction_history).most_common(1)[0][0]
                        confidence_text = f"{confidence_value:.0%} confidence"

                cv2.rectangle(frame, (8, 8), (width - 8, 82), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    f"Prediction: {prediction}",
                    (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0) if prediction != "unsure" else (0, 200, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"{confidence_text}   threshold: {CONFIDENCE_THRESHOLD:.0%}   Q quits",
                    (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )
                cv2.imshow("ISL word recognizer", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
