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


def draw_panel(frame, x, y, width, height, color=(24, 28, 38), alpha=0.88):
    """Draw a soft translucent HUD panel using OpenCV primitives."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def draw_landmark_skeleton(frame, hand, width, height):
    points = [
        (int(point.x * width), int(point.y * height))
        for point in hand
    ]
    for connection in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[connection.start],
            points[connection.end],
            (255, 190, 80),
            2,
            cv2.LINE_AA,
        )
    for point in points:
        cv2.circle(frame, point, 4, (90, 245, 190), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 5, (24, 28, 38), 1, cv2.LINE_AA)


def draw_hud(frame, prediction, confidence_text):
    height, width = frame.shape[:2]
    margin = 18
    panel_width = min(width - margin * 2, 560)
    draw_panel(frame, margin, margin, panel_width, 116, alpha=0.9)

    # Small live indicator and title.
    cv2.circle(frame, (margin + 22, margin + 24), 6, (80, 235, 130), -1, cv2.LINE_AA)
    cv2.putText(frame, "LIVE  |  ISL WORD RECOGNIZER", (margin + 38, margin + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 218, 232), 1, cv2.LINE_AA)

    word_color = (90, 245, 190) if prediction not in ("unsure", "warming up") else (90, 190, 255)
    shown_prediction = prediction.upper()
    cv2.putText(frame, shown_prediction, (margin + 20, margin + 78),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, word_color, 2, cv2.LINE_AA)
    cv2.putText(frame, confidence_text or "Hold a sign steady for a moment", (margin + 22, margin + 102),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 238, 245), 1, cv2.LINE_AA)

    # Compact key hint at the bottom edge.
    hint = "Q  CLOSE"
    (text_width, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    hint_x = width - text_width - 30
    hint_y = height - 20
    draw_panel(frame, hint_x - 12, hint_y - 22, text_width + 24, 34,
               color=(24, 28, 38), alpha=0.82)
    cv2.putText(frame, hint, (hint_x, hint_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (220, 226, 238), 1, cv2.LINE_AA)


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

                for hand in hands[:2]:
                    draw_landmark_skeleton(frame, hand, width, height)

                draw_hud(frame, prediction, confidence_text)
                cv2.imshow("MUDRA | ISL Word Recognizer", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


