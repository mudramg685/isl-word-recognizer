import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--word", required=True)
parser.add_argument("--signer", required=True)
parser.add_argument("--count", type=int, default=1)
args = parser.parse_args()

labels = Path("config/labels.txt").read_text(encoding="utf-8-sig").splitlines()
if args.word not in labels:
    raise SystemExit(f"Unknown word: {args.word}. Check config/labels.txt")
if args.count < 1:
    raise SystemExit("--count must be at least 1")

model_path = Path("models/hand_landmarker.task")
if not model_path.exists():
    raise SystemExit(f"Model file not found: {model_path}")

output_dir = Path("data/recordings") / args.signer / args.word
output_dir.mkdir(parents=True, exist_ok=True)

numbers = []
for path in output_dir.glob("sample_*.npz"):
    try:
        numbers.append(int(path.stem.split("_")[1]))
    except (IndexError, ValueError):
        pass
next_number = max(numbers, default=0) + 1

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open webcam.")

target_frames = 30
saved_count = 0
sequence = []
valid_frames = 0
recording = False

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while saved_count < args.count:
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

            for hand in hands:
                for point in hand:
                    cv2.circle(
                        frame,
                        (int(point.x * width), int(point.y * height)),
                        4,
                        (0, 255, 0),
                        -1,
                    )

            if recording:
                frame_data = np.zeros((2, 21, 3), dtype=np.float32)
                if hands:
                    valid_frames += 1
                for hand_index, hand in enumerate(hands[:2]):
                    for point_index, point in enumerate(hand):
                        frame_data[hand_index, point_index] = [
                            point.x, point.y, point.z
                        ]
                sequence.append(frame_data)
                status = f"Recording {len(sequence)}/{target_frames}"

                if len(sequence) == target_frames:
                    if valid_frames >= 20:
                        output_path = output_dir / f"sample_{next_number:03d}.npz"
                        np.savez_compressed(
                            output_path,
                            landmarks=np.array(sequence, dtype=np.float32),
                            word=args.word,
                            signer=args.signer,
                        )
                        print(f"Saved sample: {output_path}")
                        next_number += 1
                        saved_count += 1
                    else:
                        print("Too few frames had a visible hand. That clip was skipped.")

                    sequence = []
                    valid_frames = 0
                    recording = False
                    if saved_count >= args.count:
                        break
            else:
                status = f"Press SPACE for sample {saved_count + 1}/{args.count}"

            cv2.putText(
                frame,
                f"{args.word} | {status} | Q quits",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.imshow("ISL sample recorder", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and not recording:
                sequence = []
                valid_frames = 0
                recording = True

finally:
    camera.release()
    cv2.destroyAllWindows()
