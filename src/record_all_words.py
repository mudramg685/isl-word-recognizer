import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


parser = argparse.ArgumentParser(
    description="Record a set of landmark clips for every word label."
)
parser.add_argument("--signer", required=True)
parser.add_argument("--count", type=int, default=3)
args = parser.parse_args()

labels = [
    line.strip()
    for line in Path("config/labels.txt")
    .read_text(encoding="utf-8-sig")
    .splitlines()
    if line.strip()
]
if not labels:
    raise SystemExit("No word labels found in config/labels.txt")
if args.count < 1:
    raise SystemExit("--count must be at least 1")

model_path = Path("models/hand_landmarker.task")
if not model_path.exists():
    raise SystemExit(f"Model file not found: {model_path}")

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open webcam.")

target_frames = 30
stop_requested = False

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        for word in labels:
            output_dir = Path("data/recordings") / args.signer / word
            output_dir.mkdir(parents=True, exist_ok=True)

            existing_numbers = []
            for path in output_dir.glob("sample_*.npz"):
                try:
                    existing_numbers.append(int(path.stem.split("_")[1]))
                except (IndexError, ValueError):
                    pass
            next_number = max(existing_numbers, default=0) + 1

            saved_count = len(existing_numbers)
            recording = False
            sequence = []
            valid_frames = 0
            print(f"Starting {word}: target {args.count}; already have {saved_count}.")

            while saved_count < args.count:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read from webcam.")
                    stop_requested = True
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

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    stop_requested = True
                    break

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

                    if len(sequence) == target_frames:
                        if valid_frames >= 20:
                            output_path = output_dir / f"sample_{next_number:03d}.npz"
                            np.savez_compressed(
                                output_path,
                                landmarks=np.array(sequence, dtype=np.float32),
                                word=word,
                                signer=args.signer,
                            )
                            print(f"Saved {output_path}")
                            next_number += 1
                            saved_count += 1
                        else:
                            print(
                                f"Skipped one {word} clip: hand was visible in too few frames."
                            )

                        sequence = []
                        valid_frames = 0
                        recording = False
                elif key == ord(" "):
                    sequence = []
                    valid_frames = 0
                    recording = True

                if recording:
                    status = f"Recording {len(sequence)}/{target_frames}"
                else:
                    status = (
                        f"Press SPACE for {word} "
                        f"{saved_count + 1}/{args.count}; Q quits"
                    )

                cv2.putText(
                    frame,
                    status,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("ISL batch recorder", frame)

            if stop_requested:
                break
            print(f"Finished {word}: saved {saved_count}/{args.count} clips.")

finally:
    camera.release()
    cv2.destroyAllWindows()

if stop_requested:
    print("Recording stopped early.")
else:
    print("Finished every word in config/labels.txt.")

