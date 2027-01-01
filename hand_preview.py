import time
import cv2
import mediapipe as mp

model_path = "models/hand_landmarker.task"

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)

camera = cv2.VideoCapture(0)

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read from the camera.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.perf_counter() * 1000)

        result = landmarker.detect_for_video(image, timestamp_ms)

        height, width = frame.shape[:2]
        hand_count = len(result.hand_landmarks)

        for hand in result.hand_landmarks:
            for point in hand:
                x = int(point.x * width)
                y = int(point.y * height)
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        cv2.putText(
            frame,
            f"Hands detected: {hand_count} - press Q to close",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("ISL hand landmark check", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
