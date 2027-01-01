import cv2

camera = cv2.VideoCapture(0)

while True:
    ok, frame = camera.read()
    if not ok:
        print("Could not read from the camera.")
        break

    cv2.imshow("Webcam check - press Q to close", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
