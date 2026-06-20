from ultralytics import YOLO
import cv2
import os
import sys
sys.path.append(r"C:\Project\CodeAlpha-ODT\sort")

from sort import Sort

USE_WEBCAM = True

VIDEO_PATH = r"C:\capjct\CodeAlpha-ODT\object_detection_tracking\videos\sample.mp4"
OUTPUT_PATH = "outputs/result.mp4"
print("Video exists:", os.path.exists(VIDEO_PATH))
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")
print("Model loaded successfully!")

tracker = Sort()

if USE_WEBCAM:
    cap = cv2.VideoCapture(0)
else:
    cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Cannot open video source.")
    exit()

os.makedirs("outputs", exist_ok=True)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30

out = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (width, height)
)

print("Press ESC to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    results = model(frame, verbose=False)

    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            if conf > 0.3:
                detections.append([x1, y1, x2, y2, conf])

    import numpy as np
    detections = np.array(detections)

    if len(detections) == 0:
        tracks = tracker.update()
    else:
        tracks = tracker.update(detections)

    for track in tracks:
        x1, y1, x2, y2, track_id = track

        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"ID: {int(track_id)}",
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    out.write(frame)

    cv2.imshow("YOLO + SORT Tracking", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Output saved to:", OUTPUT_PATH)