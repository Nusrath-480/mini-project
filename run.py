print("Helloooooooooo")

import os
print("Hellooooo")
import cv2
import time
import sounddevice as sd
import soundfile as sf
from flask import Flask, Response
print("Helloooo")
from ultralytics import YOLO
print("Helloo")
print("🔥 run.py is executing...")

app = Flask(__name__)
app.secret_key = "supersecretkey"

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = "uploads"
MODEL_PATH = "runs/detect/Normal_Compressed/weights/best.pt"   # ✅ Place best.pt in SAME folder as run.py
ALARM_FILE = "alarm3.mp3"  # ✅ Place alarm3.mp3 in SAME folder

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- LOAD MODEL SAFELY ----------------
print("🔄 Checking model file...")

if not os.path.exists(MODEL_PATH):
    print("❌ Model file NOT found:", MODEL_PATH)
    input("Press Enter to exit...")
    exit()

print("🔄 Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("✅ YOLO Model Loaded Successfully")

last_alarm_time = 0


# ---------------- DETECTION FUNCTION ----------------
def detect_weapons(frame):
    global last_alarm_time

    results = model.predict(frame, imgsz=640, conf=0.5, device="cpu", verbose=False)
    annotated_frame = frame.copy()

    if len(results) == 0:
        return annotated_frame

    boxes = results[0].boxes

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Draw bounding box
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

        if conf >= 0.5:
            current_time = time.time()

            # Play alarm every 5 seconds max
            if current_time - last_alarm_time > 5:
                if os.path.exists(ALARM_FILE):
                    try:
                        data, fs = sf.read(ALARM_FILE, dtype="float32")
                        sd.play(data, fs)
                        sd.wait()
                    except Exception as e:
                        print("🔊 Alarm error:", e)

                last_alarm_time = current_time

            cv2.putText(
                annotated_frame,
                f"{class_name.upper()} DETECTED!",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )

    return annotated_frame


# ---------------- VIDEO STREAM ----------------
def generate_camera():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Webcam not accessible")
        return

    print("📷 Webcam started")

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = detect_weapons(frame)

        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    cap.release()


# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return """
    <h2>Weapon Detection System</h2>
    <a href="/camera_feed">Start Camera</a>
    """


@app.route("/camera_feed")
def camera_feed():
    return Response(generate_camera(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    print("🚀 Starting Flask Server on http://127.0.0.1:5003")
    app.run(host="0.0.0.0", port=5003, debug=True)