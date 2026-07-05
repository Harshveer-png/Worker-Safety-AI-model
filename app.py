"""
app.py
------
Flask web server that:
  1. Captures frames from the local webcam (OpenCV)
  2. Runs PPE detection on each frame (YOLOv8)
  3. Streams annotated video to the browser (MJPEG)
  4. Exposes a /api/status endpoint for live JSON detection results

Run:  python app.py
Then: open http://localhost:5000 in your browser
"""

import sys
import os
import json
import time
import threading

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template

# ── Add backend folder to path ─────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from ppe_detector import PPEDetector, annotate_frame

# ─────────────────────────────────────────────
#  APP SETUP
# ─────────────────────────────────────────────

# app = Flask(

#     template_folder=os.path.join(os.path.dirname(__    __name__,file__), "..", "frontend"),
#     static_folder=os.path.join(os.path.dirname(__file__), "..", "frontend"),
# )
app = Flask(
    __name__,
    template_folder=os.path.dirname(__file__),
    static_folder=os.path.dirname(__file__),
)

# ─────────────────────────────────────────────
#  GLOBAL STATE
# ─────────────────────────────────────────────

# Latest detection result shared between threads
latest_result = {
    "helmet":  False,
    "vest":    False,
    
    "person":  False,
    "score":   0,
    "status":  "UNSAFE",
    "missing": ["helmet", "vest"],
    "boxes": [],
}

result_lock = threading.Lock()   # thread-safe access to latest_result

# ─────────────────────────────────────────────
#  WEBCAM + DETECTION THREAD
# ─────────────────────────────────────────────

detector = None       # PPEDetector instance (loaded at startup)
camera   = None       # OpenCV VideoCapture
output_frame = None   # Latest annotated frame (bytes)
frame_lock   = threading.Lock()


def init_resources():
    """Load model and open webcam. Called once at startup."""
    global detector, camera

    print("[app] Loading PPE detector …")
    detector = PPEDetector()

    print("[app] Opening webcam (index 0) …")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("[app] ERROR: Cannot open webcam. Check that it is connected.")
        sys.exit(1)

    # Optional: lower resolution for faster inference on edge devices
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[app] Webcam opened.")


def detection_loop():
    """
    Background thread:
      - Reads frames from webcam
      - Runs PPE detection
      - Updates global latest_result and output_frame
    """
    global output_frame, latest_result

    frame_count  = 0
    infer_every  = 3   # run model every N frames (lighter on CPU)

    while True:
        success, frame = camera.read()
        if not success:
            print("[detection_loop] Failed to read frame. Retrying …")
            time.sleep(0.05)
            continue

        frame_count += 1

        # ── Run inference every N frames ───────────────────────────
        if frame_count % infer_every == 0:
            result = detector.detect(frame)
            with result_lock:
                latest_result = result
        else:
            with result_lock:
                result = dict(latest_result)

        # ── Annotate frame ─────────────────────────────────────────
        annotated = annotate_frame(frame, result)

        # ── Encode to JPEG for streaming ───────────────────────────
        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with frame_lock:
            output_frame = buffer.tobytes()

        time.sleep(0.01)   # ~30 fps cap


# ─────────────────────────────────────────────
#  MJPEG STREAM GENERATOR
# ─────────────────────────────────────────────

def generate_frames():
    """Yield MJPEG frames for the /video_feed route."""
    while True:
        with frame_lock:
            frame = output_frame

        if frame is None:
            time.sleep(0.05)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )
        time.sleep(0.033)   # ~30 fps


# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main dashboard HTML page."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """Live MJPEG stream endpoint consumed by <img> tag in frontend."""
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/status")
def api_status():
    """
    JSON endpoint polled by JavaScript every second.
    Returns current PPE detection results.
    """
    with result_lock:
        data = dict(latest_result)
    # Convert booleans to JSON-serializable ints for easy JS use
    return jsonify({
        "helmet":  data["helmet"],
        "vest":    data["vest"],
       
        "person":  data["person"],
        "score":   data["score"],
        "status":  data["status"],
        "missing": data["missing"],
        "timestamp": time.strftime("%H:%M:%S"),
    })


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Load model + open camera
    init_resources()

    # 2. Start detection in background thread
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()

    # 3. Start Flask server
    print("\n" + "="*50)
    print("  Smart PPE Compliance Monitoring System")
    print("  → Open http://localhost:5000 in your browser")
    print("="*50 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
