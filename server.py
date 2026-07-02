"""
server.py
Flask backend server for Road Distress Detection System
---------------------------------------------------------
Receives video + GPS data from Android app.
Runs YOLO detection + severity analysis.
Returns PDF report + JSON results.

Requirements:
    pip install flask fpdf2 ultralytics opencv-python

Usage:
    python server.py
    Server runs on http://0.0.0.0:5000
"""

from flask import Flask, request, jsonify, send_file
from ultralytics import YOLO
import cv2
import os
import json
import uuid
from datetime import datetime
from severity import analyse_frame
from report import generate_report

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────

MODEL_PATH  = r"E:\CODE\road_distress_smartphone\yolo_runs\road_distress_v156\weights\best.pt"
UPLOAD_DIR  = r"E:\CODE\road_distress_smartphone\server_uploads"
REPORTS_DIR = r"E:\CODE\road_distress_smartphone\server_reports"
FRAME_SKIP  = 10
CONF_THRESH = 0.4

CLASS_NAMES = {
    0: "crack",
    1: "ravelling",
    2: "rutting",
    3: "pothole"
}

# ─────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

app   = Flask(__name__)
model = YOLO(MODEL_PATH)
print(f"Model loaded from {MODEL_PATH}")

# ─────────────────────────────────────────
# HELPER: Process Video
# ─────────────────────────────────────────

def process_video(video_path, gps_data, session_dir):
    """
    Runs YOLO on video frames, attaches GPS coordinates,
    runs severity analysis, returns all detections.

    gps_data: list of dicts with keys:
        {
            "timestamp": float,  ← seconds since video start
            "lat": float,
            "lon": float
        }
    """

    screenshots_dir = os.path.join(session_dir, "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open video file"

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing video: {total_frames} frames at {fps:.1f} fps")

    all_detections = []
    frame_number   = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number % FRAME_SKIP != 0:
            frame_number += 1
            continue

        frame_h, frame_w = frame.shape[:2]
        timestamp = frame_number / fps

        # Run YOLO
        results = model(frame, conf=CONF_THRESH, verbose=False)[0]

        # Build detections list
        detections = []
        for box in results.boxes:
            class_id   = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            detections.append({
                "class_id":   class_id,
                "class_name": CLASS_NAMES.get(class_id, "unknown"),
                "confidence": round(confidence, 3),
                "box":        [x1, y1, x2, y2]
            })

        if detections:
            severity_output = analyse_frame(detections, frame_w, frame_h)

            # Save screenshot
            annotated_frame = results.plot()
            screenshot_path = os.path.join(
                screenshots_dir, f"frame_{frame_number:06d}.jpg"
            )
            cv2.imwrite(screenshot_path, annotated_frame)

            # Match GPS to timestamp
            gps = match_gps(gps_data, timestamp)

            for det in severity_output["detections"]:
                det["frame_number"] = frame_number
                det["timestamp"]    = round(timestamp, 2)
                det["screenshot"]   = screenshot_path
                det["gps"]          = gps
                all_detections.append(det)

        frame_number += 1

    cap.release()
    print(f"Detection complete. Found {len(all_detections)} detections.")
    return all_detections, None


def match_gps(gps_data, timestamp):
    """
    Finds the closest GPS coordinate to a given video timestamp.
    Returns None if no GPS data available.
    """
    if not gps_data:
        return None

    closest = min(gps_data, key=lambda g: abs(g["timestamp"] - timestamp))
    return {
        "lat": closest["lat"],
        "lon": closest["lon"]
    }


# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Simple health check — lets the app verify server is reachable."""
    return jsonify({
        "status": "ok",
        "message": "Road distress detection server is running"
    })


@app.route("/analyse", methods=["POST"])
def analyse():
    """
    Main endpoint. Receives video + GPS data from Android app.

    Expected request:
        - video file  : multipart form field "video"
        - gps data    : JSON string in form field "gps"
                        Format: [{"timestamp": 0.0, "lat": 26.45, "lon": 80.34}, ...]

    Returns:
        - JSON with summary + detections list
        - PDF report available via /report/<session_id>
    """

    # ── Validate request ──
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    video_file = request.files["video"]
    if video_file.filename == "":
        return jsonify({"error": "Empty video filename"}), 400

    # ── Parse GPS data ──
    gps_data = []
    if "gps" in request.form:
        try:
            gps_data = json.loads(request.form["gps"])
        except json.JSONDecodeError:
            return jsonify({"error": "Invalid GPS data format"}), 400

    # ── Create session folder ──
    session_id  = str(uuid.uuid4())[:8]
    session_dir = os.path.join(REPORTS_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    # ── Save uploaded video ──
    video_path = os.path.join(UPLOAD_DIR, f"{session_id}.mp4")
    video_file.save(video_path)
    print(f"Video saved: {video_path}")

    # ── Process video ──
    all_detections, error = process_video(video_path, gps_data, session_dir)
    if error:
        return jsonify({"error": error}), 500

    if not all_detections:
        return jsonify({
            "session_id": session_id,
            "message":    "No defects detected in video",
            "detections": []
        })

    # ── Generate reports ──
    generate_report(
        detections=all_detections,
        output_dir=session_dir,
        video_path=video_path,
        class_names=CLASS_NAMES
    )

    # ── Load JSON report to return in response ──
    json_path = os.path.join(session_dir, "report.json")
    with open(json_path, "r") as f:
        report_data = json.load(f)

    # Add session ID so app knows where to download PDF
    report_data["session_id"] = session_id
    report_data["pdf_url"]    = f"/report/{session_id}"

    return jsonify(report_data)


@app.route("/report/<session_id>", methods=["GET"])
def get_report(session_id):
    """
    Returns the PDF report for a given session.
    Called by the app after receiving the JSON response.
    """
    pdf_path = os.path.join(REPORTS_DIR, session_id, "report.pdf")

    if not os.path.exists(pdf_path):
        return jsonify({"error": "Report not found"}), 404

    return send_file(
        pdf_path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"road_report_{session_id}.pdf"
    )


@app.route("/screenshot/<session_id>/<filename>", methods=["GET"])
def get_screenshot(session_id, filename):
    """
    Returns a specific defect screenshot.
    Used by the app to display individual defect images.
    """
    img_path = os.path.join(REPORTS_DIR, session_id, "screenshots", filename)

    if not os.path.exists(img_path):
        return jsonify({"error": "Screenshot not found"}), 404

    return send_file(img_path, mimetype="image/jpeg")


# ─────────────────────────────────────────
# RUN SERVER
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Starting Road Distress Detection Server...")
    print("Server will be available at http://0.0.0.0:5000")
    print("Make sure your phone and PC are on the same WiFi network")
    app.run(host="0.0.0.0", port=5000, debug=False)