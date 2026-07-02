"""
detect.py
Main detection script — runs YOLO on a video and collects all detections.
Focuses detection on road area by cropping out the sky.

Usage:
    python detect.py
"""

from ultralytics import YOLO
import cv2
import os
from severity import analyse_frame
from report import generate_report

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────

MODEL_PATH   = r"E:\CODE\road_distress_smartphone\yolo_runs\road_distress_v156\weights\best.pt"
VIDEO_PATH   = r"E:\CODE\road_distress_smartphone\saini6.mp4"
OUTPUT_DIR   = r"E:\CODE\road_distress_smartphone\reports"
CONF_THRESH  = 0.4

# How much of the top to ignore (0.4 = ignore top 40%, focus on bottom 60%)
# Increase this if camera is mounted high and road takes up less of the frame
# Decrease this if road takes up most of the frame already
CROP_FROM    = 0.4

CLASS_NAMES = {
    0: "crack",
    1: "ravelling",
    2: "rutting",
    3: "pothole"
}

# ─────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
screenshots_dir = os.path.join(OUTPUT_DIR, "screenshots")
os.makedirs(screenshots_dir, exist_ok=True)

model = YOLO(MODEL_PATH)
cap   = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"Error: Could not open video at {VIDEO_PATH}")
    exit()

fps          = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
wait_time    = int(1000 / fps)

print(f"Video loaded: {total_frames} frames at {fps:.1f} fps")
print(f"Focusing on bottom {int((1 - CROP_FROM) * 100)}% of frame (road area)")

cv2.namedWindow("Road Distress Detection", cv2.WINDOW_NORMAL)

# ─────────────────────────────────────────
# DETECTION LOOP
# ─────────────────────────────────────────

all_detections = []
frame_number   = 0
processed      = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_h, frame_w = frame.shape[:2]
    timestamp  = frame_number / fps
    crop_start = int(frame_h * CROP_FROM)

    # Crop to road area only for detection
    frame_cropped = frame[crop_start:frame_h, 0:frame_w]

    # Run YOLO on cropped frame
    results = model(frame_cropped, conf=CONF_THRESH, verbose=False)[0]

    # Build detections list
    # Important: shift box coordinates back to full frame position
    detections = []
    for box in results.boxes:
        class_id   = int(box.cls[0])
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]

        # Shift y coordinates back up to full frame position
        y1 += crop_start
        y2 += crop_start

        detections.append({
            "class_id":   class_id,
            "class_name": CLASS_NAMES.get(class_id, "unknown"),
            "confidence": round(confidence, 3),
            "box":        [x1, y1, x2, y2]
        })

    if detections:
        severity_output = analyse_frame(detections, frame_w, frame_h)

        # Draw boxes on full frame at corrected positions
        annotated_frame = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            label = f"{det['class_name']} {det['confidence']}"
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw crop line so you can see where detection starts
        cv2.line(annotated_frame, (0, crop_start), (frame_w, crop_start),
                 (0, 0, 255), 2)
        cv2.putText(annotated_frame, "Detection zone starts here",
                    (10, crop_start - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Save screenshot
        screenshot_path = os.path.join(
            screenshots_dir, f"frame_{frame_number:06d}.jpg"
        )
        cv2.imwrite(screenshot_path, annotated_frame)

        for det in severity_output["detections"]:
            det["frame_number"] = frame_number
            det["timestamp"]    = round(timestamp, 2)
            det["screenshot"]   = screenshot_path
            det["gps"]          = None
            all_detections.append(det)

        processed += 1
        print(f"Frame {frame_number:5d} | {len(detections)} detection(s) | "
              f"distressed: {severity_output['summary']['total_distressed_pct']}%")

        cv2.imshow("Road Distress Detection", annotated_frame)

    else:
        # No detections — show full frame with crop line
        display_frame = frame.copy()
        cv2.line(display_frame, (0, crop_start), (frame_w, crop_start),
                 (0, 0, 255), 2)
        cv2.imshow("Road Distress Detection", display_frame)

    if cv2.waitKey(wait_time) & 0xFF == ord('q'):
        break

    frame_number += 1

cap.release()
cv2.destroyAllWindows()
print(f"\nDone. {processed} frames had detections out of {frame_number} total frames.")

# ─────────────────────────────────────────
# GENERATE REPORT
# ─────────────────────────────────────────

if __name__ == '__main__':
    if all_detections:
        print("\nGenerating report...")
        generate_report(
            detections=all_detections,
            output_dir=OUTPUT_DIR,
            video_path=VIDEO_PATH,
            class_names=CLASS_NAMES
        )
    else:
        print("No detections found in video. Report not generated.")