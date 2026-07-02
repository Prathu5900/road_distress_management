"""
severity.py
Road Distress Severity Calculation Module
------------------------------------------
Works on top of YOLOv8 detection output.
Each detected bounding box is passed through
the appropriate severity function based on class.

Class IDs (must match your data.yaml):
    0 = pothole
    1 = crack
    2 = ravelling
    3 = rutting
"""

# ─────────────────────────────────────────
# CLASS CONFIGURATION
# ─────────────────────────────────────────

CLASS_NAMES = {
    0: "crack",
    1: "ravelling",
    2: "rutting",
    3: "pothole"
}

# ─────────────────────────────────────────
# HELPER: Bounding Box Dimensions
# ─────────────────────────────────────────

def get_box_dimensions(box, frame_width, frame_height):
    """
    Converts YOLO bounding box [x1, y1, x2, y2] into
    useful measurements relative to the frame.

    Returns a dict with:
        - pixel width, height, area of the box
        - frame area
        - box_area_pct: box area as % of frame
        - width_pct: box width as % of frame width
        - aspect_ratio: width / height
    """
    x1, y1, x2, y2 = box

    box_w = x2 - x1
    box_h = y2 - y1
    box_area = box_w * box_h

    frame_area = frame_width * frame_height

    # Avoid division by zero
    aspect_ratio = box_w / box_h if box_h > 0 else 1.0

    box_area_pct = (box_area / frame_area) * 100
    width_pct = (box_w / frame_width) * 100

    return {
        "box_w": box_w,
        "box_h": box_h,
        "box_area": box_area,
        "frame_area": frame_area,
        "aspect_ratio": aspect_ratio,
        "box_area_pct": round(box_area_pct, 3),
        "width_pct": round(width_pct, 3)
    }


# ─────────────────────────────────────────
# SEVERITY: Pothole (Area-Based)
# ─────────────────────────────────────────

def pothole_severity(dims):
    """
    Potholes are compact and roughly circular.
    Their area as a % of the frame is the best severity indicator.

    Thresholds:
        small  → < 1% of frame
        medium → 1% to 4%
        large  → > 4%
    """
    pct = dims["box_area_pct"]

    if pct < 1.0:
        severity = "small"
    elif pct < 4.0:
        severity = "medium"
    else:
        severity = "large"

    return {
        "severity": severity,
        "metric": "area",
        "value": pct,
        "unit": "% of frame"
    }


# ─────────────────────────────────────────
# SEVERITY: Crack (Aspect Ratio + Length)
# ─────────────────────────────────────────

def crack_severity(dims):
    """
    Cracks are linear, so we look at:
        1. Aspect ratio → tells us the crack TYPE
        2. Longest dimension → tells us severity (length)

    Crack types:
        horizontal  → aspect_ratio > 3  (wide, flat box)
        vertical    → aspect_ratio < 0.33 (tall, narrow box)
        alligator   → aspect_ratio between 0.33 and 3 (map-like spread)

    Length severity:
        short  → longest side < 10% of frame dimension
        medium → 10% to 25%
        long   → > 25%
    """
    ratio = dims["aspect_ratio"]
    box_w = dims["box_w"]
    box_h = dims["box_h"]

    frame_area = dims["frame_area"]
    # Estimate frame dimensions from area (approximate, good enough)
    import math
    frame_w_approx = math.sqrt(frame_area * (16/9))  # assume 16:9
    frame_h_approx = frame_area / frame_w_approx

    # Crack type from aspect ratio
    if ratio > 3.0:
        crack_type = "horizontal"
        longest = box_w
        ref_dim = frame_w_approx
    elif ratio < 0.33:
        crack_type = "vertical"
        longest = box_h
        ref_dim = frame_h_approx
    else:
        crack_type = "alligator"
        longest = max(box_w, box_h)
        ref_dim = max(frame_w_approx, frame_h_approx)

    length_pct = (longest / ref_dim) * 100

    if length_pct < 10:
        severity = "short"
    elif length_pct < 25:
        severity = "medium"
    else:
        severity = "long"

    return {
        "severity": severity,
        "crack_type": crack_type,
        "metric": "length",
        "value": round(length_pct, 2),
        "unit": "% of frame dimension"
    }


# ─────────────────────────────────────────
# SEVERITY: Ravelling (Coverage-Based)
# ─────────────────────────────────────────

def ravelling_severity(dims):
    """
    Ravelling is surface degradation that spreads across a patch.
    Area coverage % is the right metric, but thresholds are larger
    than potholes because ravelling naturally covers more surface.

    Thresholds:
        low    → < 5% of frame
        medium → 5% to 15%
        high   → > 15%
    """
    pct = dims["box_area_pct"]

    if pct < 5.0:
        severity = "low"
    elif pct < 15.0:
        severity = "medium"
    else:
        severity = "high"

    return {
        "severity": severity,
        "metric": "coverage",
        "value": pct,
        "unit": "% of frame"
    }


# ─────────────────────────────────────────
# SEVERITY: Rutting (Width-Based)
# ─────────────────────────────────────────

def rutting_severity(dims):
    """
    Rutting runs along the road lengthwise.
    What matters is how much of the lane WIDTH it occupies.
    A rut spanning half the lane is far more dangerous than a narrow one.

    Thresholds:
        minor    → < 20% of frame width
        moderate → 20% to 50%
        severe   → > 50%
    """
    pct = dims["width_pct"]

    if pct < 20.0:
        severity = "minor"
    elif pct < 50.0:
        severity = "moderate"
    else:
        severity = "severe"

    return {
        "severity": severity,
        "metric": "width",
        "value": pct,
        "unit": "% of frame width"
    }


# ─────────────────────────────────────────
# MAIN: Analyse a Single Frame
# ─────────────────────────────────────────

def analyse_frame(detections, frame_width, frame_height):
    """
    Takes all YOLO detections from one frame and returns:
        - A list of per-detection results with severity info
        - A frame-level summary (% distressed area, class breakdown)

    Args:
        detections: list of dicts, each with keys:
            {
                "class_id": int,
                "confidence": float,
                "box": [x1, y1, x2, y2]  ← pixel coords
            }
        frame_width: int (pixels)
        frame_height: int (pixels)

    Returns:
        {
            "detections": [...],
            "summary": {...}
        }
    """

    frame_area = frame_width * frame_height
    results = []

    # Track area per class for summary
    class_areas = {name: 0.0 for name in CLASS_NAMES.values()}
    total_distressed_area = 0.0

    for det in detections:
        class_id = det["class_id"]
        confidence = det["confidence"]
        box = det["box"]  # [x1, y1, x2, y2]

        class_name = CLASS_NAMES.get(class_id, "unknown")
        dims = get_box_dimensions(box, frame_width, frame_height)

        # Route to correct severity function
        if class_id == 0:
            severity_info = crack_severity(dims)
        elif class_id == 1:
            severity_info = ravelling_severity(dims)
        elif class_id == 2:
            severity_info = rutting_severity(dims)
        elif class_id == 3:
            severity_info = pothole_severity(dims)

        # Accumulate area (for summary)
        class_areas[class_name] += dims["box_area"]
        total_distressed_area += dims["box_area"]

        results.append({
            "class": class_name,
            "confidence": round(confidence, 3),
            "box": box,
            "severity": severity_info
        })

    # ── Frame Summary ──
    total_pct = (total_distressed_area / frame_area) * 100

    # Breakdown: each class as % of total distressed area
    breakdown = {}
    for class_name, area in class_areas.items():
        if total_distressed_area > 0:
            breakdown[class_name] = round((area / total_distressed_area) * 100, 1)
        else:
            breakdown[class_name] = 0.0

    summary = {
        "total_distressed_pct": round(total_pct, 2),
        "breakdown_pct": breakdown,
        "total_detections": len(results)
    }

    return {
        "detections": results,
        "summary": summary
    }


# ─────────────────────────────────────────
# UTILITY: Pretty Print Results
# ─────────────────────────────────────────

def print_frame_results(frame_number, output):
    """
    Prints severity results for one frame in a readable format.
    Useful for debugging before you build the full report.
    """
    print(f"\n{'='*50}")
    print(f"Frame {frame_number}")
    print(f"{'='*50}")

    for i, det in enumerate(output["detections"]):
        sev = det["severity"]
        print(f"\n  Detection {i+1}: {det['class'].upper()}")
        print(f"    Confidence : {det['confidence']}")
        print(f"    Severity   : {sev['severity']}")
        print(f"    Metric     : {sev.get('metric', '-')}")
        print(f"    Value      : {sev.get('value', '-')} {sev.get('unit', '')}")
        if "crack_type" in sev:
            print(f"    Crack type : {sev['crack_type']}")

    summary = output["summary"]
    print(f"\n  ── Frame Summary ──")
    print(f"  Total distressed area : {summary['total_distressed_pct']}% of frame")
    print(f"  Breakdown by class    :")
    for cls, pct in summary["breakdown_pct"].items():
        print(f"      {cls:<12} → {pct}%")


# ─────────────────────────────────────────
# EXAMPLE: How to use with your YOLO model
# ─────────────────────────────────────────

"""
USAGE EXAMPLE — paste this into your main detection script:

from ultralytics import YOLO
import cv2
from severity import analyse_frame, print_frame_results

model = YOLO("best.pt")
cap = cv2.VideoCapture("your_road_video.mp4")

frame_number = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_h, frame_w = frame.shape[:2]
    results = model(frame)[0]

    # Build detections list from YOLO output
    detections = []
    for box in results.boxes:
        detections.append({
            "class_id": int(box.cls[0]),
            "confidence": float(box.conf[0]),
            "box": [
                int(box.xyxy[0][0]),
                int(box.xyxy[0][1]),
                int(box.xyxy[0][2]),
                int(box.xyxy[0][3])
            ]
        })

    # Run severity analysis
    output = analyse_frame(detections, frame_w, frame_h)
    print_frame_results(frame_number, output)

    frame_number += 1

cap.release()
"""