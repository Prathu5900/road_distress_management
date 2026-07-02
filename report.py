"""
report.py
Generates PDF and JSON reports from collected road defect detections.

Requirements:
    pip install fpdf2

Usage:
    Called automatically by detect.py — do not run directly.
"""

import json
import os
from datetime import datetime
from fpdf import FPDF

# ─────────────────────────────────────────
# SEVERITY COLOUR MAPPING (for PDF)
# ─────────────────────────────────────────

SEVERITY_COLORS = {
    # Pothole
    "small":    (34,  139, 34),    # green
    "medium":   (255, 165, 0),     # orange
    "large":    (220, 20,  60),    # red
    # Crack
    "short":    (34,  139, 34),
    "long":     (220, 20,  60),
    # Ravelling
    "low":      (34,  139, 34),
    "high":     (220, 20,  60),
    # Rutting
    "minor":    (34,  139, 34),
    "moderate": (255, 165, 0),
    "severe":   (220, 20,  60),
    # Default
    "unknown":  (128, 128, 128),
}

# ─────────────────────────────────────────
# HELPER: Build Summary Statistics
# ─────────────────────────────────────────

def build_summary(detections, class_names):
    """
    Aggregates all detections into a summary dict.
    Returns overall stats and per-class breakdowns.
    """

    total = len(detections)
    class_counts    = {name: 0 for name in class_names.values()}
    severity_counts = {}
    total_area_pct  = 0.0
    frames_seen     = set()

    for det in detections:
        class_name = det["class"]
        if class_name in class_counts:
            class_counts[class_name] += 1

        sev = det["severity"].get("severity", "unknown")
        key = f"{class_name}_{sev}"
        severity_counts[key] = severity_counts.get(key, 0) + 1

        # Accumulate distressed area (average across frames)
        area_val = det["severity"].get("value", 0)
        total_area_pct += area_val
        frames_seen.add(det["frame_number"])

    avg_distressed = round(total_area_pct / total, 2) if total > 0 else 0

    # Class breakdown as % of total detections
    class_breakdown = {}
    for name, count in class_counts.items():
        class_breakdown[name] = round((count / total) * 100, 1) if total > 0 else 0

    return {
        "total_detections":  total,
        "frames_with_defects": len(frames_seen),
        "avg_distressed_pct": avg_distressed,
        "class_counts":      class_counts,
        "class_breakdown":   class_breakdown,
        "severity_counts":   severity_counts
    }


# ─────────────────────────────────────────
# JSON REPORT
# ─────────────────────────────────────────

def generate_json(detections, summary, output_dir, video_path):
    """
    Saves a structured JSON file with all detection data.
    This will be used by the app later.
    """

    report_data = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "video_source": video_path,
        "summary": summary,
        "detections": detections
    }

    json_path = os.path.join(output_dir, "report.json")
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)

    print(f"JSON saved → {json_path}")
    return json_path


# ─────────────────────────────────────────
# PDF REPORT
# ─────────────────────────────────────────

class RoadReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 30, 30)
        self.cell(0, 10, "Road Distress Detection Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                  align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(4)
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def generate_pdf(detections, summary, output_dir, video_path):
    """
    Generates a structured PDF report with:
    - Summary section (overall stats + class breakdown)
    - Per-detection section (screenshot + severity + GPS)
    """

    pdf = RoadReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Section 1: Summary ──
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 8, "1. Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(60, 60, 60)

    summary_lines = [
        f"Video source          : {os.path.basename(video_path)}",
        f"Total detections      : {summary['total_detections']}",
        f"Frames with defects   : {summary['frames_with_defects']}",
        f"Avg distressed area   : {summary['avg_distressed_pct']}% per detection",
    ]
    for line in summary_lines:
        pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)

    # Class breakdown table
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(60, 7, "Defect Type", border=1)
    pdf.cell(40, 7, "Count", border=1)
    pdf.cell(40, 7, "% of Total", border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 10)
    for class_name, count in summary["class_counts"].items():
        if count > 0:
            pct = summary["class_breakdown"][class_name]
            pdf.cell(60, 7, class_name.capitalize(), border=1)
            pdf.cell(40, 7, str(count), border=1)
            pdf.cell(40, 7, f"{pct}%", border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(8)

    # ── Section 2: Per-Detection Details ──
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 8, "2. Individual Detections", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    for i, det in enumerate(detections):
        # Page break check
        if pdf.get_y() > 240:
            pdf.add_page()

        sev_info   = det["severity"]
        severity   = sev_info.get("severity", "unknown")
        class_name = det["class"]
        timestamp  = det["timestamp"]
        confidence = det["confidence"]
        gps        = det.get("gps")

        # Detection header
        pdf.set_font("Helvetica", "B", 10)
        r, g, b = SEVERITY_COLORS.get(severity, (80, 80, 80))
        pdf.set_text_color(r, g, b)
        pdf.cell(0, 7,
                 f"Detection {i+1}  |  {class_name.upper()}  |  Severity: {severity.upper()}",
                 new_x="LMARGIN", new_y="NEXT")

        # Detection details
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(80, 80, 80)
        pdf.cell(0, 6, f"  Timestamp  : {timestamp}s  |  Confidence: {confidence}",
                 new_x="LMARGIN", new_y="NEXT")

        # Metric info
        metric = sev_info.get("metric", "")
        value  = sev_info.get("value", "")
        unit   = sev_info.get("unit", "")
        if metric:
            pdf.cell(0, 6, f"  Metric     : {metric} = {value} {unit}",
                     new_x="LMARGIN", new_y="NEXT")

        # Crack type if available
        if "crack_type" in sev_info:
            pdf.cell(0, 6, f"  Crack type : {sev_info['crack_type']}",
                     new_x="LMARGIN", new_y="NEXT")

        # GPS
        if gps:
            pdf.cell(0, 6, f"  GPS        : {gps['lat']}, {gps['lon']}",
                     new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.cell(0, 6, "  GPS        : not available",
                     new_x="LMARGIN", new_y="NEXT")

        # Screenshot
        screenshot = det.get("screenshot")
        if screenshot and os.path.exists(screenshot):
            try:
                pdf.image(screenshot, w=80)
            except Exception:
                pdf.cell(0, 6, "  [screenshot not available]",
                         new_x="LMARGIN", new_y="NEXT")

        pdf.ln(4)
        pdf.set_draw_color(220, 220, 220)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(4)

    pdf_path = os.path.join(output_dir, "report.pdf")
    pdf.output(pdf_path)
    print(f"PDF saved  → {pdf_path}")
    return pdf_path


# ─────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────

def generate_report(detections, output_dir, video_path, class_names):
    """
    Called by detect.py after all frames are processed.
    Generates both PDF and JSON reports.
    """

    print("\nBuilding summary...")
    summary = build_summary(detections, class_names)

    print(f"  Total detections  : {summary['total_detections']}")
    print(f"  Class counts      : {summary['class_counts']}")
    print(f"  Avg distressed    : {summary['avg_distressed_pct']}%")

    generate_json(detections, summary, output_dir, video_path)
    generate_pdf(detections, summary, output_dir, video_path)

    print("\nReport generation complete.")
    print(f"Reports saved to: {output_dir}")