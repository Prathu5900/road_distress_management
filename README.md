# Smartphone-Based Road Distress Detection System

A computer vision system that detects and quantifies road surface defects from video footage using YOLOv8.

## What It Does

- Detects road defects including **potholes, cracks, and ravelling** from video input
- Classifies severity of each defect using geometric analysis of bounding boxes
- Generates structured **PDF and JSON reports** with per-defect screenshots and severity levels
- Calculates **% distressed area** across the road segment
- Client-server architecture allowing video processing on PC with results delivered to mobile devices

## Model Performance

| Class | mAP50 |
|---|---|
| Pothole | 0.983 |
| Crack | 0.902 |
| Ravelling | 0.894 |
| Overall | 0.926 |

Trained on a merged dataset of 4600+ images across multiple sources including IIT Madras Roboflow and Tokyo University Road Rutting Dataset.

## Project Structure

```
road_distress_smartphone/
    detect.py                  ← run this for local video detection
    severity.py                ← severity calculation logic
    report.py                  ← PDF and JSON report generation
    server.py                  ← Flask backend server
    train_bigger_dataset2.py   ← training script
    convert_labels.py          ← dataset merging utility
    video_to_frames.py         ← frame extraction utility
```

## Setup

**Install dependencies:**
```
pip install ultralytics opencv-python flask fpdf2
```

**Add your trained model:**
Place `best.pt` in the project root directory.

## Usage

**Local video detection:**
```
python detect.py
```
Edit `VIDEO_PATH` in `detect.py` to point to your video file.
Results saved to `reports/` folder.

**Run as server:**
```
python server.py
```
Server runs at `http://0.0.0.0:5000`

**API Endpoints:**
- `GET /health` — check server status
- `POST /analyse` — send video + GPS data, receive JSON report
- `GET /report/<session_id>` — download PDF report

## Dataset

Merged from 5 sources:
- IIT Madras Pothole Dataset (Roboflow) — 2722 images
- Crack Dataset 1 (Roboflow) — 474 images
- Crack Dataset 2 (Roboflow) — 543 images
- Road Rutting Dataset (Tokyo University, Mendeley) — 503 images
- Ravelling Dataset (Roboflow) — 63 images
- Mixed Dataset (Roboflow) — 1120 images

## Severity Classification

| Defect | Metric | Thresholds |
|---|---|---|
| Pothole | Bounding box area | Small <1%, Medium 1-4%, Large >4% |
| Crack | Longest dimension | Short <10%, Medium 10-25%, Long >25% |
| Ravelling | Coverage area | Low <5%, Medium 5-15%, High >15% |
| Rutting | Box width | Minor <20%, Moderate 20-50%, Severe >50% |