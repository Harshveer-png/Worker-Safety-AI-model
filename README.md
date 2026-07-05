# 🦺 Smart PPE Compliance Monitoring System
### Edge AI for Operator Safety & Human–Machine Interaction

> **Hackathon Category:** Edge AI for Operator Safety  
> **Tech Stack:** Python · Flask · OpenCV · YOLOv8 · HTML/CSS/JS  
> **Runs 100% locally — no cloud, no internet required during runtime**

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Folder Structure](#folder-structure)
4. [Installation Guide](#installation-guide)
5. [Running the System](#running-the-system)
6. [How It Works](#how-it-works)
7. [Compliance Scoring Logic](#compliance-scoring-logic)
8. [Using a Real PPE Model](#using-a-real-ppe-model)
9. [Future Roadmap](#future-roadmap)
10. [Hackathon Presentation Notes](#hackathon-presentation-notes)

---

## Project Overview

Industrial workers must wear Personal Protective Equipment (PPE) before
entering hazardous zones. Manual inspection is slow and inconsistent.

**This system automates PPE verification using Edge AI:**

- Worker stands in front of a webcam
- YOLOv8 detects Helmet, Safety Vest, and Gloves in real time
- Compliance score is computed (0–100%)
- Dashboard shows SAFE ✅ or UNSAFE ❌ with specific missing-item alerts
- Everything runs locally on a laptop — no cloud, no data leaves the device

---

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│                  EDGE DEVICE (Laptop)                │
│                                                      │
│  ┌──────────┐     ┌──────────┐     ┌─────────────┐ │
│  │  Webcam  │────▶│ OpenCV   │────▶│   YOLOv8    │ │
│  │  (USB)   │     │ Capture  │     │  Inference  │ │
│  └──────────┘     └──────────┘     └──────┬──────┘ │
│                                           │         │
│                                    ┌──────▼──────┐  │
│                                    │  PPE Parser │  │
│                                    │  (classes → │  │
│                                    │  helmet/vest│  │
│                                    │   /gloves)  │  │
│                                    └──────┬──────┘  │
│                                           │         │
│                                    ┌──────▼──────┐  │
│                                    │ Compliance  │  │
│                                    │   Scoring   │  │
│                                    │ (0–100 pts) │  │
│                                    └──────┬──────┘  │
│                                           │         │
│                              ┌────────────▼───────┐ │
│                              │  Flask Web Server  │ │
│                              │  MJPEG stream      │ │
│                              │  /api/status JSON  │ │
│                              └────────────┬───────┘ │
│                                           │         │
│                              ┌────────────▼───────┐ │
│                              │ Industrial Dashboard│ │
│                              │  (Browser UI)       │ │
│                              └────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
ppe-monitor/
│
├── backend/
│   ├── app.py              # Flask server — webcam stream + API
│   └── ppe_detector.py     # YOLOv8 detection engine
│
├── frontend/
│   └── index.html          # Industrial dashboard (HTML/CSS/JS)
│
├── models/
│   └── .gitkeep            # Place your PPE .pt model file here
│
├── assets/
│   └── sounds/             # Optional: alert beep files (.wav)
│
├── utils/
│   └── compliance.py       # Scoring logic (standalone, testable)
│
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Installation Guide

### Step 1 — Clone / Download the project

```bash
git clone https://github.com/your-repo/ppe-monitor.git
cd ppe-monitor
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> This installs Flask, OpenCV, and Ultralytics (YOLOv8).  
> YOLOv8 will automatically download `yolov8n.pt` on first run.

### Step 4 — (Optional) Add a PPE-trained model

Place your custom PPE `.pt` model in the `models/` folder and
update `MODEL_PATH` in `backend/ppe_detector.py`:

```python
MODEL_PATH = "models/ppe_yolov8.pt"
```

Free PPE datasets for fine-tuning:
- [Roboflow PPE Detection Dataset](https://universe.roboflow.com/search?q=ppe)
- [Hard Hat Workers Dataset (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection)

---

## Running the System

```bash
# From the project root:
python backend/app.py
```

Then open your browser: **http://localhost:5000**

The dashboard will show:
- 📷 Live webcam feed with detection bounding boxes
- 🛡️ PPE status cards (Helmet / Vest / Gloves)
- 📊 Real-time compliance score bar
- 🔐 SAFE / UNSAFE verdict with access decision

---

## How It Works

### Detection Pipeline

```
Frame grabbed by OpenCV
        ↓
YOLOv8 inference (runs every 3rd frame for performance)
        ↓
Raw class names from model (e.g. "helmet", "safety-vest")
        ↓
PPE mapping: class → helmet / vest / gloves (True/False)
        ↓
Compliance score computed
        ↓
Result sent to Flask API (/api/status)
        ↓
Browser polls API every 800ms → updates dashboard
```

### Core Detection Logic

```python
if "helmet" in detected_classes:
    helmet = True   # → 40 points

if "safety-vest" in detected_classes:
    vest = True     # → 35 points

if "gloves" in detected_classes:
    gloves = True   # → 25 points
```

---

## Compliance Scoring Logic

| PPE Item     | Points | Required |
|-------------|--------|----------|
| Helmet       | 40     | Yes      |
| Safety Vest  | 35     | Yes      |
| Gloves       | 25     | Yes      |
| **Total**    | **100**|          |

### Decision Rule

```
Score ≥ 75  →  ✅ SAFE  →  ACCESS GRANTED (green)
Score < 75  →  ❌ UNSAFE →  ACCESS DENIED  (red)
```

### Example Scenarios

| Helmet | Vest | Gloves | Score | Decision    |
|--------|------|--------|-------|-------------|
| ✔      | ✔    | ✔      | 100%  | ✅ SAFE     |
| ✔      | ✔    | ✖      | 75%   | ✅ SAFE     |
| ✔      | ✖    | ✔      | 65%   | ❌ UNSAFE   |
| ✔      | ✖    | ✖      | 40%   | ❌ UNSAFE   |
| ✖      | ✖    | ✖      | 0%    | ❌ UNSAFE   |

---

## Using a Real PPE Model

The default setup uses YOLOv8's general COCO model for demo.
For a real deployment, fine-tune on a PPE dataset:

### Option A — Use a pre-trained PPE model from Roboflow

1. Go to https://universe.roboflow.com/
2. Search "PPE detection"
3. Download a YOLOv8-format `.pt` model
4. Place it in `models/`
5. Update `MODEL_PATH` in `ppe_detector.py`
6. Update `PPE_CLASS_MAP` with that model's class names

### Option B — Fine-tune YOLOv8 yourself

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # start from pretrained
model.train(
    data="ppe_dataset.yaml",  # your dataset config
    epochs=50,
    imgsz=640
)
```

---

## Future Roadmap

| Feature                   | Priority | Notes                              |
|---------------------------|----------|------------------------------------|
| Face Shield Detection     | High     | Add to PPE weights                 |
| Ear Protection Detection  | Medium   | Harder to detect at distance       |
| Safety Shoes Detection    | Medium   | Requires full-body frame           |
| Fall Detection            | High     | Pose estimation (YOLOv8-pose)      |
| Restricted Zone Monitoring| High     | Zone boundary + person detection   |
| Alert Sound               | Low      | Web Audio API beep on violation    |
| Compliance Log (CSV)      | Medium   | Append-only, no database needed    |
| Multi-Camera Support      | Future   | Multiple entry points              |
| Raspberry Pi / Jetson     | Future   | True edge hardware deployment      |

---

## Hackathon Presentation Notes

### 🎯 Problem (30 seconds)
> "Manual PPE checks are slow, inconsistent, and require dedicated
> supervisors. One missed check can cost a life."

### 💡 Solution (30 seconds)
> "We built an Edge AI gate that automatically verifies helmet, vest,
> and gloves using a local camera and YOLOv8. No cloud. No internet.
> No latency. The decision happens in milliseconds, on the device."

### ⚙️ Tech (30 seconds)
> "Python + Flask streams annotated video to a browser dashboard.
> YOLOv8 runs locally using Ultralytics. The compliance engine scores
> 0–100% and issues SAFE/UNSAFE verdict. The whole stack is open-source
> and runs on any laptop."

### 🚀 Impact (30 seconds)
> "This can be deployed at factory gates, construction site entrances,
> or mining site access points. It's consistent, objective, and always
> on. With a Raspberry Pi or Jetson Nano, it becomes a true embedded
> edge device costing under ₹5,000."

### Common Judge Questions

**Q: Why not cloud?**
A: Industrial sites often have poor connectivity. Edge means zero latency,
   no data privacy risk, and it works offline.

**Q: What if the lighting is bad?**
A: OpenCV preprocessing (brightness normalization) and YOLO's robustness
   handle most real-world conditions. IR cameras can be added for dark areas.

**Q: How accurate is it?**
A: A fine-tuned PPE-specific YOLOv8 model achieves 85–95% mAP.
   The demo uses a general model; accuracy improves significantly with
   domain-specific training data.

---

*Built for Edge AI Hackathon · Smart PPE Compliance Monitoring System*
