"""
ppe_detector.py
---------------
Core PPE Detection Engine using YOLOv8.
Loads the model, runs inference on frames, and returns detection results.

Author: Smart PPE Compliance Monitoring System
For: Edge AI Hackathon
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────

# Confidence threshold: detections below this score are ignored
CONFIDENCE_THRESHOLD = 0.40

# Model path (we use YOLOv8n pre-trained on COCO as a placeholder;
# swap with a PPE-specific fine-tuned model for production)
MODEL_PATH = "runs/detect/train/weights/best.pt"

# COCO class IDs that map to our PPE categories
# NOTE: For a real system, replace with a PPE-trained model
# and update these class names accordingly.
# Using a general model here for demo purposes:
PPE_CLASS_MAP = {
    # class_name_in_model : our_ppe_category
    # For demo with COCO model:
    "person":       None,      # we detect persons but don't count as PPE
    # For a real PPE model, entries would look like:
    # "helmet":     "helmet",
    # "safety-vest":"vest",
    # "gloves":     "gloves",
}

# PPE items and their compliance score weights
PPE_WEIGHTS = {
    "helmet": 50,
    "vest":   40,
    
}

# Score threshold to consider a worker SAFE
SAFE_THRESHOLD = 75


# ─────────────────────────────────────────────
#  PPE DETECTOR CLASS
# ─────────────────────────────────────────────

class PPEDetector:
    """
    Wraps a YOLOv8 model and exposes a simple detect() method
    that returns structured PPE detection results.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        """Load the YOLO model once at startup."""
        print(f"[PPEDetector] Loading model from: {model_path}")
        self.model = YOLO(model_path)
        self.class_names = self.model.names  # {0: 'person', 1: 'bicycle', ...}
        print(f"[PPEDetector] Model loaded. Classes: {list(self.class_names.values())[:10]} ...")

    def detect(self, frame: np.ndarray) -> dict:
        """
        Run YOLOv8 inference on a single BGR frame.

        Returns a dict:
        {
            "helmet":  bool,
            "vest":    bool,
            "gloves":  bool,
            "person":  bool,
            "score":   int (0–100),
            "status":  "SAFE" | "UNSAFE",
            "missing": [list of missing PPE names],
            "boxes":   [list of (x1,y1,x2,y2,conf,class_name)],
        }
        """
        # ── Run inference ──────────────────────────────────────────
        results = self.model(frame, verbose=False)[0]

        # ── Parse detections ───────────────────────────────────────
        detected_classes = set()
        boxes_out = []

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < CONFIDENCE_THRESHOLD:
                continue

            cls_id    = int(box.cls[0])
            cls_name  = self.class_names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detected_classes.add(cls_name)
            boxes_out.append((x1, y1, x2, y2, conf, cls_name))

        # ── Map detections to PPE categories ───────────────────────
        # For demo: simulate PPE using detected objects
        # In production, replace with actual PPE model class names
        ppe_status = self._map_to_ppe(detected_classes)

        # ── Compliance scoring ─────────────────────────────────────
        score   = self._compute_score(ppe_status)
        status  = "SAFE" if score >= SAFE_THRESHOLD else "UNSAFE"
        missing = [k for k, v in ppe_status.items() if not v]

        return {
            "helmet":  ppe_status["helmet"],
            "vest":    ppe_status["vest"],
            
            "person": any(c in detected_classes for c in [
    "Person", "person"
]),
            "score":   score,
            "status":  status,
            "missing": missing,
            "boxes":   boxes_out,
        }

    def _map_to_ppe(self, detected_classes: set) -> dict:
        """
        Map raw YOLO class names to PPE categories.

          DEMO MODE: When using a general COCO model,
            we use keyboard simulation keys for testing.
            For a real PPE-trained model, update the mapping below.

        Real PPE model example:
            "hard-hat" → helmet
            "safety-vest" → vest
            "gloves" → gloves
        """
        return {
            # Real PPE model: replace with actual class names
           "helmet": any(c in detected_classes for c in [
    "Hardhat" , "hardhat"
]),
"vest": any(c in detected_classes for c in [
    "Safety Vest", "safety vest"
]),


        }

    def _compute_score(self, ppe_status: dict) -> int:
        """
        Calculate compliance score based on detected PPE.

        Helmet = 40 points
        Vest   = 35 points
        Gloves = 0 points
        Max    = 100 points
        """
        score = 0
        for item, detected in ppe_status.items():
            if detected:
                score += PPE_WEIGHTS.get(item, 0)
        return score


# ─────────────────────────────────────────────
#  FRAME ANNOTATOR
# ─────────────────────────────────────────────

def annotate_frame(frame: np.ndarray, result: dict) -> np.ndarray:
    """
    Draw bounding boxes and status overlay on the webcam frame.
    Returns the annotated frame.
    """
    annotated = frame.copy()

    # ── Draw bounding boxes ────────────────────────────────────────
    for (x1, y1, x2, y2, conf, cls_name) in result["boxes"]:
        color = (0, 200, 100)  # default green
        label = f"{cls_name} {conf:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label,
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2)

    # ── Status banner (top of frame) ───────────────────────────────
    status   = result["status"]
    score    = result["score"]
    banner_color = (0, 180, 0) if status == "SAFE" else (0, 0, 200)

    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 48), banner_color, -1)
    cv2.putText(annotated, f"{status}  |  Compliance: {score}%",
                (12, 32), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)

    return annotated
