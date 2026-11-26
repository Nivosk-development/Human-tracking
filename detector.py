"""
detector.py
YOLO26s person-detection wrapper. Loads your trained model; NO retraining.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    YOLO_MODEL_PATH, YOLO_CONF_THRESHOLD, YOLO_IOU_THRESHOLD,
    YOLO_PERSON_CLASS_ID, YOLO_IMG_SIZE, DEVICE,
)

@dataclass
class Detection:
    bbox: List[float]      # [x1, y1, x2, y2]
    confidence: float
    class_id: int

class PersonDetector:
    def __init__(self, model_path=YOLO_MODEL_PATH, conf_threshold=YOLO_CONF_THRESHOLD,
                 iou_threshold=YOLO_IOU_THRESHOLD, person_class_id=YOLO_PERSON_CLASS_ID,
                 img_size=YOLO_IMG_SIZE, device=DEVICE):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.person_class_id = person_class_id
        self.img_size = img_size
        self.device = device
        self.model = YOLO(model_path)
        self.model.to(device)
        self._warmup()

    def _warmup(self):
        try:
            dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            _ = self.model(dummy, verbose=False)
        except Exception as exc:
            print(f"[Detector] Warm-up failed (non-fatal): {exc}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []
        results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold,
                             classes=[self.person_class_id], imgsz=self.img_size,
                             device=self.device, verbose=False)
        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls in zip(xyxy, confs, clss):
                if cls != self.person_class_id:
                    continue
                x1, y1, x2, y2 = box
                detections.append(Detection(
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    confidence=float(conf), class_id=int(cls)))
        return detections