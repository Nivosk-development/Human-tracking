"""
visualization.py
Draw tracking & Re-ID results on video frames.
"""
from __future__ import annotations
from typing import List, Dict, Any, Optional
import cv2
import numpy as np

from config import (VIS_FONT_SCALE, VIS_FONT_THICKNESS, VIS_BOX_THICKNESS,
                    VIS_SHOW_FPS, VIS_SHOW_FRAME_NUMBER)

COLOR_NEW = (0, 255, 255)        # yellow
COLOR_TRACKING = (0, 255, 0)     # green
COLOR_RECOVERED = (255, 0, 0)    # blue
COLOR_UNCERTAIN = (0, 165, 255)  # orange
COLOR_TEXT_BG = (0, 0, 0)

class Visualizer:
    def __init__(self, font_scale=VIS_FONT_SCALE, font_thickness=VIS_FONT_THICKNESS,
                 box_thickness=VIS_BOX_THICKNESS, show_fps=VIS_SHOW_FPS,
                 show_frame_number=VIS_SHOW_FRAME_NUMBER):
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.box_thickness = box_thickness
        self.show_fps = show_fps
        self.show_frame_number = show_frame_number

    @staticmethod
    def _status_colour(status: str) -> tuple:
        status = (status or "tracking").lower()
        if status == "new": return COLOR_NEW
        if status == "tracking": return COLOR_TRACKING
        if status == "recovered": return COLOR_RECOVERED
        if status in ("uncertain", "unknown"): return COLOR_UNCERTAIN
        return COLOR_TRACKING

    def draw(self, frame, tracks, frame_number=0, fps=None) -> np.ndarray:
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        scale = max(0.5, self.font_scale * (h / 720.0))
        thickness = max(1, self.font_thickness)
        for t in tracks:
            x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
            x1 = max(0, min(x1, w)); y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w)); y2 = max(0, min(y2, h))
            if x2 <= x1 or y2 <= y1: continue
            track_id = t.get("track_id", -1)
            person_id = t.get("person_id", "?")
            status = t.get("status", "tracking")
            colour = self._status_colour(status)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, self.box_thickness)
            label = f"PID: {person_id} | TID: {track_id} | {status.upper()}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            tx = x1
            ty = y1 - 10 if y1 - 10 > th + 10 else y1 + th + 10
            cv2.rectangle(annotated, (tx, ty - th - 4), (tx + tw + 4, ty + 4),
                          COLOR_TEXT_BG, -1)
            cv2.putText(annotated, label, (tx + 2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, colour, thickness, cv2.LINE_AA)
        info_lines = []
        if VIS_SHOW_FRAME_NUMBER: info_lines.append(f"Frame: {frame_number}")
        if fps is not None and self.show_fps: info_lines.append(f"FPS: {fps:.1f}")
        if info_lines:
            header = "  |  ".join(info_lines)
            (tw, th), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX,
                                          scale * 0.9, thickness)
            cv2.rectangle(annotated, (5, 5), (10 + tw, 10 + th + 8),
                          COLOR_TEXT_BG, -1)
            cv2.putText(annotated, header, (10, 10 + th), cv2.FONT_HERSHEY_SIMPLEX,
                        scale * 0.9, (255, 255, 255), thickness, cv2.LINE_AA)
        return annotated