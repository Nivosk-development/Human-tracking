"""
tracker.py
ByteTrack wrapper. ByteTrack IDs are temporary tracking identifiers, not permanent Person IDs.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
from ultralytics.engine.results import Boxes
import numpy as np

try:
    from ultralytics.trackers.byte_tracker import BYTETracker
    print("ByteTrack imported successfully!")

except Exception as e:
    print("ByteTrack import failed!")
    print("Actual error:", repr(e))
    raise

from config import (BYTETRACK_TRACK_THRESH, BYTETRACK_TRACK_BUFFER,
                    BYTETRACK_MATCH_THRESH, BYTETRACK_MOT20)
from detector import Detection

@dataclass
class Track:
    track_id: int
    bbox: List[float]
    confidence: float
    is_activated: bool = True

        
class _TrackArgs:
    def __init__(self):
        self.track_high_thresh = BYTETRACK_TRACK_THRESH
        self.track_low_thresh = 0.1
        self.new_track_thresh = BYTETRACK_TRACK_THRESH
        self.track_buffer = BYTETRACK_TRACK_BUFFER
        self.match_thresh = BYTETRACK_MATCH_THRESH
        self.fuse_score = True


class ByteTrackWrapper:
    def __init__(self, frame_rate: int = 30):
        self.frame_rate = frame_rate
        self.args = _TrackArgs()
        if BYTETracker is None:
            raise ImportError("ByteTrack is not available. Install ultralytics>=8.0.")
        self.tracker = BYTETracker(args=self.args)

    def update(self, detections: List[Detection], frame: np.ndarray) -> List[Track]:
        if len(detections) == 0:
            dets_array = np.empty((0, 6), dtype=np.float32)
        else:
            rows = []
            for d in detections:
                x1, y1, x2, y2 = d.bbox
                rows.append([x1, y1, x2, y2, d.confidence, float(d.class_id)])
            dets_array = np.array(rows, dtype=np.float32)
        if frame is not None:
            img_h, img_w = frame.shape[:2]
            img_info = (img_h, img_w); img_size = (img_h, img_w)
        else:
            img_info = (1, 1); img_size = (1, 1)
        boxes = Boxes(dets_array, (img_h, img_w)).numpy()
        online_targets = self.tracker.update(boxes, frame)
        print("Tracking output:", online_targets)
        print("Tracking output shape:", np.asarray(online_targets).shape)
        tracks: List[Track] = []
        if online_targets is not None and len(online_targets) > 0:
            for target in online_targets:
                target = np.asarray(target).reshape(-1)
                if len(target) < 7:
                    continue
                x1, y1, x2, y2 = target[:4]
                track_id = int(target[4])
                score = float(target[5])
                tracks.append(
                    Track(
                        track_id=track_id,
                        bbox=[
                            float(x1),
                            float(y1),
                            float(x2),
                            float(y2) 
                        ],
                        confidence=score,
                        is_activated=True
                    )
                )
        return tracks