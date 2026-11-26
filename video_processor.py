"""
video_processor.py
Main video-processing pipeline. Frame-by-frame; never loads full video into RAM.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Optional
import time
import cv2
import numpy as np

from config import INPUT_VIDEO_PATH, OUTPUT_VIDEO_DIR, OUTPUT_VIDEO_PATH, OSNET_MIN_CROP_SIZE
from detector import PersonDetector, Detection
from tracker import ByteTrackWrapper, Track
from reid import OSNetReID
from identity_manager import PersistentIdentityManager
from visualization import Visualizer

def extract_crop(frame: np.ndarray, bbox: List[float],
                 min_size: int = OSNET_MIN_CROP_SIZE) -> Optional[np.ndarray]:
    if frame is None or frame.size == 0: return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
    if x2 <= x1 or y2 <= y1: return None
    crop = frame[y1:y2, x1:x2]
    if crop.shape[0] < min_size or crop.shape[1] < min_size: return None
    return crop

class VideoProcessor:
    def __init__(self, input_video=INPUT_VIDEO_PATH, output_video=OUTPUT_VIDEO_PATH,
                 detector=None, tracker=None, reid=None,
                 identity_manager=None, visualizer=None, frame_rate=30):
        self.input_video = input_video
        self.output_video = output_video
        self.frame_rate = frame_rate
        self.detector = detector or PersonDetector()
        self.tracker = tracker or ByteTrackWrapper(frame_rate=frame_rate)
        self.reid = reid or OSNetReID()
        self.identity_manager = identity_manager or PersistentIdentityManager()
        self.visualizer = visualizer or Visualizer()
        self.frame_count = 0
        self.total_detections = 0
        self.total_tracks = 0
        self.recoveries = 0
        self.new_identities = 0

    def _process_frame(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        detections = self.detector.detect(frame)
        self.total_detections += len(detections)
        tracks = self.tracker.update(detections, frame)
        self.total_tracks += len(tracks)
        self.identity_manager.new_frame()
        results: List[Dict[str, Any]] = []
        for track in tracks:
            track_id = track.track_id
            bbox = track.bbox
            existing_pid = self.identity_manager.get_person_id(track_id)
            if existing_pid is not None:
                person_id = existing_pid
                status = "tracking"
                crop = extract_crop(frame, bbox)
                if crop is not None:
                    emb = self.reid.extract_embedding(crop)
                    if emb is not None:
                        self.identity_manager.update_embedding(person_id, emb)
            else:
                crop = extract_crop(frame, bbox)
                embedding = self.reid.extract_embedding(crop) if crop is not None else None
                if embedding is None:
                    person_id = self.identity_manager.register_person(None, track_id)
                    status = "new"
                    self.new_identities += 1
                else:
                    matched_pid, best_sim, second_sim = self.identity_manager.match_embedding(
                        embedding,
                        exclude_person_ids=self.identity_manager.assigned_this_frame)
                    if matched_pid is not None:
                        person_id = matched_pid
                        status = "recovered"
                        self.identity_manager.associate_track(track_id, person_id)
                        self.identity_manager.update_embedding(person_id, embedding)
                        self.recoveries += 1
                    else:
                        person_id = self.identity_manager.register_person(embedding, track_id)
                        status = "new"
                        self.new_identities += 1
            results.append({"track_id": track_id, "bbox": bbox,
                            "person_id": person_id, "status": status})
        return results

    def run(self) -> None:
        input_path = Path(self.input_video)
        if not input_path.exists():
            raise FileNotFoundError(f"Input video not found: {input_path}")
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {input_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0: fps = self.frame_rate
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        output_path = Path(self.output_video)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"[VideoProcessor] Input : {input_path}")
        print(f"[VideoProcessor] Resolution : {width}x{height}, FPS : {fps:.2f}, Frames : {total_frames}")
        print(f"[VideoProcessor] Output : {output_path}")
        print(f"[VideoProcessor] Device : {self.reid.device}")
        print("-" * 60)
        start_time = time.time()
        self.frame_count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None: break
                self.frame_count += 1
                results = self._process_frame(frame)
                elapsed = time.time() - start_time
                avg_fps = self.frame_count / elapsed if elapsed > 0 else 0.0
                annotated = self.visualizer.draw(frame, results,
                                                 frame_number=self.frame_count, fps=avg_fps)
                writer.write(annotated)
                if self.frame_count % 30 == 0:
                    print(f"[VideoProcessor] Frame {self.frame_count}/{total_frames} "
                          f"(avg {avg_fps:.1f} FPS, identities: {self.identity_manager.gallery_size()}, "
                          f"recoveries: {self.recoveries})")
        finally:
            cap.release(); writer.release()
            print("-" * 60)
            elapsed = time.time() - start_time
            print(f"[VideoProcessor] Done. Processed {self.frame_count} frames "
                  f"in {elapsed:.2f}s ({self.frame_count / max(elapsed, 1e-6):.1f} FPS avg).")
            print(f"[VideoProcessor] Total detections : {self.total_detections}")
            print(f"[VideoProcessor] Total tracks     : {self.total_tracks}")
            print(f"[VideoProcessor] Persistent identities : {self.identity_manager.gallery_size()}")
            print(f"[VideoProcessor] Identity recoveries  : {self.recoveries}")
            print(f"[VideoProcessor] New identities created : {self.new_identities}")
            print(f"[VideoProcessor] Output saved to      : {output_path}")