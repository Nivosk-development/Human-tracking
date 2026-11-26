"""
main.py
Entry point. Usage: python main.py [--input VIDEO] [--output VIDEO] [--yolo-model PATH] [--conf FLOAT]
"""
from __future__ import annotations
import argparse
from config import INPUT_VIDEO_PATH, OUTPUT_VIDEO_PATH, YOLO_MODEL_PATH, YOLO_CONF_THRESHOLD
from detector import PersonDetector
from tracker import ByteTrackWrapper
from reid import OSNetReID
from identity_manager import PersistentIdentityManager
from visualization import Visualizer
from video_processor import VideoProcessor

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smart Yard: People Detection, Tracking & Re-Identification")
    parser.add_argument("--input", default=INPUT_VIDEO_PATH, help="Path to input video file.")
    parser.add_argument("--output", default=OUTPUT_VIDEO_PATH, help="Path to save annotated output video.")
    parser.add_argument("--yolo-model", default=None, help="Path to YOLO26s weights (overrides config).")
    parser.add_argument("--conf", type=float, default=None, help="YOLO detection confidence threshold.")
    return parser

def main() -> None:
    args = build_arg_parser().parse_args()
    model_path = args.yolo_model or YOLO_MODEL_PATH
    conf = args.conf if args.conf is not None else YOLO_CONF_THRESHOLD
    detector = PersonDetector(model_path=model_path, conf_threshold=conf)
    tracker = ByteTrackWrapper(frame_rate=30)
    reid = OSNetReID()
    identity_manager = PersistentIdentityManager()
    visualizer = Visualizer()
    processor = VideoProcessor(input_video=args.input, output_video=args.output,
                               detector=detector, tracker=tracker, reid=reid,
                               identity_manager=identity_manager, visualizer=visualizer)
    processor.run()

if __name__ == "__main__":
    main()