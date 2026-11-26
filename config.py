"""
config.py
Central configuration for the Smart Yard People Detection, Tracking & Re-ID system.
"""

from pathlib import Path
import torch

# Project folder location
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
# 1. YOLO model path
YOLO_MODEL_PATH = str(MODELS_DIR / "yolo26s.pt")

# 2. OSNet model path

OSNET_WEIGHTS_PATH = str(MODELS_DIR / "osnet_x1_0_msmt17.pth")

# 3. Input video path
INPUT_VIDEO_PATH = r"C:\People Detection\Sample Video\sample1.mp4"

# 4. Output video path
OUTPUT_VIDEO_DIR = r"C:\People Detection\Output"
OUTPUT_VIDEO_PATH = str(Path(OUTPUT_VIDEO_DIR) / "tracked_output.mp4")


YOLO_CONF_THRESHOLD = 0.45
YOLO_IOU_THRESHOLD = 0.45
YOLO_PERSON_CLASS_ID = 0
YOLO_IMG_SIZE = 640

BYTETRACK_TRACK_THRESH = 0.5
BYTETRACK_TRACK_BUFFER = 30
BYTETRACK_MATCH_THRESH = 0.8
BYTETRACK_MOT20 = False

OSNET_INPUT_SIZE = (256, 128)
OSNET_EMBEDDING_DIM = 512
OSNET_MIN_CROP_SIZE = 32

IDENTITY_SIMILARITY_THRESHOLD = 0.70
IDENTITY_MAX_EMBEDDINGS_PER_PERSON = 5
IDENTITY_REQUIRE_UNAMBIGUOUS = True
IDENTITY_AMBIGUITY_GAP = 0.05

EMBEDDING_MIN_NORM = 1e-6

VIS_FONT_SCALE = 0.6
VIS_FONT_THICKNESS = 2
VIS_BOX_THICKNESS = 2
VIS_SHOW_FPS = True
VIS_SHOW_FRAME_NUMBER = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FUTURE_IDENTITY_MEMORY_SECONDS = 30   # placeholder, not implemented