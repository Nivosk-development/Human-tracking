# Human Tracking and Re-Identification

## Project Overview

This project implements a Human Detection, Tracking, and Re-Identification system using YOLO26s, ByteTrack, and OSNet.

The system processes video frames to detect people, track their movements, and maintain persistent person identities using appearance-based feature embeddings.

## Technologies Used

- Python
- PyTorch
- YOLO26s (Ultralytics)
- ByteTrack
- OSNet (Person Re-Identification)
- OpenCV
- NumPy

## Project Structure

```text
Human-tracking/
│
├── config.py
├── detector.py
├── identity_manager.py
├── main.py
├── reid.py
├── tracker.py
├── video_processor.py
├── visualization.py
│
├── models/
│   ├── yolo26s.pt
│   └── osnet_x1_0_msmt17.pth
│
├── requirements.txt
├── README.md
└── .gitignore
```

## System Components

### 1. Person Detection
YOLO26s is used to detect people in video frames.

### 2. Object Tracking
ByteTrack assigns temporary tracking IDs to detected people.

### 3. Person Re-Identification
OSNet extracts appearance-based feature embeddings to help recognize previously observed people.

### 4. Persistent Identity Management
The identity manager compares embeddings using cosine similarity and maintains person identities across tracking changes.

### 5. Video Processing and Visualization
The video processor handles frame-by-frame processing, while the visualization module displays bounding boxes, tracking IDs, person IDs, and processing information.

## Installation

### Step 1: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 2: Install PyTorch with CUDA support

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

### Step 3: Install project dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

Run the main script with an input video and output path:

```bash
python main.py --input "path/to/input.mp4" --output "path/to/output.mp4"
```

To specify a different YOLO model:

```bash
python main.py --input "path/to/input.mp4" --output "path/to/output.mp4" --yolo-model "models/yolo26s.pt"
```

To change the detection confidence threshold:

```bash
python main.py --input "path/to/input.mp4" --output "path/to/output.mp4" --conf 0.45
```

## Model Files

The repository includes:

- `yolo26s.pt` – YOLO26s model weights for person detection.
- `osnet_x1_0_msmt17.pth` – OSNet pretrained weights for person re-identification.

## Notes

- Input videos must be provided separately.
- Output videos are generated during execution.
- PyTorch should be installed with a compatible CUDA version if GPU acceleration is required.
- Model weights must be available in the configured models directory.

