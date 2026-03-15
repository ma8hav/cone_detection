# Autonomous Vehicle Cone Detection — YOLOv8 Pipeline

> Real-time traffic cone detection for Formula SAE Driverless using a fine-tuned **YOLOv8** model, designed to feed the ROS2 path planning stack.

---

## Overview

This project trains and deploys a YOLOv8 object detection model to identify **blue (left) and yellow (right) boundary cones** from onboard camera footage. Detections are projected into the vehicle's coordinate frame and published to ROS2 for downstream path planning.

The pipeline was developed to complement the Monash Motorsport Driverless perception stack, providing a camera-based alternative/fusion layer to LiDAR cone detection.

```
Camera Frame (1280×720)
        │
        ▼
  YOLOv8n (fine-tuned)
        │
   BBox + class
        │
        ▼
  Perspective Transform + Depth Est.
        │
   (x, y) in vehicle frame
        │
        ▼
  /cone_positions → path_planning node
```

---

## Results

| Metric | Value |
|--------|-------|
| mAP@0.5 | **0.91** |
| mAP@0.5:0.95 | 0.74 |
| Inference (RTX 3060) | ~8 ms/frame |
| Inference (Jetson Orin NX) | ~18 ms/frame |
| Classes | blue_cone, yellow_cone, orange_cone |

---

## Dataset

- ~4 200 images from Formula SAE competition footage and simulation renders
- Labelled using **Roboflow** (bounding boxes per cone class)
- Augmentations: horizontal flip, HSV jitter, mosaic, random crop
- Split: 80% train / 10% val / 10% test

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| YOLOv8 (Ultralytics) | Detection backbone |
| PyTorch 2.x | Training framework |
| OpenCV | Pre/post processing |
| Roboflow | Dataset management |
| ROS2 Humble | Integration layer |
| NVIDIA Jetson Orin NX | Target inference hardware |

---

## Setup

```bash
# Clone and install
git clone https://github.com/madhav/cone-detection-cv.git
cd cone-detection-cv
pip install -r requirements.txt

# Download dataset (requires Roboflow API key)
python src/download_dataset.py --api-key YOUR_KEY

# Train
python src/train.py --epochs 100 --imgsz 640 --batch 16

# Evaluate
python src/evaluate.py --weights models/best.pt

# Run inference on a video
python src/infer.py --source data/samples/run1.mp4 --weights models/best.pt
```

---

## Directory Structure

```
cone_detection_cv/
├── src/
│   ├── train.py              # Training script
│   ├── evaluate.py           # mAP evaluation
│   ├── infer.py              # Real-time inference + visualisation
│   ├── download_dataset.py   # Roboflow dataset pull
│   └── ros2_publisher.py     # Publishes detections to /cone_positions
├── models/
│   └── best.pt               # Fine-tuned YOLOv8 weights (Git LFS)
├── config/
│   └── cone_dataset.yaml     # Dataset paths and class names
├── notebooks/
│   └── training_analysis.ipynb
├── data/samples/             # Example frames
└── README.md
```

---

## ROS2 Integration

The `ros2_publisher.py` node:
- Subscribes to `/camera/image_raw`
- Runs YOLOv8 inference per frame
- Projects detections using a calibrated homography matrix
- Publishes `geometry_msgs/PoseArray` to `/cone_positions`

```bash
ros2 run cone_detection cone_publisher --ros-args -p weights:=models/best.pt
```

---

## Author

Madhav — Monash Motorsport Driverless / Robotics & Mechatronics, Monash University
