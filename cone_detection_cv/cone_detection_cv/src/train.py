"""
train.py — Fine-tune YOLOv8 on the cone detection dataset.
Usage:
    python src/train.py --epochs 100 --imgsz 640 --batch 16
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv8 for cone detection")
    p.add_argument("--model",   default="yolov8n.pt", help="Base weights")
    p.add_argument("--data",    default="config/cone_dataset.yaml")
    p.add_argument("--epochs",  type=int, default=100)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--device",  default="0", help="cuda device or 'cpu'")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name",    default="cone_yolov8")
    return p.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)

    results = model.train(
        data      = args.data,
        epochs    = args.epochs,
        imgsz     = args.imgsz,
        batch     = args.batch,
        device    = args.device,
        project   = args.project,
        name      = args.name,
        patience  = 20,           # early stopping patience
        save      = True,
        val       = True,
        augment   = True,
        hsv_h     = 0.015,
        hsv_s     = 0.7,
        hsv_v     = 0.4,
        fliplr    = 0.5,
        mosaic    = 1.0,
    )

    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights saved to: {best_weights}")
    return results


if __name__ == "__main__":
    main()
