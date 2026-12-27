"""
Baseline YOLOv8 training on OPIXray.

Just plain YOLOv8s with no extras. This is the 'before' number that the
Focal Loss and EMA experiments are compared against.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    p.add_argument("--model", default="yolov8s.pt",
                   help="Pretrained weights to start from (s = small).")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="CUDA device id, or 'cpu'")
    p.add_argument("--name", default="baseline")
    p.add_argument("--project", type=Path, default=Path("runs/detect"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=20,
                   help="Early-stopping patience in epochs.")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
        seed=args.seed,
        workers=args.workers,
        patience=args.patience,
        exist_ok=False,
        verbose=True,
        # augmentation tweaks for X-ray data:
        #   - no vertical flip (bags only sit one way up on a real conveyor)
        #   - no hue jitter  (X-ray colour encodes material, can't shift it)
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        hsv_h=0.0,
        hsv_s=0.4,
        hsv_v=0.4,
    )


if __name__ == "__main__":
    main()
