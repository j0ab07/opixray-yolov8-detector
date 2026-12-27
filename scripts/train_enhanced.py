"""
Train YOLOv8 on OPIXray with optional Focal Loss or EMA attention.

Same training pipeline as the baseline - the flags just toggle the extras
on, so the only thing different between runs is the configuration.

Usage:
    python scripts/train_enhanced.py --focal           # Focal Loss only
    python scripts/train_enhanced.py --ema             # EMA attention only
    python scripts/train_enhanced.py                    # same as baseline
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss


class FocalBCE(nn.Module):
    """
    Replacement for the BCE loss YOLOv8 uses internally.

    Returns a per-element tensor (same shape as the input), NOT a scalar.
    YOLOv8 calls self.bce(pred, target).sum() / target_sum, so the output
    has to be a tensor or the .sum() call breaks. This was the gotcha
    that bit me when I first tried to use Ultralytics' built-in FocalLoss.
    """

    def __init__(self, gamma: float = 1.5, alpha: float = 0.25):
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        p = torch.sigmoid(pred)
        p_t = target * p + (1.0 - target) * (1.0 - p)
        modulating = (1.0 - p_t).clamp(min=1e-6).pow(self.gamma)
        loss = bce * modulating
        if self.alpha > 0:
            alpha_factor = target * self.alpha + (1.0 - target) * (1.0 - self.alpha)
            loss = loss * alpha_factor
        return loss


def make_focal_patch(gamma: float, alpha: float):
    """Returns a callback that swaps BCE for FocalBCE when training starts."""
    def patch(trainer):
        # set criterion now so YOLO doesn't rebuild it later with the default BCE
        criterion = v8DetectionLoss(trainer.model)
        criterion.bce = FocalBCE(gamma=gamma, alpha=alpha)
        trainer.model.criterion = criterion
        print(f"[focal] swapped BCE -> FocalBCE(gamma={gamma}, alpha={alpha})")
    return patch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--name", default="focal")
    p.add_argument("--project", type=Path, default=Path("runs/detect"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=20)

    p.add_argument("--focal", action="store_true",
                   help="Replace classification BCE with Focal Loss.")
    p.add_argument("--focal-gamma", type=float, default=1.5,
                   help="Focal Loss focusing parameter (1.5-2.0 typical).")
    p.add_argument("--focal-alpha", type=float, default=0.25,
                   help="Focal Loss balancing parameter (0.25 typical).")

    p.add_argument("--ema", action="store_true",
                   help="Use yolov8s + EMA attention architecture.")
    p.add_argument("--ema-cfg", type=Path, default=Path("configs/yolov8s-ema.yaml"),
                   help="Path to EMA-augmented architecture YAML.")
    p.add_argument("--ema-pretrained", type=Path, default=Path("yolov8s.pt"),
                   help="Pretrained yolov8s weights to transfer (matching layers only).")
    args = p.parse_args()

    if args.ema:
        # register EMA so YOLO's YAML parser recognises it by name
        from ema_module import register as register_ema
        register_ema()
        print(f"[ema] building model from {args.ema_cfg}")
        model = YOLO(str(args.ema_cfg))
        if args.ema_pretrained and args.ema_pretrained.exists():
            print(f"[ema] transferring weights from {args.ema_pretrained}")
            model.load(str(args.ema_pretrained))
    else:
        model = YOLO(args.model)

    if args.focal:
        model.add_callback(
            "on_train_start",
            make_focal_patch(args.focal_gamma, args.focal_alpha),
        )

    if not args.focal and not args.ema:
        print("[note] no enhancement flag set - this is equivalent to baseline.")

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
        # same augmentation as baseline so only the loss/architecture differs
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        hsv_h=0.0,
        hsv_s=0.4,
        hsv_v=0.4,
    )


if __name__ == "__main__":
    main()
