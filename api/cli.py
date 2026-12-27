"""
Command-line wrapper around api.Detector.

Lets you run the detector from a terminal without writing any Python.
Used by the demo and as a worked example for non-Python callers.

Examples:
    # one image, JSON to stdout
    python -m api.cli --weights models/opixray-yolov8s-ema.pt \
                      --image data/images/test/010466.jpg

    # one image, save annotated copy too
    python -m api.cli --weights models/opixray-yolov8s-ema.pt \
                      --image data/images/test/010466.jpg \
                      --save out/annotated.jpg

    # whole directory, write all results to one JSON file
    python -m api.cli --weights models/opixray-yolov8s-ema.pt \
                      --dir data/images/test/ \
                      --json-out out/all_detections.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .detect import Detector, DetectorError


def main() -> int:
    p = argparse.ArgumentParser(description="OPIXray cutter detector CLI")
    p.add_argument("--weights", type=Path, required=True,
                   help="Path to a trained .pt checkpoint")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="Single image to process")
    src.add_argument("--dir", type=Path, help="Directory of images to process")

    p.add_argument("--conf", type=float, default=0.25,
                   help="Confidence threshold (default 0.25)")
    p.add_argument("--iou", type=float, default=0.45,
                   help="NMS IoU threshold (default 0.45)")
    p.add_argument("--device", default=None,
                   help="cpu / cuda / 0 / 1 (default: auto)")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Inference resolution (default 640)")

    p.add_argument("--save", type=Path,
                   help="(single image) save annotated copy to this path")
    p.add_argument("--json-out", type=Path,
                   help="Write JSON results to this file (default stdout)")

    args = p.parse_args()

    try:
        det = Detector(
            weights=args.weights,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            device=args.device,
            imgsz=args.imgsz,
        )
    except DetectorError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    if args.image:
        return _process_single(det, args)
    return _process_dir(det, args)


def _process_single(det: Detector, args) -> int:
    t0 = time.perf_counter()
    try:
        detections = det.detect(args.image)
    except DetectorError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    dt_ms = (time.perf_counter() - t0) * 1000

    payload = {
        "image": str(args.image),
        "elapsed_ms": round(dt_ms, 1),
        "n_detections": len(detections),
        "detections": detections,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[ok] wrote {args.json_out}")
    else:
        print(json.dumps(payload, indent=2))

    if args.save:
        out = det.annotate(args.image, detections, args.save)
        print(f"[ok] annotated image -> {out}", file=sys.stderr)
    return 0


def _process_dir(det: Detector, args) -> int:
    if not args.dir.exists() or not args.dir.is_dir():
        print(f"[error] not a directory: {args.dir}", file=sys.stderr)
        return 2

    images = sorted([p for p in args.dir.iterdir()
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    if not images:
        print(f"[error] no images in {args.dir}", file=sys.stderr)
        return 2

    print(f"[info] processing {len(images)} images from {args.dir}", file=sys.stderr)
    results = []
    t0 = time.perf_counter()
    for i, img in enumerate(images, 1):
        try:
            dets = det.detect(img)
        except DetectorError as e:
            print(f"[skip] {img.name}: {e}", file=sys.stderr)
            results.append({"image": str(img), "error": str(e)})
            continue
        results.append({
            "image": str(img),
            "n_detections": len(dets),
            "detections": dets,
        })
        if i % 50 == 0:
            print(f"[info] {i}/{len(images)} done", file=sys.stderr)

    total_ms = (time.perf_counter() - t0) * 1000
    summary = {
        "n_images": len(images),
        "elapsed_ms": round(total_ms, 1),
        "ms_per_image": round(total_ms / max(1, len(images)), 2),
        "results": results,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[ok] wrote {args.json_out}")
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
