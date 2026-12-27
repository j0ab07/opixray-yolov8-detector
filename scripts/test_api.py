"""
Quick end-to-end check for the API.

Loads the trained EMA model, runs detect() on three test images (one
per occlusion level), prints the JSON, and saves annotated copies in
runs/api_smoke/. Also confirms DetectorError fires on a missing file.

Needs the OPIXray data prepared first (scripts/prepare_data.py) and the EMA
weights in models/. Run from the repo root:
    python scripts/test_api.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api import Detector, DetectorError


WEIGHTS = Path("models/opixray-yolov8s-ema.pt")
OUT_DIR = Path("runs/api_smoke")


def pick_one_image_per_split() -> list[Path]:
    """Grabs the first image from each of ol1.txt, ol2.txt, ol3.txt."""
    images: list[Path] = []
    for level in (1, 2, 3):
        lst = Path(f"data/splits/ol{level}.txt")
        if not lst.exists():
            continue
        first = lst.read_text(encoding="utf-8").splitlines()[0].strip()
        images.append(Path(first))
    return images


def main() -> int:
    if not WEIGHTS.exists():
        print(f"[error] weights not found: {WEIGHTS}", file=sys.stderr)
        return 1

    try:
        det = Detector(WEIGHTS, conf_threshold=0.25)
    except DetectorError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1

    images = pick_one_image_per_split()
    if not images:
        print("[error] no split lists found - run prepare_data.py first",
              file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # warm-up: the first call is always slow because of GPU init
    print("[warmup]", flush=True)
    det.detect(images[0])

    # timed runs
    for img in images:
        t0 = time.perf_counter()
        dets = det.detect(img)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== {img.name}  ({ms:.1f} ms, {len(dets)} detection(s)) ===")
        print(json.dumps(dets, indent=2))
        annotated = det.annotate(img, dets, OUT_DIR / f"annotated_{img.name}")
        print(f"-> annotated saved to {annotated}")

    # check the error contract works
    print("\n=== error boundary check (missing file) ===")
    try:
        det.detect("does_not_exist.jpg")
    except DetectorError as e:
        print(f"raised DetectorError as expected: {e}")

    print("\n[ok] api smoke test complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
