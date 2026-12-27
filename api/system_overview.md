# System Overview — OPIXray Cutter Detector Integration

## 1. Purpose

This module provides an object-detection AI component that identifies
five categories of prohibited cutters (Folding Knife, Straight Knife,
Scissor, Utility Knife, Multi-tool Knife) inside X-ray baggage scans.
It is designed to be called by a larger AI agent: the agent
hands the component an image, the component returns a list of
detections in a standard JSON-friendly shape.

## 2. Public surface

The integration boundary is one Python class. Everything else is an
implementation detail.

```python
from api import Detector, DetectorError

det = Detector("models/opixray-yolov8s-ema.pt")  # load once
detections = det.detect("path/to/scan.jpg")      # call many times
```

### `Detector(weights, conf_threshold=0.25, iou_threshold=0.45, device=None, imgsz=640)`

Constructor. Loads the trained YOLOv8s+EMA checkpoint into GPU memory
(or CPU, if no GPU is available). Raises `DetectorError` on a missing
or unreadable weights file.

### `detect(image) -> list[dict]`

Single-image inference. `image` may be a path (str/Path), a `PIL.Image`,
a numpy HxWxC array in BGR order (OpenCV style), or raw bytes. Returns a list of detection dicts:

```json
[
  {
    "class_id": 1,
    "class_name": "Straight_Knife",
    "confidence": 0.6484,
    "bbox": [862.2, 485.0, 922.8, 648.7]
  }
]
```

`bbox` is `[x1, y1, x2, y2]` in absolute pixel coordinates relative to
the original image. Sorted by descending confidence. The list is
JSON-serialisable directly via `json.dumps()`.

### `detect_batch(images) -> list[list[dict]]`

Same as `detect()` but accepts an iterable of inputs and returns a
list-of-lists in input order. Useful for processing a queue of bags.

### `detect_json(image) -> str`

Convenience wrapper that returns a pretty-printed JSON string.

### `annotate(image, detections, out_path) -> Path`

Draws the boxes + labels onto a copy of the image and writes it to
disk. Used by the demo CLI; not needed for automated integration.

## 3. Error contract

Every recoverable failure raises `DetectorError`. Callers only need
one `except` clause:

```python
try:
    dets = det.detect(scan)
except DetectorError as e:
    log.error("detection failed: %s", e)
    # ... fallback: route bag for manual inspection
```

`DetectorError` is raised on:

* Weights file missing or unreadable (constructor)
* Image file missing (`detect`)
* Image file present but corrupt or undecodable (`detect`)
* Numpy array with the wrong shape or channel count (`detect`)
* Unsupported input type (`detect`)
* Any unexpected exception from the underlying ultralytics pipeline,
  re-wrapped with context

Ultralytics, PyTorch and CUDA exceptions are **never** propagated
unmodified; the agent never has to import or know about them.

## 4. Command-line interface

`python -m api.cli` is provided for two reasons: (1) the live demo,
and (2) as a worked example of how to call the API from outside Python.

```bash
# Single image -> JSON to stdout
python -m api.cli --weights models/opixray-yolov8s-ema.pt \
                  --image scan.jpg

# Single image -> save annotated copy + JSON
python -m api.cli --weights models/opixray-yolov8s-ema.pt \
                  --image scan.jpg \
                  --save out/scan_annotated.jpg \
                  --json-out out/scan.json

# Whole directory -> single JSON file
python -m api.cli --weights models/opixray-yolov8s-ema.pt \
                  --dir scans/ \
                  --json-out out/all.json
```

## 5. Performance envelope

Measured on NVIDIA RTX 4070 Ti Super, 1225x954 input scaled to 640px:

| Metric | Value |
|--------|-------|
| End-to-end latency | 14-15 ms / image after warm-up (3 images, `results/latency_log_gpu.txt`) |
| Model size on disk | ~22 MB |

## 6. Data flow

```
   master agent
        |
        |  image (path | PIL | numpy | bytes)
        v
   Detector.detect(image)
        |
        +---> _prepare()        validate input,
        |                       open + verify image
        |
        +---> YOLO.predict()    inference on GPU/CPU
        |
        +---> _format()         convert results -> list[dict]
        |
        v
   list of detections (JSON-serialisable)
        |
        v
   master agent (decides: alert / log / route)
```

## 7. Deployment notes

* **Weights**: ship `models/opixray-yolov8s-ema.pt` (~22 MB) with the
  module. The weights are not stored in git (see README).
* **Dependencies**: `requirements.txt` covers training and inference.
  The API itself needs torch, torchvision, ultralytics, pillow and numpy.
* **GPU vs CPU**: the API auto-detects. On CPU expect
  roughly 100 ms/image or more, depending heavily on machine load.
* **Thread safety**: a single `Detector` instance is safe for
  sequential calls. For concurrent serving, instantiate one Detector
  per worker process (the underlying torch model doesn't share well
  across threads).
* **Model versioning**: the `class_name` field is filled from the
  model's embedded `names` dict, so swapping the weights for a
  retrained version with the same labels is drop-in. If labels
  change, the constructor logs a warning per mismatched class.

## 8. Future work / out of scope

* Multi-object tracking across frames.
* Network/HTTP serving — easy to wrap with FastAPI/Flask if the agent
  lives in a different process.
* Per-passenger session state (cumulative risk score, multi-bag
  reasoning) — belongs in the master agent layer, not here.
