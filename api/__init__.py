"""
Public API for the OPIXray cutter detector.

Usage:
    from api import Detector
    det = Detector("models/opixray-yolov8s-ema.pt")
    detections = det.detect("path/to/image.jpg")

Each detection is a dict:
    {
        "class_id":   int,
        "class_name": str,
        "confidence": float in [0, 1],
        "bbox":       [x1, y1, x2, y2]   # pixel coordinates
    }

The whole list can be passed straight to json.dumps().
"""

from .detect import CLASS_NAMES, Detector, DetectorError

__all__ = ["Detector", "DetectorError", "CLASS_NAMES"]
