"""
Detector class. This is what other code imports.

The model is loaded once in __init__ and reused for every call. Accepts a
file path, a PIL image, a numpy array or raw bytes, and returns a plain
list of dicts you can json.dumps() straight away.

Anything that goes wrong gets wrapped in DetectorError, so the caller
doesn't need to know about ultralytics or torch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

# the EMA checkpoint is pickled against scripts/ema_module.py, so that folder
# has to be importable whatever directory the caller runs from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from ultralytics import YOLO


CLASS_NAMES: list[str] = [
    "Folding_Knife",
    "Straight_Knife",
    "Scissor",
    "Utility_Knife",
    "Multi-tool_Knife",
]


ImageLike = Union[str, Path, Image.Image, np.ndarray, bytes]


class DetectorError(Exception):
    """Single error class. The caller only needs `except DetectorError`."""


class Detector:
    """
    The detector. Wraps a trained YOLOv8 model and exposes a simple API.

    Args:
        weights: path to a .pt checkpoint.
        conf_threshold: min confidence to keep a detection (default 0.25).
        iou_threshold: NMS overlap threshold for merging boxes (default 0.45).
        device: 'cpu' / 'cuda' / '0' etc. None lets YOLO pick.
        imgsz: inference resolution. Must match training (640).
    """

    def __init__(
        self,
        weights: Union[str, Path],
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Union[str, None] = None,
        imgsz: int = 640,
    ) -> None:
        weights = Path(weights)
        if not weights.exists():
            raise DetectorError(f"weights file not found: {weights}")

        self.weights_path = weights
        self.conf = float(conf_threshold)
        self.iou = float(iou_threshold)
        self.device = device
        self.imgsz = int(imgsz)

        try:
            self.model = YOLO(str(weights))
        except Exception as e:
            raise DetectorError(f"failed to load model from {weights}: {e}") from e

        # check class names match the ones we expect
        model_names = self.model.names if isinstance(self.model.names, dict) else {}
        for i, expected in enumerate(CLASS_NAMES):
            actual = model_names.get(i)
            if actual is not None and actual != expected:
                print(
                    f"[detector] warning: model class {i} = '{actual}', "
                    f"expected '{expected}'. Using model's name.",
                    file=sys.stderr,
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image: ImageLike) -> list[dict[str, Any]]:
        """
        Run the detector on one image.

        Numpy arrays must be in BGR channel order (OpenCV style).

        Returns a list of dicts, each with:
            class_id (int), class_name (str), confidence (float),
            bbox [x1, y1, x2, y2] in pixels.

        Raises DetectorError on missing files, bad images or weird inputs.
        """
        prepared = self._prepare(image)
        try:
            results = self.model.predict(
                source=prepared,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception as e:
            raise DetectorError(f"inference failed: {e}") from e

        if not results:
            return []
        return self._format(results[0])

    def detect_batch(self, images: Iterable[ImageLike]) -> list[list[dict[str, Any]]]:
        """Same as detect() but takes a list of images. Returns a list-of-lists."""
        return [self.detect(img) for img in images]

    def detect_json(self, image: ImageLike) -> str:
        """Like detect() but returns the JSON string instead of the list."""
        return json.dumps(self.detect(image), indent=2)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare(self, image: ImageLike) -> Any:
        """Convert whatever the caller passed in into something YOLO will take."""
        if isinstance(image, (str, Path)):
            p = Path(image)
            if not p.exists():
                raise DetectorError(f"image file not found: {p}")
            try:
                # fully decode once: verify() misses truncated JPEGs, which would
                # otherwise come back as "no detections" instead of an error
                with Image.open(p) as im:
                    im.load()
            except (UnidentifiedImageError, OSError) as e:
                raise DetectorError(f"cannot decode image {p}: {e}") from e
            return str(p)

        if isinstance(image, Image.Image):
            return image

        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] not in (1, 3, 4):
                raise DetectorError(
                    f"numpy image must be HxWxC with 1/3/4 channels, "
                    f"got shape {image.shape}"
                )
            return image

        if isinstance(image, (bytes, bytearray)):
            try:
                from io import BytesIO
                return Image.open(BytesIO(image))
            except UnidentifiedImageError as e:
                raise DetectorError(f"cannot decode image bytes: {e}") from e

        raise DetectorError(
            f"unsupported image input type: {type(image).__name__}. "
            f"Pass a path, PIL.Image, numpy array, or bytes."
        )

    def _format(self, result: Any) -> list[dict[str, Any]]:
        """Turn ultralytics' Results object into plain dicts."""
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        names = result.names if isinstance(result.names, dict) else {}
        out = []
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            out.append({
                "class_id": int(k),
                "class_name": str(names.get(int(k), CLASS_NAMES[int(k)])),
                "confidence": round(float(c), 4),
                "bbox": [round(float(x1), 1), round(float(y1), 1),
                         round(float(x2), 1), round(float(y2), 1)],
            })
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    # ------------------------------------------------------------------
    # Drawing helper (used by the CLI)
    # ------------------------------------------------------------------

    def annotate(
        self,
        image: ImageLike,
        detections: list[dict[str, Any]],
        out_path: Union[str, Path],
    ) -> Path:
        """Draw boxes + labels on a copy of the image and save it. Just for the demo."""
        from PIL import ImageDraw, ImageFont

        if isinstance(image, (str, Path)):
            im = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            im = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            im = Image.fromarray(image[..., ::-1] if image.shape[2] == 3 else image)
        else:
            raise DetectorError("annotate() needs a path/PIL/np input.")

        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except OSError:
            font = ImageFont.load_default()

        palette = [
            (255, 99, 71),    # Folding
            (255, 215, 0),    # Straight
            (60, 179, 113),   # Scissor
            (30, 144, 255),   # Utility
            (218, 112, 214),  # Multi-tool
        ]
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            colour = palette[d["class_id"] % len(palette)]
            draw.rectangle([x1, y1, x2, y2], outline=colour, width=3)
            label = f"{d['class_name']} {d['confidence']:.2f}"
            tw = draw.textlength(label, font=font)
            th = font.size + 4
            draw.rectangle([x1, y1 - th, x1 + tw + 6, y1], fill=colour)
            draw.text((x1 + 3, y1 - th + 1), label, fill="black", font=font)

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path)
        return out_path
