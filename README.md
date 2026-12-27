# X-ray prohibited-item detection with YOLOv8

Detects five kinds of cutter (folding knife, straight knife, scissors, utility knife, multi-tool knife) in airport
baggage X-rays. YOLOv8s is fine-tuned on the [OPIXray](https://github.com/OPIXray-author/OPIXray) dataset, compared with
two variants (EMA attention and focal loss), and wrapped in a small Python API and command-line tool that return JSON.

University coursework project. It is a study, not a screening product.

## Results

OPIXray test set, 1,776 images. OL1 to OL3 are the dataset's own occlusion levels (OL3 = most hidden).

| Model | mAP@0.50 | mAP@0.50-0.95 | OL1 mAP@0.50 | OL2 mAP@0.50 | OL3 mAP@0.50 | Straight knife AP@0.50 |
|---|---|---|---|---|---|---|
| YOLOv8s baseline | 0.892 | 0.402 | **0.904** | 0.875 | **0.882** | 0.743 |
| + EMA attention | **0.901** | **0.404** | 0.903 | **0.906** | 0.876 | **0.763** |
| + focal loss | 0.761 | 0.344 | 0.781 | 0.758 | 0.726 | 0.558 |

Sources: `results/<model>/eval_summary.csv`; the last column is from `results/<model>/BoxPR_curve.png`.

- **EMA** gave a small gain: +0.9 points overall, +2.0 on straight knife (the rarest class) and +3.1 on OL2. It was
  slightly worse than the baseline on OL3, the most occluded images.
- **Focal loss** cost 13 points overall and was worst on the class it was meant to help. A likely reason is that YOLOv8's
  task-aligned assignment uses soft targets, which classic focal loss was not designed for, and `alpha=0.25` also
  down-weights positives. I did not test that explanation separately. The result is kept as a negative ablation.

![Precision-recall curves for the EMA model](results/ema/BoxPR_curve.png)

### Read these numbers with care

- **The test set was also the validation set.** `data.yaml` uses `images/test` for `val`, so early stopping and
  best-checkpoint selection saw the test images. The scores are probably optimistic. A held-out validation split is the
  first thing to fix.
- Each model was trained once with one seed, so a 0.9-point gap may be within run-to-run noise.
- The EMA run did not start on equal terms. Inserting EMA blocks shifts the layer numbers, so only about a quarter of the
  pretrained tensors transfer (97 of 373 in a re-check that used the baseline checkpoint as the source).
- One dataset, five cutter types. No guns, explosives or other prohibited items, and no live scanner data.

## Setup

Python 3.13. On Windows, install the CUDA build of PyTorch first if you have an NVIDIA GPU
([selector](https://pytorch.org/get-started/locally/)); otherwise `requirements.txt` installs the default build.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Weights

Trained weights (about 22 MB each) are not stored in git. If this repository has a Release, download them from there into
`models/`. Otherwise train them with the steps below.

The EMA checkpoint is a pickled PyTorch model that needs `scripts/ema_module.py`; the API adds that folder to the import
path for you. Only load `.pt` files you trust.

## Detect

```bash
# one image, JSON to stdout
python -m api.cli --weights models/opixray-yolov8s-ema.pt --image scan.jpg

# save an annotated copy
python -m api.cli --weights models/opixray-yolov8s-ema.pt --image scan.jpg --save out/annotated.jpg

# a whole folder into one JSON file
python -m api.cli --weights models/opixray-yolov8s-ema.pt --dir scans/ --json-out out/all.json
```

```python
from api import Detector, DetectorError

det = Detector("models/opixray-yolov8s-ema.pt")
det.detect("scan.jpg")   # path, PIL image, BGR numpy array or raw bytes
# [{"class_id": 1, "class_name": "Straight_Knife", "confidence": 0.65, "bbox": [862.2, 485.0, 922.8, 648.7]}]
```

Unreadable images and bad inputs raise `DetectorError`. More detail in [api/system_overview.md](api/system_overview.md).

Speed: 14-15 ms per image after warm-up on an RTX 4070 Ti SUPER (three images, `results/latency_log_gpu.txt`), and roughly
100 ms or more on a Ryzen 7 5800X CPU depending on load.

## Train and evaluate

1. Request or download OPIXray from its [authors' repository](https://github.com/OPIXray-author/OPIXray).
2. Run:

```bash
python scripts/prepare_data.py --zip ../OPIXray.zip --out data   # convert labels, write configs/data.yaml
python scripts/train_baseline.py                                 # also downloads yolov8s.pt
python scripts/train_enhanced.py --ema --name ema                # needs yolov8s.pt in the repo root to start pretrained
python scripts/train_enhanced.py --focal --name focal
python scripts/evaluate.py --weights models/opixray-yolov8s-ema.pt --name ema_eval
python scripts/test_api.py                                       # needs data/ and the EMA weights
```

Training writes `weights/best.pt` under `runs/` (the exact folder is printed at the end; Ultralytics 8.4 nests it as
`runs/detect/runs/detect/<name>`). Copy it into `models/` under the name used above. Add `--device cpu` without a GPU.

The recorded runs used image size 640, batch 16, seed 0 and up to 80 epochs with a patience of 20. Hue jitter is off
because X-ray colour encodes material. Full settings are in `results/<model>/args.yaml`.

## Layout

```
api/       Detector class, CLI, design notes
scripts/   data conversion, training, evaluation, EMA block, API smoke test
configs/   YOLOv8s + EMA architecture
results/   metrics, curves and settings from the recorded runs
```

## Credits and licences

- **Dataset:** Wei et al., "Occluded Prohibited Items Detection: An X-ray Security Inspection Benchmark and De-occlusion
  Attention Module", ACM Multimedia 2020. The authors allow academic use only, not commercial use. No dataset images are
  included here.
- **YOLOv8:** [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0. Ultralytics states that this also covers
  models trained with it.
- **EMA attention:** Ouyang et al., "Efficient Multi-Scale Attention Module with Cross-Spatial Learning", ICASSP 2023.
  `scripts/ema_module.py` closely follows the authors'
  [reference code](https://github.com/YOLOonMe/EMA-attention-module), which has no licence file.
- **Focal loss:** Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
