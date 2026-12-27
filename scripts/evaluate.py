"""
Evaluate a trained model on the full test set + each occlusion level.

Runs four passes:
  - the whole test set
  - OL1 (barely covered)
  - OL2 (partly covered)
  - OL3 (mostly covered)

Reports mAP50, mAP50-95, and per-class AP for each. Saves a CSV at
runs/<name>/eval_summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO

CLASSES = [
    "Folding_Knife",
    "Straight_Knife",
    "Scissor",
    "Utility_Knife",
    "Multi-tool_Knife",
]


def make_subset_yaml(base_yaml: Path, image_list: Path, tmpdir: Path) -> Path:
    """
    Make a temp data.yaml that points at one occlusion split as its val set.
    YOLO evaluates on whatever 'val' points to, so this is how I get
    per-OL metrics out of one model.
    """
    base = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    sub = dict(base)
    sub["val"] = str(image_list.resolve())
    sub["test"] = str(image_list.resolve())
    out = tmpdir / f"data_{image_list.stem}.yaml"
    out.write_text(yaml.safe_dump(sub, sort_keys=False), encoding="utf-8")
    return out


def run_eval(model: YOLO, data_yaml: Path, name: str, project: Path) -> dict:
    metrics = model.val(
        data=str(data_yaml),
        split="val",
        project=str(project),
        name=name,
        exist_ok=True,
        verbose=True,
    )
    # metrics.box has: mp (precision), mr (recall), map50, map (=map50-95),
    # and per-class APs in metrics.box.maps
    row = {
        "split": name,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }
    for i, cls in enumerate(CLASSES):
        try:
            row[f"AP50-95_{cls}"] = float(metrics.box.maps[i])
        except (IndexError, AttributeError):
            row[f"AP50-95_{cls}"] = float("nan")
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True,
                   help="Path to trained .pt checkpoint")
    p.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    p.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--project", type=Path, default=Path("runs"))
    p.add_argument("--name", default="eval")
    args = p.parse_args()

    model = YOLO(str(args.weights))

    rows: list[dict] = [run_eval(model, args.data, f"{args.name}_overall", args.project)]

    tmp = Path(tempfile.mkdtemp(prefix="opixray_eval_"))
    try:
        for level in (1, 2, 3):
            lst = args.splits_dir / f"ol{level}.txt"
            if not lst.exists():
                print(f"[skip] missing {lst}")
                continue
            sub_yaml = make_subset_yaml(args.data, lst, tmp)
            rows.append(run_eval(model, sub_yaml, f"{args.name}_ol{level}", args.project))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    summary_path = args.project / args.name / "eval_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[summary] wrote {summary_path}")
    for r in rows:
        print(f"  {r['split']:25s}  mAP50={r['mAP50']:.4f}  mAP50-95={r['mAP50-95']:.4f}")


if __name__ == "__main__":
    main()
