"""
Unzips OPIXray and converts the labels into YOLO format.

OPIXray ships with VOC-style lines like:
    "filename ClassName x1 y1 x2 y2"
YOLO wants:
    "class_id cx cy w h"   (everything scaled 0-1)

Also writes:
  - configs/data.yaml         dataset config YOLO reads at train time
  - data/splits/ol{1,2,3}.txt image lists for the OL1/2/3 occlusion subsets
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

CLASSES = [
    "Folding_Knife",
    "Straight_Knife",
    "Scissor",
    "Utility_Knife",
    "Multi-tool_Knife",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def extract_zip(zip_path: Path, raw_dir: Path) -> None:
    if (raw_dir / "train" / "train_image").exists() and (raw_dir / "test" / "test_image").exists():
        print(f"[skip] {raw_dir} already populated")
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {zip_path} -> {raw_dir}")
    with zipfile.ZipFile(zip_path) as z:
        members = z.namelist()
        for m in tqdm(members, desc="extract", unit="files"):
            z.extract(m, raw_dir)


def convert_split(
    raw_dir: Path,
    split: str,
    out_root: Path,
) -> dict[str, int]:
    """
    Convert one split (train or test).

    Reads:  raw_dir/<split>/<split>_image/*.jpg
            raw_dir/<split>/<split>_annotation/*.txt  (one box per line)
    Writes: out_root/images/<split>/  and  out_root/labels/<split>/
    """
    img_src = raw_dir / split / f"{split}_image"
    ann_src = raw_dir / split / f"{split}_annotation"

    img_dst = out_root / "images" / split
    lbl_dst = out_root / "labels" / split
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    ann_files = sorted(ann_src.glob("*.txt"))
    if not ann_files:
        print(f"[warn] no annotations in {ann_src}", file=sys.stderr)

    counts: dict[str, int] = {c: 0 for c in CLASSES}
    skipped_bad_box = 0
    skipped_unknown = 0

    for ann_path in tqdm(ann_files, desc=f"convert/{split}", unit="img"):
        stem = ann_path.stem
        img_path = img_src / f"{stem}.jpg"
        if not img_path.exists():
            continue

        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception as e:
            print(f"[warn] cannot read {img_path}: {e}", file=sys.stderr)
            continue

        yolo_lines: list[str] = []
        with ann_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                parts = raw.strip().split()
                if len(parts) < 6:
                    continue
                cls = parts[1]
                if cls not in CLASS_TO_ID:
                    skipped_unknown += 1
                    continue
                try:
                    x1, y1, x2, y2 = (float(parts[2]), float(parts[3]),
                                      float(parts[4]), float(parts[5]))
                except ValueError:
                    skipped_bad_box += 1
                    continue
                if x2 <= x1 or y2 <= y1:
                    skipped_bad_box += 1
                    continue
                x1 = max(0.0, min(x1, w - 1))
                x2 = max(0.0, min(x2, w - 1))
                y1 = max(0.0, min(y1, h - 1))
                y2 = max(0.0, min(y2, h - 1))
                cx = (x1 + x2) / 2.0 / w
                cy = (y1 + y2) / 2.0 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                yolo_lines.append(
                    f"{CLASS_TO_ID[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                )
                counts[cls] += 1

        dst_img = img_dst / f"{stem}.jpg"
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)
        (lbl_dst / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

    print(f"[{split}] per-class boxes: {counts}")
    if skipped_bad_box or skipped_unknown:
        print(f"[{split}] skipped {skipped_bad_box} bad boxes, "
              f"{skipped_unknown} unknown classes")
    return counts


def write_split_lists(raw_dir: Path, out_root: Path) -> None:
    """Write the OL1/2/3 image-path lists for evaluate.py to use later."""
    splits_dir = out_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir = (out_root / "images" / "test").resolve()

    for level in (1, 2, 3):
        src = raw_dir / "test" / f"test_knife-{level}.txt"
        if not src.exists():
            print(f"[warn] missing {src}", file=sys.stderr)
            continue
        ids = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out = splits_dir / f"ol{level}.txt"
        with out.open("w", encoding="utf-8") as f:
            for stem in ids:
                f.write(f"{(test_img_dir / f'{stem}.jpg').as_posix()}\n")
        print(f"[splits] wrote {out} ({len(ids)} images)")


def write_data_yaml(out_root: Path, configs_dir: Path) -> Path:
    configs_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = configs_dir / "data.yaml"
    abs_root = out_root.resolve().as_posix()
    body = (
        f"# Auto-generated by prepare_data.py\n"
        f"path: {abs_root}\n"
        f"train: images/train\n"
        f"val: images/test\n"
        f"test: images/test\n"
        f"\n"
        f"nc: {len(CLASSES)}\n"
        f"names:\n"
    )
    for i, name in enumerate(CLASSES):
        body += f"  {i}: {name}\n"
    yaml_path.write_text(body, encoding="utf-8")
    print(f"[yaml] wrote {yaml_path}")
    return yaml_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path, default=Path("../OPIXray.zip"),
                   help="Path to OPIXray.zip")
    p.add_argument("--raw", type=Path, default=Path("data/raw"),
                   help="Where to extract the zip")
    p.add_argument("--out", type=Path, default=Path("data"),
                   help="YOLO-format dataset root")
    p.add_argument("--configs", type=Path, default=Path("configs"),
                   help="Where to write data.yaml")
    p.add_argument("--skip-extract", action="store_true",
                   help="Skip zip extraction (raw dir already populated)")
    args = p.parse_args()

    if not args.skip_extract:
        extract_zip(args.zip, args.raw)

    convert_split(args.raw, "train", args.out)
    convert_split(args.raw, "test", args.out)
    write_split_lists(args.raw, args.out)
    write_data_yaml(args.out, args.configs)
    print("[done]")


if __name__ == "__main__":
    main()
