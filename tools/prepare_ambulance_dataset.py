"""
Prepare the Roboflow "Indian emergency vehicles" dataset for YOLOv8 training
===========================================================================

The dataset was downloaded in "YOLOv5 Oriented Bounding Boxes" format
(DOTA style): every label line is

    x1 y1 x2 y2 x3 y3 x4 y4 <class name> <difficulty>

with pixel coordinates of a rotated box. YOLOv8 detection needs normal
(axis-aligned) boxes:  <class id> <cx> <cy> <w> <h>  (0..1).

This script
  1. prints / saves statistics per class (count, typical box size)
     -> output/dataset_stats.txt            (always)
  2. with --convert: writes YOLO labels into <split>/labels/ next to
     <split>/images/ (images are NOT copied) and creates
     datasets/greencorridor_emergency.yaml for training.

Only the classes in CLASS_MAP are kept; everything else is dropped
(it simply becomes background for the model).

Usage (from the GreenCorridor folder):
    python tools/prepare_ambulance_dataset.py            # statistics only
    python tools/prepare_ambulance_dataset.py --convert  # statistics + convert
"""

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is missing: python -m pip install pillow")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "Indian emergency vehicles.v3-dataset-8227.yolov5-obb"
SPLITS = ("train", "valid", "test")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Final classes of the GreenCorridor model (order = class id)
TARGET_NAMES = ["car", "bus", "truck", "ambulance", "fire_truck", "police"]

# dataset class name -> target class name (None / missing = dropped)
CLASS_MAP = {
    "car": "car",
    "Vehicle": "car",            # README: "other vehicles (indian scenario)"
    "tempo traveller": "car",
    "tempo-traveller": "car",
    "bus": "bus",
    "truck": "truck",
    "Army": "truck",
    "ambulance": "ambulance",
    "fire_truck": "fire_truck",
    "police": "police",
    # parts / symbols / others are dropped:
    # ambulance_108, ambulance_SOL, ambulance_lamp, ambulance_text,
    # fireladder, firelamp, firesymbol, firewriting, police_lamp,
    # police_lamp_ON, writing, road_sign, auto, bike, horse
}


def parse_line(line):
    """Return (8 coords, class name) or None for header / broken lines."""
    parts = line.strip().split()
    if len(parts) < 9:
        return None
    try:
        coords = [float(v) for v in parts[:8]]
    except ValueError:
        return None
    rest = parts[8:]
    if len(rest) > 1 and rest[-1].lstrip("-").isdigit():
        rest = rest[:-1]                       # difficulty flag
    return coords, " ".join(rest)


def find_image(images_dir, stem, cache):
    if not cache:
        for p in images_dir.iterdir():
            if p.suffix.lower() in IMAGE_EXT:
                cache[p.stem] = p
    return cache.get(stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--convert", action="store_true")
    args = ap.parse_args()

    ds = Path(args.dataset).resolve()
    if not ds.exists():
        sys.exit(f"Dataset folder not found: {ds}")

    report = []
    say = lambda s="": (print(s), report.append(s))
    say(f"Dataset: {ds}")

    for split in SPLITS:
        img_dir, lbl_dir = ds / split / "images", ds / split / "labelTxt"
        if not lbl_dir.exists():
            say(f"\n[{split}] no labelTxt folder - skipped")
            continue
        out_dir = ds / split / "labels"
        if args.convert:
            out_dir.mkdir(exist_ok=True)

        counts = defaultdict(int)
        sizes = defaultdict(list)             # (w_frac, h_frac)
        n_files = n_missing_img = n_written = n_boxes_kept = 0
        cache = {}
        for lf in sorted(lbl_dir.glob("*.txt")):
            n_files += 1
            img = find_image(img_dir, lf.stem, cache)
            if img is None:
                n_missing_img += 1
                continue
            with Image.open(img) as im:
                W, H = im.size
            out_lines = []
            for line in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
                parsed = parse_line(line)
                if parsed is None:
                    continue
                c, name = parsed
                xs = [min(max(v, 0), W) for v in c[0::2]]
                ys = [min(max(v, 0), H) for v in c[1::2]]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                w, h = x1 - x0, y1 - y0
                if w < 2 or h < 2:
                    continue
                counts[name] += 1
                sizes[name].append((w / W, h / H))
                target = CLASS_MAP.get(name)
                if target is None:
                    continue
                cid = TARGET_NAMES.index(target)
                out_lines.append(f"{cid} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                                 f"{w / W:.6f} {h / H:.6f}")
            n_boxes_kept += len(out_lines)
            if args.convert:
                # an empty file = background image (allowed and useful)
                (out_dir / f"{img.stem}.txt").write_text("\n".join(out_lines), encoding="utf-8")
                n_written += 1

        say(f"\n[{split}] label files: {n_files}  images missing: {n_missing_img}  "
            f"boxes kept: {n_boxes_kept}" + (f"  labels written: {n_written}" if args.convert else ""))
        say(f"  {'class':<18}{'boxes':>8}  {'median w':>9} {'median h':>9}  -> used as")
        for name in sorted(counts, key=lambda n: -counts[n]):
            ws = [s[0] for s in sizes[name]]
            hs = [s[1] for s in sizes[name]]
            say(f"  {name:<18}{counts[name]:>8}  {statistics.median(ws):>9.3f} "
                f"{statistics.median(hs):>9.3f}  -> {CLASS_MAP.get(name) or 'dropped'}")

    if args.convert:
        yaml_path = ROOT / "datasets" / "greencorridor_emergency.yaml"
        yaml_path.parent.mkdir(exist_ok=True)
        lines = [f"path: {ds.as_posix()}", "train: train/images", "val: valid/images"]
        if (ds / "test" / "images").exists():
            lines.append("test: test/images")
        lines.append(f"nc: {len(TARGET_NAMES)}")
        lines.append("names: [" + ", ".join(f"'{n}'" for n in TARGET_NAMES) + "]")
        yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        say(f"\nTraining config written: {yaml_path}")

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    (out / "dataset_stats.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nStatistics saved to {out / 'dataset_stats.txt'}")


if __name__ == "__main__":
    main()
