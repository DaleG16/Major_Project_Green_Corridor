"""
Fine-tune YOLOv8 on the Indian emergency vehicles dataset (GPU)
===============================================================

Transfer learning: starts from the COCO-pretrained weights (yolov8n.pt)
and learns 6 classes: car, bus, truck, ambulance, fire_truck, police.

Before running:
    python tools/prepare_ambulance_dataset.py --convert

Run (from the GreenCorridor folder):
    python tools/train_ambulance.py                   # YOLOv8n, 60 epochs
    python tools/train_ambulance.py --model yolov8s.pt --name emergency_yolov8s
    python tools/train_ambulance.py --epochs 5        # quick test run

Output:
    runs/<name>/                   curves, confusion matrix, weights
    models/<name>.pt               copy of the best weights
    reports/<name>_metrics.json    validation + test metrics
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "datasets" / "greencorridor_emergency.yaml"


def metrics_dict(res, names):
    box = res.box
    out = {
        "precision": float(box.mp), "recall": float(box.mr),
        "mAP50": float(box.map50), "mAP50_95": float(box.map),
        "per_class": {},
    }
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        out["per_class"][names[int(c)]] = {
            "precision": float(p), "recall": float(r),
            "mAP50": float(ap50), "mAP50_95": float(ap)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt", help="start weights (COCO)")
    ap.add_argument("--name", default="emergency_yolov8n")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16, help="lower to 8 if GPU memory error")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15, help="stop early if no improvement")
    args = ap.parse_args()

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        sys.exit(f"Missing package ({e}). Run: python -m pip install -U ultralytics")

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU not available - install the CUDA build of PyTorch first.")
    if not DATA_YAML.exists():
        sys.exit(f"{DATA_YAML} not found - run: python tools/prepare_ambulance_dataset.py --convert")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Data: {DATA_YAML}\nStart weights: {args.model}\n")

    t0 = time.time()
    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=0, workers=args.workers, patience=args.patience,
        project=str(ROOT / "runs"), name=args.name, exist_ok=True,
        pretrained=True, amp=True, seed=0, plots=True,
    )
    train_minutes = (time.time() - t0) / 60

    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    if not best.exists():
        sys.exit(f"best.pt not found in {best.parent}")
    (ROOT / "models").mkdir(exist_ok=True)
    final = ROOT / "models" / f"{args.name}.pt"
    shutil.copy2(best, final)
    print(f"\nBest weights copied to {final}")

    trained = YOLO(str(final))
    names = trained.names
    report = {"model": args.model, "epochs_requested": args.epochs,
              "train_minutes": round(train_minutes, 1),
              "gpu": torch.cuda.get_device_name(0)}
    for split in ("val", "test"):
        try:
            res = trained.val(data=str(DATA_YAML), split=split, imgsz=args.imgsz,
                              batch=args.batch, device=0, plots=False,
                              project=str(ROOT / "runs"), name=f"{args.name}_{split}", exist_ok=True)
            report[split] = metrics_dict(res, names)
        except Exception as e:                     # e.g. no test split
            report[split] = {"error": str(e)}

    (ROOT / "reports").mkdir(exist_ok=True)
    out = ROOT / "reports" / f"{args.name}_metrics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nMetrics saved to {out}")
    for split in ("val", "test"):
        m = report.get(split, {})
        if "mAP50" in m:
            amb = m["per_class"].get("ambulance", {})
            print(f"  {split:<5} mAP50={m['mAP50']:.3f}  mAP50-95={m['mAP50_95']:.3f}  "
                  f"ambulance AP50={amb.get('mAP50', float('nan')):.3f}")
    print(f"  training time: {train_minutes:.1f} min")


if __name__ == "__main__":        # required on Windows (dataloader workers)
    main()
