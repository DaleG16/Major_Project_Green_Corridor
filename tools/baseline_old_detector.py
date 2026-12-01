"""
BEFORE/AFTER baseline: run the OLD visual detection stage (archived
code) on the same videos, so the refinement can be compared with
measured numbers.

Old stage (archive/old_pipeline): YOLO conf 0.45 on every frame, any
car/bus/truck, old EmergencyVehicleAnalyzer.detect_emergency_lights
(top 22 % band, no occlusion masking), per frame "any candidate with
red or blue", 3 consecutive frames. (The old audio fusion could only
ever pass NORTH, because only north had an audio score, so the visual
stage is the fair per-video comparison.)

    python tools/baseline_old_detector.py
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "archive" / "old_pipeline"
VIDEOS = {
    "input/north.mp4": True,
    "input/WhatsApp Video 2026-08-05 at 11.04.39 AM.mp4": True,
    "input/east.mp4": False,
    "input/south.mp4": False,
    "input/west.mp4": False,
}


def load_old_analyzer():
    # The archived module does "from config import Config" and
    # "from models.detected_vehicle import DetectedVehicle": provide both.
    shim = types.ModuleType("config")
    shim.Config = type("Config", (), {"RED_THRESHOLD": 60, "BLUE_THRESHOLD": 60})
    sys.modules["config"] = shim
    spec = importlib.util.spec_from_file_location("models.detected_vehicle", OLD / "models" / "detected_vehicle.py")
    dv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dv)
    sys.modules["models"] = types.ModuleType("models")
    sys.modules["models.detected_vehicle"] = dv
    spec = importlib.util.spec_from_file_location("old_analyzer", OLD / "analyzer" / "emergency_vehicle_analyzer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EmergencyVehicleAnalyzer(), dv.DetectedVehicle


def main():
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "yolov8n.pt"))
    analyzer, DetectedVehicle = load_old_analyzer()
    rows = []
    for video, has_amb in VIDEOS.items():
        cap = cv2.VideoCapture(str(ROOT / video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        flags, idx = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model(frame, conf=0.45, verbose=False)[0]
            hit = False
            for box in result.boxes:
                label = model.names[int(box.cls[0])]
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                v = DetectedVehicle(0, label, float(box.conf[0]), (x1, y1, x2, y2),
                                    ((x1 + x2) // 2, (y1 + y2) // 2), idx, 0.0)
                if analyzer.analyze(v):
                    r, b = analyzer.detect_emergency_lights(frame, v)
                    hit = hit or r or b
            flags.append(hit)
            idx += 1
        run = best = 0
        first = None
        for i, f in enumerate(flags):
            run = run + 1 if f else 0
            best = max(best, run)
            if run >= 3 and first is None:
                first = i / fps
        row = {"video": video, "ambulance_present": has_amb, "frames": len(flags),
               "frames_flagged": sum(flags), "longest_consecutive_run": best,
               "would_confirm_3_frames": first is not None,
               "first_confirm_s": None if first is None else round(first, 2)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = ROOT / "reports" / "results" / "baseline_old_detector.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
