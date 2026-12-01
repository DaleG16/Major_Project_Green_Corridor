"""
Detection evaluation on the project videos (real measurements)
==============================================================

Runs the SAME detection pipeline used by main.py on each video,
offline (video time, not wall-clock), and records:

  * frames analysed
  * frames where any vehicle showed beacon evidence
  * whether / when a 3-frame emergency confirmation happened
  * the confirmed emergency confidence
  * YOLO class assigned to the confirmed vehicle

Ground truth is given per VIDEO (does it contain an ambulance with
emergency lights?), so results are system-level, video-level events.

Usage:
    python tools/evaluate_detection.py              # audio if available
    python tools/evaluate_detection.py --no-audio   # vision-only
    python tools/evaluate_detection.py --json reports/results/detection.json
    python tools/evaluate_detection.py --model yolov8n.pt          # old COCO model
    python tools/evaluate_detection.py --extra input/uk_test.mp4:yes  # extra video
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import config as cfg                          # noqa: E402
from detection.detector import VehicleDetector            # noqa: E402
from detection.sources import FrameSource                 # noqa: E402
from detection.stream_monitor import MultiStreamMonitor   # noqa: E402

# video -> True if an ambulance with lit emergency lights appears
GROUND_TRUTH = {
    "input/north.mp4": True,
    "input/WhatsApp Video 2026-08-05 at 11.04.39 AM.mp4": True,
    "input/east.mp4": False,
    "input/south.mp4": False,
    "input/west.mp4": False,
}


def evaluate_video(detector, path, use_audio, audio_builder):
    source = FrameSource("TEST", str(cfg.PROJECT_ROOT / path))
    if not source.opened:
        return {"video": path, "error": "cannot open"}
    audio = audio_builder({"TEST": path}) if use_audio else {}
    monitor = MultiStreamMonitor(detector, {"TEST": source}, audio, log=lambda *_: None)

    step = 1.0 / cfg.INFERENCE_FPS
    t, first_confirm, confirmed_tracks = 0.0, None, {}
    light_frames, max_conf, t0 = 0, 0.0, time.perf_counter()
    while not monitor.all_ended():
        for c in monitor.step(t):
            if c.track_id not in confirmed_tracks:
                confirmed_tracks[c.track_id] = c
                if first_confirm is None:
                    first_confirm = c
        state = monitor.states["TEST"]
        if not state.ended:
            tracks = [x for x in state.tracker.tracks if x.seen_this_frame]
            if any(x.light_history and x.light_history[-1] > 0 for x in tracks):
                light_frames += 1
            max_conf = max([max_conf] + [x.emergency_confidence for x in tracks])
        t += step
    elapsed = time.perf_counter() - t0
    state = monitor.states["TEST"]
    source.release()

    audio_obj = audio.get("TEST")
    return {
        "video": path,
        "ground_truth_ambulance": GROUND_TRUTH.get(path),
        "audio_used": bool(audio_obj and audio_obj.available),
        "frames_analysed": state.frames_analysed,
        "frames_with_beacon_evidence": light_frames,
        "max_emergency_confidence": round(max_conf, 3),
        "confirmed": first_confirm is not None,
        "distinct_confirmed_tracks": len(confirmed_tracks),
        "first_confirmation_time_s": None if first_confirm is None else round(first_confirm.stream_time, 2),
        "confirmed_confidence": None if first_confirm is None else round(first_confirm.confidence, 3),
        "confirmed_yolo_class": None if first_confirm is None else first_confirm.label,
        "confirmed_vehicle_score": None if first_confirm is None else round(first_confirm.vehicle_score, 3),
        "processing_seconds": round(elapsed, 2),
        "seconds_per_analysed_frame": round(elapsed / max(1, state.frames_analysed), 3),
    }


def summarise(results):
    tp = sum(1 for r in results if r.get("confirmed") and r["ground_truth_ambulance"])
    fp = sum(1 for r in results if r.get("confirmed") and not r["ground_truth_ambulance"])
    fn = sum(1 for r in results if not r.get("confirmed") and r["ground_truth_ambulance"])
    tn = sum(1 for r in results if not r.get("confirmed") and r["ground_truth_ambulance"] is False)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "videos": len(results)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--json", default=None)
    parser.add_argument("--model", default=None, help="model file (default: config YOLO_MODEL_PATH)")
    parser.add_argument("--extra", action="append", default=[],
                        help="extra video as PATH:yes|no (ambulance or not); repeatable")
    args = parser.parse_args()

    for item in args.extra:
        path, _, gt = item.rpartition(":")
        GROUND_TRUTH[path] = gt.lower() in ("yes", "y", "true", "1")

    detector = VehicleDetector(args.model)
    print(f"Model: {detector.description}")

    from detection.audio_siren import build_stream_audio
    use_audio = not args.no_audio and cfg.AUDIO_ENABLED
    results = []
    for path in GROUND_TRUTH:
        r = evaluate_video(detector, path, use_audio, build_stream_audio)
        results.append(r)
        print(json.dumps(r))
    summary = summarise(results)
    print("SUMMARY", json.dumps(summary))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"results": results, "summary": summary,
                                               "config": {"CONFIDENCE_THRESHOLD": cfg.CONFIDENCE_THRESHOLD,
                                                          "REQUIRED_FRAMES": cfg.REQUIRED_FRAMES,
                                                          "INFERENCE_FPS": cfg.INFERENCE_FPS,
                                                          "audio": use_audio,
                                                          "model": detector.model_file.name}}, indent=2))


if __name__ == "__main__":
    main()
