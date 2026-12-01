"""
System-level scenario tests (offline, no hardware) - real measurements
======================================================================

Runs the full four-stream pipeline + EmergencyManager (dry-run serial
link, commands recorded) on the project videos in video time.

  A. direction identification: the ambulance video is placed on each of
     the four approaches in turn (the program is NOT told where)
  B. no ambulance at all
  C. two ambulances on two approaches (first-detected-first-served)
  D. robustness: synthetic perturbations of the ambulance videos and of
     the normal-traffic videos (motion blur, smaller/distant, occluder,
     dropped frames, darker)

    python tools/scenario_tests.py [--no-audio] [--quick]
Results: reports/results/scenarios.json, snapshots in reports/figures/
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import config as cfg                           # noqa: E402
from controller.emergency import EmergencyManager          # noqa: E402
from controller.serial_controller import ESP32Link         # noqa: E402
from detection.detector import VehicleDetector             # noqa: E402
from detection.sources import FrameSource                  # noqa: E402
from detection.stream_monitor import MultiStreamMonitor    # noqa: E402

AMB_NIGHT = "input/north.mp4"
AMB_DAY = "input/WhatsApp Video 2026-08-05 at 11.04.39 AM.mp4"
NORMALS = ["input/south.mp4", "input/east.mp4", "input/west.mp4"]
FIG_DIR = ROOT / "reports" / "figures"


# ---------------------------------------------------------------------
# Perturbations (applied to every frame of one stream)
# ---------------------------------------------------------------------
def motion_blur(frame, k=15):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(frame, -1, kernel)


def distant(frame, scale=0.5):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros_like(frame)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def darker(frame, gain=0.6):
    return cv2.convertScaleAbs(frame, alpha=gain, beta=0)


class PerturbedSource(FrameSource):
    """FrameSource with a per-frame transform, occluder or dropped frames."""

    def __init__(self, direction, source, mode=None):
        super().__init__(direction, source)
        self.mode = mode
        self._count = 0

    def read_at(self, stream_time):
        frame, t = super().read_at(stream_time)
        if frame is None or self.mode is None:
            return frame, t
        self._count += 1
        if self.mode == "blur":
            frame = motion_blur(frame)
        elif self.mode == "distant":
            frame = distant(frame)
        elif self.mode == "dark":
            frame = darker(frame)
        elif self.mode == "occluder":
            # a vertical bar (25 % of the width) sweeping across the view
            h, w = frame.shape[:2]
            bar = w // 4
            x = int((t * 0.25 % 1.0) * (w + bar)) - bar
            frame = frame.copy()
            frame[:, max(0, x):max(0, x + bar)] = 30
        elif self.mode == "drop":
            # every 3rd analysed frame lost (camera glitch / full occlusion)
            if self._count % 3 == 0:
                frame = np.zeros_like(frame)
        return frame, t


# ---------------------------------------------------------------------
def run_scenario(detector, streams, perturb=None, audio=None, snapshot=None):
    """streams: {direction: video}. Returns dict of measured results."""
    perturb = perturb or {}
    sources = {d: PerturbedSource(d, str(ROOT / v), perturb.get(d)) for d, v in streams.items()}
    monitor = MultiStreamMonitor(detector, sources, audio or {}, log=lambda *_: None)
    link = ESP32Link(enabled=False, log=lambda *_: None)
    manager = EmergencyManager(link, monitor, log=lambda *_: None)

    step = 1.0 / cfg.INFERENCE_FPS
    t, confirmations, t0 = 0.0, [], time.perf_counter()
    absence_log, last_absence = [], None
    while not monitor.all_ended():
        confirmed = monitor.step(t)
        confirmed.sort(key=lambda c: cfg.DIRECTIONS.index(c.direction))
        for c in confirmed:
            confirmations.append({"direction": c.direction, "t": round(c.stream_time, 2),
                                  "confidence": round(c.confidence, 3), "yolo_class": c.label,
                                  "track": c.track_id})
            if snapshot and not any(x["direction"] == c.direction for x in confirmations[:-1]):
                frame = monitor.states[c.direction].last_frame.copy()
                x1, y1, x2, y2 = c.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, f"{c.direction} {c.label} E={c.confidence:.2f} t={c.stream_time:.1f}s",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                FIG_DIR.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(FIG_DIR / f"{snapshot}_{c.direction}.jpg"), frame)
            manager.on_confirmed(c, t)
        manager.update(t)
        act = manager.active
        cur = None if act is None else act.absence_started_at
        if act is not None and act.green_started_at is not None and cur != last_absence:
            absence_log.append({"t": round(t, 2), "ambulance_seen": cur is None})
        last_absence = cur
        t += step
    manager.update(t)
    manager.finish_all(t, "END_OF_TEST")
    for s in sources.values():
        s.release()

    first = {}
    for c in confirmations:
        first.setdefault(c["direction"], c)
    emergency_cmds = [line for _, line in link.sent if line.startswith("EMERGENCY|")]
    return {
        "streams": streams,
        "perturbation": perturb,
        "directions_confirmed": sorted(first, key=lambda d: first[d]["t"]),
        "first_confirmation": first,
        "frames_confirming_after_latch": max(0, len(confirmations) - len(first)),
        "emergency_commands_sent": emergency_cmds,
        "served_order": [e.direction for e in manager.history if e.clear_reason != "STREAM_ENDED_WHILE_PENDING"],
        "events": [{"direction": e.direction, "confirmed_at": round(e.confirmed_at, 2),
                    "green_started_at": None if e.green_started_at is None else round(e.green_started_at, 2),
                    "cleared_at": None if e.cleared_at is None else round(e.cleared_at, 2),
                    "reason": e.clear_reason} for e in manager.history],
        "processing_s": round(time.perf_counter() - t0, 1),
        "absence_log": absence_log,
    }


def rotate_normals(k):
    return NORMALS[k % 3:] + NORMALS[:k % 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--quick", action="store_true", help="skip robustness section")
    ap.add_argument("--json", default="reports/results/scenarios.json")
    ap.add_argument("--sections", default="ABCDE", help="subset to (re)run, merged into the JSON")
    a = ap.parse_args()

    detector = VehicleDetector()
    audio_builder = None
    if not a.no_audio and cfg.AUDIO_ENABLED:
        from detection.audio_siren import build_stream_audio
        audio_builder = build_stream_audio

    def audio_for(streams):
        return audio_builder(streams, log=lambda *_: None) if audio_builder else {}

    out = ROOT / a.json
    old = json.loads(out.read_text()) if out.exists() and a.sections != "ABCDE" else {}
    results = {**old, "config": {"CONFIDENCE_THRESHOLD": cfg.CONFIDENCE_THRESHOLD,
                          "REQUIRED_FRAMES": cfg.REQUIRED_FRAMES,
                          "INFERENCE_FPS": cfg.INFERENCE_FPS,
                          "audio": audio_builder is not None}}

    # A. direction identification -------------------------------------
    direction_rows = []
    for name, amb in ((("night", AMB_NIGHT), ("day", AMB_DAY)) if "A" in a.sections else ()):
        for k, target in enumerate(cfg.DIRECTIONS):
            normals = rotate_normals(k)
            streams, j = {}, 0
            for d in cfg.DIRECTIONS:
                if d == target:
                    streams[d] = amb
                else:
                    streams[d] = normals[j]
                    j += 1
            r = run_scenario(detector, streams, audio=audio_for(streams),
                             snapshot=f"direction_{name}")
            detected = r["directions_confirmed"]
            row = {"ambulance_video": name, "expected": target,
                   "detected": detected[0] if detected else None,
                   "false_directions": [d for d in detected if d != target],
                   "confirm_time_s": r["first_confirmation"].get(target, {}).get("t"),
                   "confidence": r["first_confirmation"].get(target, {}).get("confidence"),
                   "yolo_class": r["first_confirmation"].get(target, {}).get("yolo_class"),
                   "emergency_commands_sent": len(r["emergency_commands_sent"]),
                   "frames_confirming_after_latch": r["frames_confirming_after_latch"]}
            row["result"] = "Correct" if row["detected"] == target and not row["false_directions"] else "Wrong"
            direction_rows.append(row)
            print("A", json.dumps(row), flush=True)
    if "A" in a.sections:
        results["direction_tests"] = direction_rows

    # B. no ambulance ---------------------------------------------------
    streams = {"NORTH": NORMALS[0], "SOUTH": NORMALS[1], "EAST": NORMALS[2], "WEST": NORMALS[0]}
    if "B" in a.sections:
        r = run_scenario(detector, streams, audio=audio_for(streams))
        results["no_ambulance"] = {"streams": streams, "confirmed": r["directions_confirmed"],
                                   "commands": r["emergency_commands_sent"]}
        print("B", json.dumps(results["no_ambulance"]), flush=True)

    # C. two ambulances ---------------------------------------------------
    # NORTH uses the longer derived clip (ambulance visible 0-23 s) so it is
    # still present when the first emergency finishes and it is served.
    long_clip = "input/test_scenarios/ambulance_long_then_clear.mp4"
    if "C" in a.sections and not (ROOT / long_clip).exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_test_scenarios.py")], check=True)
    streams = {"NORTH": long_clip, "SOUTH": NORMALS[0], "EAST": NORMALS[1], "WEST": AMB_DAY}
    if "C" in a.sections:
        r = run_scenario(detector, streams, audio=audio_for(streams), snapshot="two_ambulances")
        results["two_ambulances"] = {
            "streams": streams,
            "confirmation_order": r["directions_confirmed"],
            "first_confirmation": r["first_confirmation"],
            "commands": r["emergency_commands_sent"],
            "served_order": r["served_order"],
            "events": r["events"],
        }
        print("C", json.dumps(results["two_ambulances"]), flush=True)

    # E. clearance: ambulance still visible when emergency GREEN starts ----
    if "E" in a.sections:
        streams = {"NORTH": long_clip, "SOUTH": NORMALS[0], "EAST": NORMALS[1], "WEST": NORMALS[2]}
        r = run_scenario(detector, streams, audio=audio_for(streams))
        results["clearance"] = {
            "streams": streams,
            "ambulance_visible_in_clip_s": [0.0, 23.0],
            "events": r["events"],
            "absence_timeline": r["absence_log"],
        }
        print("E", json.dumps(results["clearance"]), flush=True)

    # D. robustness -------------------------------------------------------
    if not a.quick and "D" in a.sections:
        rob = []
        for mode in ("blur", "distant", "occluder", "drop", "dark"):
            for name, video, expect in (("night_ambulance", AMB_NIGHT, True),
                                        ("day_ambulance", AMB_DAY, True),
                                        ("south_normal", NORMALS[0], False),
                                        ("east_normal_red_cars", NORMALS[1], False),
                                        ("west_normal_red_suv", NORMALS[2], False)):
                streams = {"NORTH": video}
                r = run_scenario(detector, streams, perturb={"NORTH": mode}, audio=audio_for(streams))
                conf = r["first_confirmation"].get("NORTH")
                row = {"perturbation": mode, "video": name, "ambulance_present": expect,
                       "confirmed": conf is not None,
                       "confirm_time_s": conf["t"] if conf else None,
                       "correct": (conf is not None) == expect}
                rob.append(row)
                print("D", json.dumps(row), flush=True)
        results["robustness"] = rob

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
