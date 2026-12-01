"""
Build derived test videos from the project videos (for clearance and
robustness tests). Nothing here is used at runtime.

  input/test_scenarios/ambulance_long_then_clear.mp4
      north.mp4 played twice (ambulance visible ~23 s, long enough to
      still be in view when the emergency GREEN starts after the 12 s
      yellow + 2 s all-red), followed by 20 s of east.mp4 (normal
      traffic, no ambulance) = "the ambulance has left this approach".

These are CONCATENATED clips (the scene changes abruptly). They test
the clearance LOGIC on real detector output; they are not a real
recording of an ambulance crossing a junction.

    python tools/make_test_scenarios.py
"""

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "input" / "test_scenarios"
OUT_FPS = 25.0


def append_clip(writer, path, size, max_seconds=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = fps / OUT_FPS
    index, written, next_pick = 0, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index >= next_pick:
            writer.write(cv2.resize(frame, size))
            written += 1
            next_pick += step
            if max_seconds and written >= max_seconds * OUT_FPS:
                break
        index += 1
    cap.release()
    return written / OUT_FPS


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    north = ROOT / "input" / "north.mp4"
    east = ROOT / "input" / "east.mp4"
    size = (848, 478)
    out = OUT_DIR / "ambulance_long_then_clear.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, size)
    if not writer.isOpened():
        print("cannot create", out)
        return 1
    t1 = append_clip(writer, north, size)
    t2 = append_clip(writer, north, size)
    t3 = append_clip(writer, east, size, max_seconds=20)
    writer.release()
    print(f"{out}: ambulance 0-{t1 + t2:.1f}s, no ambulance {t1 + t2:.1f}-{t1 + t2 + t3:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
