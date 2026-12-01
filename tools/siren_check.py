"""
YAMNet siren check - see exactly what YAMNet hears in each video
================================================================

Runs ONLY the audio part (no YOLO) on the four configured videos (or
the files you give) and prints the siren score every 0.5 s, so you can
verify YAMNet works and see where the siren is.

    python tools/siren_check.py
    python tools/siren_check.py input/north.mp4 input/east.mp4
    python tools/siren_check.py --json reports/results/siren_scores.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import config as cfg                                  # noqa: E402
from detection.audio_siren import StreamAudio, YamnetModel, load_audio_track  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    videos = a.videos or [cfg.CAMERA_STREAMS[d] for d in cfg.DIRECTIONS]

    print("Loading YAMNet ...")
    model = YamnetModel()
    print("YAMNet loaded. Emergency classes used:", ", ".join(model.class_labels))
    print(f"Siren counted as HEARD when score >= {cfg.SIREN_DETECT_THRESHOLD}\n")

    results = {}
    for video in videos:
        path = Path(video) if Path(video).is_absolute() else ROOT / video
        waveform, reason = load_audio_track(path)
        print("=" * 64)
        print(video)
        if waveform is None:
            print(f"  no audio: {reason}")
            results[video] = {"audio": False, "reason": reason}
            continue
        audio = StreamAudio(video, waveform, model)
        duration = len(waveform) / cfg.AUDIO_SAMPLE_RATE
        timeline, t = [], 0.0
        while t < duration:
            score = audio.score_at(t)
            timeline.append({"t": round(t, 1), "score": round(score, 3), "class": audio.last_label})
            bar = "#" * int(score * 40)
            mark = "  <-- SIREN" if score >= cfg.SIREN_DETECT_THRESHOLD else ""
            print(f"  t={t:5.1f}s  {score:0.2f} {bar:<40} {audio.last_label or ''}{mark}")
            t += cfg.AUDIO_HOP_SECONDS
        heard = [x for x in timeline if x["score"] >= cfg.SIREN_DETECT_THRESHOLD]
        print(f"  -> max {max(x['score'] for x in timeline):.2f}; siren heard in "
              f"{len(heard)}/{len(timeline)} windows")
        results[video] = {"audio": True, "duration_s": round(duration, 1),
                          "max_score": max(x["score"] for x in timeline),
                          "windows_with_siren": len(heard), "windows": len(timeline),
                          "timeline": timeline}
    if a.json:
        out = ROOT / a.json
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        print("\nsaved", out)


if __name__ == "__main__":
    main()
