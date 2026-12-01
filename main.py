"""
GreenCorridor - main entry point (the ONLY active runtime)
==========================================================

    FOUR APPROACH VIDEOS / CAMERAS  (NORTH, SOUTH, EAST, WEST)
              |  all four analysed every step, independent state
              v
    YOLOv8n vehicles -> beacon-light analysis -> tracking
              + YAMNet siren score of the SAME stream
              v
    emergency confidence >= 0.70 for 3 consecutive frames
              v
    confirmed emergency; direction = the stream it came from
              v
    EmergencyManager: latch, FIFO queue, clearance
              v
    USB serial  ->  ESP32  ->  4 traffic lights + OLED

Usage (from the project folder):
    python main.py                          # videos from config/config.py
    python main.py --port COM5              # choose the ESP32 port
    python main.py --east input/north.mp4 --north input/east.mp4
                                            # put the ambulance video on any approach
    python main.py --no-audio --no-display --debug --offline

There is NO setting that tells the program where the ambulance is.
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

# Keep the terminal readable: silence TensorFlow / absl start-up noise
# (must be set before TensorFlow is imported).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")

from config import config as cfg  # noqa: E402

# Lines shown in the terminal with --quiet (everything always goes to the log file)
_QUIET_KEEP = ("[MODEL]", "[AUDIO]", "[SERIAL] connected", "[SERIAL] cannot", "[SERIAL] no ESP32",
               "[SERIAL] link lost", "[SERIAL] ->", "[SERIAL] (dry-run) EMERGENCY",
               "[SERIAL] (dry-run) CLEAR|", "[RUN]", "[EMERGENCY", "[CLEARANCE]", "[QUEUE]",
               "[SIREN] NORTH", "[SIREN] SOUTH", "[SIREN] EAST", "[SIREN] WEST",
               "[ESP32] ACK", "[ESP32] EVT|EMERGENCY", "[ESP32] EVT|RETURN", "[ESP32] ERR",
               "[ERROR]", "[FATAL]", "[STREAM]", "[CONFIRMATION]", "=====", "GREENCORRIDOR")


class Logger:
    """Console + file log with a timestamp relative to start."""

    def __init__(self, log_dir, quiet=False, status=None):
        self.start = time.monotonic()
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base = Path(log_dir) / f"run_{stamp}"
        self.file = open(f"{self.base}.log", "w", encoding="utf-8")
        self.quiet = quiet
        self.status = status

    def __call__(self, message):
        line = f"[{time.monotonic() - self.start:7.2f}] {message}"
        if not self.quiet or message.startswith(_QUIET_KEEP):
            print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()
        if self.status is not None:
            self.status.on_log(message)

    def close(self):
        self.file.close()


def write_live_view(grid):
    """Save the annotated camera grid for the dashboard (atomic replace)."""
    import cv2
    path = cfg.PROJECT_ROOT / cfg.LIVE_VIEW_FILE
    tmp = path.with_name("live_view_tmp.jpg")
    try:
        if cv2.imwrite(str(tmp), grid, [cv2.IMWRITE_JPEG_QUALITY, 75]):
            os.replace(tmp, path)
    except OSError:
        pass                                  # dashboard is reading it: next time


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="GreenCorridor four-direction emergency priority")
    for d in cfg.DIRECTIONS:
        p.add_argument(f"--{d.lower()}", default=None, help=f"{d} video file / camera index / URL")
    p.add_argument("--port", default=None, help="ESP32 serial port, e.g. COM5 (default: config)")
    p.add_argument("--no-serial", action="store_true", help="never open a serial port (dry-run)")
    p.add_argument("--no-audio", action="store_true", help="disable YAMNet (vision-only)")
    p.add_argument("--no-display", action="store_true", help="no OpenCV window")
    p.add_argument("--debug", action="store_true", help="log every candidate detection")
    p.add_argument("--offline", action="store_true",
                   help="process video time as fast as possible (no wall-clock pacing)")
    p.add_argument("--quiet", action="store_true",
                   help="terminal shows only the important steps (full detail stays in the log file)")
    return p.parse_args(argv)


def build_stream_config(args):
    streams = dict(cfg.CAMERA_STREAMS)
    for d in cfg.DIRECTIONS:
        value = getattr(args, d.lower())
        if value is not None:
            streams[d] = int(value) if value.isdigit() else value
    # Resolve relative file paths against the project folder.
    for d, src in streams.items():
        if isinstance(src, str) and not src.startswith(("rtsp://", "http://", "https://")):
            path = Path(src)
            if not path.is_absolute():
                streams[d] = str(cfg.PROJECT_ROOT / path)
    return streams


def run(args):
    from controller.live_status import LiveStatus
    status = LiveStatus()
    stop_file = cfg.PROJECT_ROOT / cfg.STOP_REQUEST_FILE
    if stop_file.exists():
        stop_file.unlink()
    log = Logger(cfg.PROJECT_ROOT / cfg.LOG_DIR, quiet=args.quiet, status=status)
    status.set("log_file", f"{log.base}.log")
    log("=" * 60)
    log("GREENCORRIDOR - four-direction emergency vehicle priority")
    log("=" * 60)

    # Imported here so --help works without the heavy libraries.
    from controller.emergency import EmergencyManager
    from controller.serial_controller import ESP32Link
    from detection.audio_siren import build_stream_audio
    from detection.detector import VehicleDetector
    from detection.sources import open_sources
    from detection.stream_monitor import MultiStreamMonitor

    streams = build_stream_config(args)
    for d, src in streams.items():
        log(f"[CONFIG] {d:<5} <- {src}")

    sources, errors = open_sources(streams)
    for d, err in errors.items():
        log(f"[ERROR] {d}: {err}")
    status.set("sources", {d: Path(str(v)).name for d, v in streams.items()})
    if not sources:
        log("[FATAL] no input stream could be opened")
        status.set("run_state", "error")
        status.write(force=True)
        return 1

    try:
        detector = VehicleDetector()
    except (FileNotFoundError, ValueError) as exc:
        log(f"[FATAL] {exc}")
        status.set("run_state", "error")
        status.write(force=True)
        return 1
    if detector.is_fallback:
        log(f"[MODEL] WARNING {cfg.YOLO_MODEL_PATH} not found - using fallback")
    if detector.has_ambulance_class:
        log(f"[MODEL] {detector.description}; emergency = YOLO emergency class "
            f"+ beacon lights + siren")
    else:
        log(f"[MODEL] {detector.description}; emergency vehicles are found as "
            f"car/bus/truck + beacon lights + siren")

    if args.no_audio:
        cfg.AUDIO_ENABLED = False
        status.step("audio", "warn", "audio disabled (--no-audio)")
    else:
        status.step("audio", "active", "loading YAMNet ...")
    status.write(force=True)
    audio = build_stream_audio({d: streams[d] for d in sources}, log=log)

    link = ESP32Link(port=args.port or cfg.ESP32_PORT, log=log, enabled=not args.no_serial)
    status.step("esp32", "active", f"opening {args.port or cfg.ESP32_PORT} ...")
    status.write(force=True)
    link.connect()
    if not link.connected:
        status.step("esp32", "warn", "not connected - DRY-RUN (commands only printed)")

    monitor = MultiStreamMonitor(detector, sources, audio, log=log, debug=args.debug or cfg.DEBUG)
    manager = EmergencyManager(link, monitor, log=log)

    show = cfg.SHOW_WINDOW and not args.no_display
    realtime = cfg.REALTIME_PACING and not args.offline
    step = 1.0 / cfg.INFERENCE_FPS
    wall_start = time.monotonic()
    stream_time = 0.0
    log(f"[RUN] monitoring {', '.join(sources)} at {cfg.INFERENCE_FPS:g} analysed frames/s per stream "
        f"({'real-time' if realtime else 'offline'})")
    status.set("run_state", "running")
    status.step("monitoring", "active", f"{len(sources)} cameras, {cfg.INFERENCE_FPS:g} frames/s each")
    status.write(force=True)

    try:
        videos_ended_at = None
        last_live_view = 0.0
        while True:
            if stop_file.exists():
                log("[RUN] stop requested from the dashboard")
                stop_file.unlink()
                break
            if monitor.all_ended():
                status.step("monitoring", "done", "all videos finished")
                status.set("run_state", "finishing")
                # Keep running after the videos end while an emergency is
                # still in progress, so the ESP32 can finish yellow ->
                # all-red -> green -> clearance before we stop.
                if manager.active is None and not manager.pending:
                    break
                if videos_ended_at is None:
                    videos_ended_at = stream_time
                    log("[RUN] all videos ended - finishing the active emergency on the ESP32")
                if stream_time - videos_ended_at > cfg.FINISH_EMERGENCY_AFTER_END_SECONDS:
                    log("[RUN] finish time limit reached")
                    break
            loop_start = time.monotonic()
            if realtime:
                stream_time = loop_start - wall_start

            confirmed = monitor.step(stream_time)
            summary = monitor.siren_summary(stream_time)
            if summary:
                log(summary)
            # Same step: serve in fixed direction order (deterministic FIFO).
            confirmed.sort(key=lambda c: cfg.DIRECTIONS.index(c.direction))
            for detection in confirmed:
                manager.on_confirmed(detection, stream_time)

            for line in link.poll():
                log(f"[ESP32] {line}")
                manager.on_esp32_line(line, stream_time)
            manager.update(stream_time)
            status.update(monitor, manager, link, stream_time)

            grid = None
            if show or time.monotonic() - last_live_view >= cfg.LIVE_VIEW_INTERVAL_SECONDS:
                import cv2
                from visualization.overlay import render_grid
                grid = render_grid(monitor, manager, link, stream_time)
            if grid is not None and time.monotonic() - last_live_view >= cfg.LIVE_VIEW_INTERVAL_SECONDS:
                # Annotated 2x2 camera view for the dashboard.
                last_live_view = time.monotonic()
                write_live_view(grid)
            if show:
                cv2.imshow("GreenCorridor", grid)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    log("[RUN] stopped by user")
                    break

            if realtime:
                spare = step - (time.monotonic() - loop_start)
                if spare > 0:
                    time.sleep(spare)
            else:
                stream_time += step
    except KeyboardInterrupt:
        log("[RUN] interrupted (Ctrl+C)")
    finally:
        manager.update(stream_time)
        manager.finish_all(stream_time, "SHUTDOWN")
        # Wait until the ESP32 reports that normal traffic is running again
        # (complete 2 s -> yellow 3 s -> all-red 1 s), so the log shows it.
        if link.connected and manager.history:
            deadline = time.monotonic() + cfg.WAIT_FOR_NORMAL_SECONDS
            back_to_normal = status.data["steps"]["normal"] == "done"
            while time.monotonic() < deadline and not back_to_normal:
                for line in link.poll():
                    log(f"[ESP32] {line}")
                    if line.startswith("EVT|NORMAL"):
                        back_to_normal = True
                time.sleep(0.05)
            log("[RUN] ESP32 back to NORMAL traffic" if back_to_normal
                else "[RUN] no NORMAL event from ESP32 yet (it continues on its own)")
        for line in link.poll():
            log(f"[ESP32] {line}")
        status.update(monitor, manager, link, stream_time)
        link.close()
        for s in sources.values():
            s.release()
        if show:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:   # noqa: BLE001
                pass

        summary = {
            "streams": {d: str(s) for d, s in streams.items()},
            "audio": {d: bool(a.available) for d, a in audio.items()},
            "esp32_connected": link.port,
            "events": [
                {k: (round(v, 3) if isinstance(v, float) else v)
                 for k, v in vars(e).items() if k != "log"}
                for e in manager.history
            ],
        }
        Path(f"{log.base}.json").write_text(json.dumps(summary, indent=2))
        log(f"[RUN] finished; {len(manager.history)} emergency event(s); log: {log.base}.log")
        status.set("run_state", "finished")
        if status.data["steps"]["monitoring"] == "active":
            status.step("monitoring", "done", "stopped")
        status.write(force=True)
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(run(parse_args()))
