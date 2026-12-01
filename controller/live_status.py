"""
Live status for the dashboard
=============================

main.py keeps one small JSON file up to date (output/live_status.json)
with everything the Streamlit dashboard shows under "System Status":

  * workflow steps (model, YAMNet, ESP32, monitoring, emergency, ...)
  * per-camera state (frames, confirmation x/3, siren score)
  * the emergency (direction, confidence parts, stage, queue)
  * the traffic lights as reported by the ESP32
  * a short, clean event timeline

The dashboard only READS this file; it never changes decisions.
The file is written atomically (temp file + rename) so the dashboard
never reads half a file.
"""

import json
import os
import re
import time
from pathlib import Path

from config import config as cfg

# Which log lines become timeline events, and how they are shown.
_EVENT_RULES = (
    ("[FATAL]", "error"), ("[ERROR]", "error"),
    ("[MODEL]", "setup"), ("[AUDIO] YAMNet", "setup"), ("[AUDIO]", "audio"),
    ("[SERIAL] connected", "setup"), ("[SERIAL] cannot open", "warn"),
    ("[SERIAL] no ESP32", "warn"), ("[SERIAL] link lost", "warn"),
    ("[SERIAL] -> EMERGENCY", "command"), ("[SERIAL] -> CLEAR|", "command"),
    ("[SERIAL] (dry-run) EMERGENCY", "command"), ("[SERIAL] (dry-run) CLEAR|", "command"),
    ("[SIREN] ", "siren"),
    ("[EMERGENCY CONFIRMED]", "emergency"), ("[EMERGENCY COMPLETE]", "done"),
    ("[EMERGENCY]", "emergency"), ("[QUEUE]", "queue"), ("[CLEARANCE]", "clearance"),
    ("[ESP32] ACK|", "esp32"), ("[ESP32] EVT|", "esp32"), ("[ESP32] ERR|", "warn"),
    ("[STREAM]", "stream"), ("[RUN]", "run"),
)
_SKIP = ("[SIREN] YAMNet scores",)          # periodic summary: not an event

_LIGHT_WORD = {"R": "RED", "Y": "YELLOW", "G": "GREEN",
               "RED": "RED", "YELLOW": "YELLOW", "GREEN": "GREEN"}
_SHORT_DIR = {"N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST"}


_FRIENDLY = {
    "EMERGENCY_YELLOW": "{d} YELLOW for 12 s (normal timers suspended)",
    "EMERGENCY_ALL_RED": "ALL RED safety gap before {d} green",
    "EMERGENCY_GREEN": "{d} GREEN - all other directions RED",
    "EMERGENCY_CLEARANCE": "{d} clearance check (OLED: WAITING...)",
    "EMERGENCY_COMPLETE": "EMERGENCY COMPLETE - {d} ambulance passed",
    "RETURN_TO_NORMAL": "returning to normal traffic",
    "NORMAL": "NORMAL traffic - {d} green",
    "TIMEOUT": "failsafe timeout for {d}",
}


def _friendly_esp32(text):
    parts = text.split("|")
    if parts[0] == "EVT" and len(parts) >= 3 and parts[1] in _FRIENDLY:
        return _FRIENDLY[parts[1]].format(d=parts[2])
    if parts[0] == "ACK" and len(parts) >= 3:
        return {"EMERGENCY": "accepted emergency {d}", "QUEUED": "queued {d} (another emergency active)",
                "DUPLICATE": "already handling {d}", "CLEAR": "clear received for {d}"}.get(
                    parts[1], text).format(d=parts[2])
    return text


def event_kind(message):
    if any(message.startswith(s) for s in _SKIP):
        return None
    for prefix, kind in _EVENT_RULES:
        if message.startswith(prefix):
            return kind
    return None


class LiveStatus:

    def __init__(self, path=None):
        self.path = Path(path or cfg.PROJECT_ROOT / cfg.LIVE_STATUS_FILE)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start = time.monotonic()
        self._last_write = 0.0
        self.data = {
            "run_state": "starting",          # starting / running / finishing / finished / error
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": 0.0,
            "stream_time_s": 0.0,
            "steps": {
                "model": "pending", "audio": "pending", "esp32": "pending",
                "monitoring": "pending", "confirmed": "pending",
                "transition": "pending", "green": "pending",
                "clearance": "pending", "normal": "pending",
            },
            "details": {},
            "esp32": {"connected": False, "port": None, "state": None, "state_dir": None},
            "lights": {d: None for d in cfg.DIRECTIONS},
            "streams": {},
            "emergency": None,
            "pending": [],
            "completed": [],
            "events": [],
            "log_file": None,
        }
        self.write(force=True)

    # ------------------------------------------------------------ helpers
    def _t(self):
        return round(time.monotonic() - self.start, 1)

    def step(self, name, state, detail=None):
        self.data["steps"][name] = state
        if detail is not None:
            self.data["details"][name] = detail

    def set(self, key, value):
        self.data[key] = value

    # ------------------------------------------------------------ log hook
    def on_log(self, message):
        """Called by the logger for every line."""
        if message.startswith("[ESP32] "):
            self._on_esp32(message[len("[ESP32] "):])     # lights / state, also LIGHTS lines
        kind = event_kind(message)
        if kind is None:
            return
        text = re.sub(r"^\[[A-Z0-9 ]+\]\s*", "", message)
        if message.startswith("[ESP32]"):
            text = "ESP32: " + _friendly_esp32(text)
        elif message.startswith("[SERIAL] ->"):
            text = "sent to ESP32: " + text[3:]
        self.data["events"].append({"t": self._t(), "kind": kind, "text": text})
        self.data["events"] = self.data["events"][-cfg.LIVE_STATUS_MAX_EVENTS:]

        # workflow steps driven by log lines
        if message.startswith("[MODEL]"):
            if "fine-tuned" in message:
                self.step("model", "done", "YOLOv8n fine-tuned (ambulance / police / fire truck)")
            elif "WARNING" not in message:
                self.step("model", "done", "YOLOv8n loaded (COCO: car/bus/truck)")
        elif message.startswith("[AUDIO] YAMNet loaded"):
            self.step("audio", "done", "YAMNet siren model loaded")
        elif message.startswith("[AUDIO] YAMNet unavailable"):
            self.step("audio", "warn", "YAMNet not available - vision only")
        elif message.startswith("[SERIAL] connected"):
            self.step("esp32", "done", message.split("connected to ", 1)[-1])
        elif message.startswith(("[SERIAL] cannot open", "[SERIAL] no ESP32", "[SERIAL] pyserial")):
            if not self.data["esp32"]["connected"]:
                self.step("esp32", "warn", "not connected - DRY-RUN (commands only printed)")

    def _on_esp32(self, line):
        parts = line.split("|")
        kind = parts[0]
        if kind == "LIGHTS":
            for field in parts[1:]:
                for name, colour in re.findall(r"([A-Z]+)=([A-Z]+)", field):
                    direction = _SHORT_DIR.get(name, name)
                    if direction in self.data["lights"] and colour in _LIGHT_WORD:
                        self.data["lights"][direction] = _LIGHT_WORD[colour]
        elif kind == "EVT" and len(parts) >= 3:
            state, direction = parts[1], parts[2]
            self.data["esp32"]["state"] = state
            self.data["esp32"]["state_dir"] = None if direction == "-" else direction
            s = self.data["steps"]
            if state == "EMERGENCY_YELLOW":
                s["transition"] = "active"
                self.data["details"]["transition"] = f"{direction} YELLOW for 12 s"
            elif state == "EMERGENCY_ALL_RED":
                s["transition"] = "active"
                self.data["details"]["transition"] = "ALL RED (2 s safety gap)"
            elif state == "EMERGENCY_GREEN":
                if s["transition"] in ("pending", "active"):
                    s["transition"] = "done" if s["transition"] == "active" else "skipped"
                    if s["transition"] == "skipped":
                        self.data["details"]["transition"] = f"{direction} was already GREEN - no yellow needed"
                s["green"] = "active"
                s["clearance"] = "pending"
                self.data["details"]["green"] = f"{direction} GREEN, all others RED"
            elif state == "EMERGENCY_CLEARANCE":
                s["clearance"] = "active"
                self.data["details"]["clearance"] = "ambulance not seen / siren quiet - 3 s check"
            elif state == "EMERGENCY_COMPLETE":
                s["green"] = "done"
                s["clearance"] = "done"
                self.data["details"]["clearance"] = f"{direction} ambulance passed"
                s["normal"] = "active"
            elif state == "RETURN_TO_NORMAL":
                s["normal"] = "active"
                self.data["details"]["normal"] = "safe yellow / all-red, then saved phase restored"
            elif state == "NORMAL" and s["confirmed"] == "done":
                s["normal"] = "done"
                self.data["details"]["normal"] = f"normal cycle running ({direction} green)"
            elif state == "TIMEOUT":
                s["clearance"] = "warn"
                self.data["details"]["clearance"] = "ESP32 failsafe timeout"

    # ------------------------------------------------------------ snapshot
    def update(self, monitor, manager, link, stream_time):
        d = self.data
        d["elapsed_s"] = self._t()
        d["stream_time_s"] = round(stream_time, 1)
        d["esp32"]["connected"] = bool(link.connected)
        d["esp32"]["port"] = link.port

        streams = {}
        for name, st in monitor.states.items():
            streams[name] = {
                "frames": st.frames_analysed,
                "ended": st.ended,
                "confirm": min(st.confirmation.progress, cfg.REQUIRED_FRAMES),
                "required": cfg.REQUIRED_FRAMES,
                "siren": None if st.last_audio is None else round(st.last_audio, 2),
                "siren_on": st.siren_on,
                "siren_label": st.siren_label,
                "best_emergency": round(max([t.emergency_confidence for t in st.tracker.tracks
                                             if t.seen_this_frame] or [0.0]), 2),
            }
        d["streams"] = streams

        a = manager.active
        if a is not None:
            key = (a.direction, round(a.confirmed_at, 2))
            if key != getattr(self, "_emergency_key", None):
                # A new emergency (e.g. the next one from the queue): start
                # the emergency part of the workflow again.
                self._emergency_key = key
                for step in ("transition", "green", "clearance", "normal"):
                    if self.data["steps"][step] != "active":
                        self.data["steps"][step] = "pending"
                        self.data["details"].pop(step, None)
            if a.green_started_at is None:
                stage = "TRANSITION"
            elif a.absence_started_at is not None:
                stage = "CLEARANCE CHECK"
            else:
                stage = "EMERGENCY GREEN"
            d["emergency"] = {
                "direction": a.direction,
                "confidence": round(a.confidence, 2),
                "vehicle": round(getattr(a, "vehicle_score", 0.0) or 0.0, 2),
                "lights": round(getattr(a, "light_score", 0.0) or 0.0, 2),
                "siren": None if getattr(a, "siren_score", None) is None else round(a.siren_score, 2),
                "stage": stage,
                "confirmed_at": round(a.confirmed_at, 1),
                "green_for_s": None if a.green_started_at is None else round(stream_time - a.green_started_at, 1),
                "siren_hold": bool(getattr(a, "siren_hold", False)),
            }
            d["steps"]["confirmed"] = "done"
            d["details"]["confirmed"] = f"{a.direction} (confidence {a.confidence:.2f})"
            if not link.connected:          # no ESP32 events: follow Python's view
                if stage == "TRANSITION":
                    d["steps"]["transition"] = "active"
                else:
                    d["steps"]["transition"] = "done"
                    d["steps"]["green"] = "active"
                    d["steps"]["clearance"] = "active" if stage == "CLEARANCE CHECK" else d["steps"]["clearance"]
        else:
            d["emergency"] = None
        d["pending"] = [p.direction for p in manager.pending]
        d["completed"] = [
            {"direction": e.direction, "reason": e.clear_reason,
             "confidence": round(e.confidence, 2),
             "green_s": None if (e.green_started_at is None or e.cleared_at is None)
             else round(e.cleared_at - e.green_started_at, 1)}
            for e in manager.history
        ]
        if not link.connected and manager.history and a is None:
            d["steps"]["green"] = "done"
            d["steps"]["clearance"] = "done"
            d["steps"]["normal"] = "done"
            d["details"]["normal"] = "no ESP32 - normal traffic assumed"
        self.write()

    def write(self, force=False):
        now = time.monotonic()
        if not force and now - self._last_write < cfg.LIVE_STATUS_INTERVAL_SECONDS:
            return
        self._last_write = now
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.data, indent=1))
            os.replace(tmp, self.path)
        except OSError:
            pass                                 # dashboard reading it: try next time
