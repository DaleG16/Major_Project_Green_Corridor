"""
Unit tests for the Python decision logic (no YOLO, no video, no ESP32).

    python -m pytest tests -q
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import config as cfg                                   # noqa: E402
from controller.emergency import EmergencyManager                  # noqa: E402
from controller.protocol import clear_command, emergency_command   # noqa: E402
from detection.confirmation import StreamConfirmation              # noqa: E402
from detection.detector import VehicleDetection, merge_duplicates  # noqa: E402
from detection.fusion import emergency_confidence                  # noqa: E402
from detection.light_analysis import analyze_lights                # noqa: E402
from detection.stream_monitor import ConfirmedDetection            # noqa: E402
from detection.tracking import IoUTracker                          # noqa: E402


# ---------------------------------------------------------------- config
def test_required_constants():
    assert cfg.CONFIDENCE_THRESHOLD == 0.70
    assert cfg.REQUIRED_FRAMES == 3
    assert cfg.EMERGENCY_YELLOW_DURATION == 12
    assert set(cfg.CAMERA_STREAMS) == {"NORTH", "SOUTH", "EAST", "WEST"}


def test_no_manual_ambulance_direction_setting():
    names = [n.lower() for n in dir(cfg)]
    assert not any("ambulance_direction" in n or "emergency_direction" in n for n in names)


# ---------------------------------------------------------------- confirmation
def _track(tid, conf, seen=True):
    return SimpleNamespace(track_id=tid, emergency_confidence=conf, seen_this_frame=seen)


def test_three_consecutive_confirms():
    c = StreamConfirmation("EAST")
    assert c.update([_track(1, 0.72)]) is None
    assert c.update([_track(1, 0.81)]) is None
    assert c.update([_track(1, 0.89)]).track_id == 1


def test_break_resets():
    c = StreamConfirmation("EAST")
    c.update([_track(1, 0.91)])
    c.update([_track(1, 0.42)])
    assert c.update([_track(1, 0.78)]) is None
    assert c.progress == 1


def test_one_unobserved_frame_holds_two_reset():
    c = StreamConfirmation("EAST")
    c.update([_track(1, 0.9)])
    c.update([_track(1, 0.9, seen=False)])          # not observed: holds 1
    c.update([_track(1, 0.9)])
    assert c.progress == 2
    assert c.update([_track(1, 0.9)]).track_id == 1  # 3 observed qualifying frames

    c = StreamConfirmation("EAST")
    c.update([_track(1, 0.9)])
    c.update([_track(1, 0.9, seen=False)])
    c.update([_track(1, 0.9, seen=False)])          # 2 unobserved: dropped
    c.update([_track(1, 0.9)])
    assert c.progress == 1


def test_different_vehicles_do_not_add_up():
    c = StreamConfirmation("EAST")
    c.update([_track(1, 0.9)])
    c.update([_track(2, 0.9)])
    assert c.update([_track(3, 0.9)]) is None


def test_streams_are_independent():
    south, east = StreamConfirmation("SOUTH"), StreamConfirmation("EAST")
    south.update([_track(1, 0.9)])
    south.update([_track(1, 0.9)])
    east.update([_track(1, 0.9)])
    assert south.progress == 2 and east.progress == 1


# ---------------------------------------------------------------- fusion
def test_fusion_requires_lights():
    assert emergency_confidence(0.9, 0.0, 1.0) == 0.0          # siren alone
    assert emergency_confidence(0.9, 0.2, 1.0) == 0.0


def test_fusion_examples():
    assert emergency_confidence(0.5, 1.0, 0.8) >= 0.70         # ambulance
    assert emergency_confidence(0.8, 0.5, 0.0) < 0.70          # red-only car, no siren
    assert emergency_confidence(0.9, 0.5, None) < 0.70         # red-only, vision-only
    assert emergency_confidence(0.6, 1.0, None) >= 0.70        # red+blue, vision-only


# ---------------------------------------------------------------- detector helpers
def test_duplicate_merge():
    a = VehicleDetection("truck", 7, 0.6, (0, 0, 100, 100))
    b = VehicleDetection("car", 2, 0.4, (2, 2, 100, 100))
    c = VehicleDetection("car", 2, 0.5, (200, 0, 300, 100))
    kept = merge_duplicates([a, b, c], 0.7)
    assert a in kept and c in kept and b not in kept


def test_merge_keeps_emergency_class_evidence():
    truck = VehicleDetection("truck", 2, 0.6, (0, 0, 100, 100))
    amb = VehicleDetection("ambulance", 3, 0.4, (5, 5, 100, 100),
                           emergency_class="ambulance", emergency_confidence=0.4)
    kept = merge_duplicates([truck, amb], 0.5)
    assert len(kept) == 1
    assert kept[0].bbox == truck.bbox                 # best box kept
    assert kept[0].emergency_class == "ambulance"     # class evidence kept
    assert kept[0].emergency_confidence == 0.4


def test_emergency_class_raises_vehicle_score_but_needs_lights():
    tr = IoUTracker()
    none = SimpleNamespace(score=0.0, red=False, blue=False)
    for i in range(3):
        d = VehicleDetection("ambulance", 3, 0.6, (100, 100, 200, 200),
                             emergency_class="ambulance", emergency_confidence=0.6)
        tr.update([(d, none)], i * 0.2)
    t = tr.tracks[0]
    assert abs(t.class_score - 0.6) < 1e-9
    expected = cfg.EMERGENCY_CLASS_BASE_SCORE + (1 - cfg.EMERGENCY_CLASS_BASE_SCORE) * 0.6
    assert abs(t.vehicle_score - expected) < 1e-9
    # no beacon evidence -> still no emergency (hard light rule)
    assert emergency_confidence(t.vehicle_score, t.light_score, 0.9) == 0.0


def test_single_stray_emergency_box_counts_half():
    tr = IoUTracker()
    none = SimpleNamespace(score=0.0, red=False, blue=False)
    d = VehicleDetection("ambulance", 3, 0.8, (100, 100, 200, 200),
                         emergency_class="ambulance", emergency_confidence=0.8)
    tr.update([(d, none)], 0.0)
    d2 = VehicleDetection("car", 0, 0.8, (100, 100, 200, 200))
    tr.update([(d2, none)], 0.2)
    assert abs(tr.tracks[0].class_score - 0.4) < 1e-9     # 1 hit of 2 required


# ---------------------------------------------------------------- tracker
def test_tracker_keeps_identity():
    tr = IoUTracker()
    none = SimpleNamespace(score=0.0, red=False, blue=False)
    d1 = VehicleDetection("car", 2, 0.8, (100, 100, 200, 200))
    tr.update([(d1, none)], 0.0)
    tid = tr.tracks[0].track_id
    d2 = VehicleDetection("bus", 5, 0.7, (130, 110, 230, 210))    # moved, low IoU
    tr.update([(d2, none)], 0.5)
    assert len(tr.tracks) == 1 and tr.tracks[0].track_id == tid


# ---------------------------------------------------------------- light analysis
def _scene(lamp_colour=None, paint=None):
    frame = np.full((300, 400, 3), 40, np.uint8)                  # dark road
    frame[100:260, 100:300] = (200, 200, 200)                    # white van body
    if paint is not None:
        frame[100:260, 100:300] = paint                          # fully painted vehicle
    if lamp_colour is not None:
        frame[108:120, 130:170] = lamp_colour                    # lamp in beacon band
    return frame


def test_lamps_detected():
    red_blue = _scene((0, 0, 255))
    red_blue[108:120, 230:270] = (255, 60, 0)                    # blue lamp (BGR)
    ev = analyze_lights(red_blue, (100, 100, 300, 260))
    assert ev.red and ev.blue and ev.score == 1.0


def test_red_paint_is_not_a_lamp():
    ev = analyze_lights(_scene(paint=(0, 0, 230)), (100, 100, 300, 260))
    assert not ev.red


def test_colour_from_overlapping_vehicle_ignored():
    frame = _scene((0, 0, 255))
    other = (120, 60, 190, 125)                                  # box covering the lamp area
    assert not analyze_lights(frame, (100, 100, 300, 260), [other]).red


# ---------------------------------------------------------------- protocol
def test_protocol_format():
    assert emergency_command("east", 0.912) == "EMERGENCY|AMBULANCE|EAST|0.91"
    assert clear_command("WEST") == "CLEAR|AMBULANCE|WEST"


# ---------------------------------------------------------------- emergency manager
class FakeLink:
    def __init__(self, connected=True):
        self.connected = connected
        self.sent = []

    def send(self, line):
        self.sent.append(line)
        return True


class FakeMonitor:
    def __init__(self):
        self.visible = {}
        self.states = {d: SimpleNamespace(ended=False, last_audio=None) for d in cfg.DIRECTIONS}

    def ambulance_visible(self, direction, track_id):
        return self.visible.get(direction, False)


def _det(direction, t=0.0, track=1):
    return ConfirmedDetection(direction, track, 0.9, "truck", (0, 0, 1, 1), t)


def test_latch_sends_one_command():
    link, mon = FakeLink(), FakeMonitor()
    m = EmergencyManager(link, mon, log=lambda *_: None)
    for i in range(10):
        m.on_confirmed(_det("NORTH", i * 0.2), i * 0.2)
    assert [s for s in link.sent if s.startswith("EMERGENCY")] == ["EMERGENCY|AMBULANCE|NORTH|0.90"]


def test_fifo_and_clearance():
    link, mon = FakeLink(), FakeMonitor()
    m = EmergencyManager(link, mon, log=lambda *_: None)
    m.on_confirmed(_det("NORTH"), 0.0)
    m.on_confirmed(_det("EAST", 1.0), 1.0)
    assert m.active.direction == "NORTH" and [p.direction for p in m.pending] == ["EAST"]

    m.on_esp32_line("EVT|EMERGENCY_GREEN|NORTH|123", 14.0)
    mon.visible["NORTH"] = True
    m.update(14.0)
    m.update(20.0)
    assert m.active.direction == "NORTH"                        # still passing
    mon.visible["NORTH"] = False
    m.update(21.0)
    m.update(22.0)                                              # 1 s lost: keep
    mon.visible["NORTH"] = True
    m.update(22.5)                                              # seen again: reset
    mon.visible["NORTH"] = False
    m.update(23.0)
    m.update(25.9)
    assert m.active.direction == "NORTH"
    m.update(26.0)                                              # 3 s continuous absence
    assert "CLEAR|AMBULANCE|NORTH" in link.sent
    assert m.active.direction == "EAST"                         # next in queue
    assert m.history[0].clear_reason == "CLEARED"


def test_siren_keeps_emergency():
    link, mon = FakeLink(), FakeMonitor()
    m = EmergencyManager(link, mon, log=lambda *_: None)
    m.on_confirmed(_det("WEST"), 0.0)
    m.on_esp32_line("EVT|EMERGENCY_GREEN|WEST|1", 14.0)
    mon.states["WEST"].last_audio = 0.8                         # siren still loud
    for t in range(15, 30):
        m.update(float(t))
    assert m.active is not None


def test_timeout_is_only_failsafe():
    link, mon = FakeLink(), FakeMonitor()
    mon.visible["SOUTH"] = True
    m = EmergencyManager(link, mon, log=lambda *_: None)
    m.on_confirmed(_det("SOUTH"), 0.0)
    m.on_esp32_line("EVT|EMERGENCY_GREEN|SOUTH|1", 14.0)
    m.update(14.0 + cfg.EMERGENCY_MAX_GREEN_SECONDS - 1)
    assert m.active is not None
    m.update(14.0 + cfg.EMERGENCY_MAX_GREEN_SECONDS)
    assert m.history[-1].clear_reason == "TIMEOUT"


def test_resync_after_esp32_restart():
    link, mon = FakeLink(), FakeMonitor()
    m = EmergencyManager(link, mon, log=lambda *_: None)
    m.on_confirmed(_det("EAST"), 0.0)
    m.on_esp32_line("EVT|EMERGENCY_GREEN|EAST|1", 14.0)
    m.on_esp32_line("READY|GREENCORRIDOR|1.0", 20.0)           # ESP32 rebooted
    assert link.sent.count("EMERGENCY|AMBULANCE|EAST|0.90") == 2
    assert m.active.green_started_at is None                    # wait for new green
