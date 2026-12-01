"""
Emergency manager (Python side)
===============================

Owns everything that happens AFTER a stream confirms an ambulance:

  * LATCH       - one confirmed emergency = one EMERGENCY command.
                  Further detections of the same ambulance do nothing.
                  Missing frames never cancel an active emergency.
  * FIFO QUEUE  - first-detected-first-served. A second direction that
                  confirms while another emergency is active becomes
                  PENDING; it never overwrites the active one.
  * CLEARANCE   - decides when the ambulance has passed (see below)
                  and sends CLEAR, then serves the next pending one.

How "ambulance passed" is decided (no fixed emergency green):
  1. Clearance is only evaluated after the emergency GREEN has really
     started (ESP32 reports EVT|EMERGENCY_GREEN|<DIR>; without an ESP32
     the configured transition time is assumed).
  2. Each analysed frame of the ambulance's OWN approach camera asks:
     is the confirmed ambulance (its track, or any vehicle that still
     looks like an emergency vehicle) visible?  Is that stream's siren
     still loud (score > CLEARANCE_AUDIO_MAX)?
  3. If NEITHER is true continuously for CLEARANCE_ABSENCE_SECONDS,
     the ambulance has left the approach camera -> passed -> CLEAR.
     One or a few missed frames only restart the absence timer.
  4. If the camera stream ends during emergency green, the system can
     no longer observe the approach -> CLEAR with reason STREAM_ENDED.
  5. SAFETY FAILSAFE only: EMERGENCY_MAX_GREEN_SECONDS -> CLEAR with
     reason TIMEOUT (logged as a failsafe, not as a clearance).

What this does NOT do (honest limitation): it does not see the stop
line or the far side of the junction. "Passed" means "no longer
visible/audible in its approach camera for 3 s after getting green".
"""

from collections import deque
from dataclasses import dataclass, field

from config import config as cfg
from controller.protocol import clear_command, emergency_command, presence_command


@dataclass
class EmergencyEvent:
    direction: str
    confidence: float
    track_id: int
    confirmed_at: float                 # stream time of confirmation
    command_sent_at: float = None
    esp32_ack_at: float = None
    green_started_at: float = None
    absence_started_at: float = None
    siren_hold: bool = False            # green held only because of the siren
    vehicle_score: float = 0.0          # parts of the confirmed confidence
    light_score: float = 0.0
    siren_score: object = None
    cleared_at: float = None
    clear_reason: str = None
    log: list = field(default_factory=list)


class EmergencyManager:

    def __init__(self, link, monitor, log=print):
        self.link = link                  # ESP32Link
        self.monitor = monitor            # MultiStreamMonitor
        self.log = log
        self.active = None
        self.pending = deque()
        self.history = []                 # finished EmergencyEvent objects

    # ------------------------------------------------------------------
    # Detection side
    # ------------------------------------------------------------------
    def on_confirmed(self, detection, now):
        d = detection.direction
        if self.active is not None and self.active.direction == d:
            # Latched: same direction already served. If the tracker lost
            # the original ID, follow the newly confirmed track instead.
            if detection.track_id != self.active.track_id:
                self.active.track_id = detection.track_id
            return
        if any(p.direction == d for p in self.pending):
            return                        # already waiting in the queue

        event = EmergencyEvent(d, detection.confidence, detection.track_id, now)
        event.vehicle_score = getattr(detection, "vehicle_score", 0.0)
        event.light_score = getattr(detection, "light_score", 0.0)
        event.siren_score = getattr(detection, "siren_score", None)
        siren = getattr(detection, "siren_score", None)
        siren_txt = "n/a (no audio)" if siren is None else (
            f"{siren:.2f}" + (f" '{detection.siren_label}'" if getattr(detection, "siren_label", None) else ""))
        self.log(
            f"[EMERGENCY CONFIRMED] direction={d} confidence={detection.confidence:.2f} "
            f"| vehicle={getattr(detection, 'vehicle_score', 0.0):.2f} "
            f"lights={getattr(detection, 'light_score', 0.0):.2f} siren={siren_txt} "
            f"| class={detection.label} t={now:.2f}s"
        )
        if self.active is None:
            self._activate(event, now)
        else:
            self.pending.append(event)
            self.log(f"[QUEUE] {d} PENDING behind active {self.active.direction} (first-detected-first-served)")
            # The ESP32 keeps its own FIFO copy too (ACK|QUEUED).
            self.link.send(emergency_command(d, detection.confidence))

    def _activate(self, event, now):
        self.active = event
        event.command_sent_at = now
        self.link.send(emergency_command(event.direction, event.confidence))

    # ------------------------------------------------------------------
    # ESP32 feedback
    # ------------------------------------------------------------------
    def on_esp32_line(self, line, now):
        parts = line.strip().split("|")
        kind = parts[0].upper() if parts else ""
        a = self.active
        if kind == "ACK" and len(parts) >= 3 and a and parts[2] == a.direction:
            if parts[1] in ("EMERGENCY", "DUPLICATE") and a.esp32_ack_at is None:
                a.esp32_ack_at = now
        elif kind == "EVT" and len(parts) >= 3:
            state, direction = parts[1], parts[2]
            if a and state == "EMERGENCY_GREEN" and direction == a.direction and a.green_started_at is None:
                a.green_started_at = now
                self.log(f"[EMERGENCY] {direction} GREEN started (ESP32) - clearance monitoring on")
            elif a and state == "TIMEOUT" and direction == a.direction:
                self._finish(now, "ESP32_TIMEOUT", send_clear=False)
        elif kind == "READY":
            self._resync(now, "ESP32 restarted")
        elif kind == "ERR":
            self.log(f"[ESP32] {line}")

    def _resync(self, now, reason):
        """
        The ESP32 rebooted (USB re-plugged / reset on port open) and is in
        NORMAL traffic again. Re-send the active and pending emergencies so
        the lights follow the Python state; the green start is taken again
        from the ESP32's new EVT|EMERGENCY_GREEN.
        """
        if self.active is None:
            return
        self.log(f"[SERIAL] {reason} during emergency - re-sending active/pending emergencies")
        a = self.active
        a.green_started_at = None
        a.absence_started_at = None
        a.command_sent_at = now
        self.link.send(emergency_command(a.direction, a.confidence))
        for p in self.pending:
            self.link.send(emergency_command(p.direction, p.confidence))

    # ------------------------------------------------------------------
    # Called once per processing step
    # ------------------------------------------------------------------
    def update(self, now):
        if getattr(self.link, "consume_reconnect", None) and self.link.consume_reconnect():
            self._resync(now, "ESP32 (re)connected")
        a = self.active
        if a is None:
            return

        if a.green_started_at is None and not self.link.connected:
            # Dry-run (no ESP32): assume the configured transition time.
            if now - a.command_sent_at >= cfg.ASSUMED_TRANSITION_SECONDS:
                a.green_started_at = now
                self.log(f"[EMERGENCY] {a.direction} GREEN assumed (no ESP32) - clearance monitoring on")
        if a.green_started_at is None:
            return                         # still YELLOW / ALL-RED

        state = self.monitor.states.get(a.direction)
        if state is None:
            self._finish(now, "STREAM_ENDED")
            return

        if state.ended:
            # The camera/video has ended: nothing can be seen or heard any
            # more, so the normal 3 s absence rule decides (green is kept
            # for 3 s, then CLEAR).
            visible, siren, audible = False, None, False
        else:
            visible = self.monitor.ambulance_visible(a.direction, a.track_id)
            siren = state.last_audio
            audible = siren is not None and siren > cfg.CLEARANCE_AUDIO_MAX

        siren_txt = "n/a" if siren is None else f"{siren:.2f}"
        if not visible and audible and not a.siren_hold:
            self.log(f"[CLEARANCE] {a.direction} ambulance out of view but SIREN still heard "
                     f"(YAMNet {siren_txt}) - holding GREEN")
        a.siren_hold = (not visible) and audible

        if visible or audible:
            if a.absence_started_at is not None:
                why = "seen again" if visible else f"siren heard again (YAMNet {siren_txt})"
                self.log(f"[CLEARANCE] {a.direction} ambulance {why} - absence timer reset")
                self.link.send(presence_command("PRESENT", a.direction))
            a.absence_started_at = None
        else:
            if a.absence_started_at is None:
                a.absence_started_at = now
                self.log(f"[CLEARANCE] {a.direction} ambulance not seen AND siren quiet "
                         f"(YAMNet {siren_txt}) - waiting {cfg.CLEARANCE_ABSENCE_SECONDS:.0f}s")
                self.link.send(presence_command("CLEARING", a.direction))
            elif now - a.absence_started_at >= cfg.CLEARANCE_ABSENCE_SECONDS:
                self._finish(now, "CLEARED")
                return

        if now - a.green_started_at >= cfg.EMERGENCY_MAX_GREEN_SECONDS:
            self._finish(now, "TIMEOUT")

    def _finish(self, now, reason, send_clear=True):
        a = self.active
        a.cleared_at, a.clear_reason = now, reason
        green = now - a.green_started_at if a.green_started_at is not None else 0.0
        self.log(f"[EMERGENCY COMPLETE] {a.direction} reason={reason} emergency_green={green:.1f}s")
        if send_clear:
            self.link.send(clear_command(a.direction))
        self.history.append(a)
        self.active = None
        while self.pending:
            nxt = self.pending.popleft()
            nxt_state = self.monitor.states.get(nxt.direction)
            if nxt_state is None or nxt_state.ended:
                # Its camera has ended (end of a test video): it can no
                # longer be observed, so remove it from the ESP32 queue.
                nxt.cleared_at, nxt.clear_reason = now, "STREAM_ENDED_WHILE_PENDING"
                self.log(f"[QUEUE] {nxt.direction} dropped: its stream ended while pending")
                self.link.send(clear_command(nxt.direction))
                self.history.append(nxt)
                continue
            self.log(f"[QUEUE] serving next pending emergency: {nxt.direction}")
            # The ESP32 already has it queued; resend so a restarted or
            # reconnected ESP32 still gets it (ESP32 answers DUPLICATE).
            self._activate(nxt, now)
            break

    def finish_all(self, now, reason="SHUTDOWN"):
        while self.active is not None:
            self._finish(now, reason)

    # ------------------------------------------------------------------
    @property
    def status_text(self):
        if self.active is None:
            return "NORMAL"
        a = self.active
        phase = "TRANSITION" if a.green_started_at is None else "GREEN/CLEARANCE"
        q = ",".join(p.direction for p in self.pending) or "-"
        return f"EMERGENCY {a.direction} {phase} | pending: {q}"
