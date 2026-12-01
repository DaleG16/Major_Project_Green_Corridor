"""
Four-stream monitor
===================

Runs the complete detection pipeline on all four directions, with
completely independent state per direction:

  FrameSource -> YOLO (batched) -> light analysis (per box, occlusion
  aware) -> IoU tracker -> fusion (vehicle + light + THIS stream's
  siren) -> 3-frame confirmation

The DIRECTION of a confirmed emergency is simply the name of the
stream that produced it. Bounding-box coordinates are never used to
decide direction.
"""

from dataclasses import dataclass, field

from config import config as cfg
from detection.confirmation import StreamConfirmation
from detection.fusion import emergency_confidence
from detection.light_analysis import analyze_lights
from detection.tracking import IoUTracker


@dataclass
class ConfirmedDetection:
    direction: str
    track_id: int
    confidence: float
    label: str
    bbox: tuple
    stream_time: float
    vehicle_score: float = 0.0          # vehicle term of the fusion (YOLO + emergency class)
    light_score: float = 0.0            # beacon evidence of that vehicle
    siren_score: object = None          # YAMNet score of the stream (None = no audio)
    siren_label: object = None


@dataclass
class StreamState:
    direction: str
    tracker: IoUTracker = field(default_factory=IoUTracker)
    confirmation: StreamConfirmation = None
    last_frame: object = None
    last_time: float = 0.0
    last_audio: object = None         # None = no audio for this stream
    ended: bool = False
    frames_analysed: int = 0
    siren_on: bool = False            # last siren state (for edge logging)
    siren_label: object = None

    def __post_init__(self):
        if self.confirmation is None:
            self.confirmation = StreamConfirmation(self.direction)


class MultiStreamMonitor:

    def __init__(self, detector, sources, audio=None, log=print, debug=False):
        self.detector = detector
        self.sources = sources                    # direction -> FrameSource
        self.audio = audio or {}                  # direction -> StreamAudio
        self.log = log
        self.debug = debug
        self.states = {d: StreamState(d) for d in sources}
        self._last_siren_summary = -1e9

    def step(self, stream_time):
        """
        Analyse one frame per live stream at `stream_time`.
        Returns a list of ConfirmedDetection (0..4, one per stream max).
        """
        batch_dirs, batch_frames, batch_times = [], [], []
        for direction, source in self.sources.items():
            state = self.states[direction]
            if state.ended:
                continue
            frame, frame_time = source.read_at(stream_time)
            if frame is None:
                state.ended = True
                self.log(f"[STREAM] {direction} ended")
                continue
            batch_dirs.append(direction)
            batch_frames.append(frame)
            batch_times.append(frame_time)

        if not batch_frames:
            return []

        detections_per_stream = self.detector.detect_batch(batch_frames)
        confirmed = []
        for direction, frame, frame_time, detections in zip(
            batch_dirs, batch_frames, batch_times, detections_per_stream
        ):
            result = self._process_stream(direction, frame, frame_time, detections)
            if result is not None:
                confirmed.append(result)
        return confirmed

    def _process_stream(self, direction, frame, frame_time, detections):
        state = self.states[direction]
        state.last_frame = frame
        state.last_time = frame_time
        state.frames_analysed += 1

        boxes = [d.bbox for d in detections]
        with_lights = []
        for i, det in enumerate(detections):
            others = boxes[:i] + boxes[i + 1:]
            with_lights.append((det, analyze_lights(frame, det.bbox, others)))

        tracks = state.tracker.update(with_lights, frame_time)

        stream_audio = self.audio.get(direction)
        audio_score = stream_audio.score_at(frame_time) if stream_audio else None
        state.last_audio = audio_score
        self._log_siren_edge(state, stream_audio, audio_score, frame_time)

        for track in tracks:
            if track.seen_this_frame:
                track.emergency_confidence = emergency_confidence(
                    track.vehicle_score, track.light_score, audio_score
                )
            else:
                track.emergency_confidence = 0.0

        before = min(state.confirmation.progress, cfg.REQUIRED_FRAMES)
        confirmed = state.confirmation.update(tracks)

        if self.debug:
            for track in tracks:
                if track.seen_this_frame and (track.light_score > 0 or track.class_score > 0):
                    cls_txt = (f"{track.emergency_class}={track.class_score:.2f} "
                               if track.class_score > 0 else "")
                    self.log(
                        f"[DETECTION] {direction} t={frame_time:5.2f}s "
                        f"track={track.track_id} class={track.label} "
                        f"yolo={track.vehicle_confidence:.2f} {cls_txt}"
                        f"vehicle={track.vehicle_score:.2f} "
                        f"light={track.light_score:.2f} "
                        f"audio={'n/a' if audio_score is None else f'{audio_score:.2f}'} "
                        f"emergency={track.emergency_confidence:.2f} "
                        f"bbox={track.bbox}"
                    )
        progress = min(state.confirmation.progress, cfg.REQUIRED_FRAMES)
        if progress and progress != before:
            self.log(f"[CONFIRMATION] {direction} = {progress}/{cfg.REQUIRED_FRAMES}")

        if confirmed is None:
            return None
        return ConfirmedDetection(
            direction=direction,
            track_id=confirmed.track_id,
            confidence=confirmed.emergency_confidence,
            label=confirmed.label,
            bbox=confirmed.bbox,
            stream_time=frame_time,
            vehicle_score=confirmed.vehicle_score,
            light_score=confirmed.light_score,
            siren_score=audio_score,
            siren_label=state.siren_label,
        )

    # ------------------------------------------------------------------
    # YAMNet visibility in the log
    # ------------------------------------------------------------------
    def _log_siren_edge(self, state, stream_audio, score, frame_time):
        """Log when a stream starts / stops hearing a siren."""
        if score is None:
            return
        label = getattr(stream_audio, "last_label", None)
        on = score >= cfg.SIREN_DETECT_THRESHOLD
        if on and not state.siren_on:
            self.log(f"[SIREN] {state.direction} siren DETECTED by YAMNet: "
                     f"score={score:.2f} class='{label}' t={frame_time:.1f}s")
        elif state.siren_on and not on:
            self.log(f"[SIREN] {state.direction} siren no longer heard: "
                     f"score={score:.2f} t={frame_time:.1f}s")
        state.siren_on = on
        if on:
            state.siren_label = label

    def siren_summary(self, stream_time):
        """One line with every stream's current YAMNet score (rate-limited)."""
        if stream_time - self._last_siren_summary < cfg.SIREN_LOG_INTERVAL_SECONDS:
            return None
        if not any(s.last_audio is not None for s in self.states.values()):
            return None
        self._last_siren_summary = stream_time
        parts = []
        for d, s in self.states.items():
            value = "n/a" if s.last_audio is None else f"{s.last_audio:.2f}"
            parts.append(f"{d}={value}{'*' if s.siren_on else ''}")
        return "[SIREN] YAMNet scores  " + "  ".join(parts) + "   (* = siren heard)"

    # ------------------------------------------------------------------
    # Used by the clearance logic
    # ------------------------------------------------------------------

    def ambulance_visible(self, direction, track_id):
        """
        Is the confirmed ambulance still seen in its approach camera?
        True if its track was matched this frame, or if any vehicle in
        that stream currently looks like an emergency vehicle (covers the
        tracker losing the ID after an occlusion).
        """
        state = self.states.get(direction)
        if state is None or state.ended:
            return False
        track = state.tracker.get(track_id)
        if track is not None and track.seen_this_frame:
            return True
        return any(
            t.seen_this_frame
            and t.emergency_confidence >= cfg.CLEARANCE_REDETECT_CONFIDENCE
            for t in state.tracker.tracks
        )

    def all_ended(self):
        return all(s.ended for s in self.states.values())
