"""
Lightweight IoU tracker (one instance PER STREAM)
=================================================

Why: the old code picked "the best box of this frame" every frame,
so three consecutive frames could come from three DIFFERENT cars.
The tracker links boxes of the same vehicle across processed frames,
so persistence, smoothing and the 3-frame confirmation all refer to
one physical vehicle.

Association: greedy, best IoU first. If a laptop can only analyse
~1-2 frames per second per stream (measured on a 2-core CPU: 0.56 s
per 4-frame YOLO batch) a moving vehicle may not overlap its previous
box enough, so a centre-distance fallback is used: same vehicle if the
centre moved less than TRACK_MAX_CENTER_SHIFT box diagonals and the
box area changed by less than a factor TRACK_MAX_AREA_RATIO.
"""

from collections import deque
from dataclasses import dataclass, field

from config import config as cfg
from detection.detector import box_iou


@dataclass
class Track:
    track_id: int
    bbox: tuple
    label: str
    vehicle_confidence: float            # EMA of YOLO confidence
    light_history: deque = field(
        default_factory=lambda: deque(maxlen=cfg.TRACK_LIGHT_WINDOW)
    )
    # fine-tuned model only: emergency-class confidence per frame
    class_history: deque = field(
        default_factory=lambda: deque(maxlen=cfg.TRACK_LIGHT_WINDOW)
    )
    emergency_class: str = None          # last emergency class name seen
    hits: int = 1                        # frames this track was seen
    missed: int = 0                      # consecutive frames not seen
    seen_this_frame: bool = True
    last_seen_time: float = 0.0
    # filled by the fusion step every processed frame:
    emergency_confidence: float = 0.0
    last_light_red: bool = False
    last_light_blue: bool = False

    @property
    def light_score(self):
        """
        Persistence-weighted beacon score. Lamps flash, so evidence is
        intermittent; we take the strongest recent evidence, but only
        give full credit once it was seen in >= TRACK_LIGHT_MIN_HITS of
        the recent frames of THIS vehicle.
        """
        if not self.light_history:
            return 0.0
        hits = sum(1 for s in self.light_history if s > 0)
        if hits == 0:
            return 0.0
        persistence = min(1.0, hits / cfg.TRACK_LIGHT_MIN_HITS)
        return max(self.light_history) * persistence

    @property
    def class_score(self):
        """
        Emergency-class evidence of this vehicle (fine-tuned model):
        strongest 'ambulance'/'fire_truck'/'police' confidence in the
        recent frames, with the same persistence rule as the beacons,
        so one stray 'ambulance' box on one frame counts only half.
        """
        if not self.class_history:
            return 0.0
        hits = sum(1 for s in self.class_history if s > 0)
        if hits == 0:
            return 0.0
        persistence = min(1.0, hits / cfg.TRACK_LIGHT_MIN_HITS)
        return max(self.class_history) * persistence

    @property
    def vehicle_score(self):
        """Vehicle term of the fusion (see config EMERGENCY_CLASS_BASE_SCORE)."""
        cs = self.class_score
        if cs <= 0:
            return self.vehicle_confidence
        base = cfg.EMERGENCY_CLASS_BASE_SCORE
        return max(self.vehicle_confidence, base + (1.0 - base) * cs)


def _centre_closeness(a, b):
    """0 if not plausibly the same vehicle, else (0, 1): closer = higher."""
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    diag = max(((a[2] - a[0]) ** 2 + (a[3] - a[1]) ** 2) ** 0.5, 1.0)
    shift = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 / diag
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    ratio = max(area_a, area_b) / min(area_a, area_b)
    if shift > cfg.TRACK_MAX_CENTER_SHIFT or ratio > cfg.TRACK_MAX_AREA_RATIO:
        return 0.0
    return 1.0 - shift / cfg.TRACK_MAX_CENTER_SHIFT * 0.999


class IoUTracker:

    def __init__(self):
        self.tracks = []
        self._next_id = 1

    def update(self, detections, frame_time):
        """
        detections: list of (VehicleDetection, LightEvidence)
        Returns the list of live tracks.
        """
        for track in self.tracks:
            track.seen_this_frame = False

        # All (iou, track, detection) pairs, best first -> greedy match.
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, (det, _) in enumerate(detections):
                iou = box_iou(track.bbox, det.bbox)
                if iou >= cfg.TRACK_MATCH_IOU:
                    pairs.append((1.0 + iou, ti, di))          # IoU matches first
                else:
                    closeness = _centre_closeness(track.bbox, det.bbox)
                    if closeness > 0:
                        pairs.append((closeness, ti, di))      # fallback, < 1
        pairs.sort(reverse=True)

        used_tracks, used_dets = set(), set()
        alpha = cfg.TRACK_EMA_ALPHA
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            det, light = detections[di]
            track = self.tracks[ti]
            track.bbox = det.bbox
            track.label = det.label
            track.vehicle_confidence = (
                alpha * det.confidence + (1 - alpha) * track.vehicle_confidence
            )
            track.light_history.append(light.score)
            track.class_history.append(det.emergency_confidence)
            if det.emergency_class:
                track.emergency_class = det.emergency_class
            track.last_light_red, track.last_light_blue = light.red, light.blue
            track.hits += 1
            track.missed = 0
            track.seen_this_frame = True
            track.last_seen_time = frame_time

        # New tracks for unmatched detections.
        for di, (det, light) in enumerate(detections):
            if di in used_dets:
                continue
            track = Track(
                track_id=self._next_id,
                bbox=det.bbox,
                label=det.label,
                vehicle_confidence=det.confidence,
                last_seen_time=frame_time,
                emergency_class=det.emergency_class,
            )
            track.light_history.append(light.score)
            track.class_history.append(det.emergency_confidence)
            track.last_light_red, track.last_light_blue = light.red, light.blue
            self._next_id += 1
            self.tracks.append(track)

        # Age out unmatched tracks.
        for track in self.tracks:
            if not track.seen_this_frame:
                track.missed += 1
                track.light_history.append(0.0)
                track.class_history.append(0.0)
        self.tracks = [
            t for t in self.tracks if t.missed <= cfg.TRACK_MAX_MISSED_FRAMES
        ]
        return self.tracks

    def get(self, track_id):
        for track in self.tracks:
            if track.track_id == track_id:
                return track
        return None
