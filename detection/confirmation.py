"""
3-consecutive-frame confirmation (one instance PER STREAM)
==========================================================

A tracked vehicle must reach emergency confidence >= 0.70 in
REQUIRED_FRAMES (3) CONSECUTIVE analysed frames of ITS OWN stream.

    0.72, 0.81, 0.89  -> confirmed
    0.91, 0.42, 0.78  -> NOT confirmed (the 0.42 resets the count)

"Relevant frame": a frame in which the vehicle was actually OBSERVED.
If the tracked vehicle is simply not observed in a frame (fully
occluded, blank/lost frame, missed by YOLO) that frame is not
relevant: it neither counts nor resets, for at most
CONFIRMATION_MAX_UNOBSERVED consecutive frames. An OBSERVED frame
below 0.70 always resets the count to 0.

Counters are kept per track inside each stream, and every stream has
its own StreamConfirmation object, so a SOUTH detection can never
add to the EAST count.
"""

from config import config as cfg


class StreamConfirmation:

    def __init__(self, direction):
        self.direction = direction
        self.counts = {}          # track_id -> consecutive qualifying frames
        self.unobserved = {}      # track_id -> consecutive frames not observed

    def update(self, tracks):
        """
        tracks: live tracks of this stream after the fusion step.
        Returns the track that has just reached REQUIRED_FRAMES, or None.
        """
        new_counts, new_unobserved = {}, {}
        confirmed = None
        for track in tracks:
            tid = track.track_id
            if not track.seen_this_frame:
                gap = self.unobserved.get(tid, 0) + 1
                if tid in self.counts and gap <= cfg.CONFIRMATION_MAX_UNOBSERVED:
                    new_counts[tid] = self.counts[tid]      # hold, do not count
                    new_unobserved[tid] = gap
                continue
            qualifies = track.emergency_confidence >= cfg.CONFIDENCE_THRESHOLD
            if qualifies:
                new_counts[track.track_id] = self.counts.get(track.track_id, 0) + 1
                if new_counts[track.track_id] >= cfg.REQUIRED_FRAMES:
                    if confirmed is None or (
                        track.emergency_confidence > confirmed.emergency_confidence
                    ):
                        confirmed = track
            # an observed non-qualifying frame resets that track to 0
        self.counts = new_counts
        self.unobserved = new_unobserved
        return confirmed

    @property
    def progress(self):
        """Best consecutive count in this stream (for the 'EAST = 2/3' log)."""
        return max(self.counts.values(), default=0)

    def reset(self):
        self.counts = {}
        self.unobserved = {}
