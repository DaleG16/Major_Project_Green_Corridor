"""
Frame sources
=============

One FrameSource per physical approach (NORTH/SOUTH/EAST/WEST).

The rest of the pipeline only calls `read_at(stream_time)` and never
knows whether frames come from a video file or a live camera, so a
future switch to live cameras does not touch the detection logic.
"""

import time

import cv2


class FrameSource:
    """Wraps cv2.VideoCapture for a file, webcam index or stream URL."""

    def __init__(self, direction, source):
        self.direction = direction
        self.source = source
        self.is_file = isinstance(source, str) and not source.lower().startswith(
            ("rtsp://", "http://", "https://")
        )
        self.capture = cv2.VideoCapture(source)
        self.opened = self.capture.isOpened()
        self.finished = not self.opened

        fps = self.capture.get(cv2.CAP_PROP_FPS) if self.opened else 0.0
        # Some webcams report 0 fps; fall back to 30 for timestamping.
        self.fps = fps if fps and fps > 1 else 30.0
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)) if self.opened else 0

        self._next_index = 0          # index of the next frame to be read
        self._live_start = None       # wall-clock origin for live sources
        self.last_frame = None
        self.last_time = 0.0

    @property
    def duration(self):
        if self.is_file and self.frame_count > 0:
            return self.frame_count / self.fps
        return None

    def read_at(self, stream_time):
        """
        Return (frame, frame_time) for the newest frame whose timestamp
        is <= stream_time. Intermediate frames are grabbed (cheap) but
        not decoded/analysed - this is the frame-skipping that keeps four
        streams in step with a fixed inference rate.

        Returns (None, None) when the source has ended.
        """
        if self.finished:
            return None, None

        if not self.is_file:
            # Live camera: whatever arrives now is "now".
            ok, frame = self.capture.read()
            if not ok:
                self.finished = True
                return None, None
            if self._live_start is None:
                self._live_start = time.monotonic()
            self.last_frame = frame
            self.last_time = time.monotonic() - self._live_start
            return frame, self.last_time

        target_index = int(stream_time * self.fps)
        if self.frame_count and target_index >= self.frame_count:
            self.finished = True
            return None, None

        # Skip frames up to the target (grab = no full decode).
        while self._next_index < target_index:
            if not self.capture.grab():
                self.finished = True
                return None, None
            self._next_index += 1

        ok, frame = self.capture.read()
        if not ok:
            self.finished = True
            return None, None
        frame_time = self._next_index / self.fps
        self._next_index += 1
        self.last_frame = frame
        self.last_time = frame_time
        return frame, frame_time

    def release(self):
        if self.capture is not None:
            self.capture.release()
        self.finished = True


def open_sources(stream_config):
    """
    Open every configured direction. Returns (sources, errors).
    A direction that cannot be opened is reported, not fatal.
    """
    sources, errors = {}, {}
    for direction, src in stream_config.items():
        source = FrameSource(direction, src)
        if not source.opened:
            errors[direction] = f"cannot open video/camera source: {src!r}"
            continue
        sources[direction] = source
    return sources, errors
