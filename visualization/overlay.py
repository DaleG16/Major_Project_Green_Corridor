"""
Debug / demo display: 2x2 grid of the four approach cameras.

Shows per stream: tracked vehicles (YOLO class, YOLO confidence,
light score, emergency confidence), confirmation count, siren score,
and the global emergency/traffic status. Drawing only - no decisions.
"""

import cv2
import numpy as np

from config import config as cfg

_GREEN = (60, 200, 60)
_RED = (40, 40, 230)
_YELLOW = (0, 215, 255)
_WHITE = (255, 255, 255)


def _tile(state, width, active_direction, active_track):
    if state.last_frame is None:
        tile = np.zeros((int(width * 9 / 16), width, 3), np.uint8)
    else:
        frame = state.last_frame.copy()
        scale = width / frame.shape[1]
        for track in state.tracker.tracks:
            if not track.seen_this_frame:
                continue
            is_ambulance = state.direction == active_direction and track.track_id == active_track
            if is_ambulance or track.emergency_confidence >= cfg.CONFIDENCE_THRESHOLD:
                colour = _RED
            elif track.light_score > 0:
                colour = _YELLOW
            else:
                colour = _GREEN
            x1, y1, x2, y2 = track.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, max(2, int(2 / scale)))
            label = (
                f"#{track.track_id} {track.label} {getattr(track, 'vehicle_score', track.vehicle_confidence):.2f}"
                f" L{track.light_score:.1f} E{track.emergency_confidence:.2f}"
            )
            cv2.putText(frame, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45 / scale, colour, max(1, int(1 / scale)))
        tile = cv2.resize(frame, (width, int(frame.shape[0] * scale)))
        tile = cv2.resize(tile, (width, int(width * 9 / 16)))

    audio = "n/a" if state.last_audio is None else f"{state.last_audio:.2f}"
    count = min(state.confirmation.progress, cfg.REQUIRED_FRAMES)
    header = f"{state.direction}  confirm {count}/{cfg.REQUIRED_FRAMES}  siren {audio}"
    if state.ended:
        header += "  [ENDED]"
    colour = _RED if state.direction == active_direction else _WHITE
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(tile, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)
    return tile


def render_grid(monitor, manager, link, stream_time):
    width = cfg.WINDOW_TILE_WIDTH
    active = manager.active
    active_dir = active.direction if active else None
    active_track = active.track_id if active else None
    tiles = {d: _tile(monitor.states[d], width, active_dir, active_track) for d in monitor.states}
    blank = np.zeros_like(next(iter(tiles.values())))
    order = [d for d in cfg.DIRECTIONS]
    t = [tiles.get(d, blank) for d in order]
    grid = np.vstack([np.hstack(t[:2]), np.hstack(t[2:])])

    bar = np.zeros((34, grid.shape[1], 3), np.uint8)
    serial = f"ESP32 {link.port}" if link.connected else "ESP32 DRY-RUN"
    text = f"t={stream_time:6.1f}s | {manager.status_text} | {serial}"
    cv2.putText(bar, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                _RED if active else _GREEN, 2 if active else 1)
    return np.vstack([bar, grid])
