"""
GreenCorridor - central configuration
=====================================

EVERY tunable number used by the Python side lives in this file.
Other modules import from here; they must not hard-code thresholds.

The ESP32 firmware has its own matching constants in
esp32/greencorridor_esp32/config_esp32.h (timings, pins).
If you change a traffic timing here, change it there too.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# =====================================================================
# 1. INPUT STREAMS
# ---------------------------------------------------------------------
# This mapping only says WHICH INPUT REPRESENTS WHICH PHYSICAL
# APPROACH OF THE JUNCTION. It does NOT say where the ambulance is.
# The ambulance may be in any of these videos; the software finds it.
#
# A value may be:
#   - a video file path      "input/north.mp4"
#   - a webcam index         0, 1, 2 ...
#   - a network stream URL   "rtsp://..." / "http://..."
# =====================================================================

DIRECTIONS = ("NORTH", "SOUTH", "EAST", "WEST")

CAMERA_STREAMS = {
    "NORTH": "input/north.mp4",
    "SOUTH": "input/south.mp4",
    "EAST": "input/east.mp4",
    "WEST": "input/west.mp4",
}

# Optional: a separate audio file for a direction. None = use the
# soundtrack of that direction's own video (the normal case).
AUDIO_OVERRIDES = {
    "NORTH": None,
    "SOUTH": None,
    "EAST": None,
    "WEST": None,
}

# =====================================================================
# 2. YOLO VEHICLE DETECTOR
# ---------------------------------------------------------------------
# Default: our fine-tuned model models/emergency_yolov8n.pt (YOLOv8n,
# transfer learning from COCO on the Roboflow "Indian emergency
# vehicles" dataset, CC BY 4.0). Classes: car, bus, truck, ambulance,
# fire_truck, police. Trained with tools/train_ambulance.py.
# If that file is missing, the stock COCO model yolov8n.pt is used
# (no ambulance class; ambulance reported as car / bus / truck).
# =====================================================================

YOLO_MODEL_PATH = "models/emergency_yolov8n.pt"
YOLO_FALLBACK_MODEL_PATH = "yolov8n.pt"

# Class NAMES that can be an emergency vehicle. Names that the loaded
# model does not have are simply ignored (so the COCO model uses only
# car / bus / truck).
VEHICLE_CLASS_NAMES = ("car", "bus", "truck", "ambulance", "fire_truck", "police")

# Classes that ARE emergency vehicles (only in the fine-tuned model).
EMERGENCY_CLASS_NAMES = ("ambulance", "fire_truck", "police")

# A box of an emergency class raises the VEHICLE score used in the
# fusion: vehicle = max(yolo_conf, BASE + (1 - BASE) * class_score).
# class_score is the strongest emergency-class confidence of that
# track in its recent frames (flicker-tolerant, like the beacon score).
# Beacons are STILL required (MIN_LIGHT_SCORE_REQUIRED), so a wrong
# "ambulance" box on an ordinary van cannot trigger an emergency alone.
EMERGENCY_CLASS_BASE_SCORE = 0.50
EMERGENCY_CLASS_MIN_CONFIDENCE = 0.25

# Low "is it a vehicle at all" gate. Deliberately NOT 0.70:
# measured on the project videos, the stock model gives the ambulance
# 0.27 - 0.85 (e.g. truck 0.49, car 0.40). The 0.70 decision threshold
# is applied later to the combined EMERGENCY confidence.
YOLO_CANDIDATE_CONFIDENCE = 0.25

YOLO_IMAGE_SIZE = 640          # inference resolution (pixels)
YOLO_NMS_IOU = 0.50            # NMS IoU inside YOLO
# Per-class NMS inside YOLO, so an "ambulance" box is NOT removed by a
# more confident "car"/"truck" box of the same vehicle. The detector
# then merges boxes of different classes that overlap by more than
# YOLO_NMS_IOU into ONE vehicle and keeps the strongest emergency-class
# confidence of the group (= class-agnostic result + class evidence).
YOLO_AGNOSTIC_NMS = False

# After YOLO: merge near-identical boxes that survived NMS.
DUPLICATE_BOX_IOU = 0.70

# Ignore boxes smaller than this fraction of the frame area.
# Beacon colours cannot be resolved reliably on tiny, distant boxes.
MIN_BOX_AREA_FRACTION = 0.004

# =====================================================================
# 3. EMERGENCY-LIGHT (BEACON) ANALYSIS
# =====================================================================

BEACON_EXTEND_UP = 0.30        # also look 30 % of box height ABOVE the box
BEACON_BAND_TOP = 0.00         # beacon band starts at top of that region
BEACON_BAND_BOTTOM = 0.35      # ... and ends at 35 % of the box height
BODY_BAND_TOP = 0.45           # body reference band (paint check)
BODY_BAND_BOTTOM = 0.85

# A box pixel shared with ANY other vehicle box is ignored (it may
# belong to a nearer or a farther vehicle, not to this one).
OCCLUSION_MASKING = True

# HSV thresholds (OpenCV: H 0-179, S/V 0-255) for a LIT lamp.
RED_HUE_RANGES = ((0, 10), (170, 179))
BLUE_HUE_RANGE = (95, 135)
LAMP_MIN_SATURATION = 120
LAMP_MIN_VALUE = 170

MORPH_KERNEL_SIZE = 3

# A lamp blob must cover at least this fraction of the box width ...
LAMP_MIN_WIDTH_FRACTION = 0.06
# ... and at least this many pixels.
LAMP_MIN_PIXELS = 12
# Lamp blob must be a light source: bright peak and local contrast.
LAMP_PEAK_VALUE = 190
LAMP_MIN_CONTRAST = 50
# Paint rejection: colour must be much more concentrated in the
# beacon band than in the body band.
PAINT_BODY_MAX_COVERAGE = 0.02
PAINT_BAND_TO_BODY_RATIO = 2.5
# A single lamp blob may not exceed this fraction of the beacon band.
LAMP_MAX_BLOB_FRACTION = 0.15
# Thin strip checked just outside the box (blob continuing = other object).
OUTSIDE_STRIP_PIXELS = 4
# Background context strips beside the band (fraction of box width)
CONTEXT_STRIP_FRACTION = 0.25
CONTEXT_MAX_COVERAGE = 0.05
# A beacon band that is mostly one colour is paint/reflection, not a lamp.
LAMP_MAX_BAND_COVERAGE = 0.45

# Per-frame light score:
LIGHT_SCORE_BOTH_COLOURS = 1.0   # red AND blue lamps in the band
LIGHT_SCORE_BLUE_ONLY = 0.70     # blue lamps are rare on ordinary cars
# Red alone is weak: at night the high-mounted brake light / tail-light
# bar of an ordinary car sits exactly in the beacon band (measured in
# north.mp4: a white SUV reached emergency conf 0.76 on red alone).
# With 0.50, red-only can never reach 0.70 in vision-only mode; it
# needs a strong siren on that stream to qualify.
LIGHT_SCORE_RED_ONLY = 0.50

# =====================================================================
# 4. TRACKING (candidate association)
# =====================================================================

TRACK_MATCH_IOU = 0.25         # min IoU to continue an existing track
TRACK_MAX_CENTER_SHIFT = 0.6    # fallback: centre moved < 0.6 box diagonals
TRACK_MAX_AREA_RATIO = 2.0      # ... and area changed < 2x
TRACK_MAX_MISSED_FRAMES = 6    # processed frames a track may be missed
TRACK_EMA_ALPHA = 0.5          # smoothing for per-track scores
TRACK_LIGHT_WINDOW = 8         # frames of light history per track
TRACK_LIGHT_MIN_HITS = 2       # lamp must be seen in >= 2 of them

# =====================================================================
# 5. AUDIO - YAMNet siren detection (one independent timeline / stream)
# =====================================================================

AUDIO_ENABLED = True
# TF-Hub handle, or a local folder containing the downloaded SavedModel
# (use the folder for offline demos).
YAMNET_MODEL_HANDLE = "https://tfhub.dev/google/yamnet/1"
# TF-Hub download cache (inside the project, not in %TEMP%).
YAMNET_CACHE_DIR = "models/tfhub_cache"
AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SECONDS = 1.0     # audio analysed around each video time
AUDIO_HOP_SECONDS = 0.5        # re-score every 0.5 s of stream time
YAMNET_EMERGENCY_CLASSES = (
    "Siren",
    "Ambulance (siren)",
    "Police car (siren)",
    "Fire engine, fire truck (siren)",
    "Emergency vehicle",
    "Civil defense siren",
)
# If a stream has no audio track (e.g. south.mp4) or YAMNet cannot be
# loaded, that stream falls back to vision-only weights (section 6).
AUDIO_FALLBACK_TO_VISION = True
# A stream "hears a siren" when its YAMNet score is >= this value
# (used for the [SIREN] log lines, the display and clearance).
SIREN_DETECT_THRESHOLD = 0.30
# Print a one-line siren summary of all four streams every N seconds.
SIREN_LOG_INTERVAL_SECONDS = 2.0

# =====================================================================
# 6. FUSION -> EMERGENCY CONFIDENCE (0..1)
# ---------------------------------------------------------------------
# emergency_confidence =
#     W_VEHICLE * smoothed YOLO vehicle confidence
#   + W_LIGHT   * smoothed beacon-light score of THAT tracked vehicle
#   + W_AUDIO   * siren score of THAT stream's audio at that moment
#
# Lights are required: a siren alone never turns an ordinary car into
# an ambulance (0.20*0.9 + 0.45*1.0 = 0.63 < 0.70).
# =====================================================================

WEIGHT_VEHICLE = 0.20
WEIGHT_LIGHT = 0.35
WEIGHT_AUDIO = 0.45

# Vision-only weights (stream without audio, or audio disabled)
WEIGHT_VEHICLE_VISION_ONLY = 0.30
WEIGHT_LIGHT_VISION_ONLY = 0.70

MIN_LIGHT_SCORE_REQUIRED = 0.30    # track must show beacon evidence

# =====================================================================
# 7. CONFIRMATION
# =====================================================================

CONFIDENCE_THRESHOLD = 0.70        # emergency confidence to qualify
REQUIRED_FRAMES = 3                # consecutive qualifying frames
# A frame where the vehicle is not observed at all (occluded / frame
# lost) is not a relevant frame: it holds the count for at most this
# many frames. An observed frame below the threshold always resets.
CONFIRMATION_MAX_UNOBSERVED = 1

# =====================================================================
# 8. PROCESSING RATE (4 streams on one laptop CPU/GPU)
# =====================================================================

# Each stream is analysed this many times per second of stream time.
# Frames in between are skipped (grabbed, not analysed).
INFERENCE_FPS = 5.0
# True  = pace to the wall clock (live demo with ESP32)
# False = process video time as fast as possible (offline tests)
REALTIME_PACING = True

# =====================================================================
# 9. AMBULANCE CLEARANCE (Python decides when the ambulance passed)
# =====================================================================

# Emergency GREEN is NOT a fixed time. It lasts until clearance:
#   the confirmed ambulance track is no longer seen in its approach
#   camera AND that stream's siren score is below the clear threshold,
#   continuously for CLEARANCE_ABSENCE_SECONDS, measured only after the
#   emergency GREEN has started.
CLEARANCE_ABSENCE_SECONDS = 3.0
CLEARANCE_AUDIO_MAX = SIREN_DETECT_THRESHOLD   # siren still heard -> keep green
# A detection only counts as "ambulance still here" if it matches the
# confirmed track, or is any track with emergency conf >= this value.
CLEARANCE_REDETECT_CONFIDENCE = 0.55

# Used only when no ESP32 is connected (dry-run): the time Python
# assumes the ESP32 needs before emergency green starts.
ASSUMED_TRANSITION_SECONDS = 12.0 + 2.0

# When all videos have ended but an emergency is still running, keep the
# program (and the serial link) alive this long so the ESP32 can show the
# whole sequence: 12 s yellow -> all-red -> green -> 3 s clearance.
FINISH_EMERGENCY_AFTER_END_SECONDS = 40.0

# SAFETY FAILSAFE (not the normal end condition). Logged as TIMEOUT.
EMERGENCY_MAX_GREEN_SECONDS = 120.0

# =====================================================================
# 10. TRAFFIC TIMING (must match esp32/.../config_esp32.h)
# =====================================================================

NORMAL_GREEN_SECONDS = 25
NORMAL_YELLOW_SECONDS = 3
NORMAL_ALL_RED_SECONDS = 1
NORMAL_CYCLE_ORDER = ("NORTH", "EAST", "SOUTH", "WEST")

EMERGENCY_YELLOW_DURATION = 12     # current GREEN -> YELLOW for 12 s
EMERGENCY_ALL_RED_SECONDS = 2

# =====================================================================
# 11. SERIAL LINK TO ESP32
# =====================================================================

# Find the port in Windows Device Manager -> Ports (COM & LPT)
# ("Silicon Labs CP210x" or "USB-SERIAL CH340"), or Arduino IDE ->
# Tools -> Port. "AUTO" tries to find a CP210x/CH340/ESP32 port.
ESP32_PORT = "AUTO"
SERIAL_BAUD = 115200
SERIAL_TIMEOUT = 0.05
SERIAL_RECONNECT_SECONDS = 5.0
WAIT_FOR_NORMAL_SECONDS = 10.0     # after the last CLEAR, wait for EVT|NORMAL
ESP32_BOOT_WAIT_SECONDS = 4.5      # ESP32 resets when the port opens (+ lamp test)

# =====================================================================
# 12. DISPLAY / DEBUG / LOGGING
# =====================================================================

SHOW_WINDOW = True
WINDOW_TILE_WIDTH = 640
DEBUG = False                      # per-detection logging
LOG_DIR = "output/logs"
# Live status for the Streamlit dashboard (written by main.py)
LIVE_STATUS_FILE = "output/live_status.json"
LIVE_STATUS_INTERVAL_SECONDS = 0.5
LIVE_STATUS_MAX_EVENTS = 60
STOP_REQUEST_FILE = "output/stop_request"
# Annotated 2x2 camera view shown in the dashboard ("Live camera view")
LIVE_VIEW_FILE = "output/live_view.jpg"
LIVE_VIEW_INTERVAL_SECONDS = 0.5
