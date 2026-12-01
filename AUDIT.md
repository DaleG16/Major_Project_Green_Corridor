# Phase-1 audit of the original ZIP (before any change)

| # | Item | Finding |
|---|---|---|
| 1 | Structure | root scripts `main.py`, `run_green_corridor.py`, `integration_test.py`, `test_fusion.py`, `config.py`, `requirements .txt` (space in name); packages `detectors analyzer fusion audio identifier camera_manager models dashboard utils`; `Sumo_Project/`; empty `communication/`, `tracking/`, `visualization/draw_detections.py` |
| 2-3 | Active path / entry | `run_green_corridor.py` (also launched by the Streamlit dashboard): VisionDetector -> EmergencyVehicleAnalyzer -> FusionEngine -> YAMNet -> SUMO `request_priority()`. `main.py` only counted vehicles, one video after another |
| 4-5 | Model | `yolov8n.pt` = stock COCO, 80 classes, **no ambulance class**; ambulance seen as truck/bus/car, often < 0.70 (0.49, 0.40, 0.27 measured) |
| 6 | Detection | YOLO 0.45 -> car/bus/truck -> HSV red/blue in top 22 % of box -> visual score 0.3/0.35/0.35 -> fused 0.4 visual + 0.6 audio -> 3 frames; light analysis executed twice per box |
| 7 | Direction | stream name (correct idea) but audio hard-coded to NORTH (`output/ambulance_audio.wav`), other directions 0.0 -> only NORTH could ever trigger |
| 8-9 | Serial / ESP32 | none (no pyserial, no firmware, `communication/` empty) |
| 10 | SUMO/TraCI | imported by `run_green_corridor.py`; `traci` in requirements; 7 s safety timer, 30 s max green |
| 11 | Obsolete / duplicate | `identifier/` = copy of `analyzer.analyze`; YAMNet code duplicated in `audio/` and `integration_test.py`; `test_fusion.py`, old `main.py`, `Sumo_Project/` |
| 12 | Weaknesses (measured) | old visual stage: east.mp4 red car -> 15 consecutive false frames (would confirm); day ambulance video -> max 1 consecutive frame (missed); no tracking (3 "consecutive" frames could be 3 different cars); no latch/queue/clearance; overlapping boxes leak colour |

Changes made: see README.md (design) and reports/PERFORMANCE_REPORT.md (measured results).
Old code moved to `archive/`.
