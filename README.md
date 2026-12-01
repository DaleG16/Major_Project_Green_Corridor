# GreenCorridor — Four-Direction Emergency Vehicle Priority

GreenCorridor watches the **four approaches of a junction** (NORTH, SOUTH, EAST, WEST). When an ambulance is confirmed in any one of them, it gives that approach priority on **real traffic lights driven by an ESP32**.

```
 north.mp4   south.mp4   east.mp4   west.mp4        (one input per approach)
     \           |          |          /
      YOLOv8n vehicles + beacon-light analysis + tracking   (per stream)
      + YAMNet siren score of the SAME stream's audio        (per stream)
                           |
      emergency confidence >= 0.70 for 3 consecutive frames
                           |
      confirmed emergency   ->   direction = the stream it came from
                           |
      Python EmergencyManager (latch, FIFO queue, clearance)
                           |
                 USB serial (115200 baud)
                           |
      ESP32 DevKit V1 -> 4 x (R/Y/G) traffic-light modules + 0.96" OLED
```

**Key facts (final design):**

| | |
|---|---|
| Hardware controller | **ESP32 DevKit V1 / ESP32-WROOM-32**, programmed with **Arduino IDE**. **Arduino UNO is NOT used.** |
| Link | Python on the laptop → **USB serial** → ESP32. **No Wi-Fi.** |
| SUMO / TraCI | **Not used.** Old files are in `archive/old_sumo/`; no active code imports `traci`, and `SUMO_HOME` is not needed. |
| Inputs | All **four streams are monitored** continuously, each with its own independent state. |
| Ambulance placement | You can put the ambulance in **any** of the four test videos. **The software determines the direction from the source stream.** No setting tells it the direction. |
| Confirmation | Confidence threshold **0.70** (on the combined emergency confidence) and **3 consecutive qualifying frames** |
| Emergency yellow | The direction that is currently GREEN goes **YELLOW for 12 s**, then RED. |
| Emergency green | The ambulance direction stays GREEN **until clearance** (not a fixed 12 s). **All other directions stay RED.** |
| Normal timers | **Suspended** during the emergency. **Normal traffic resumes** from the saved state after clearance. |
| Not implemented | Destination/turn prediction, Free-Left, medical priority |

---

## 1. Project structure

```
GreenCorridor/
├── main.py                              ← THE entry point
├── yolov8n.pt                           ← stock COCO YOLOv8n (fallback / training base)
├── requirements.txt                     ← Python dependencies
├── AUDIT.md                             ← Phase-1 audit of the original codebase
├── config/
│   ├── __init__.py                      ← safe fallback defaults for newer settings
│   └── config.py                        ← every threshold / timing / path
├── models/
│   └── emergency_yolov8n.pt             ← fine-tuned 6-class YOLOv8n (default)
├── detection/
│   ├── sources.py                       video file / webcam / RTSP → frames
│   ├── detector.py                      YOLOv8n (car/bus/truck/ambulance/fire_truck/police), batch of 4
│   ├── light_analysis.py                beacon (red/blue lamp) evidence per vehicle
│   ├── tracking.py                      IoU tracker, one per stream
│   ├── audio_siren.py                   YAMNet siren score, one timeline per stream
│   ├── fusion.py                        → emergency confidence 0..1
│   ├── confirmation.py                  3 consecutive frames, per stream
│   └── stream_monitor.py                runs the above for all 4 streams
├── controller/
│   ├── emergency.py                     latch, FIFO queue, clearance → commands
│   ├── serial_controller.py             pyserial link, auto-reconnect, dry-run
│   ├── protocol.py                      serial message format
│   └── live_status.py                   atomic JSON status writer for the dashboard
├── esp32/
│   ├── greencorridor_esp32/
│   │   ├── greencorridor_esp32.ino      Arduino IDE sketch (GPIO, OLED, serial)
│   │   ├── traffic_logic.h              traffic state machine (pure C++, tested on PC)
│   │   └── config_esp32.h               GPIO map + timings
│   └── led_pin_test/
│       └── led_pin_test.ino             12-LED wiring verification sketch
├── visualization/overlay.py             2×2 debug window
├── dashboard/dashboard.py               optional Streamlit UI → launches main.py
├── utils/file_manager.py                temp-file helper for dashboard uploads
├── tools/                               evaluation, training, & benchmark scripts (see §13)
├── tests/                               pytest + C++ firmware host tests & emulator
├── reports/
│   ├── PERFORMANCE_REPORT.md            measured software & emulator results
│   ├── emergency_yolov8n_metrics.json   fine-tuned model val/test metrics
│   ├── GreenCorridor_Presentation_Viva_Guide.pdf
│   ├── figures/                         detection snapshots & waiting-time charts
│   └── results/                         JSON outputs from tools/ & tests/
├── input/                               default 4-approach test videos
├── test_case_1/ & test_case_2/          additional 4-approach scenario video sets
└── archive/                             old SUMO + old pipeline (gitignored, not used)
```

## 2. Software and hardware stack

**Software:** Python 3.9–3.12, OpenCV, Ultralytics YOLOv8, TensorFlow + TF-Hub (YAMNet), imageio-ffmpeg, pyserial, and optionally Streamlit. **Firmware:** Arduino IDE with the ESP32 board package, Adafruit SSD1306 and Adafruit GFX.

**Hardware:** 1 × ESP32 DevKit V1 (ESP32-WROOM-32), 4 × 3-colour traffic-light modules (pins R, Y, G, GND), 1 × 0.96" 128×64 I²C SSD1306 OLED, 12 × 220 Ω resistors (3 spare), an 830-point breadboard, jumper wires and a USB cable.

## 3. YOLO model: fine-tuned emergency detector (with COCO fallback)

- **Default model:** `models/emergency_yolov8n.pt` — **YOLOv8-nano fine-tuned** for 60 epochs (on an NVIDIA GeForce RTX 3060 Laptop GPU, 178.1 min) via `tools/train_ambulance.py` on the Roboflow *"Indian emergency vehicles"* dataset (converted from OBB to axis-aligned boxes with `tools/prepare_ambulance_dataset.py`).
- **6 classes:** `car`, `bus`, `truck`, `ambulance`, `fire_truck`, `police` (emergency classes: `ambulance`, `fire_truck`, `police`).
- **Measured test-set performance** (`reports/emergency_yolov8n_metrics.json`):
  - **Overall (all 6 classes):** Precision **0.808**, Recall **0.717**, mAP@50 **0.790**, mAP@50-95 **0.511**
  - **`ambulance` class:** Precision **0.912**, Recall **0.858**, mAP@50 **0.938**, mAP@50-95 **0.671**
- **Fallback model:** `yolov8n.pt` (stock COCO, 80 classes, no `ambulance` class — ambulances are detected as `car`, `bus`, or `truck`). Used automatically if `models/emergency_yolov8n.pt` is missing.
- **Why fusion is still used:** Even with the fine-tuned `ambulance` class, the final **0.70** threshold is applied to the **combined emergency confidence** (§4) rather than raw YOLO confidence, and beacon-light evidence is still required so a misclassified ordinary van cannot trigger an emergency alone.

## 4. Detection pipeline and refinement

This is done **per stream, per analysed frame**:

1. **YOLO**, run on all 4 frames in one batch. Settings: `conf ≥ 0.25` (candidate gate only), classes `car`, `bus`, `truck`, `ambulance`, `fire_truck`, `police`, **per-class NMS** (`YOLO_AGNOSTIC_NMS = False`) followed by cross-class overlapping box merge (`YOLO_NMS_IOU = 0.50`, `DUPLICATE_BOX_IOU = 0.70`) so an `ambulance` box is not suppressed by a `car`/`truck` box of the same vehicle. Boxes smaller than 0.4 % of the frame are dropped, because beacon colours can't be resolved on them. For tracks matching an emergency class (`ambulance`, `fire_truck`, `police`), the vehicle score is boosted (`0.50 + 0.50 × class_score`, flicker-tolerant across recent frames).
2. **Beacon-light analysis** (`light_analysis.py`) on each vehicle box. The rule is never "red/blue anywhere":
   - Only the **beacon band** (upper 35 % of the box) is searched, **extended 30 % above the box**. Measured: YOLO boxes often stop just below the roof light bar.
   - Pixels shared with **any other vehicle box are ignored**. This fixes a measured false positive in `east.mp4`, where a red car behind a silver car leaked into the silver car's box.
   - A lamp must be **bright and saturated** in HSV, a **connected blob** after morphological opening, **small** (≤ 15 % of the band), **brighter than its surroundings** (90th-percentile V ≥ 190 and ≥ 50 above the band median), and **must not continue outside the box**.
   - **Paint check:** the same colour must not also cover the body band. **Background check:** the same colour must not be common just left/right of the vehicle. This comes from a measured case: a blue construction hoarding in `south.mp4`.
   - Score: red **and** blue = 1.0, blue only = 0.7, **red only = 0.5**. Red only is weak evidence because car brake lights at night look like it (measured in `north.mp4`).
3. **Tracking** (`tracking.py`): greedy IoU association with a centre-distance fallback. Persistence, smoothing and confirmation therefore refer to **one physical vehicle**, not "the best box of each frame". The light score of a track needs lamps in ≥ 2 of its last 8 frames, which tolerates flashing.
4. **Siren** (`audio_siren.py`): YAMNet runs on the **same stream's soundtrack**. It uses the last 1 s of audio up to the current video time and refreshes every 0.5 s. The score is the maximum over Siren / Ambulance (siren) / Police car (siren) / Fire engine / Emergency vehicle / Civil defense siren.
5. **Fusion** (`fusion.py`):
   - With audio: `0.20·vehicle + 0.35·light + 0.45·siren`
   - Without audio: `0.30·vehicle + 0.70·light`
   - A vehicle with no beacon evidence scores 0, so **a siren alone never makes a normal car an ambulance**.
6. **Confirmation** (`confirmation.py`): emergency confidence ≥ **0.70** in **3 consecutive analysed frames of the same track in the same stream**. `0.72, 0.81, 0.89` confirms; `0.91, 0.42, 0.78` does not.

**Audio note:** `south.mp4` has no soundtrack. That stream, or all streams if YAMNet can't load, automatically runs vision-only. The log states this at start-up.

## 5. Four streams and dynamic direction

`config/config.py`:

```python
CAMERA_STREAMS = {"NORTH": "input/north.mp4", "SOUTH": "input/south.mp4",
                  "EAST": "input/east.mp4",   "WEST": "input/west.mp4"}
```

This only says which input **is** which approach. It says nothing about where the ambulance is. To test another placement, just swap the files:

```
python main.py --east input/north.mp4 --north input/east.mp4
```

The confirmed detection carries the name of the stream it came from, and that name is the emergency direction. **Bounding-box coordinates are never used to decide direction.** Every stream has its own tracker, its own confirmation counter and its own audio timeline.

## 6. Emergency latch and multiple ambulances

- **Latch:** one confirmed emergency sends **one** `EMERGENCY` command. Later detections of the same ambulance send nothing. Missed frames never cancel it.
- **First-detected-first-served:** if another direction confirms while an emergency is active, it becomes **PENDING**. Both Python and the ESP32 keep it in a FIFO. It is served after the active one is cleared and never interrupts it. No medical severity, destination or importance is assumed.

## 7. Emergency timing model (ESP32 state machine)

`NORMAL_TRAFFIC → EMERGENCY_TRANSITION_YELLOW → EMERGENCY_ALL_RED → EMERGENCY_GREEN ⇄ EMERGENCY_CLEARANCE → EMERGENCY_COMPLETE → RETURN_TO_NORMAL → NORMAL_TRAFFIC`

**Example:** SOUTH is GREEN with 15 s left, and an ambulance is confirmed in NORTH. Sequence as measured by the firmware test:

| t | event |
|---|---|
| T0 | command received → **normal timers suspended**, SOUTH **YELLOW** immediately |
| T0+12 s | SOUTH **RED** → ALL RED (2 s safety gap) |
| T0+14 s | **NORTH GREEN**, SOUTH/EAST/WEST RED, held **until CLEAR** (no fixed length) |
| CLEAR | EMERGENCY COMPLETE (2 s) → NORTH yellow 3 s → all-red 1 s |
| after | **SOUTH GREEN restored with its saved 15 s**, then the normal cycle continues |

The same rule applies to every direction. Only the ambulance direction changes.

**Special cases:**

- **Ambulance direction already GREEN:** it stays GREEN, the others stay RED, and there is no yellow→green detour. After clearance, its interrupted green simply continues with its saved remaining time.
- **Emergency during the normal all-red gap:** there is no yellow; only the 2 s safety gap is used.
- **CLEAR arrives during the 12 s yellow:** the yellow still completes safely, then the ambulance green is skipped and normal traffic is restored.
- **Ambulance direction is in its normal yellow:** it is switched back to GREEN. No conflicting direction is non-red at that moment.

**Normal cycle:** single-direction phases N → E → S → W with green 25 s, yellow 3 s and all-red 1 s (116 s cycle). The old project had no valid four-direction cycle; the SUMO file used paired N/S–E/W 42 s phases. These values are in `config_esp32.h` and `config.py`.

**Restore policy:** the saved state is (cycle position, phase, remaining time). If the interrupted phase was GREEN, that direction gets its remaining green back (minimum 5 s). If it was yellow or all-red, the next direction's full green starts.

**Failsafe (not the normal end):** if no CLEAR arrives for 180 s, for example because the laptop or USB is lost, the ESP32 ends the emergency and reports `EVT|TIMEOUT`.

## 8. Ambulance clearance — how "passed" is decided

This is done in Python (`controller/emergency.py`):

1. Clearance is only evaluated **after emergency GREEN has really started**. The ESP32 reports `EVT|EMERGENCY_GREEN|<DIR>`. Without an ESP32, the configured 14 s transition is assumed.
2. At every analysed frame of the ambulance's **own** camera, it checks whether the confirmed track is still seen. It also accepts any vehicle there that still looks like an emergency vehicle (confidence ≥ 0.55), which covers track-ID loss after an occlusion. It also checks whether that stream's siren is still loud (> 0.30).
3. When neither is true, Python sends `CLEARING` and the OLED shows WAITING…. If this lasts **continuously for 3 s**, the ambulance counts as passed: Python sends `CLEAR`. If it is seen again within the 3 s, Python sends `PRESENT` and the timer restarts. **One or a few missed frames never end the emergency.**
4. If the camera stream ends during the emergency, the result is `CLEAR` with reason `STREAM_ENDED`. If 120 s pass, the result is `CLEAR` with reason `TIMEOUT`, which is a safety failsafe and is logged as such.

**Honest limit:** this detects that the ambulance has **left its approach camera's view and is no longer heard**. It does not see the stop line or the far side of the junction. Physical clearance depends on camera placement; see Limitations.

## 9. Serial protocol (115200 baud, `\n`-terminated)

| Laptop → ESP32 | meaning |
|---|---|
| `EMERGENCY\|AMBULANCE\|EAST\|0.91` | confirmed ambulance on EAST |
| `CLEARING\|AMBULANCE\|EAST` / `PRESENT\|AMBULANCE\|EAST` | clearance check started / cancelled (lights unchanged) |
| `CLEAR\|AMBULANCE\|EAST` | ambulance passed → end emergency |
| `PING`, `STATUS` | link test / state query |

| ESP32 → Laptop | |
|---|---|
| `READY\|GREENCORRIDOR\|1.0` | after boot |
| `ACK\|EMERGENCY\|EAST`, `ACK\|QUEUED\|WEST`, `ACK\|DUPLICATE\|EAST`, `ACK\|CLEAR\|EAST` | |
| `EVT\|EMERGENCY_YELLOW\|SOUTH\|<ms>`, `EVT\|EMERGENCY_GREEN\|EAST\|<ms>`, `EVT\|NORMAL\|NORTH\|<ms>` … | state changes |
| `ERR\|BAD_DIRECTION\|NORTHEAST`, `ERR\|BAD_CONFIDENCE\|1.5`, `ERR\|UNKNOWN_COMMAND\|…`, `ERR\|TOO_LONG\|…` | bad input, **no crash** |

The ESP32 validates the command type, event type (`AMBULANCE`), direction, confidence (0–1) and field count. Empty lines are ignored, lines over 71 characters are discarded, and lowercase and `\r\n` are accepted.

## 10. ESP32 setup (Arduino IDE)

1. Install **Arduino IDE 2.x**.
2. Go to **File → Preferences → Additional boards manager URLs** and add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`.
3. Open **Tools → Board → Boards Manager**, search for "esp32" and install **esp32 by Espressif Systems**.
4. Open **Library Manager** and install **Adafruit SSD1306** (accept **Adafruit GFX Library** when asked).
5. Open `esp32/greencorridor_esp32/greencorridor_esp32.ino`. The folder must keep the sketch name.
6. Select **Tools → Board → ESP32 Dev Module** and **Tools → Port → the ESP32 port**, then click **Upload**. If the upload stalls at "Connecting…", hold the **BOOT** button.
7. Open the Serial Monitor at 115200 and check that it shows `READY|GREENCORRIDOR|1.0`. Type `PING` and it should reply `PONG`.

### COM port (Windows)

- **Device Manager → Ports (COM & LPT)** lists the ESP32 as "Silicon Labs CP210x USB to UART Bridge (COMx)" or "USB-SERIAL CH340 (COMx)". If it doesn't appear, install the CP210x or CH340 driver.
- In **Arduino IDE → Tools → Port**, the port that appears when you plug in the ESP32 is the one.
- Set `ESP32_PORT = "COM5"` in `config/config.py`, or run `python main.py --port COM5`. `"AUTO"` tries to find a CP210x/CH340 port.
- **Close the Arduino Serial Monitor before running `main.py`**, because only one program can own the port.
- If the port is missing, wrong or unplugged, `main.py` keeps running in **DRY-RUN** mode: it logs every command and retries every 5 s.

## 11. GPIO map and wiring

The pins below match the breadboard wiring. They are set in `esp32/greencorridor_esp32/config_esp32.h`.

| Direction | RED | YELLOW | GREEN |
|---|---|---|---|
| NORTH | GPIO 4 | GPIO 5 | GPIO 13 |
| EAST | GPIO 14 | GPIO 16 | GPIO 17 |
| SOUTH | GPIO 18 | GPIO 19 | GPIO 25 |
| WEST | GPIO 26 | GPIO 27 | GPIO 32 |
| OLED | SDA → GPIO 21 | SCL/SCK → GPIO 22 | VDD → 3.3 V, GND → GND |

GPIO 5 and GPIO 14 give a short PWM burst at power-up, so the NORTH yellow or EAST red LED may blink once when the board starts. This is harmless. GPIO 0, 2, 12, 15, 1, 3, 6–11 and 34–39 are left free.

**Traffic-light module (4 pins: R, Y, G, GND):**

```
ESP32 GPIO ──[220 Ω]── module R   (same for Y and G)
ESP32 GND  ─────────── module GND
```

- **Why 220 Ω:** many of these modules already have SMD resistors on the board, and some don't. A 220 Ω series resistor on each colour pin is safe in both cases. Without an onboard resistor, (3.3 V − ~2.0 V)/220 Ω ≈ **6 mA** per LED, well under the ESP32 pin limit. With one, the LED is only slightly dimmer. That uses 12 resistors for the 12 signal lines, leaving 3 spare.
- Check your module: if it has a **VCC/common** pin instead of **GND** (common anode), set `LED_ACTIVE_HIGH = false` in `config_esp32.h`.
- **Never** connect a module pin directly to 5 V (VIN), and never power the modules from anything other than the ESP32 GPIO/GND.
- **All four module GNDs and the OLED GND go to ESP32 GND.**

**OLED (SSD1306 I²C):** VCC → **3V3**, GND → GND, SDA → **GPIO21**, SCL → **GPIO22**, address `0x3C` (some modules use `0x3D`; change `OLED_I2C_ADDRESS`).

**OLED screens:**

| State | OLED shows |
|---|---|
| Normal | `NORMAL TRAFFIC` / `SOUTH GREEN` / remaining seconds |
| Emergency transition | `EMERGENCY NORTH` / `SOUTH YELLOW` / **12…1** countdown |
| Emergency green | `EMERGENCY NORTH` / `AMBULANCE ACTIVE` (no countdown, because green is variable) |
| Clearance check | `WAITING...` |
| After clearance | `EMERGENCY` / `COMPLETE` |

A bottom line shows `N G S R E R W R` or `NEXT: EAST` when an ambulance is queued.

## 12. Install and run

```
pip install -r requirements.txt
python main.py                      # four videos from config, window + ESP32
python main.py --port COM5 --debug  # choose port, log every candidate
python main.py --no-audio           # vision only
python main.py --north 0            # live webcam 0 as NORTH (future: RTSP URLs)
python -m streamlit run dashboard/dashboard.py   # dashboard with live System Status
```

- Press **q** in the window to stop.
- Logs go to `output/logs/run_*.log`, and a per-run JSON with event times is saved next to them.
- **YAMNet** is downloaded from TF-Hub on the first run, so internet is needed once. For offline demos, download the model folder and set `YAMNET_MODEL_HANDLE` to its path.
- If `tensorflow_hub` fails with `No module named pkg_resources`, run `pip install "setuptools<81"`.
- If YAMNet fails with `contains neither 'saved_model.pb' nor 'saved_model.pbtxt'`, a download was cut off and left a broken cache folder. The program now deletes that folder and downloads again automatically. The cache is kept in `models/tfhub_cache/` instead of the Windows Temp folder. If it still fails, delete `models/tfhub_cache/` and the `%TEMP%\tfhub_modules` folder, then run again with internet.

**Dashboard:** `python -m streamlit run dashboard/dashboard.py`. Choose the four videos, or switch on "Use the project videos". Enter the COM port and press **Start analysis**. The terminal stays clean because `main.py` output goes to `output/logs/dashboard_console.txt`. **System Status** refreshes every second and shows:

- the 9-step workflow (model → YAMNet → ESP32 → monitoring → confirmed → yellow/all-red → green → clearance → normal)
- the four traffic lights as reported by the ESP32
- the emergency, with the vehicle, lights and siren parts of its confidence
- the waiting queue
- per-camera confirmation and siren bars
- a clean event timeline

**Stop** finishes safely: the ESP32 gets its CLEAR and returns to normal. Running `python main.py --quiet` also gives a short terminal output.

**Siren in the log:** `[SIREN] NORTH siren DETECTED by YAMNet: score=0.82 class='Ambulance (siren)'` when a stream starts hearing a siren. A summary line of all four YAMNet scores appears every 2 s. `[EMERGENCY CONFIRMED]` shows the vehicle, lights and siren parts of the score. During clearance, `[CLEARANCE] ... SIREN still heard - holding GREEN` means the green is being held because of the siren.

**Debug mode** (`--debug`, or `DEBUG = True`) logs the stream, YOLO class, confidence, bbox, light score, siren score, emergency confidence and the confirmation count. It also logs every serial line and ESP32 event. The window shows candidate status per box, the confirmation count, the siren score, the emergency status and the serial state.

## 13. Testing procedure

| What | Command | Needs |
|---|---|---|
| Python unit tests | `python -m pytest tests -q` | nothing |
| Firmware state machine (real `traffic_logic.h`) | `g++ -std=c++11 -I esp32/greencorridor_esp32 tests/firmware/test_traffic_logic.cpp -o t && ./t` | a C++ compiler |
| **YAMNet siren check (audio only, all 4 videos)** | `python tools/siren_check.py` | internet on first run |
| Detection per video | `python tools/evaluate_detection.py [--no-audio]` | |
| Direction / FIFO / robustness | `python tools/scenario_tests.py [--no-audio]` | |
| End-to-end with ESP32 emulator | `python tools/make_test_scenarios.py && python tools/integration_test.py` | Linux/macOS, g++ |
| Serial latency + malformed input | `python tools/serial_latency_test.py --port COM5` | **the real ESP32** |
| Waiting time | `g++ … tests/firmware/waiting_time_sim.cpp` + `python tools/make_report_charts.py` | |

**Hardware validation checklist (do it on the real board):**

1. `PING` returns `PONG`.
2. Each of the 12 LEDs lights in the normal cycle. Check the colours against the GPIO table.
3. The OLED shows NORMAL TRAFFIC with a countdown.
4. `EMERGENCY|AMBULANCE|EAST|0.9` from the Serial Monitor makes the current green go yellow for 12 s, then all red, then EAST green, which stays green.
5. `CLEAR|AMBULANCE|EAST` shows COMPLETE, then the saved state is restored.
6. Send garbage and check that `ERR|…` comes back and the lights are unaffected.
7. Run `tools/serial_latency_test.py`.
8. Run `main.py` with the four videos.
9. Unplug the USB during a run: Python must keep running in dry-run, and the ESP32 must hold emergency green until the 180 s failsafe.

## 14. Performance report

See **[reports/PERFORMANCE_REPORT.md](reports/PERFORMANCE_REPORT.md)**. It contains only measured numbers and states clearly what was tested in software, what was tested on the PC emulator, and what still **requires physical hardware validation**.

## 15. Limitations (honest)

- **Beacon requirement:** although `models/emergency_yolov8n.pt` detects `ambulance`, `fire_truck`, and `police` directly, recognition still requires lit beacon lights (`MIN_LIGHT_SCORE_REQUIRED`) by design so an ordinary white van cannot trigger a false emergency. An ambulance **without lit beacons** is not recognised. With vision-only (no audio), red-only lamps are not enough by design.
- **Small test set:** the detection thresholds were tuned and evaluated on the **same 5 videos** (2 with an ambulance). There is no held-out set, so the results show the method works on these clips. They are **not** an accuracy figure for real traffic. There is **no claim of 100 % accuracy**.
- **YAMNet was not run in the development sandbox** (TF-Hub download blocked there). The audio code path is implemented and unit-tested for its logic, but the **siren scores must be measured on your laptop** by re-running `tools/evaluate_detection.py` and `tools/scenario_tests.py` with audio enabled.
- **Clearance** means "left the approach camera and siren gone for 3 s". It is not stop-line tracking.
- **Test videos are shorter** (10–20 s) than confirmation + 12 s yellow + 2 s all-red. With the original clips, the emergency often ends as `STREAM_ENDED`. A longer derived clip is used to test clearance.
- **Speed:** measured on a 2-core cloud CPU at 0.56 s per 4-frame YOLO batch (≈1.8 analysed frames/s per stream). A normal laptop, or one with a GPU, is faster. Lower rates delay confirmation (measured 3.2 s at 5 fps vs 8.0 s at 2 fps on `north.mp4`).
- **The 12 s emergency yellow** is longer than a normal yellow. When the ambulance's own green was only a few seconds away, GreenCorridor can be slower than the fixed timer (measured in the waiting-time study).
- **Hardware** (GPIO, LEDs, OLED, USB timing) was **not** tested in this development environment. The sketch was compiled against stub headers and the state machine was tested on a PC. The real ESP32 build needs the checklist in §13.

## 16. Future work

- Expand training/evaluation with additional night, rain, and regional emergency-vehicle datasets (beyond the 60-epoch `emergency_yolov8n.pt` model).
- Stop-line / exit-zone clearance with a camera that sees the junction box.
- Streaming microphone input per approach for live deployments (`StreamAudio` already works causally).
- Held-out test videos with frame-level labels for precision/recall per frame.
- An "imminent green" rule: skip preemption if the ambulance's own green starts sooner than the transition would take.
