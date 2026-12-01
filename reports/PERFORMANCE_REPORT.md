# GreenCorridor — Performance Report

Every number in this report comes from a result file in `reports/results/`, produced by the scripts in `tools/` and `tests/`. Nothing is estimated or invented.

**Where each result comes from:**

| Label | Meaning |
|---|---|
| **SW-TESTED** | Measured by running the Python code on the project videos (development machine: 2-core cloud CPU, no GPU) |
| **FW-TESTED (PC)** | The real ESP32 state machine (`traffic_logic.h`) compiled and run on a PC with a simulated or real-time clock |
| **EMULATOR** | `main.py` talking through pyserial to that state machine running as an ESP32 emulator on a pseudo-serial port |
| **NOT TESTED / HW REQUIRED** | Needs the physical ESP32, LEDs, OLED and USB cable, or YAMNet |

> **Audio caveat.** YAMNet could not be downloaded in the development environment (tfhub.dev is blocked there). **All detection results below are vision-only.** The per-stream siren code is implemented, and its decision logic is unit-tested with injected scores. To get the audio-enabled numbers, run `python tools/evaluate_detection.py` and `python tools/scenario_tests.py` (without `--no-audio`) on the laptop.

---

## 1. Test data

| Video | Content | Ambulance? | Resolution / fps / length | Audio track |
|---|---|---|---|---|
| `north.mp4` | night, ambulance with red+blue beacons, followed by a car | **yes** | 848×478, 50 fps, 11.5 s | yes |
| `WhatsApp Video …mp4` | day, ambulance with roof bar in a traffic jam | **yes** | 480×720, 24 fps, 10.0 s | yes |
| `east.mp4` | highway, several **red cars** | no | 848×478, 50 fps, 20.1 s | yes |
| `south.mp4` | highway, trucks, blue construction hoarding | no | 768×432, 60 fps, 16.5 s | **no** |
| `west.mp4` | city junction, **red Land Rover**, bus | no | 1920×1080, 24 fps, 18.1 s | yes |

That is **5 videos: 2 positive and 3 negative.** Thresholds were tuned on these same videos, and **no held-out set exists**. The results show the method works on these clips. They are **not** a general accuracy estimate.

Two derived clips were also used:

- **`ambulance_long_then_clear.mp4`**: `north.mp4` twice (ambulance visible for 0–23 s), then 20 s of `east.mp4`. Made by `tools/make_test_scenarios.py`.
- **Synthetic perturbations**: blur, shrink, occluder, dropped frames and darkening, applied by `tools/scenario_tests.py`.

---

## 2. Model facts (SW-TESTED)

- `yolov8n.pt`: 80 COCO classes. **No ambulance class** (`has_ambulance_class = False`, checked by code).
- The ambulance was labelled `bus`, `truck` or `car` depending on the frame. At the confirmation moment it was `bus` at night and `truck` in the day video.

---

## 3. Detection performance — video level (SW-TESTED, vision-only)

Source: `results/detection_5fps.json`, `results/detection_2fps.json`, `results/baseline_old_detector.json`

### 3.1 New pipeline

At 5 analysed frames/s per stream:

| Video | Ambulance | Analysed frames | Frames with beacon evidence | Confirmed | Time to confirm | Emergency conf. |
|---|---|---|---|---|---|---|
| north | yes | 58 | 35 | **yes** | 3.2 s | 0.91 |
| WhatsApp (day) | yes | 51 | 45 | **yes** | 1.0 s | 0.79 |
| east (red cars) | no | 101 | **0** | no | – | – |
| south (hoarding) | no | 83 | **0** | no | – | – |
| west (red SUV) | no | 91 | **0** | no | – | – |

**Result: TP 2, FP 0, FN 0, TN 3. Precision 1.0, recall 1.0, F1 1.0, over 5 videos.**

This is system-level, per-video evaluation on the tuning set. It is not model-level, frame-level evaluation. The confirmation snapshots in `figures/direction_*_*.jpg` show that the confirmed box is the ambulance in both positive videos.

At **2 analysed frames/s**, the result is the same (TP 2, FP 0), but confirmation is slower: north 8.0 s, day video 2.0 s.

### 3.2 Before vs after (same videos, visual stage)

The old visual stage is `archive/old_pipeline`: YOLO at 0.45 on every frame, the old top-band colour check, and "any candidate" with 3 consecutive frames.

| Video | Ambulance | OLD: frames flagged | OLD: longest run | OLD: would confirm | NEW: confirms |
|---|---|---|---|---|---|
| north | yes | 130 / 574 | 15 | yes | yes |
| WhatsApp (day) | yes | 3 / 240 | **1** | **no (missed)** | **yes** |
| east | no | 24 / 1004 | **15** | **yes (false positive)** | no |
| south | no | 0 / 991 | 0 | no | no |
| west | no | 0 / 433 | 0 | no | no |

**Measured difference on these 5 videos:**

- The old visual stage missed the daytime ambulance and falsely confirmed the red car in `east.mp4`.
- The new pipeline confirmed both ambulances and none of the negatives.
- The old full system hid the east false positive only because its audio score was hard-coded to NORTH. For the same reason it could never trigger for SOUTH, EAST or WEST.

**Why the refinement changed these outcomes** (each change was prompted by a case seen in these videos):

| Change | Case that prompted it |
|---|---|
| Ignore pixels shared with other vehicle boxes, and reject blobs that continue outside the box | east false positive: a red car behind a silver car |
| Extend the beacon search 30 % above the YOLO box | day video: the box stopped under the light bar |
| Lamp brightness and contrast test, background-colour test | south: blue hoarding produced 41 frames of false evidence before the fix |
| Red-only lamps weighted 0.5 | north: a car's high-mounted brake light reached emergency conf 0.76 |
| Tracker with centre fallback | confirmation now refers to one physical vehicle |

---

## 4. Direction identification (SW-TESTED)

Source: `results/scenarios.json` → `direction_tests`

Each ambulance video was placed on each approach in turn, with the three normal videos on the other approaches. **The program was not told where the ambulance was.**

| Ambulance video | Expected | Detected | False directions | Confirm time | EMERGENCY commands | Result |
|---|---|---|---|---|---|---|
| night | NORTH | NORTH | none | 3.2 s | 1 | Correct |
| night | SOUTH | SOUTH | none | 3.2 s | 1 | Correct |
| night | EAST | EAST | none | 3.2 s | 1 | Correct |
| night | WEST | WEST | none | 3.2 s | 1 | Correct |
| day | NORTH | NORTH | none | 1.0 s | 1 | Correct |
| day | SOUTH | SOUTH | none | 1.0 s | 1 | Correct |
| day | EAST | EAST | none | 1.0 s | 1 | Correct |
| day | WEST | WEST | none | 1.0 s | 1 | Correct |

**8 of 8 correct.** The confirmation time does not depend on the slot, because each stream has independent state.

**No-ambulance run** (south, east, west, south on the four approaches): **0 confirmations, 0 commands.**

---

## 5. Confirmation, latch and repeated detections (SW-TESTED + unit tests)

- **3-frame rule:** 20 pytest cases pass, including `0.72/0.81/0.89 → confirmed`, `0.91/0.42/0.78 → not confirmed`, independent streams, and different vehicles not adding up.
- **Latch:** after confirmation, the ambulance kept qualifying in **30 more analysed frames (night)** and **34 (day)**, and **exactly one EMERGENCY command** was sent per run (§4 table).

---

## 6. Emergency timing on the controller (FW-TESTED on PC)

Source: `results/firmware_test_results.json`. **68/68 checks passed.** The safety invariant "never more than one direction non-red" was checked every 10 ms in all tests.

**Spec example** (SOUTH green with 15 s left, ambulance NORTH; times in ms of the simulated clock):

| Event | ms | Δ from command |
|---|---|---|
| EMERGENCY received, **SOUTH YELLOW** | 68 000 | 0 |
| SOUTH RED → ALL RED | 80 000 | **12.000 s** |
| **NORTH GREEN** (others RED) | 82 000 | 14.000 s |
| still NORTH GREEN, no CLEAR yet | 140 000 | 72 s (**no fixed 12 s green**) |
| CLEAR received | 143 000 | |
| **SOUTH GREEN restored, 15 000 ms remaining** | 149 000 | complete 2 s + yellow 3 s + all-red 1 s |

**Each direction** (NORTH green at the time of the emergency):

| Emergency direction | Detection → green |
|---|---|
| NORTH (already green) | **0 s, no yellow** |
| SOUTH | 14.0 s |
| EAST | 14.0 s |
| WEST | 14.0 s |

**Other checks that passed:**

- Already-green case restores the remaining 20 s.
- FIFO order NORTH → WEST.
- A duplicate EMERGENCY is ignored.
- CLEAR during the yellow completes the 12 s safely, then skips the green.
- An emergency during the normal all-red gap uses only the 2 s gap.
- 180 s failsafe fires only without CLEAR.
- **18/18 malformed commands** were rejected with no state change.

---

## 7. Serial link

| Test | Result | Level |
|---|---|---|
| 200 × PING/PONG, laptop ↔ emulator over pseudo-terminal | 0 lost; RTT median 0.023 ms, max 0.76 ms | EMULATOR — **not representative of USB** |
| Malformed lines (7 types incl. a 200-character line) | all answered `ERR\|…`, still alive after | EMULATOR |
| Wrong / missing port | DRY-RUN, no exception | SW-TESTED (`disconnect_test.json`) |
| ESP32 "unplugged" mid-run (emulator killed) | write error caught → DRY-RUN, 5 sends not delivered, no exception; reconnect OK | EMULATOR |
| USB round-trip latency to the real ESP32 | **NOT TESTED — HW REQUIRED:** `python tools/serial_latency_test.py --port COMx` | |

---

## 8. End-to-end run (EMULATOR, real-time)

Source: `results/integration_emulator.json`

- **Setup:** EAST = `ambulance_long_then_clear.mp4`; NORTH/SOUTH/WEST = south, west, east videos. Real-time pacing on the 2-core machine, vision-only.

| Step | Time |
|---|---|
| Confirmed EAST (stream time) | 10.74 s ¹ |
| EMERGENCY sent → ACK and EVT yellow logged by Python | ≤ 1 processing cycle (0.73 s here ²) |
| NORTH YELLOW → ALL RED (emulator clock) | **12.000 s** |
| ALL RED → EAST GREEN | **2.000 s** |
| Clearance: EAST camera had no ambulance at green start ³ → CLEARING → 3.0 s → CLEAR | 3.0 s |
| COMPLETE → RETURN_TO_NORMAL → NORTH green restored (saved state) | 2.0 s + 3 s + 1 s |

- **Notes on this run:**
  - ¹ In real time, this 2-core CPU managed only about 1 analysed frame/s per stream across four streams. Confirmation came in the clip's second pass, versus 3.2 s offline at 5 fps.
  - ² Python checks the port once per processing loop, so this is loop time, not USB latency.
  - ³ Because confirmation was late, the ambulance part of the clip had already ended when the green started.

---

## 9. Ambulance clearance (SW-TESTED)

Source: `results/scenarios.json` → `clearance`

Setup: NORTH = long clip (ambulance visible 0–23.0 s), other approaches normal. Offline at 5 fps, dry-run with the 14 s transition assumed.

| Time | Event |
|---|---|
| 3.2 s | confirmed NORTH |
| 17.4 s | emergency GREEN starts; ambulance still visible |
| 17.8 s | not seen → absence timer |
| 18.4 s | **seen again → reset** (temporary loss did not end the emergency) |
| 21.2 s | not seen → 21.6 s **seen again → reset** |
| 22.8 s | not seen (ambulance leaves the clip at 23.0 s) |
| **26.0 s** | **CLEARED** (3.2 s after the last sighting) → CLEAR |

- **Emergency green length was 8.6 s here.** It is set by the ambulance, not by a fixed timer.
- **Limit:** "passed" means the ambulance is no longer visible or audible in its approach camera for 3 s. It does not mean it was seen crossing the stop line.

---

## 10. Multiple ambulances (SW-TESTED)

Source: `results/scenarios.json` → `two_ambulances`

Setup: NORTH = long clip, WEST = day ambulance video.

| Event | Time |
|---|---|
| WEST confirmed (first) | 1.0 s → active |
| NORTH confirmed | 3.2 s → **pending** (did not interrupt WEST) |
| WEST ended (stream end) | 15.2 s → NORTH activated |
| NORTH green (assumed) | 29.4 s |
| NORTH cleared | 32.6 s (CLEARED) |

- **Served order: WEST, NORTH, which is first-detected-first-served.**
- Commands: `EMERGENCY WEST`, `EMERGENCY NORTH` (queued on the ESP32), then `EMERGENCY NORTH` resent at activation. The ESP32 answers the resend with `DUPLICATE` (FW-TESTED).

---

## 11. Robustness / edge cases (SW-TESTED, synthetic perturbations, vision-only)

Source: `results/scenarios.json` → `robustness`

| Perturbation | night amb. | day amb. | south | east (red cars) | west (red SUV) |
|---|---|---|---|---|---|
| motion blur (15 px) | ✔ 3.0 s | ✔ 1.4 s | ✔ no FP | ✔ no FP | ✔ no FP |
| distant (frame shrunk to 50 %) | ✔ 3.0 s | ✔ 1.4 s | ✔ | ✔ | ✔ |
| moving occluder (25 % width bar) | ✔ 3.6 s | ✔ 1.0 s | ✔ | ✔ | ✔ |
| every 3rd frame lost | ✔ 3.2 s | ✔ 1.2 s | ✔ | ✔ | ✔ |
| **darker (×0.6 exposure)** | **✘ missed** | **✘ missed** | ✔ | ✔ | ✔ |

- **23 of 25 correct overall; 0 false positives in 15 negative runs.**
- **Honest finding:** a 40 % darker exposure pushes the lamps below the absolute brightness thresholds, and both ambulances were missed. This is a known limitation; a relative lamp threshold is future work.
- The "frame lost" case works because a frame where the vehicle is not observed is treated as not relevant (it holds the count for 1 frame). **With the stricter version, which reset on any missed frame, both ambulances were missed under this perturbation.** That run was measured first, and it is why the rule was changed.

**Not tested** (no footage available):

- a real occlusion of an ambulance by a bus
- a real distant ambulance
- an ambulance without lit beacons
- police or fire vehicles

---

## 12. Waiting time: static fixed timer vs GreenCorridor (FW-TESTED on PC, model study)

Source: `results/waiting_time_raw.json`, `results/waiting_time_summary.json`, `figures/waiting_time_*.png`

**Method:**

- Both systems run the **real `traffic_logic.h`**.
- An ambulance arrives at every whole second of the 116 s normal cycle, on each of the 4 approaches (464 arrivals). 364 of them arrive on red or yellow; arrivals on its own green wait 0 in both systems.
- *Static:* the ambulance waits for its normal green.
- *GreenCorridor:* `EMERGENCY` is sent after a detection latency L, and the wait ends when its light turns green.
- L = 1 s is the day-video confirmation time at 5 fps. L = 2 s is the same at 2 fps. L = 8 s is the slowest measured case (night video at 2 fps).

This is a **timing model of the controller, not a field traffic measurement.** It ignores queues and vehicle dynamics.

| L | Static: mean / median / max | GreenCorridor: mean / median / max | Arrivals where GreenCorridor was slower |
|---|---|---|---|
| 1 s | 46.0 / 46 / 91 s | **14.0 / 15 / 15 s** | 56 of 364 (by up to 13 s) |
| 2 s | 46.0 / 46 / 91 s | **15.0 / 16 / 16 s** | 56 of 364 |
| 8 s | 46.0 / 46 / 91 s | **20.2 / 22 / 22 s** | 56 of 364 |

![mean waiting](figures/waiting_time_mean.png)
![south waiting](figures/waiting_time_south.png)

**Observed:**

- In this model, the mean wait for arrivals on red is lower with GreenCorridor at every tested latency, and the worst case falls from 91 s to 15–22 s.
- **In 56 of 364 cases GreenCorridor was slower.** These are arrivals when the ambulance's own green was only a few seconds away: the mandatory 12 s emergency yellow plus the 2 s all-red takes longer than simply waiting.
- This is a real trade-off of the specified 12 s yellow. See "imminent green" in the README's Future work.

---

## 13. Processing speed (SW-TESTED, 2-core CPU, no GPU)

| Measure | Value |
|---|---|
| YOLOv8n, one batch of 4 frames (640 px) | 0.56 s |
| Light analysis, 21 boxes | 0.027 s |
| Offline per analysed frame (1 stream) | 0.10–0.21 s |
| Real-time, 4 streams | ≈1 analysed frame/s per stream on this machine |

A typical laptop CPU (4+ cores) or any CUDA GPU will be faster. Re-measure with `tools/evaluate_detection.py` (the `seconds_per_analysed_frame` field).

---

## 14. Status summary

| Item | Status |
|---|---|
| Four streams, independent state, direction from the source stream | **SW-TESTED** (8/8) |
| 0.70 threshold + 3 consecutive frames | **SW-TESTED** + unit tests |
| Latch / no command spam | **SW-TESTED** |
| FIFO for two ambulances | **SW-TESTED**, FW-TESTED (PC) |
| Clearance with temporary loss | **SW-TESTED** (derived clip) |
| 12 s yellow, all-red, variable green, restore saved state | **FW-TESTED (PC)**, EMULATOR |
| Already-green edge case | **FW-TESTED (PC)** |
| Malformed commands | **FW-TESTED (PC)**, EMULATOR |
| ESP32 disconnect / reconnect handling | EMULATOR |
| Waiting-time comparison | **FW-TESTED (PC) model** |
| YAMNet siren scores per stream | **NOT TESTED here — run on the laptop** |
| Firmware build with the ESP32 core, GPIO, LEDs, OLED, USB latency | **REQUIRES PHYSICAL HARDWARE VALIDATION** (sketch compiled on the PC against stub headers only) |
| Real junction / real traffic | **NOT TESTED** |

## 15. How to reproduce

```
python -m pytest tests -q
g++ -std=c++11 -I esp32/greencorridor_esp32 tests/firmware/test_traffic_logic.cpp -o t && ./t
python tools/evaluate_detection.py --no-audio --json reports/results/detection_5fps.json
python tools/baseline_old_detector.py
python tools/make_test_scenarios.py
python tools/scenario_tests.py --no-audio
python tools/integration_test.py            # Linux/macOS + g++
python tools/disconnect_test.py             # Linux/macOS + g++
g++ -std=c++11 -O2 -I esp32/greencorridor_esp32 tests/firmware/waiting_time_sim.cpp -o w && ./w 1000 2000 8000 > reports/results/waiting_time_raw.json
python tools/make_report_charts.py
# with the real ESP32:
python tools/serial_latency_test.py --port COM5 --json reports/results/serial_hw.json
```
