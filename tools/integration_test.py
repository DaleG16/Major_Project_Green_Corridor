"""
End-to-end integration test WITHOUT hardware (developer tool, Linux/macOS)
=========================================================================

    four videos -> main.py (real detection, real pyserial) -> pseudo
    serial port -> ESP32 EMULATOR (the real traffic_logic.h compiled
    for the PC, real-time clock)

This checks the complete software path and the serial protocol. It is
NOT a hardware test: USB timing, GPIO, LEDs and OLED need the real
ESP32 (see README "Hardware validation").

    python tools/integration_test.py                       # clearance scenario
    python tools/integration_test.py --ambulance-in NORTH
"""

import argparse
import json
import os
import subprocess
import sys
import time
import tty
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EMU_SRC = ROOT / "tests" / "firmware" / "esp32_emulator.cpp"
EMU_BIN = ROOT / "tests" / "firmware" / "esp32_emulator"


def build_emulator():
    if EMU_BIN.exists() and EMU_BIN.stat().st_mtime > EMU_SRC.stat().st_mtime:
        return
    subprocess.run(["g++", "-std=c++11", "-O2", "-I", str(ROOT / "esp32" / "greencorridor_esp32"),
                    str(EMU_SRC), "-o", str(EMU_BIN)], check=True)


def start_emulator():
    """ESP32 emulator on the master side; returns (process, slave_path, tap_lines)."""
    master, slave = os.openpty()
    tty.setraw(slave)
    slave_path = os.ttyname(slave)
    emu = subprocess.Popen([str(EMU_BIN)], stdin=master, stdout=master, close_fds=True)
    return emu, slave_path, master, slave


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ambulance-in", default="EAST", choices=["NORTH", "SOUTH", "EAST", "WEST"])
    ap.add_argument("--video", default="input/test_scenarios/ambulance_long_then_clear.mp4")
    ap.add_argument("--json", default="reports/results/integration_emulator.json")
    a = ap.parse_args()

    if not (ROOT / a.video).exists():
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_test_scenarios.py")], check=True)
    build_emulator()
    emu, port, master, slave = start_emulator()

    normal = ["input/south.mp4", "input/west.mp4", "input/east.mp4"]
    streams, k = {}, 0
    for d in ("NORTH", "SOUTH", "EAST", "WEST"):
        if d == a.ambulance_in:
            streams[d] = a.video
        else:
            streams[d] = normal[k]
            k += 1

    import main as app
    argv = ["--port", port, "--no-display", "--no-audio"]
    for d, v in streams.items():
        argv += [f"--{d.lower()}", v]
    t0 = time.time()
    code = app.run(app.parse_args(argv))
    wall = time.time() - t0
    emu.terminate()
    os.close(master)
    os.close(slave)

    log = sorted((ROOT / "output" / "logs").glob("run_*.log"))[-1]
    summary = json.loads(log.with_suffix(".json").read_text())
    timeline = [line.rstrip() for line in log.read_text().splitlines()
                if any(tag in line for tag in ("[EMERGENCY", "[SERIAL]", "[ESP32] EVT|EMERGENCY",
                                               "[ESP32] ACK", "[ESP32] EVT|NORMAL", "[ESP32] EVT|RETURN",
                                               "[CLEARANCE]", "[CONFIRMATION]", "[QUEUE]"))]
    result = {"exit_code": code, "wall_seconds": round(wall, 1), "streams": streams,
              "ambulance_placed_in": a.ambulance_in, "log_file": str(log.relative_to(ROOT)),
              "events": summary["events"], "timeline": timeline}
    Path(ROOT / a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / a.json).write_text(json.dumps(result, indent=2))
    print("\n".join(timeline))
    print(json.dumps(summary["events"], indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
