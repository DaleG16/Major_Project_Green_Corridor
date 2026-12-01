"""
ESP32 disconnection handling test (developer tool, Linux/macOS).

1. wrong / missing port        -> link must fall back to DRY-RUN, no exception
2. ESP32 "unplugged" mid-run   -> emulator killed + pty closed while sending;
                                  send()/poll() must not raise, link -> DRY-RUN
3. reconnect                   -> a new emulator on a new pty; link.connect()

    python tools/disconnect_test.py
"""

import json
import os
import subprocess
import sys
import time
import tty
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import config as cfg                           # noqa: E402
from controller.serial_controller import ESP32Link         # noqa: E402

EMU = ROOT / "tests" / "firmware" / "esp32_emulator"


def emulator():
    master, slave = os.openpty()
    tty.setraw(slave)
    proc = subprocess.Popen([str(EMU)], stdin=master, stdout=master)
    return proc, master, slave, os.ttyname(slave)


def main():
    cfg.ESP32_BOOT_WAIT_SECONDS = 0.3
    cfg.SERIAL_RECONNECT_SECONDS = 0.0
    logs = []
    results = {}

    link = ESP32Link(port="/dev/does-not-exist", log=logs.append)
    ok = link.connect()
    delivered = link.send("EMERGENCY|AMBULANCE|EAST|0.90")
    results["wrong_port"] = {"connected": ok, "send_delivered": delivered, "raised": False}

    proc, master, slave, path = emulator()
    link = ESP32Link(port=path, log=logs.append)
    link.connect()
    link.send("PING")
    time.sleep(0.2)
    got = link.poll()
    before = {"connected": link.connected, "pong": "PONG" in got}

    proc.kill()
    proc.wait()
    os.close(master)
    os.close(slave)
    raised = False
    delivered = []
    try:
        for _ in range(5):
            delivered.append(link.send("EMERGENCY|AMBULANCE|NORTH|0.90"))
            link.poll()
            time.sleep(0.05)
    except Exception as exc:   # noqa: BLE001
        raised = repr(exc)
    results["unplugged_mid_run"] = {"before": before, "raised": raised,
                                    "connected_after": link.connected, "deliveries": delivered}

    proc, master, slave, path = emulator()
    link.requested_port = path
    reconnected = link.connect()
    link.send("PING")
    time.sleep(0.2)
    results["reconnect"] = {"connected": reconnected, "pong": "PONG" in link.poll()}
    proc.kill()
    os.close(master)
    os.close(slave)

    results["log"] = [line for line in logs if "SERIAL" in line]
    print(json.dumps(results, indent=2))
    out = ROOT / "reports" / "results" / "disconnect_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
