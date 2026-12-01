"""
Serial round-trip latency test (laptop <-> ESP32)
=================================================

Sends PING N times and measures the time until PONG arrives, then
sends malformed commands and checks the ESP32 answers with ERR and
keeps running.

    python tools/serial_latency_test.py --port COM5
    python tools/serial_latency_test.py --port COM5 --count 200 --json reports/results/serial_hw.json

Run it with the REAL ESP32 to get hardware numbers for the report.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def read_line(ser, timeout):
    end = time.perf_counter() + timeout
    buf = b""
    while time.perf_counter() < end:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf += chunk
            if b"\n" in buf:
                line, _ = buf.split(b"\n", 1)
                return line.decode("ascii", "replace").strip()
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--boot-wait", type=float, default=2.0)
    p.add_argument("--json", default=None)
    a = p.parse_args()

    import serial
    ser = serial.Serial(a.port, a.baud, timeout=0.01)
    time.sleep(a.boot_wait)
    ser.reset_input_buffer()

    rtts, lost = [], 0
    for _ in range(a.count):
        t0 = time.perf_counter()
        ser.write(b"PING\n")
        ser.flush()
        while True:
            line = read_line(ser, 1.0)
            if line is None:
                lost += 1
                break
            if line == "PONG":
                rtts.append((time.perf_counter() - t0) * 1000)
                break          # ignore EVT/LIGHTS lines in between

    malformed = ["HELLO", "EMERGENCY|AMBULANCE|NORTHEAST|0.9", "EMERGENCY|AMBULANCE|NORTH|7",
                 "EMERGENCY|CAR|NORTH|0.9", "CLEAR|AMBULANCE", "|||", "X" * 200]
    replies = {}
    for cmd in malformed:
        ser.write((cmd + "\n").encode())
        ser.flush()
        got = None
        for _ in range(20):
            line = read_line(ser, 0.5)
            if line and line.startswith("ERR|"):
                got = line
                break
        replies[cmd[:40]] = got
    ser.write(b"PING\n")
    alive = False
    for _ in range(20):
        if read_line(ser, 0.5) == "PONG":
            alive = True
            break
    ser.close()

    result = {
        "port": a.port,
        "pings": a.count,
        "lost": lost,
        "rtt_ms_mean": round(statistics.mean(rtts), 3) if rtts else None,
        "rtt_ms_median": round(statistics.median(rtts), 3) if rtts else None,
        "rtt_ms_p95": round(sorted(rtts)[int(0.95 * (len(rtts) - 1))], 3) if rtts else None,
        "rtt_ms_max": round(max(rtts), 3) if rtts else None,
        "malformed_replies": replies,
        "alive_after_malformed": alive,
    }
    print(json.dumps(result, indent=2))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(result, indent=2))
    return 0 if alive and not lost else 1


if __name__ == "__main__":
    sys.exit(main())
