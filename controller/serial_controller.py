"""
USB serial link to the ESP32
============================

Python on the laptop  --USB cable-->  ESP32 DevKit V1

Handles, without crashing the detection loop:
  * pyserial not installed
  * port not found / wrong COM port / ESP32 unplugged
  * write failure / read failure (ESP32 unplugged while running)

When the ESP32 is unavailable the link runs in DRY-RUN mode: every
command is still logged exactly as it would have been sent, and a
reconnect is attempted every SERIAL_RECONNECT_SECONDS.

Finding the COM port on Windows:
  * Device Manager -> Ports (COM & LPT) -> "Silicon Labs CP210x USB to
    UART Bridge (COM5)" or "USB-SERIAL CH340 (COM7)"
  * Arduino IDE -> Tools -> Port (the port that appears when the ESP32
    is plugged in)
"""

import time

from config import config as cfg

# USB vendor ids of the usual ESP32 DevKit USB-UART chips
_KNOWN_VIDS = {
    0x10C4: "Silicon Labs CP210x",
    0x1A86: "WCH CH340/CH9102",
    0x0403: "FTDI",
    0x303A: "Espressif native USB",
}


def find_esp32_port():
    """Return the first port that looks like an ESP32 USB-UART, or None."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    for port in list_ports.comports():
        if port.vid in _KNOWN_VIDS:
            return port.device
    return None


class ESP32Link:

    def __init__(self, port=cfg.ESP32_PORT, baud=cfg.SERIAL_BAUD, log=print, enabled=True):
        self.requested_port = port
        self.baud = baud
        self.log = log
        self.enabled = enabled
        self.serial = None
        self.port = None
        self._rx_buffer = b""
        self._last_attempt = -1e9
        self.reconnected = False     # set on every successful (re)connect
        self.sent = []               # (monotonic_time, line) - for reports
        self.received = []           # (monotonic_time, line)

    # ------------------------------------------------------------------
    @property
    def connected(self):
        return self.serial is not None

    def connect(self):
        """Try to open the port. Never raises."""
        self._last_attempt = time.monotonic()
        if not self.enabled:
            return False
        try:
            import serial
        except ImportError:
            self.log("[SERIAL] pyserial not installed (pip install pyserial) -> DRY-RUN")
            self.enabled = False
            return False

        port = self.requested_port
        if port is None or str(port).upper() == "AUTO":
            port = find_esp32_port()
            if port is None:
                self.log("[SERIAL] no ESP32 found (AUTO). Set ESP32_PORT in config/config.py -> DRY-RUN")
                return False
        try:
            # DTR/RTS are wired to the ESP32's EN (reset) and BOOT pins on
            # DevKit boards. Keep both released so that opening AND closing
            # the port does not reset the board or hold it in reset (which
            # switches every LED off when Python exits).
            ser = serial.Serial()
            ser.port = port
            ser.baudrate = self.baud
            ser.timeout = cfg.SERIAL_TIMEOUT
            ser.dtr = False
            ser.rts = False
            ser.open()
            self.serial = ser
            self.port = port
            # Some boards/drivers still reset on open; wait for boot.
            time.sleep(cfg.ESP32_BOOT_WAIT_SECONDS)
            self.serial.reset_input_buffer()
            self.reconnected = True
            self.log(f"[SERIAL] connected to ESP32 on {port} @ {self.baud}")
            return True
        except Exception as exc:   # noqa: BLE001 - SerialException, OSError, ValueError
            self.log(f"[SERIAL] cannot open {port}: {exc} -> DRY-RUN")
            self.serial = None
            return False

    def _maybe_reconnect(self):
        if self.enabled and not self.connected:
            if time.monotonic() - self._last_attempt >= cfg.SERIAL_RECONNECT_SECONDS:
                self.connect()

    def _drop(self, reason):
        self.log(f"[SERIAL] link lost ({reason}) -> DRY-RUN, will retry")
        try:
            self.serial.close()
        except Exception:   # noqa: BLE001
            pass
        self.serial = None

    # ------------------------------------------------------------------
    def send(self, line):
        """Send one command line. Returns True if written to the ESP32."""
        stamp = time.monotonic()
        self.sent.append((stamp, line))
        self._maybe_reconnect()
        if not self.connected:
            self.log(f"[SERIAL] (dry-run) {line}")
            return False
        try:
            self.serial.write((line + "\n").encode("ascii"))
            self.serial.flush()
            self.log(f"[SERIAL] -> {line}")
            return True
        except Exception as exc:   # noqa: BLE001
            self._drop(f"write error: {exc}")
            self.log(f"[SERIAL] (not delivered) {line}")
            return False

    def poll(self):
        """Return complete lines received from the ESP32 since last call."""
        self._maybe_reconnect()
        if not self.connected:
            return []
        try:
            waiting = self.serial.in_waiting
            if waiting:
                self._rx_buffer += self.serial.read(waiting)
        except Exception as exc:   # noqa: BLE001
            self._drop(f"read error: {exc}")
            return []
        lines = []
        while b"\n" in self._rx_buffer:
            raw, self._rx_buffer = self._rx_buffer.split(b"\n", 1)
            text = raw.decode("ascii", errors="replace").strip()
            if text:
                self.received.append((time.monotonic(), text))
                lines.append(text)
        return lines

    def consume_reconnect(self):
        """True once after each (re)connection - the ESP32 has rebooted."""
        flag, self.reconnected = self.reconnected, False
        return flag

    def close(self):
        if self.serial is not None:
            try:
                # Release DTR/RTS before closing so the ESP32 is not left
                # in reset: it keeps running the normal traffic cycle.
                self.serial.dtr = False
                self.serial.rts = False
                self.serial.close()
            except Exception:   # noqa: BLE001
                pass
        self.serial = None
