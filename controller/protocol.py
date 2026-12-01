"""
Serial protocol between the laptop (Python) and the ESP32
=========================================================

All messages are ASCII lines terminated by '\\n', fields separated by '|'.

Laptop -> ESP32
---------------
EMERGENCY|AMBULANCE|<DIR>|<confidence>   confirmed ambulance, e.g.
                                         EMERGENCY|AMBULANCE|EAST|0.91
CLEAR|AMBULANCE|<DIR>                    Python decided the ambulance passed
CLEARING|AMBULANCE|<DIR>                 ambulance no longer seen; 3 s check
                                         running (OLED shows WAITING...)
PRESENT|AMBULANCE|<DIR>                  seen again during that check
PING                                     link check  -> PONG
STATUS                                   ask for the current state

<DIR> is one of NORTH SOUTH EAST WEST. <confidence> is 0.00 - 1.00.

ESP32 -> Laptop
---------------
READY|GREENCORRIDOR|<version>
ACK|EMERGENCY|<DIR>      emergency accepted, transition starts now
ACK|QUEUED|<DIR>         another emergency is active; this one waits (FIFO)
ACK|DUPLICATE|<DIR>      already active or already queued - ignored
ACK|CLEAR|<DIR>
ERR|<code>|<detail>      malformed / unknown / invalid command (no crash)
EVT|<state>|<DIR>|<ms>   state change, e.g. EVT|EMERGENCY_GREEN|NORTH|53012
PONG
STATE|...                reply to STATUS
"""

VALID_DIRECTIONS = ("NORTH", "SOUTH", "EAST", "WEST")


def emergency_command(direction, confidence):
    direction = direction.upper()
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"invalid direction {direction!r}")
    confidence = max(0.0, min(1.0, float(confidence)))
    return f"EMERGENCY|AMBULANCE|{direction}|{confidence:.2f}"


def clear_command(direction):
    direction = direction.upper()
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"invalid direction {direction!r}")
    return f"CLEAR|AMBULANCE|{direction}"


def presence_command(kind, direction):
    """kind = 'CLEARING' or 'PRESENT' (display/state hint, lights unchanged)."""
    direction = direction.upper()
    if kind not in ("CLEARING", "PRESENT") or direction not in VALID_DIRECTIONS:
        raise ValueError(f"invalid presence command {kind!r} {direction!r}")
    return f"{kind}|AMBULANCE|{direction}"


def parse_esp32_line(line):
    """Split an ESP32 line into (kind, fields). Unknown lines are kept as-is."""
    line = line.strip()
    if not line:
        return None, []
    parts = line.split("|")
    return parts[0].upper(), parts[1:]
