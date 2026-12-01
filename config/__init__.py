"""
Central configuration package. Use:  from config import config as cfg

Settings that were added in later updates get a safe default here, so an
older config/config.py (for example one where you only changed the COM
port) still works with newer main.py / dashboard files.
"""

from config import config as _cfg

_DEFAULTS = {
    # dashboard / live status
    "LIVE_STATUS_FILE": "output/live_status.json",
    "LIVE_STATUS_INTERVAL_SECONDS": 0.5,
    "LIVE_STATUS_MAX_EVENTS": 60,
    "STOP_REQUEST_FILE": "output/stop_request",
    "LIVE_VIEW_FILE": "output/live_view.jpg",
    "LIVE_VIEW_INTERVAL_SECONDS": 0.5,
    # run control
    "FINISH_EMERGENCY_AFTER_END_SECONDS": 40.0,
    "WAIT_FOR_NORMAL_SECONDS": 10.0,
    # siren / YAMNet
    "SIREN_DETECT_THRESHOLD": 0.30,
    "SIREN_LOG_INTERVAL_SECONDS": 2.0,
    "YAMNET_CACHE_DIR": "models/tfhub_cache",
}

for _name, _value in _DEFAULTS.items():
    if not hasattr(_cfg, _name):
        setattr(_cfg, _name, _value)
