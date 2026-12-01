"""
Fusion: vehicle + beacon lights + siren  ->  emergency confidence
=================================================================

The 0.70 CONFIDENCE_THRESHOLD is applied to THIS combined score, not
to the raw YOLO score (the stock COCO model has no ambulance class and
rates the ambulance as car/bus/truck at 0.27-0.85 on our videos).

With audio (stream has a soundtrack and YAMNet is loaded):
    conf = 0.20 * vehicle + 0.35 * light + 0.45 * siren
Without audio (no soundtrack / YAMNet unavailable / disabled):
    conf = 0.30 * vehicle + 0.70 * light

Hard rule in both modes: the tracked vehicle must itself show beacon
evidence (light >= MIN_LIGHT_SCORE_REQUIRED). A siren heard on a
stream never turns an ordinary car of that stream into an ambulance.

Worked examples (with audio):
  ambulance: vehicle 0.50, light 1.0, siren 0.80 -> 0.10+0.35+0.36 = 0.81  qualifies
  red car  : vehicle 0.80, light 0.7, siren 0.00 -> 0.16+0.245+0   = 0.41  rejected
  siren only, no lamp on this car                -> light rule           rejected
"""

from config import config as cfg


def emergency_confidence(vehicle_conf, light_score, audio_score):
    """
    audio_score = None means "no audio available for this stream".
    Returns a value in 0..1.
    """
    if light_score < cfg.MIN_LIGHT_SCORE_REQUIRED:
        return 0.0

    if audio_score is None:
        score = (
            cfg.WEIGHT_VEHICLE_VISION_ONLY * vehicle_conf
            + cfg.WEIGHT_LIGHT_VISION_ONLY * light_score
        )
    else:
        score = (
            cfg.WEIGHT_VEHICLE * vehicle_conf
            + cfg.WEIGHT_LIGHT * light_score
            + cfg.WEIGHT_AUDIO * audio_score
        )
    return max(0.0, min(1.0, score))
