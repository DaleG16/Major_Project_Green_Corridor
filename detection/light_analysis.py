"""
Emergency-light (beacon) analysis for ONE detected vehicle
==========================================================

This is the visual evidence that separates an ambulance from an
ordinary car, because the YOLO model has no ambulance class.

It never uses "red/blue anywhere in the frame". Evidence must be:

  1. inside a YOLO vehicle box (vehicle context),
  2. in the BEACON BAND (upper part of the box, where roof bars and
     upper corner lamps are),
  3. from pixels that belong to THIS vehicle - pixels shared with any
     other vehicle box are masked out, and a colour blob that runs
     out of the box (same colour continues just outside it) is
     rejected. This targets the measured false positive in east.mp4
     where a red car behind a silver car leaked into the silver car's
     beacon band for 15 consecutive frames,
  4. bright AND saturated (lit lamp, not dull paint): HSV thresholds,
  5. a real connected blob after morphological opening (not noise),
  6. NOT paint: the same colour must not also cover the body band,
     and must not flood the whole beacon band,
  7. NOT background: the same colour must not be common in the
     background just left/right of the vehicle (measured false
     evidence in south.mp4: a blue construction hoarding behind a
     parked truck).

Temporal persistence is handled later by the tracker (a lamp must be
seen on the SAME tracked vehicle over several frames).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from config import config as cfg


@dataclass
class LightEvidence:
    red: bool = False
    blue: bool = False
    red_pixels: int = 0
    blue_pixels: int = 0

    @property
    def score(self):
        if self.red and self.blue:
            return cfg.LIGHT_SCORE_BOTH_COLOURS
        if self.blue:
            return cfg.LIGHT_SCORE_BLUE_ONLY
        if self.red:
            return cfg.LIGHT_SCORE_RED_ONLY
        return 0.0


_KERNEL = cv2.getStructuringElement(
    cv2.MORPH_RECT, (cfg.MORPH_KERNEL_SIZE, cfg.MORPH_KERNEL_SIZE)
)


def _clip_box(bbox, width, height):
    x1, y1, x2, y2 = bbox
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def _occlusion_mask(bbox, other_boxes, roi_shape):
    """255 = pixel visible (belongs to this vehicle), 0 = hidden."""
    visible = np.full(roi_shape, 255, dtype=np.uint8)
    if not cfg.OCCLUSION_MASKING:
        return visible
    x1, y1, x2, y2 = bbox
    for ox1, oy1, ox2, oy2 in other_boxes:
        # Overlap with ANY other vehicle box is ambiguous: a nearer
        # vehicle may hide ours, or a farther vehicle (e.g. a red car
        # behind a silver car) may show through the top of our box.
        # Either way those pixels are not trusted as OUR lamps.
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        if ix1 < ix2 and iy1 < iy2:
            visible[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = 0
    return visible


def _lamp_mask(hsv, hue_ranges):
    mask = None
    for h_lo, h_hi in hue_ranges:
        part = cv2.inRange(
            hsv,
            (h_lo, cfg.LAMP_MIN_SATURATION, cfg.LAMP_MIN_VALUE),
            (h_hi, 255, 255),
        )
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    return mask


def _has_lamp_blob(mask, roi_width, outside_mask=None, band_value=None):
    """
    True if the mask contains a connected blob that looks like a lamp:
      * big enough (width and pixel count),
      * not too big (a lamp is small compared to the beacon band;
        a red container side or a red roof is not),
      * a real light source: its brightest pixels (90th percentile of V)
        reach LAMP_PEAK_VALUE and stand out from the band's median
        brightness by LAMP_MIN_CONTRAST. Measured on the project videos:
        lamps peak at V 188-255 (median ~230) with ~110 contrast; the
        sunlit blue hoarding in south.mp4 peaked at V ~180 with ~34.
      * not continuing outside the vehicle box: a blob that touches the
        box border where the SAME colour continues just outside the box
        belongs to some other object.
    outside_mask: same colour mask of a thin strip just outside the
                  box, as dict {"top": row, "left": col, "right": col}
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    band_area = mask.shape[0] * mask.shape[1]
    min_width = cfg.LAMP_MIN_WIDTH_FRACTION * roi_width
    for i in range(1, count):   # 0 = background
        bx = stats[i, cv2.CC_STAT_LEFT]
        by = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if w < min_width or area < cfg.LAMP_MIN_PIXELS:
            continue
        if area > cfg.LAMP_MAX_BLOB_FRACTION * band_area:
            continue
        if band_value is not None:
            peak = np.percentile(band_value[labels == i], 90)
            if peak < cfg.LAMP_PEAK_VALUE or peak - np.median(band_value) < cfg.LAMP_MIN_CONTRAST:
                continue
        if outside_mask is not None and _continues_outside(
            labels == i, bx, by, w, h, mask.shape, outside_mask
        ):
            continue
        return True
    return False


def _continues_outside(blob, bx, by, w, h, shape, outside):
    """Does this blob touch the box edge where the colour continues outside?"""
    rows, cols = shape
    if by == 0 and outside.get("top") is not None:
        edge_cols = np.nonzero(blob[0])[0]
        if edge_cols.size and outside["top"][edge_cols].mean() > 0.3:
            return True
    for side, col in (("left", 0), ("right", cols - 1)):
        touches = (bx == 0) if side == "left" else (bx + w == cols)
        if touches and outside.get(side) is not None:
            edge_rows = np.nonzero(blob[:, col])[0]
            if edge_rows.size and outside[side][edge_rows].mean() > 0.3:
                return True
    return False


def _coverage(mask, visible):
    visible_count = cv2.countNonZero(visible)
    if visible_count == 0:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(mask, visible)) / visible_count


def analyze_lights(frame, bbox, other_boxes=()):
    """
    frame       : full BGR frame
    bbox        : (x1, y1, x2, y2) of the vehicle being analysed
    other_boxes : boxes of the other vehicles in the same frame
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = _clip_box(bbox, width, height)
    box_w, box_h = x2 - x1, y2 - y1
    if box_w < 12 or box_h < 12:
        return LightEvidence()

    # YOLO boxes often stop just BELOW a thin roof light bar (measured
    # on the WhatsApp test video: box top y=341, light bar at y~312).
    # The analysed region is therefore extended upward a little.
    # Pixels of other vehicles in that extension are masked below.
    ry1 = max(0, y1 - int(cfg.BEACON_EXTEND_UP * box_h))
    offset = y1 - ry1
    roi = frame[ry1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    visible = _occlusion_mask((x1, ry1, x2, y2), other_boxes, (roi_h, roi_w))

    band_top = int(box_h * cfg.BEACON_BAND_TOP)          # 0 = top of region
    band_bottom = max(band_top + 1, offset + int(box_h * cfg.BEACON_BAND_BOTTOM))
    body_top = offset + int(box_h * cfg.BODY_BAND_TOP)
    body_bottom = max(body_top + 1, offset + int(box_h * cfg.BODY_BAND_BOTTOM))

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    band_hsv, band_vis = hsv[band_top:band_bottom], visible[band_top:band_bottom]
    body_hsv, body_vis = hsv[body_top:body_bottom], visible[body_top:body_bottom]

    # Most of the beacon band hidden by a nearer vehicle -> no verdict.
    if cv2.countNonZero(band_vis) < 0.25 * band_vis.size:
        return LightEvidence()

    strip = cfg.OUTSIDE_STRIP_PIXELS

    def outside_strips(hue_ranges):
        """Same-colour fraction in thin strips just outside the box."""
        result = {"top": None, "left": None, "right": None}
        if ry1 - strip >= 0:
            top = cv2.cvtColor(frame[ry1 - strip:ry1, x1:x2], cv2.COLOR_BGR2HSV)
            result["top"] = (_lamp_mask(top, hue_ranges) > 0).mean(axis=0)
        rows = slice(ry1 + band_top, ry1 + band_bottom)
        if x1 - strip >= 0:
            left = cv2.cvtColor(frame[rows, x1 - strip:x1], cv2.COLOR_BGR2HSV)
            result["left"] = (_lamp_mask(left, hue_ranges) > 0).mean(axis=1)
        if x2 + strip <= width:
            right = cv2.cvtColor(frame[rows, x2:x2 + strip], cv2.COLOR_BGR2HSV)
            result["right"] = (_lamp_mask(right, hue_ranges) > 0).mean(axis=1)
        return result

    # Background context: strips left and right of the beacon band,
    # with every vehicle box masked out. If the lamp colour is common in
    # that background (blue hoarding, sky, a red wall), a same-coloured
    # blob in our band is background showing through, not a lamp.
    ctx_w = max(4, int(box_w * cfg.CONTEXT_STRIP_FRACTION))
    ctx_rows = (ry1 + band_top, ry1 + band_bottom)
    all_boxes = list(other_boxes) + [(x1, y1, x2, y2)]
    context_regions = []
    for cx1, cx2 in ((max(0, x1 - ctx_w), x1), (x2, min(width, x2 + ctx_w))):
        if cx2 - cx1 < 2:
            continue
        region = frame[ctx_rows[0]:ctx_rows[1], cx1:cx2]
        vis = _occlusion_mask((cx1, ctx_rows[0], cx2, ctx_rows[1]), all_boxes, region.shape[:2])
        context_regions.append((cv2.cvtColor(region, cv2.COLOR_BGR2HSV), vis))

    def context_coverage(hue_ranges):
        total = hit = 0
        for region_hsv, vis in context_regions:
            total += cv2.countNonZero(vis)
            hit += cv2.countNonZero(cv2.bitwise_and(_lamp_mask(region_hsv, hue_ranges), vis))
        return hit / total if total else 0.0

    evidence = LightEvidence()
    for colour, hue_ranges in (
        ("red", cfg.RED_HUE_RANGES),
        ("blue", (cfg.BLUE_HUE_RANGE,)),
    ):
        band_mask = _lamp_mask(band_hsv, hue_ranges)
        band_mask = cv2.bitwise_and(band_mask, band_vis)
        band_mask = cv2.morphologyEx(band_mask, cv2.MORPH_OPEN, _KERNEL)

        band_cov = _coverage(band_mask, band_vis)
        body_cov = _coverage(_lamp_mask(body_hsv, hue_ranges), body_vis)

        is_paint = not (
            body_cov < cfg.PAINT_BODY_MAX_COVERAGE
            or band_cov > body_cov * cfg.PAINT_BAND_TO_BODY_RATIO
        )
        floods_band = band_cov > cfg.LAMP_MAX_BAND_COVERAGE
        found = (
            band_cov > 0
            and not is_paint
            and not floods_band
            and context_coverage(hue_ranges) <= cfg.CONTEXT_MAX_COVERAGE
            and _has_lamp_blob(band_mask, roi_w, outside_strips(hue_ranges), band_hsv[..., 2])
        )
        setattr(evidence, colour, found)
        setattr(evidence, f"{colour}_pixels", cv2.countNonZero(band_mask))

    return evidence
