"""
YOLO vehicle detector
=====================

Model (config.YOLO_MODEL_PATH):
  * models/emergency_yolov8n.pt - our fine-tuned YOLOv8n with the
    classes car, bus, truck, ambulance, fire_truck, police (default)
  * yolov8n.pt - stock COCO model, NO ambulance class (fallback);
    an ambulance is then reported as 'car', 'bus' or 'truck'.

This module answers "where are the vehicles, how sure is YOLO that
each is a vehicle, and (fine-tuned model) how sure is it that it is an
emergency vehicle". The final decision still happens later (beacon
light analysis + siren + tracking + 3-frame confirmation).

Refinements over the old VisionDetector:
  * batch inference: the 4 direction frames go to YOLO in one call
  * class filter inside YOLO (vehicle classes only)
  * one box per vehicle: boxes of different classes that overlap
    (e.g. 'truck' 0.6 and 'ambulance' 0.4 on the same van) are merged,
    keeping the best box and the strongest emergency-class evidence
  * extra duplicate-box merge after NMS
  * minimum box size (distant specks cannot show beacon colours)
  * no printing / no light analysis inside the detector (the old code
    ran the light analysis twice per box)
"""

from dataclasses import dataclass
from pathlib import Path

from config import config as cfg


@dataclass
class VehicleDetection:
    label: str                 # YOLO class name: car / bus / truck / ambulance ...
    class_id: int
    confidence: float          # YOLO vehicle confidence
    bbox: tuple                # (x1, y1, x2, y2) in pixels
    emergency_class: str = None     # 'ambulance' / 'fire_truck' / 'police' or None
    emergency_confidence: float = 0.0   # YOLO confidence of that class

    @property
    def area(self):
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / float(area_a + area_b - inter)


def merge_duplicates(detections, iou_threshold):
    """
    Keep the most confident box of any group of overlapping boxes.
    The kept box inherits the strongest emergency-class evidence of
    the boxes merged into it (one physical vehicle = one detection).
    """
    kept = []
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        for k in kept:
            if box_iou(det.bbox, k.bbox) >= iou_threshold:
                if det.emergency_confidence > k.emergency_confidence:
                    k.emergency_class = det.emergency_class
                    k.emergency_confidence = det.emergency_confidence
                    k.label = det.label
                break
        else:
            kept.append(det)
    return kept


class VehicleDetector:

    def __init__(self, model_path=None):
        candidates = [model_path] if model_path else [
            cfg.YOLO_MODEL_PATH, getattr(cfg, "YOLO_FALLBACK_MODEL_PATH", None)]
        model_file = None
        for cand in candidates:
            if not cand:
                continue
            path = Path(cand)
            if not path.is_absolute():
                path = cfg.PROJECT_ROOT / path
            if path.exists():
                model_file = path
                break
        if model_file is None:
            raise FileNotFoundError(
                f"YOLO model not found (tried {', '.join(str(c) for c in candidates if c)}). "
                "Put models/emergency_yolov8n.pt or yolov8n.pt in the project folder."
            )
        self.model_file = model_file
        self.is_fallback = model_path is None and Path(cfg.YOLO_MODEL_PATH).name != model_file.name

        from ultralytics import YOLO   # imported late: slow import

        self.model = YOLO(str(model_file))
        self.class_names = dict(self.model.names)
        wanted = {n.lower() for n in cfg.VEHICLE_CLASS_NAMES}
        emergency = {n.lower() for n in cfg.EMERGENCY_CLASS_NAMES}
        self.class_ids = sorted(i for i, n in self.class_names.items() if n.lower() in wanted)
        self.emergency_ids = {i for i in self.class_ids if self.class_names[i].lower() in emergency}
        if not self.class_ids:
            raise ValueError(
                f"{model_file.name} has none of the vehicle classes {cfg.VEHICLE_CLASS_NAMES}. "
                "Check VEHICLE_CLASS_NAMES in config.py."
            )

    @property
    def has_ambulance_class(self):
        return any("ambulance" in n.lower() for n in self.class_names.values())

    @property
    def description(self):
        used = ", ".join(self.class_names[i] for i in self.class_ids)
        kind = ("fine-tuned emergency-vehicle model" if self.emergency_ids
                else "stock COCO model, no ambulance class")
        return f"{self.model_file.name} ({kind}; classes used: {used})"

    def detect_batch(self, frames):
        """
        frames: list of BGR images (one per direction).
        Returns a list (same order) of lists of VehicleDetection.
        """
        if not frames:
            return []

        results = self.model.predict(
            frames,
            conf=cfg.YOLO_CANDIDATE_CONFIDENCE,
            iou=cfg.YOLO_NMS_IOU,
            imgsz=cfg.YOLO_IMAGE_SIZE,
            classes=self.class_ids,
            agnostic_nms=cfg.YOLO_AGNOSTIC_NMS,
            verbose=False,
        )

        all_detections = []
        for frame, result in zip(frames, results):
            frame_area = frame.shape[0] * frame.shape[1]
            min_area = cfg.MIN_BOX_AREA_FRACTION * frame_area
            detections = []
            if result.boxes is not None:
                xyxy = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), conf, cid in zip(xyxy, confs, classes):
                    cid = int(cid)
                    is_emergency = (cid in self.emergency_ids
                                    and conf >= cfg.EMERGENCY_CLASS_MIN_CONFIDENCE)
                    det = VehicleDetection(
                        label=self.class_names[cid],
                        class_id=cid,
                        confidence=float(conf),
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        emergency_class=self.class_names[cid] if is_emergency else None,
                        emergency_confidence=float(conf) if is_emergency else 0.0,
                    )
                    if det.area >= min_area:
                        detections.append(det)
            # Per-class NMS can leave a 'truck' and an 'ambulance' box on
            # the same vehicle: merge them like class-agnostic NMS would.
            merge_iou = (cfg.DUPLICATE_BOX_IOU if cfg.YOLO_AGNOSTIC_NMS
                         else min(cfg.DUPLICATE_BOX_IOU, cfg.YOLO_NMS_IOU))
            all_detections.append(merge_duplicates(detections, merge_iou))
        return all_detections
