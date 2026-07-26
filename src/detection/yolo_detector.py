"""
YOLOv8 Detector for wildlife species detection.
Modified to specifically use the custom trained model and native plotting.
"""

from ultralytics import YOLO
from pathlib import Path
import torch
import cv2
import os
from typing import Tuple

_BOX_COLORS = [
    (0,255,0),(255,0,0),(0,0,255),(255,255,0),(0,255,255),(255,0,255),
    (128,255,0),(255,128,0),(0,128,255),(128,0,255),(0,200,128),(200,0,128),
    (128,200,0),(0,128,200),(200,128,0),(64,255,128),(255,64,128),
    (128,64,255),(64,128,255),(255,200,64),
]

def _draw(image, detections, show_confidence=True, show_track_id=True):
    out = image.copy()
    for det in detections:
        x1,y1,x2,y2 = map(int, det.bbox)
        color = _BOX_COLORS[(det.track_id or 0) % len(_BOX_COLORS)]
        label = det.class_name
        if show_confidence: label += f" {det.confidence:.2f}"
        if show_track_id and det.track_id is not None: label += f" ID:{det.track_id}"
        cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
        font=cv2.FONT_HERSHEY_SIMPLEX
        (tw,th),_=cv2.getTextSize(label,font,0.6,2)
        ty=max(y1,th+5)
        cv2.rectangle(out,(x1,ty-th-5),(x1+tw+4,ty),color,-1)
        cv2.putText(out,label,(x1+2,ty-5),font,0.6,(0,0,0),2)
    return out

class Detection:
    def __init__(self, bbox, confidence, class_id, class_name):
        self.bbox             = bbox
        self.confidence       = confidence
        self.class_id         = class_id
        self.class_name       = class_name
        self.track_id         = None

    def __repr__(self):
        tid  = f" ID:{self.track_id}" if self.track_id is not None else ""
        return f"Detection({self.class_name} {self.confidence:.2f}{tid})"

class YOLODetector:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    # Exactly these 15 classes (no extras)
    ALLOWED_CLASSES = {
        "lion", "tiger", "elephant", "deer", "zebra", "bear", "giraffe",
        "leopard", "wolf", "fox", "dog", "cat", "cow", "horse", "buffalo",
    }

    def __init__(
        self,
        model_path=None,
        confidence_threshold=0.5,
        device="cuda",
        *,
        conf_min: float = 0.5,
        conf_max: float = 0.6,
        overlap_iou_suppress: float = 0.5,
        debug: bool = False,
    ):
        self.confidence_threshold = confidence_threshold
        # Balanced confidence handling:
        # - clamp to [0.5, 0.6] so we don't over-filter (hide dog)
        # - still respects the GUI slider within the clamp
        self.conf_min = float(os.environ.get("WILDLIFE_CONF_MIN", conf_min))
        self.conf_max = float(os.environ.get("WILDLIFE_CONF_MAX", conf_max))
        self.overlap_iou_suppress = float(os.environ.get("WILDLIFE_OVERLAP_IOU", overlap_iou_suppress))

        self.debug = debug or os.environ.get("WILDLIFE_DEBUG", "0").lower() in {"1", "true", "yes"}

        if str(device) in ["cuda", "0"] and torch.cuda.is_available():
            self.device = 0
        else:
            self.device = "cpu"

        if model_path is None:
            model_path = "runs/detect/wildlife_model/weights/best.pt"
            
        p = Path(model_path)
        if not p.is_absolute():
            p = self.PROJECT_ROOT / p
        model_path = str(p.resolve())

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"\n{'='*60}\n"
                f"[ERROR] Custom wildlife model NOT FOUND at:\n"
                f"  {model_path}\n"
                f"Please ensure you have trained the model and it is in the correct path.\n"
                f"{'='*60}\n"
            )

        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.class_names = self.model.names
        self.last_results = None
        print(f"[YOLODetector] ✅ Loaded custom model: {len(self.class_names)} classes | {self.device}")

        # Warm-up model to prevent initial inference lag
        try:
            print("[YOLODetector] ⏳ Warming up model. Please wait...")
            import numpy as np
            dummy = np.zeros((416, 416, 3), dtype=np.uint8)
            self.model(dummy, verbose=False, device=self.device, imgsz=416)
            print("[YOLODetector] 🚀 Warmup complete")
        except Exception as e:
            print(f"[YOLODetector] ⚠ Warmup failed: {e}")

    @classmethod
    def from_config(cls, config=None):
        cfg = config or {}
        return cls(
            model_path=cfg.get("model_path"),
            confidence_threshold=cfg.get("confidence_threshold", 0.25),
            device=cfg.get("device","cuda"),
        )

    def detect(self, image) -> list[Detection]:
        # User requirement: results = model(frame)
        # We specify imgsz=416 to ensure high FPS playback matching video speed.
        # We also enforce half=True (FP16) which grants massive framerate spikes on RTX cards.
        slider_conf = float(self.confidence_threshold)
        eff_conf = max(slider_conf, self.conf_min)
        eff_conf = min(eff_conf, self.conf_max)
        self.last_results = self.model(
            image,
            conf=eff_conf,
            device=self.device,
            verbose=False,
            imgsz=416,
            half=True,
        )
        
        dets = []

        def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
            xA = max(a[0], b[0])
            yA = max(a[1], b[1])
            xB = min(a[2], b[2])
            yB = min(a[3], b[3])
            inter_w = max(0.0, xB - xA)
            inter_h = max(0.0, yB - yA)
            inter = inter_w * inter_h
            area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
            area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            denom = area_a + area_b - inter
            return (inter / denom) if denom > 0 else 0.0

        for r in self.last_results:
            if not r.boxes or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                # User Requirement: class_name = model.names[int(cls)]
                class_name = str(self.model.names[cls]).strip()
                
                # Rule 3: Class Filtering (ONLY allowed 15 classes)
                if class_name.lower() not in self.ALLOWED_CLASSES:
                    continue
                
                # Rule 2: Strict confidence filter
                if conf < eff_conf:
                    continue

                # Rule 5: Bounding Box Filtering (min area > 400 px)
                w = x2 - x1
                h = y2 - y1
                if w <= 0 or h <= 0:
                    continue
                box_area = float(w * h)
                if box_area <= 400:  # ignore noisy, extremely tiny boxes
                    continue

                if self.debug:
                    # Required debug format: "<class_name> <conf:.2f>"
                    print(f"{class_name} {conf:.2f}")

                det = Detection(
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=conf,
                    class_id=cls,
                    class_name=class_name
                )
                if hasattr(box, "id") and box.id is not None:
                    det.track_id = int(box.id[0])
                dets.append(det)

        # Choose highest-confidence detection when boxes overlap:
        # Greedy selection keeps the most confident box and suppresses other boxes
        # with IoU >= overlap_iou_suppress (regardless of class).
        dets_sorted = sorted(dets, key=lambda d: d.confidence, reverse=True)
        kept: list[Detection] = []
        for d in dets_sorted:
            should_keep = True
            for k in kept:
                if iou_xyxy(d.bbox, k.bbox) >= self.overlap_iou_suppress:
                    should_keep = False
                    break
            if should_keep:
                kept.append(d)

        return kept

    def draw_detections(self, image, detections, show_confidence=True, show_track_id=True):
        # We restore the custom _draw logic because native plot() ignores DeepSORT stabilization
        return _draw(image, detections, show_confidence, show_track_id)