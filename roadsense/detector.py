"""YOLO wrapper + temporal alert engine + drawing helpers."""
import time
from pathlib import Path

import cv2

from . import config
from .types import Alert, Detection


class RoadDetector:
    """Wraps an Ultralytics YOLO model. `predict_fn` lets tests inject a fake model."""

    def __init__(self, weights: str | None = None, conf: float | None = None, imgsz: int | None = None, predict_fn=None):
        self.weights = weights or config.WEIGHTS
        self.conf = config.CONF if conf is None else conf
        self.imgsz = imgsz or config.IMGSZ
        self._fn = predict_fn
        self._model = None
        self.names = {i: n for i, n in enumerate(config.CLASSES)}

    @property
    def ready(self) -> bool:
        return self._fn is not None or Path(self.weights).exists()

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO  # imported lazily so the UI still opens without weights
            self._model = YOLO(self.weights)
            self.names = dict(self._model.names)
        return self._model

    def predict(self, frame) -> list[Detection]:
        if self._fn is not None:
            return [d for d in self._fn(frame) if d.conf >= self.conf]
        r = self._load().predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for b in r.boxes:
            c = int(b.cls[0])
            out.append(Detection(c, self.names.get(c, str(c)), float(b.conf[0]), tuple(float(v) for v in b.xyxy[0].tolist())))
        return out


def classify_hazard(det: Detection, frame_w: int, frame_h: int) -> tuple[str, str]:
    """Heuristic severity + distance from the box position/size in the image (NOT a metric distance)."""
    x1, y1, x2, y2 = det.box
    area = max(0.0, (x2 - x1) * (y2 - y1)) / float(frame_w * frame_h)
    bottom = y2 / float(frame_h)           # lower in the frame = closer to the vehicle
    dist = "very close" if bottom > 0.85 else "ahead" if bottom > 0.65 else "far"
    score = (0.6 if area > 0.05 else 0.35 if area > 0.015 else 0.1) + (0.4 if bottom > 0.85 else 0.2 if bottom > 0.65 else 0.0)
    if det.name == "speed_breaker":
        score *= 0.85  # a marked bump is expected; slowing down is enough
    sev = "High" if score >= 0.7 else "Medium" if score >= 0.35 else "Low"
    return sev, dist


class AlertEngine:
    """Turns noisy per-frame detections into a few stable alerts:
    a hazard class must appear in CONFIRM_FRAMES consecutive-ish frames, then a cooldown stops repeats."""

    def __init__(self, confirm=None, miss_tol=None, cooldown=None):
        self.confirm = confirm or config.CONFIRM_FRAMES
        self.miss_tol = config.MISS_TOLERANCE if miss_tol is None else miss_tol
        self.cooldown = config.COOLDOWN_S if cooldown is None else cooldown
        self._seen: dict[str, int] = {}
        self._miss: dict[str, int] = {}
        self._last: dict[str, float] = {}

    def update(self, dets: list[Detection], frame_w: int, frame_h: int, frame_idx: int = 0, now: float | None = None) -> list[Alert]:
        now = time.time() if now is None else now
        by_cls: dict[str, Detection] = {}
        for d in dets:
            if d.name not in by_cls or d.conf > by_cls[d.name].conf:
                by_cls[d.name] = d
        alerts = []
        for name in set(self._seen) | set(by_cls):
            if name in by_cls:
                self._seen[name] = self._seen.get(name, 0) + 1
                self._miss[name] = 0
            else:
                self._miss[name] = self._miss.get(name, 0) + 1
                if self._miss[name] > self.miss_tol:
                    self._seen[name] = 0
            if name in by_cls and self._seen[name] >= self.confirm and now - self._last.get(name, -1e9) >= self.cooldown:
                d = by_cls[name]
                sev, dist = classify_hazard(d, frame_w, frame_h)
                label = "Pothole" if name == "pothole" else "Speed breaker"
                alerts.append(Alert(name, sev, dist, d.conf, now, frame_idx, f"{label} {dist} - {'slow down!' if sev == 'High' else 'be careful'}"))
                self._last[name] = now
        return alerts


def draw(frame, dets: list[Detection], banner: str | None = None):
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        col = config.COLORS_BGR.get(d.name, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)
        label = f"{d.name} {d.conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), col, -1)
        cv2.putText(out, label, (x1 + 4, max(th, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if banner:
        h, w = out.shape[:2]
        cv2.rectangle(out, (0, 0), (w, 44), (30, 30, 200), -1)
        cv2.putText(out, banner, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    return out
