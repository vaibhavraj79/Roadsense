"""Classical (non-deep-learning) baseline: edge/threshold/colour rules. Used to show what the trained model adds."""
import cv2
import numpy as np

from .types import Detection


def detect(frame) -> list[Detection]:
    h, w = frame.shape[:2]
    out = []
    # ---- potholes: dark, compact, roughly round blobs in the lower road area
    roi_y = int(h * 0.45)
    roi = frame[roi_y:]
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    g = cv2.GaussianBlur(g, (9, 9), 0)
    thr = np.percentile(g, 12)
    mask = cv2.morphologyEx((g < thr).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a = cv2.contourArea(c)
        if not (0.002 * w * h < a < 0.12 * w * h):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        solidity = a / max(1.0, cv2.contourArea(cv2.convexHull(c)))
        if solidity > 0.8 and 0.4 < bw / max(1, bh) < 3.5:
            out.append(Detection(0, "pothole", round(min(0.9, 0.4 + solidity * 0.4), 2), (x, y + roi_y, x + bw, y + bh + roi_y)))
    # ---- speed breakers: repeated yellow/white horizontal paint stripes
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    paint = cv2.inRange(hsv, (15, 80, 120), (35, 255, 255)) | cv2.inRange(hsv, (0, 0, 200), (180, 40, 255))
    paint[: int(h * 0.45)] = 0
    paint = cv2.morphologyEx(paint, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    cnts, _ = cv2.findContours(paint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = [cv2.boundingRect(c) for c in cnts if cv2.boundingRect(c)[2] > 0.15 * w and cv2.boundingRect(c)[2] > 3 * cv2.boundingRect(c)[3]]
    if len(bars) >= 3:
        x1 = min(b[0] for b in bars); y1 = min(b[1] for b in bars)
        x2 = max(b[0] + b[2] for b in bars); y2 = max(b[1] + b[3] for b in bars)
        out.append(Detection(1, "speed_breaker", 0.5, (x1, y1, x2, y2)))
    return out
