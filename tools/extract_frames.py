"""Turn your own dashcam/phone videos into images to label (use Roboflow / LabelImg / CVAT).
    python tools/extract_frames.py clip.mp4 frames_out --every 0.5      # one frame every 0.5 s, blurry ones skipped"""
import argparse
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("outdir")
ap.add_argument("--every", type=float, default=0.5, help="seconds between frames")
ap.add_argument("--blur", type=float, default=60.0, help="skip frames with Laplacian variance below this")
a = ap.parse_args()
out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
step, i, saved = max(1, int(fps * a.every)), 0, 0
stem = Path(a.video).stem
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i % step == 0 and cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() >= a.blur:
        cv2.imwrite(str(out / f"{stem}_{i:06d}.jpg"), f); saved += 1
    i += 1
print(f"saved {saved} frames to {out}  (keep frames from one video in ONE split - see docs/TASKS.md)")
