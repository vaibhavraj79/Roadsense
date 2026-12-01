"""Make a synthetic road clip (dark pothole blobs + painted speed-breaker stripes) so you can test the app before real data.
    python tools/make_demo_video.py demo.mp4"""
import sys

import cv2
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "demo.mp4"
W, H, FPS, N = 640, 360, 20, 200
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
rng = np.random.default_rng(0)
for i in range(N):
    f = np.full((H, W, 3), (120, 125, 130), np.uint8)
    f[: int(H * .4)] = (200, 190, 170)                                  # sky
    pts = np.array([[W * .35, H * .4], [W * .65, H * .4], [W, H], [0, H]], np.int32)
    cv2.fillPoly(f, [pts], (95, 98, 100))                              # road
    f += rng.integers(0, 12, f.shape, dtype=np.uint8)
    p = (i % 100) / 100.0                                              # object moves towards the camera
    y = int(H * (.45 + .5 * p)); s = 0.3 + 1.6 * p
    if i < 100:                                                        # pothole
        cv2.ellipse(f, (int(W * .5 + 40 * p), y), (int(28 * s), int(12 * s)), 0, 0, 360, (30, 30, 32), -1)
    else:                                                              # speed breaker: 4 yellow/white stripes
        for k in range(4):
            yy = y + int(k * 14 * s)
            if yy < H - 4:
                cv2.rectangle(f, (int(W * .25 - 30 * p), yy), (int(W * .75 + 30 * p), yy + max(3, int(7 * s))), (0, 215, 255) if k % 2 == 0 else (240, 240, 240), -1)
    vw.write(f)
vw.release()
print("wrote", out)
