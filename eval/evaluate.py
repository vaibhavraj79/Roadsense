"""Compare systems on the TEST split:  classical baseline  vs  one or more trained YOLO weights.

    python eval/evaluate.py --data datasets/roadsense/data.yaml --weights weights/best.pt
    python eval/evaluate.py --data datasets/roadsense/data.yaml --weights weights/yolov8n_best.pt,weights/yolov8s_best.pt

Metrics: precision, recall, F1 (IoU>=0.5), per class, + mAP@0.5 / mAP@0.5:0.95 (Ultralytics), + ms/image and FPS (CPU/GPU you run on).
Outputs: eval/results/summary.csv, summary.json, per_class.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from roadsense import baseline, config  # noqa: E402
from roadsense.detector import RoadDetector  # noqa: E402

OUT = Path(__file__).parent / "results"


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_gt(label_path: Path, w: int, h: int):
    gts = []
    if label_path.exists():
        for ln in label_path.read_text().split("\n"):
            p = ln.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(float(p[0])), *map(float, p[1:5])
                gts.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return gts


def match(dets, gts, thr=0.5):
    """Greedy matching by confidence. Returns per-class tp, fp, fn dicts."""
    tp, fp, fn = {}, {}, {}
    used = set()
    for d in sorted(dets, key=lambda x: -x.conf):
        best, bj = 0.0, -1
        for j, (c, b) in enumerate(gts):
            if j in used or c != d.cls:
                continue
            v = iou(d.box, b)
            if v > best:
                best, bj = v, j
        if best >= thr:
            used.add(bj); tp[d.cls] = tp.get(d.cls, 0) + 1
        else:
            fp[d.cls] = fp.get(d.cls, 0) + 1
    for j, (c, _) in enumerate(gts):
        if j not in used:
            fn[c] = fn.get(c, 0) + 1
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate_system(name, predict, images, label_dir, classes, conf):
    T, F, N = {}, {}, {}
    t_total = 0.0
    for img in images:
        im = cv2.imread(str(img))
        if im is None:
            continue
        h, w = im.shape[:2]
        t = time.time()
        dets = [d for d in predict(im) if d.conf >= conf]
        t_total += time.time() - t
        tp, fp, fn = match(dets, load_gt(label_dir / (img.stem + ".txt"), w, h))
        for src, dst in ((tp, T), (fp, F), (fn, N)):
            for k, v in src.items():
                dst[k] = dst.get(k, 0) + v
    per, rows = [], {}
    for ci, cn in enumerate(classes):
        p, r, f = prf(T.get(ci, 0), F.get(ci, 0), N.get(ci, 0))
        per.append({"system": name, "class": cn, "precision": p, "recall": r, "f1": f, "tp": T.get(ci, 0), "fp": F.get(ci, 0), "fn": N.get(ci, 0)})
    p, r, f = prf(sum(T.values()), sum(F.values()), sum(N.values()))
    ms = 1000 * t_total / max(1, len(images))
    rows = {"system": name, "precision": p, "recall": r, "f1": f, "ms_per_image": ms, "fps": 1000 / ms if ms else 0.0,
            "false_alarms": sum(F.values()), "missed": sum(N.values()), "n_images": len(images)}
    return rows, per


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT), help="results folder (use a different one per test set)")
    ap.add_argument("--data", required=True); ap.add_argument("--weights", default=config.WEIGHTS)
    ap.add_argument("--split", default="test"); ap.add_argument("--conf", type=float, default=config.CONF)
    a = ap.parse_args()
    OUT = Path(a.out)
    cfg = yaml.safe_load(open(a.data, encoding="utf-8"))
    root = Path(cfg.get("path", Path(a.data).parent))
    names = cfg["names"]; classes = list(names.values()) if isinstance(names, dict) else list(names)
    rel = cfg.get(a.split) or cfg.get("val")
    imgdir = (root / rel) if not Path(rel).is_absolute() else Path(rel)
    labdir = Path(str(imgdir).replace("images", "labels"))
    images = sorted(p for p in imgdir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"{len(images)} {a.split} images, classes={classes}")
    summary, per_all = [], []
    r, per = evaluate_system("classical_baseline", baseline.detect, images, labdir, classes, 0.0); summary.append(r); per_all += per
    for w in [x for x in a.weights.split(",") if x]:
        if not Path(w).exists():
            print("missing weights:", w); continue
        det = RoadDetector(w, a.conf)
        nm = f"yolo_{Path(w).stem}"
        r, per = evaluate_system(nm, det.predict, images, labdir, classes, a.conf)
        try:
            v = det._load().val(data=a.data, split=a.split, verbose=False, project=str(OUT / "ultralytics"), name="val", exist_ok=True)
            r["map50"], r["map50_95"] = float(v.box.map50), float(v.box.map)
        except Exception as e:
            print("mAP skipped:", e)
        summary.append(r); per_all += per
    OUT.mkdir(exist_ok=True)
    s = pd.DataFrame(summary).round(3)
    s.to_csv(OUT / "summary.csv", index=False); pd.DataFrame(per_all).round(3).to_csv(OUT / "per_class.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({"meta": {"split": a.split, "n_images": len(images), "conf": a.conf,
                                                         "note": f"{len(images)} {a.split} images; IoU>=0.5; speed measured on this machine."},
                                                  "summary": s.to_dict("records")}, indent=1))
    print(s.to_string(index=False)); print("\nPer class:\n", pd.DataFrame(per_all).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
