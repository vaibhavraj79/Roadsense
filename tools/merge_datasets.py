"""Merge several YOLO-format datasets (e.g. a pothole set + a speed-breaker set) into one with classes [pothole, speed_breaker].

    python tools/merge_datasets.py --out datasets/roadsense \
        --src datasets/potholes:"pothole=pothole,potholes=pothole" \
        --src datasets/bumps:"speed bump=speed_breaker,speed_breaker=speed_breaker,hump=speed_breaker"

Each --src is  folder:"source_class_name=target_class,...".  Source classes not listed are DROPPED.
Original train/valid/test splits are kept (so frames from one video never leak across splits).
"""
import argparse
import shutil
from pathlib import Path

import yaml

TARGET = ["pothole", "speed_breaker"]
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--src", action="append", required=True)
a = ap.parse_args()
out = Path(a.out)
stats = {}
for n, spec in enumerate(a.src):
    folder, _, mp = spec.partition(":")
    folder = Path(folder)
    mapping = {k.strip().lower(): v.strip() for k, v in (p.split("=") for p in mp.split(",") if "=" in p)}
    names = yaml.safe_load(open(folder / "data.yaml", encoding="utf-8"))["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    cid = {i: TARGET.index(mapping[nm.lower()]) for i, nm in enumerate(names) if nm.lower() in mapping}
    print(f"[{folder.name}] source classes: {names} -> kept: { {names[i]: TARGET[j] for i, j in cid.items()} }")
    for sp_in, sp_out in SPLITS.items():
        imgdir = folder / sp_in / "images"
        if not imgdir.exists():
            continue
        (out / "images" / sp_out).mkdir(parents=True, exist_ok=True); (out / "labels" / sp_out).mkdir(parents=True, exist_ok=True)
        for img in imgdir.iterdir():
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lab = folder / sp_in / "labels" / (img.stem + ".txt")
            lines = []
            if lab.exists():
                for ln in lab.read_text().splitlines():
                    p = ln.split()
                    if len(p) >= 5 and int(float(p[0])) in cid:
                        lines.append(" ".join([str(cid[int(float(p[0]))])] + p[1:]))
            if not lines:       # keep images with no kept objects only if they were labelled-empty background; otherwise skip
                if lab.exists() and lab.read_text().strip():
                    continue
            nm = f"{folder.name}_{img.name}"
            shutil.copy2(img, out / "images" / sp_out / nm)
            (out / "labels" / sp_out / (Path(nm).stem + ".txt")).write_text("\n".join(lines))
            stats[(sp_out, folder.name)] = stats.get((sp_out, folder.name), 0) + 1
yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
                "names": {i: n for i, n in enumerate(TARGET)}}, open(out / "data.yaml", "w", encoding="utf-8"))
print("images per split/source:", stats)
print("wrote", out / "data.yaml")
