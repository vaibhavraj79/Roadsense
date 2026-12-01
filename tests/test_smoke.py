import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from roadsense import baseline, logger, sound  # noqa: E402
from roadsense.detector import AlertEngine, RoadDetector, classify_hazard, draw  # noqa: E402
from roadsense.types import Detection  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import evaluate  # noqa: E402


def D(name="pothole", conf=0.9, box=(100, 300, 200, 360)):
    return Detection(0 if name == "pothole" else 1, name, conf, box)


def test_alert_needs_confirmation_and_cooldown():
    e = AlertEngine(confirm=3, miss_tol=1, cooldown=4)
    assert e.update([D()], 640, 360, 1, now=0) == []
    assert e.update([D()], 640, 360, 2, now=0.1) == []
    a = e.update([D()], 640, 360, 3, now=0.2)
    assert len(a) == 1 and a[0].kind == "pothole"
    assert e.update([D()], 640, 360, 4, now=1.0) == []          # cooldown
    assert len(e.update([D()], 640, 360, 5, now=5.0)) == 1      # after cooldown


def test_flicker_is_ignored():
    e = AlertEngine(confirm=3, miss_tol=0, cooldown=0)
    for i, present in enumerate([1, 0, 1, 0, 1, 0]):
        assert e.update([D()] if present else [], 640, 360, i, now=i) == []


def test_severity_close_big_is_high():
    sev, dist = classify_hazard(D(box=(100, 200, 500, 355)), 640, 360)
    assert sev == "High" and dist == "very close"
    sev, dist = classify_hazard(D(box=(300, 150, 320, 160)), 640, 360)
    assert sev == "Low" and dist == "far"


def test_detector_injected_model_and_draw():
    det = RoadDetector(conf=0.5, predict_fn=lambda f: [D(conf=0.9), D(conf=0.2)])
    ds = det.predict(np.zeros((360, 640, 3), np.uint8))
    assert len(ds) == 1
    assert draw(np.zeros((360, 640, 3), np.uint8), ds, "x").shape == (360, 640, 3)


def test_baseline_finds_dark_blob_and_stripes():
    img = np.full((360, 640, 3), 110, np.uint8)
    cv2.ellipse(img, (320, 280), (45, 22), 0, 0, 360, (20, 20, 20), -1)
    out = baseline.detect(img)
    assert any(d.name == "pothole" for d in out)
    img2 = np.full((360, 640, 3), 100, np.uint8)
    for k in range(4):
        cv2.rectangle(img2, (160, 220 + 22 * k), (480, 232 + 22 * k), (0, 215, 255), -1)
    assert any(d.name == "speed_breaker" for d in baseline.detect(img2))


def test_matching_metrics():
    gts = [(0, (10, 10, 50, 50)), (1, (100, 100, 150, 150))]
    dets = [Detection(0, "pothole", .9, (12, 12, 52, 52)), Detection(0, "pothole", .8, (300, 300, 340, 340))]
    tp, fp, fn = evaluate.match(dets, gts)
    assert tp == {0: 1} and fp == {0: 1} and fn == {1: 1}
    p, r, f = evaluate.prf(1, 1, 1)
    assert round(p, 2) == 0.5 and round(r, 2) == 0.5


def test_logger_roundtrip(tmp_path, monkeypatch):
    from roadsense import config
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    from roadsense.types import Alert
    logger.log_alert(Alert("pothole", "High", "ahead", .8, 1.0), "t", 30.3, 78.0)
    df = logger.events()
    assert len(df) == 1 and df.cls[0] == "pothole"
    assert logger.interpolate((0, 0), (10, 20), .5) == (5, 10)


def test_beep_is_valid_wav():
    assert sound.beep_wav()[:4] == b"RIFF"


def test_merge_datasets(tmp_path):
    import yaml
    for nm, cls in (("pot", ["Pothole", "crack"]), ("bump", ["Speed Bump"])):
        d = tmp_path / nm
        for sp in ("train", "valid", "test"):
            (d / sp / "images").mkdir(parents=True); (d / sp / "labels").mkdir(parents=True)
            cv2.imwrite(str(d / sp / "images" / "a.jpg"), np.zeros((20, 20, 3), np.uint8))
            (d / sp / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n" + ("1 0.2 0.2 0.1 0.1\n" if nm == "pot" else ""))
        yaml.safe_dump({"names": cls}, open(d / "data.yaml", "w"))
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, str(root / "tools" / "merge_datasets.py"), "--out", str(tmp_path / "out"),
                        "--src", f"{tmp_path / 'pot'}:Pothole=pothole", "--src", f"{tmp_path / 'bump'}:Speed Bump=speed_breaker"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lab = (tmp_path / "out" / "labels" / "train" / "bump_a.txt").read_text().strip()
    assert lab.startswith("1 ")                                  # speed_breaker -> class 1
    assert (tmp_path / "out" / "labels" / "train" / "pot_a.txt").read_text().strip().startswith("0 ")   # crack dropped
    assert (tmp_path / "out" / "data.yaml").exists()
