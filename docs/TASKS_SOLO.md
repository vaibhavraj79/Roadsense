# SOLO plan - RoadSense AI (deadline Tue 1 Dec · finish Mon 30 Nov evening)
Cut scope, keep the core: **train YOLOv8n → compare with baseline → working app → report.** Everything else is optional.

## MUST (do in this order)
**SAT 28 (tonight, ~3 h)**
- [ ] Run `setup_windows.ps1` → `run_app.ps1` → test with `demo.mp4`.
- [ ] Make Roboflow + Colab accounts. Find 1 pothole + 1 speed-bump dataset (YOLOv8 format). Note names/licences in `docs/DATASETS.md`.
- [ ] Colab notebook cells 1-5 → **start YOLOv8n training** (≈40 min). No speed-bump set? Train pothole-only.

**SUN 29**
- [ ] Morning: read training results. Run notebook cell 6 (evaluation). Save results.png, confusion matrix, PR curve.
- [ ] Copy `yolov8n_best.pt` → `weights\best.pt`; run the app on real road videos (YouTube dashcam clips you download for the demo are fine for a demo; cite the source) and tune sidebar sliders.
- [ ] Film **1-2 short clips (30 s)** of Dehradun roads (as passenger) → `extract_frames.py` → label ~50 frames → your small independent test. *Optional - skip if behind; say "tested qualitatively on local footage".*
- [ ] Evening: write report sections 1-5 (already drafted in `docs/REPORT.md`).

**MON 30**
- [ ] Morning: fill report results + error analysis (screenshot 4 failures). Record backup demo video (screen recording).
- [ ] Afternoon: slides (`docs/SLIDES.md`, 10 slides). Rehearse `DEMO_SCRIPT.md` twice. Read `VIVA_QA.md` aloud once.
- [ ] **4 pm FREEZE.** Copy project + weights + slides + report to pen-drive and Google Drive.

## SKIP / OPTIONAL (only if everything above is done)
YOLOv8s comparison · own labelled Dehradun test set · phone GPS · alert-engine ablation numbers.

## Minimum that still scores well
Working app + trained YOLOv8n + one comparison table (classical baseline vs YOLOv8n: precision, recall, F1, mAP, FPS) + 4 failure cases + honest limits.
