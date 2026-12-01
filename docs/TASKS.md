# RoadSense AI - task plan  (deadline Tue 1 Dec · FINISH by Mon 30 Nov evening)

Owners assume the same 3 people as ScrollSense: **V** = Vaibhav (lead, training, app) · **P** = Priyam (data) · **A** = Aditya (evaluation, report, slides). Rename if your team differs.
**Golden rule:** data is the bottleneck, not code. Start dataset download + your own filming TODAY.

## SAT 28 Nov (today, ~3 h)
- [ ] **V** Unzip project → run `setup_windows.ps1` → `run_app.ps1` → test with `demo.mp4` (baseline mode works with no training). *Done when: you see boxes + alert + hazard map.*
- [ ] **V** Create free accounts: **Roboflow** (API key) and **Google Colab** (GPU).
- [ ] **P** Find datasets on Roboflow Universe: ≥1 *pothole* set (1000+ images) and ≥1 *speed bump / speed breaker / hump* set. Note name, licence, image count in `docs/DATASETS.md`. Also try Kaggle (`RDD2022` India subset has potholes).
- [ ] **A** Start `docs/REPORT.md`: fill Introduction, Problem statement, Objectives (already drafted - edit in your words).
- [ ] **V+P** Upload project zip to Colab → run notebook cells 1-5 (download + merge + sanity check). Start **YOLOv8n training** before you sleep (≈30-45 min on T4).

## SUN 29 Nov (full day)
- [ ] **P** (morning) **Film your own test data**: 4-6 clips × 30-60 s on Dehradun roads (UPES road, Rajpur Rd, etc.). Passenger films, or phone fixed on a bike/car **only while parked or by a passenger - never film while driving**. Include potholes, speed-breakers, night/shade if possible.
- [ ] **P** `python tools\extract_frames.py clip.mp4 frames_out --every 0.5` → upload frames to Roboflow → label ~120-150 frames (pothole / speed_breaker). Export YOLOv8. **These frames are your independent "Dehradun test set": NEVER train on them.**
- [ ] **V** Check YOLOv8n training: read mAP, confusion matrix. If speed_breaker is weak (<150 boxes) → ask P to add more labelled speed-breaker images.
- [ ] **V** Train **YOLOv8s** (notebook cell 5) for the comparison.
- [ ] **A** Run `python eval\evaluate.py` (notebook cell 6): fills the Results table: baseline vs YOLOv8n vs YOLOv8s. Save `confusion_matrix`, `PR_curve`, `results.png`.
- [ ] **A** Evaluate on the Dehradun test set too (second `data.yaml`, split=test) → report both tables.
- [ ] **V** (evening) Copy best model → `weights\best.pt`; run the app on real clips; tune `confidence / confirm frames / cooldown` in the sidebar to cut false alarms. Note settings.

## MON 30 Nov (finish by evening)
- [ ] **V** (morning) Record the **backup demo video** (screen-record the app detecting on your clip). If wifi/laptop fails in the viva, play this.
- [ ] **A** Finish `docs/REPORT.md` (results, error analysis, limits). Put real numbers + 3 screenshots + confusion matrix.
- [ ] **A** Slides: follow `docs/SLIDES.md` (10 slides).
- [ ] **P** Collect **failure cases** (missed pothole at night, false alarm on shadow/manhole) - 4 screenshots for the "limitations" slide. Honest limits impress examiners.
- [ ] **V+P+A** Rehearse `docs/DEMO_SCRIPT.md` twice (3 min). Each person answers 5 questions from `docs/VIVA_QA.md`.
- [ ] **ALL** (4 pm) **FREEZE**: no new features. Copy final project + weights + slides + report to a pen-drive AND Google Drive.
- [ ] (evening) Print/submit as your college requires. Sleep.

## TUE 1 Dec - deadline day
Only: charge laptop, open the app once, play the backup video once, submit.

## If something goes wrong (fallbacks)
| Problem | Fix |
|---|---|
| No speed-breaker dataset found | Train **pothole only** + add your own labelled speed-breaker frames; say so in the report. |
| Training too slow / Colab disconnects | Use `epochs=30`, `imgsz=480`; Colab free GPU resets after ~12 h - save `best.pt` to Drive. |
| torch/OpenCV blocked on laptop (Application Control) | Copy the folder to `C:\roadsense`, new venv with Python 3.12, pause antivirus (same as ScrollSense). |
| Low accuracy | Show the baseline vs YOLO comparison + error analysis - an honest result is still a good project. |
