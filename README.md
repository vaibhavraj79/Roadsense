# RoadSense AI 🚧
Real-time **pothole & speed-breaker** detection with driver alerts, hazard log and map.
YOLOv8 (trained by you) + temporal alert engine + Streamlit UI. Deadline plan: **docs/TASKS.md** (team) or **docs/TASKS_SOLO.md** (one person).

## Windows quick start
```powershell
cd C:\roadsense                                   # copy the folder here (short path, avoids Application Control issues)
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1                               # venv + CPU torch + packages + tests + demo.mp4
.\run_app.ps1                                     # http://localhost:8501   (iPhone: http://<laptop-IPv4>:8501, same Wi-Fi)
```
Without trained weights the app runs the **classical baseline** so you can demo the UI immediately (the sidebar says so).

## Train (Colab, free GPU)
Open `train/RoadSense_Colab.ipynb` → run top to bottom → copy the better weights to `weights\best.pt`.

## Evaluate
```powershell
python eval\evaluate.py --data datasets\roadsense\data.yaml --weights weights\yolov8n_best.pt,weights\yolov8s_best.pt
```
Add `--out eval\results_dehradun` to keep a second test set separate. Writes `eval/results/summary.csv|json` (shown in the app's Results tab): precision, recall, F1, mAP, FPS - baseline vs YOLO.

## Tools
| Tool | Use |
|---|---|
| `tools/make_demo_video.py` | synthetic road clip to test the app |
| `tools/extract_frames.py` | your own videos → frames to label |
| `tools/merge_datasets.py` | merge pothole + speed-bump datasets into 2 classes, keeping original splits |

## Layout
`roadsense/` detector, alert engine, baseline, logger · `app.py` UI · `eval/` evaluation · `train/` Colab notebook · `docs/` plan, report draft, viva Q&A, demo script, slides outline · `tests/` (9 tests: `python -m pytest -q tests`).

## Be honest in the viva
- The classical baseline numbers in a synthetic test mean nothing - quote only numbers from YOUR real test split.
- Map positions are **simulated** unless you log real GPS. "Distance" is a heuristic.
- It is an assistive alert, not a safety system. Report failures (night, shadows, manholes).
