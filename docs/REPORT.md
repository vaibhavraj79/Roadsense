# RoadSense AI: Real-Time Pothole and Speed-Breaker Detection for Road-Safety Alerts
Vaibhav Raj Singh Rathore · Priyam Sharma · Aditya Pratap Singh — BCA (AI & ML), UPES · Mentor: Prof. Santram Prajapat

> Fill every **[FILL]** with your real number. Delete this line at the end. Never write a number you did not measure.

## 1. Introduction
Poor road surfaces and unmarked speed-breakers cause accidents, vehicle damage and injuries, especially at night. Drivers get no warning before a hazard. RoadSense AI detects potholes and speed-breakers from a camera in real time and raises an on-screen and audible alert, and logs each hazard to a map for road-maintenance reporting.

## 2. Problem statement
Build a system that, from a dashcam/phone video stream, (a) detects potholes and speed-breakers, (b) alerts the driver with low false alarms, and (c) records hazard locations, running in real time on a laptop.

## 3. Objectives
1. Fine-tune a deep object detector (YOLOv8) for two classes: pothole, speed_breaker.
2. Compare it against a classical non-deep-learning baseline and a larger model (YOLOv8s).
3. Reduce alert flicker/false alarms using a temporal alert engine.
4. Deliver a working real-time app with hazard log and map.
5. Test on our own Dehradun road footage (independent test set).

## 4. Related work (write 1 paragraph each, cite)
YOLO family (Redmon et al.; Ultralytics YOLOv8) · pothole detection with CNNs · Road Damage Detection (RDD2022 challenge) · classical pothole detection with image processing. **[FILL: 4-5 references you actually read]**

## 5. Methodology
**5.1 Data.** Public pothole and speed-breaker datasets (see DATASETS.md), merged to 2 classes with `tools/merge_datasets.py`; original train/val/test splits kept so frames of one video never appear in two splits. Counts: train **[FILL]**, val **[FILL]**, test **[FILL]** images. Independent Dehradun test set: **[FILL]** frames from our own clips, never used in training.
**5.2 Model.** YOLOv8n (3.0 M parameters) and YOLOv8s fine-tuned from COCO-pretrained weights: 60 epochs, 640 px, batch 16, early stopping (patience 15), default augmentation (mosaic, HSV, flips). Transfer learning is used because our dataset is small.
**5.3 Alert engine.** Raw detections flicker frame to frame. A hazard class must appear in ≥3 frames (tolerating 2 missed frames) before an alert; a 4 s cooldown prevents repeats. Severity and distance label (far / ahead / very close) are heuristics from box size and vertical position - not metric distance.
**5.4 Baseline.** Classical pipeline: CLAHE + blur + percentile threshold + morphology + contour filters for dark blobs (potholes) and HSV yellow/white repeated stripe detection (speed-breakers).
**5.5 System.** OpenCV capture → YOLO → alert engine → Streamlit UI (boxes, alert banner, beep) → SQLite log → map/CSV export.

## 6. Experiments and results
Metrics: precision, recall, F1 at IoU 0.5; mAP@0.5 and mAP@0.5:0.95; ms/image and FPS (hardware: **[FILL laptop CPU / Colab T4]**).

| System | Precision | Recall | F1 | mAP@0.5 | FPS |
|---|---|---|---|---|---|
| Classical baseline | [FILL] | [FILL] | [FILL] | - | [FILL] |
| YOLOv8n | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |
| YOLOv8s | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |

Same table on the **Dehradun test set**: **[FILL]** - expected lower than the public test set; explain why (domain shift: different road colour, camera angle, lighting).
Alert engine ablation: false alerts per minute with and without temporal confirmation **[FILL: count on one clip]**.
Figures: confusion matrix, PR curve, training curves, 3 screenshots of the app.

## 7. Error analysis (most valued by examiners)
List the failure types you actually saw with a screenshot each: shadows / manhole covers read as potholes; water-filled potholes; faded speed-breaker paint; night glare; very small distant potholes. **[FILL]**

## 8. Limitations and ethics
Assistive alert only - not a safety guarantee; accuracy drops at night/rain; distance is approximate; map positions are simulated unless real GPS is logged; datasets may not represent all Indian road types; no faces/number plates are stored (we store only hazard type, time, position).

## 9. Conclusion and future work
Summary of the numbers. Future: night/rain augmentation, real GPS from phone, TFLite/mobile deployment, depth-based distance, crowdsourced pothole map for municipal reporting.

## References **[FILL]**
Ultralytics YOLOv8 docs · datasets used (links) · papers read.
