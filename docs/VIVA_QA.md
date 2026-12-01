# Viva Q&A - RoadSense AI (answer in your own words; numbers from YOUR results)

1. **What problem does it solve?** Drivers get no warning of potholes/speed-breakers; we detect them live and alert + log them.
2. **Why YOLO?** One-stage detector: fast enough for real time on a laptop, good accuracy; YOLOv8n is small (3M params).
3. **Why n and s?** n = fastest (real-time on CPU), s = more accurate; the table shows the speed-accuracy trade-off.
4. **What is transfer learning and why use it?** Start from COCO-pretrained weights, fine-tune on our data - needs far less data and training time.
5. **Why is plain accuracy not used?** Detection needs localisation: we use precision, recall, F1 at IoU 0.5 and mAP.
6. **What is IoU / mAP?** IoU = overlap of predicted and true box over union. mAP = mean over classes of the area under the precision-recall curve.
7. **What is your baseline and why?** Classical image processing (threshold/contours/colour). It shows what deep learning adds. **[say your numbers]**
8. **How did you avoid data leakage?** Kept original dataset splits (frames of a video stay together); our own Dehradun frames are test-only.
9. **Why does the alert engine exist?** Raw detections flicker; requiring ≥3 frames + cooldown cuts false alarms. **[say your false-alert numbers]**
10. **How do you get distance?** We don't measure it. It's a heuristic from the box's vertical position/size - labelled "approximate".
11. **Where does it fail?** Night, rain, shadows, manholes, faded paint (show your failure screenshots).
12. **Is the GPS real?** Positions on the map are simulated along a route unless you log real GPS; say so honestly.
13. **Real-time claim - proof?** FPS from the evaluation table on our hardware **[FILL]**; live demo.
14. **Class imbalance?** Speed-breakers are fewer than potholes; we report per-class metrics, not only the average.
15. **Privacy / ethics?** No faces or plates stored; only hazard type, time, position. It's assistive, not a safety guarantee.
16. **What would you do next?** Night/rain data, real GPS from phone, TFLite mobile app, send hazards to municipal portals.
17. **Why didn't you train from scratch?** Too little data and time; pretrained features (edges, textures) transfer well to roads.
18. **What does confidence threshold do?** Higher = fewer false alarms but more misses; we tuned it **[value]** on validation data, not the test set.
