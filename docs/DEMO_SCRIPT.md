# 3-minute demo script
**0:00** "Potholes and unmarked speed-breakers cause accidents. RoadSense warns the driver in real time." (slide with 1 photo)
**0:20** Open the app. Point at "Trained YOLO model" green line. "This is YOLOv8 fine-tuned by us on [N] images."
**0:35** Upload your Dehradun clip → **Start detection**. Narrate: red box = pothole, orange = speed-breaker; the banner + beep appear after 3 consecutive frames - "that is our alert engine; it removes flicker."
**1:30** Show the KPI row: FPS, alerts. "Real time on this laptop: [FPS] FPS."
**1:45** Hazard map tab: "Every alert is logged with time and position - this is what a municipality could use. Positions are simulated here; with phone GPS they'd be real." Export CSV.
**2:10** Results tab: baseline vs YOLOv8n vs YOLOv8s table. "Deep learning beats classical image processing by [x] F1 points; n is [y]x faster than s."
**2:30** Failures slide: "It fails at night and on shadows - here are examples. It's an assistive alert, not a guarantee."
**2:50** "Future: night augmentation, real GPS, mobile app." Done.

**Backup:** if anything breaks, play the screen recording (record it Monday morning).
