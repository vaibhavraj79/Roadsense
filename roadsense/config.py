import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["pothole", "speed_breaker"]
COLORS_BGR = {"pothole": (60, 60, 230), "speed_breaker": (0, 165, 255)}   # red, orange (OpenCV is BGR)
COLORS_HEX = {"pothole": "#e63c3c", "speed_breaker": "#ffa500"}

WEIGHTS = os.getenv("ROADSENSE_WEIGHTS", str(ROOT / "weights" / "best.pt"))
CONF = float(os.getenv("CONF", "0.35"))        # detection confidence threshold
IMGSZ = int(os.getenv("IMGSZ", "640"))
CONFIRM_FRAMES = int(os.getenv("CONFIRM_FRAMES", "3"))   # a hazard must be seen in N frames before we alert (kills flicker)
MISS_TOLERANCE = int(os.getenv("MISS_TOLERANCE", "2"))   # frames a hazard may vanish without resetting the counter
COOLDOWN_S = float(os.getenv("COOLDOWN_S", "4"))         # min seconds between alerts of the same class
DB_PATH = ROOT / "data" / "roadsense.db"
