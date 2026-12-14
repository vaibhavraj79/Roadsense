"""RoadSense AI - real-time pothole & speed-breaker alerts.   Run:  python -m streamlit run app.py"""
import json
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from roadsense import baseline, config, logger, sound
from roadsense.detector import AlertEngine, RoadDetector, draw

st.set_page_config(page_title="RoadSense AI", page_icon="🚧", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes pulseRed{0%{box-shadow:0 0 0 0 rgba(230,60,60,.55)}70%{box-shadow:0 0 0 16px rgba(230,60,60,0)}100%{box-shadow:0 0 0 0 rgba(230,60,60,0)}}
@keyframes pulseOr{0%{box-shadow:0 0 0 0 rgba(255,165,0,.55)}70%{box-shadow:0 0 0 16px rgba(255,165,0,0)}100%{box-shadow:0 0 0 0 rgba(255,165,0,0)}}
@keyframes pop{0%{transform:scale(.9);opacity:0}60%{transform:scale(1.03)}100%{transform:scale(1);opacity:1}}
@keyframes road{from{background-position:0 0}to{background-position:0 40px}}
.block-container{padding-top:3.5rem;padding-bottom:4rem;max-width:880px;animation:fadeUp .5s ease both}
.hero{font-size:2rem;font-weight:800;margin:0;color:#e8590c}
.sub{opacity:.7;margin:0 0 .8rem 0}
.stButton>button,.stDownloadButton>button{min-height:48px;border-radius:12px;font-weight:600;transition:transform .15s,box-shadow .15s}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 6px 16px rgba(232,89,12,.2)}
.roadline{height:10px;border-radius:99px;background:repeating-linear-gradient(90deg,#fff 0 18px,#444 18px 36px);background-size:36px 100%;opacity:.5;margin:.2rem 0 1rem}
.alert{padding:16px 20px;border-radius:16px;margin:8px 0;color:#fff;font-weight:700;font-size:1.25rem;animation:pop .35s ease both}
.alert.pothole{background:#e63c3c;animation:pop .35s ease both,pulseRed 1.1s infinite}
.alert.speed_breaker{background:#f08c00;animation:pop .35s ease both,pulseOr 1.1s infinite}
.alert small{display:block;font-weight:500;opacity:.9;font-size:.85rem;margin-top:2px}
.clear{padding:16px 20px;border-radius:16px;margin:8px 0;background:#e9f7ef;color:#1b7f3b;font-weight:700}
.kpi{background:#fff;border-radius:14px;padding:10px 14px;box-shadow:0 2px 10px rgba(20,20,60,.06);text-align:center}
.kpi b{display:block;font-size:1.5rem}
.kpi span{opacity:.65;font-size:.78rem}
.card{background:#fff;border-radius:14px;padding:12px 16px;margin:8px 0;box-shadow:0 2px 10px rgba(20,20,60,.06)}
@media (max-width:640px){.hero{font-size:1.5rem}.alert{font-size:1.05rem}}
</style>""", unsafe_allow_html=True)

KIND = {"pothole": "🕳️ Pothole", "speed_breaker": "🚧 Speed breaker"}

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.subheader("Settings")
    weights_ok = Path(config.WEIGHTS).exists()
    mode = st.radio("Detector", ["Trained YOLO model", "Classical baseline (no training)"], index=0 if weights_ok else 1)
    if mode.startswith("Trained") and not weights_ok:
        st.error("weights/best.pt not found. Train in Colab (train/RoadSense_Colab.ipynb) and copy best.pt into the weights folder.")
    conf = st.slider("Confidence threshold", 0.10, 0.90, config.CONF, 0.05)
    confirm = st.slider("Confirm frames (anti-flicker)", 1, 8, config.CONFIRM_FRAMES)
    cooldown = st.slider("Alert cooldown (s)", 1, 15, int(config.COOLDOWN_S))
    sound_on = st.toggle("Alert sound", value=True)
    st.caption("Simulated GPS for the hazard map (a straight route across the video):")
    c1, c2 = st.columns(2)
    lat0 = c1.number_input("Start lat", value=30.3165, format="%.4f"); lon0 = c2.number_input("Start lon", value=78.0322, format="%.4f")
    lat1 = c1.number_input("End lat", value=30.3300, format="%.4f"); lon1 = c2.number_input("End lon", value=78.0450, format="%.4f")


@st.cache_resource
def get_detector(weights, conf):
    return RoadDetector(weights, conf)


use_yolo = mode.startswith("Trained") and weights_ok
detector = get_detector(config.WEIGHTS, conf) if use_yolo else RoadDetector(conf=conf, predict_fn=baseline.detect)
detector.conf = conf

st.markdown("<p class='hero'>🚧 RoadSense AI</p><p class='sub'>Real-time pothole & speed-breaker alerts for safer roads</p><div class='roadline'></div>", unsafe_allow_html=True)
if use_yolo:
    st.caption(f"🟢 Trained YOLO model · {Path(config.WEIGHTS).name} · conf ≥ {conf:.0%}")
else:
    st.warning("Running the classical baseline (edge/colour rules), not the trained model. Good for a first look; train YOLO for real accuracy.")

tab_live, tab_map, tab_res, tab_about = st.tabs(["🎥 Detect", "🗺️ Hazard map", "📊 Results", "ℹ️ About"])


# ------------------------------------------------------------------ helpers
def alert_html(a):
    return (f"<div class='alert {a.kind}'>{KIND[a.kind]} {a.distance}"
            f"<small>Severity: {a.severity} · confidence {a.conf:.0%} · {'slow down!' if a.severity == 'High' else 'be careful'}</small></div>")


_beeps = [sound.beep_wav(freq=880 + 3 * i) for i in range(8)]   # slightly different tones -> unique element each time (Streamlit needs it)
_beep_n = [0]


def play_beep(slot, n):
    if sound_on:
        _beep_n[0] += 1
        slot.audio(_beeps[_beep_n[0] % 8] + b"\x00" * _beep_n[0], format="audio/wav", autoplay=True)


def run_stream(cap, source_name, total_frames=0, realtime=True):
    engine = AlertEngine(confirm=confirm, cooldown=cooldown)
    frame_slot, alert_slot, beep_slot, kpi_slot = st.empty(), st.empty(), st.empty(), st.empty()
    counts = {"pothole": 0, "speed_breaker": 0}
    t_start, n, shown_until, last_alert = time.time(), 0, 0.0, None
    fps = 0.0
    fps_t = time.time()
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    while cap.isOpened():
        loop_t = time.time()
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        h0, w0 = frame.shape[:2]
        if w0 > 960:
            frame = cv2.resize(frame, (960, int(h0 * 960 / w0)))
        h, w = frame.shape[:2]
        dets = detector.predict(frame)
        alerts = engine.update(dets, w, h, n)
        for a in alerts:
            counts[a.kind] += 1
            frac = (n / total_frames) if total_frames else 0.0
            la, lo = logger.interpolate((lat0, lon0), (lat1, lon1), frac)
            logger.log_alert(a, source_name, la, lo)
            last_alert, shown_until = a, time.time() + 2.5
            alert_slot.markdown(alert_html(a), unsafe_allow_html=True)
            play_beep(beep_slot, n)
        if last_alert and time.time() > shown_until:
            last_alert = None
            alert_slot.markdown("<div class='clear'>✅ Road looks clear</div>", unsafe_allow_html=True)
        elif not last_alert and n == 1:
            alert_slot.markdown("<div class='clear'>✅ Road looks clear</div>", unsafe_allow_html=True)
        frame_slot.image(draw(frame, dets), channels="BGR", width="stretch")
        if realtime and total_frames:  # play the video at its own speed so the demo looks live
            time.sleep(max(0.0, 1.0 / src_fps - (time.time() - loop_t)))
        if n % 5 == 0:
            now = time.time(); fps = 5 / max(1e-6, now - fps_t); fps_t = now
            kpi_slot.markdown(f"<div style='display:flex;gap:10px'><div class='kpi' style='flex:1'><b>{fps:.1f}</b><span>FPS</span></div>"
                              f"<div class='kpi' style='flex:1'><b>{counts['pothole']}</b><span>pothole alerts</span></div>"
                              f"<div class='kpi' style='flex:1'><b>{counts['speed_breaker']}</b><span>speed-breaker alerts</span></div>"
                              f"<div class='kpi' style='flex:1'><b>{n}</b><span>frames</span></div></div>", unsafe_allow_html=True)
    cap.release()
    st.success(f"Done: {n} frames in {time.time() - t_start:.1f}s · {counts['pothole']} pothole and {counts['speed_breaker']} speed-breaker alerts. See the Hazard map tab.")


# ------------------------------------------------------------------ Detect tab
with tab_live:
    src = st.radio("Input", ["📁 Upload dashcam video", "📷 Laptop webcam (live)", "🖼️ Upload images"], horizontal=True)
    if src.startswith("📁"):
        vid = st.file_uploader("Dashcam / phone video", type=["mp4", "avi", "mov", "mkv"])
        rt = st.toggle("Play at real speed", value=True, help="Off = process as fast as possible")
        if vid and st.button("▶️ Start detection", type="primary", width="stretch"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid.name).suffix)
            tmp.write(vid.getvalue()); tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            run_stream(cap, vid.name, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), rt)
        st.caption("Tip: tap ■ Stop at the top right of the page to end early. A 10–30 s clip is perfect for a demo.")
    elif src.startswith("📷"):
        idx = st.number_input("Camera index", 0, 5, 0)
        if st.button("▶️ Start live camera", type="primary", width="stretch"):
            cap = cv2.VideoCapture(int(idx), cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") and Path("C:/").exists() else cv2.VideoCapture(int(idx))
            if not cap.isOpened():
                st.error("Could not open the camera. Close other apps using it, or try index 1.")
            else:
                run_stream(cap, f"webcam{idx}")
        st.caption("To demo: point the webcam at a road video playing on your phone, or mount a phone camera on a bike (use a phone video for safety).")
    else:
        files = st.file_uploader("Road photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if files:
            cols = st.columns(2)
            for i, f in enumerate(files):
                img = cv2.imdecode(__import__("numpy").frombuffer(f.getvalue(), dtype="uint8"), cv2.IMREAD_COLOR)
                dets = detector.predict(img)
                cols[i % 2].image(draw(img, dets), channels="BGR", caption=f"{f.name} · {len(dets)} hazard(s)", width="stretch")

# ------------------------------------------------------------------ Hazard map
with tab_map:
    ev = logger.events()
    if ev.empty:
        st.info("No hazards logged yet. Run a detection first.")
    else:
        ev["when"] = pd.to_datetime(ev.ts, unit="s")
        k1, k2, k3 = st.columns(3)
        k1.metric("Hazards logged", len(ev)); k2.metric("Potholes", int((ev.cls == "pothole").sum())); k3.metric("High severity", int((ev.severity == "High").sum()))
        m = ev.dropna(subset=["lat", "lon"]).copy()
        m["color"] = m.cls.map(config.COLORS_HEX)
        st.map(m, latitude="lat", longitude="lon", color="color", size=18)
        st.caption("⚠️ Positions are SIMULATED along the route you set in the sidebar. For real mapping, log GPS from a phone alongside the video.")
        st.dataframe(ev[["when", "source", "cls", "severity", "distance", "conf", "lat", "lon"]], hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Export CSV", ev.to_csv(index=False), "roadsense_hazards.csv", "text/csv", width="stretch")
        if c2.button("🗑️ Clear log", width="stretch"):
            logger.clear(); st.rerun()

# ------------------------------------------------------------------ Results
with tab_res:
    sp = config.ROOT / "eval" / "results" / "summary.json"
    if sp.exists():
        data = json.loads(sp.read_text())
        sm = pd.DataFrame(data["summary"])
        st.dataframe(sm, hide_index=True)
        met = [c for c in ("precision", "recall", "f1", "map50") if c in sm]
        if met:
            st.plotly_chart(px.bar(sm.melt(id_vars="system", value_vars=met), x="variable", y="value", color="system", barmode="group",
                                   title="Trained model vs baselines (test set)"), width="stretch")
        st.caption(data.get("meta", {}).get("note", ""))
    else:
        st.info("Run `python eval\\evaluate.py --weights weights\\best.pt --data datasets\\roadsense\\data.yaml` to fill this tab.")

# ------------------------------------------------------------------ About
with tab_about:
    st.markdown("""
**How it works**  
Camera frame → **YOLOv8** detects potholes / speed-breakers → **alert engine** requires the hazard in several frames (no flicker), estimates severity and distance from where the box sits in the image → **beep + on-screen alert** → logged to a **hazard map**.

**Honest limits**
- An *assistive alert*, not a safety guarantee. Never rely on it instead of watching the road.
- Accuracy drops at night, in rain, shadows and on unusual road surfaces.
- "Distance" is a rough estimate from the image position, not a measurement.
- Map positions are simulated unless you supply real GPS.
""")
