"""SQLite hazard log -> hazard map / CSV export."""
import sqlite3
import time

import pandas as pd

from . import config

SCHEMA = """CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, source TEXT, cls TEXT, conf REAL,
severity TEXT, distance TEXT, lat REAL, lon REAL, frame_idx INTEGER)"""


def _con():
    config.DB_PATH.parent.mkdir(exist_ok=True)
    c = sqlite3.connect(config.DB_PATH)
    c.execute(SCHEMA)
    return c


def log_alert(alert, source="demo", lat=None, lon=None):
    with _con() as c:
        c.execute("INSERT INTO events(ts,source,cls,conf,severity,distance,lat,lon,frame_idx) VALUES(?,?,?,?,?,?,?,?,?)",
                  (alert.ts or time.time(), source, alert.kind, alert.conf, alert.severity, alert.distance, lat, lon, alert.frame_idx))


def events(limit=1000) -> pd.DataFrame:
    with _con() as c:
        return pd.read_sql_query("SELECT * FROM events ORDER BY id DESC LIMIT ?", c, params=(limit,))


def clear():
    with _con() as c:
        c.execute("DELETE FROM events")


def interpolate(start: tuple, end: tuple, frac: float) -> tuple:
    """Simulated GPS: straight line between two points (label it as simulated in the UI unless a real track is used)."""
    frac = max(0.0, min(1.0, frac))
    return (start[0] + (end[0] - start[0]) * frac, start[1] + (end[1] - start[1]) * frac)
