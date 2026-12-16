"""FRED observations (needs a free API key in env FRED_API_KEY)."""
import requests
from ..db import utcnow
from .base import run_log

SRC = "fred"
DEFAULT_SERIES = ["DFF", "DGS10", "DGS2", "CPIAUCSL", "UNRATE", "INDPRO", "BAMLH0A0HYM2"]


def parse_observations(payload):
    out = []
    for o in payload.get("observations", []):
        v = None if o["value"] in (".", "", None) else float(o["value"])
        out.append((o["date"], v))
    return out


def ingest_series(con, series_id, api_key):
    with run_log(con, SRC) as st:
        r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                         params={"series_id": series_id, "api_key": api_key, "file_type": "json"}, timeout=30)
        r.raise_for_status()
        now = utcnow()
        obs = parse_observations(r.json())
        con.executemany("INSERT OR REPLACE INTO macro_series VALUES (?,?,?,?,?)",
                        [(series_id, d, v, SRC, now) for d, v in obs])
        st["rows"] = len(obs)
