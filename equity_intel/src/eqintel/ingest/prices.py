"""Daily price ingestion. Prototype adapter reads CSV (Stooq format or any OHLCV CSV).
Stooq licence is unclear -> flagged 'verify'; swap for a licensed vendor before launch."""
import io
import pandas as pd
import requests
from ..db import utcnow
from .base import run_log

SRC = "stooq"


def parse_ohlcv_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "adj_close" not in df:
        df["adj_close"] = df["close"]
    return df[["date", "open", "high", "low", "close", "adj_close", "volume"]]


def store_prices(con, entity_id, df, source_id=SRC):
    now = utcnow()
    con.executemany(
        "INSERT OR REPLACE INTO price_daily VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(entity_id, str(r.date)[:10], r.open, r.high, r.low, r.close, r.adj_close, r.volume, source_id, now)
         for r in df.itertuples()])
    con.commit()
    return len(df)


def ingest_stooq(con, entity_id, ticker):
    with run_log(con, SRC) as st:
        r = requests.get(f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d", timeout=30)
        r.raise_for_status()
        st["rows"] = store_prices(con, entity_id, parse_ohlcv_csv(r.text))
