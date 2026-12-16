"""Strategy A — Momentum & price dislocations. Input: long DataFrame
columns [security_id, date, open, high, low, close, volume] (close should be adjusted).
All features at date t use data <= t only (no look-ahead)."""
import numpy as np
import pandas as pd


def features(px: pd.DataFrame, sector: pd.Series | None = None) -> pd.DataFrame:
    px = px.sort_values(["security_id", "date"]).copy()
    g = px.groupby("security_id", group_keys=False)
    px["ret_1d"] = g["close"].pct_change()
    prev_close = g["close"].shift(1)
    px["gap_pct"] = px["open"] / prev_close - 1
    px["rel_volume"] = px["volume"] / g["volume"].transform(lambda s: s.shift(1).rolling(50, min_periods=20).mean())
    tr = pd.concat([px.high - px.low, (px.high - prev_close).abs(), (px.low - prev_close).abs()], axis=1).max(axis=1)
    px["tr"] = tr
    px["atr14"] = px.groupby("security_id")["tr"].transform(lambda s: s.rolling(14, min_periods=10).mean())
    px["atr_pct"] = px["atr14"] / px["close"]
    px["vol_20d"] = g["ret_1d"].transform(lambda s: s.rolling(20, min_periods=15).std() * np.sqrt(252))
    px["vol_60d"] = g["ret_1d"].transform(lambda s: s.rolling(60, min_periods=40).std() * np.sqrt(252))
    px["ret_z"] = px["ret_1d"] / g["ret_1d"].transform(lambda s: s.shift(1).rolling(60, min_periods=30).std())
    px["mom_12_1"] = g["close"].shift(21) / g["close"].shift(252) - 1
    px["mom_3m"] = g["close"].pct_change(63)
    px["accel"] = px["mom_3m"] - g["mom_3m"].shift(21)
    px["hi_252_prev"] = g["close"].transform(lambda s: s.shift(1).rolling(252, min_periods=120).max())
    px["breakout"] = px["close"] > px["hi_252_prev"]
    # cross-sectional (same-date) relative strength and sector-relative return
    px["rel_strength"] = px.groupby("date")["mom_3m"].rank(pct=True)
    if sector is not None:
        px["sector"] = px["security_id"].map(sector)
        px["sector_rel_ret"] = px["ret_1d"] - px.groupby(["date", "sector"])["ret_1d"].transform("median")
    return px.drop(columns=["tr"])


def dislocations(feat: pd.DataFrame, date, min_abs_ret=0.07, min_rel_vol=3.0) -> pd.DataFrame:
    """Names that moved >=7% on >=3x volume on `date`, with the six investigation questions
    left as explicit flags for enrichment (news / earnings / estimates / short interest / sector / peers)."""
    d = feat[feat["date"] == pd.Timestamp(date)]
    hit = d[(d.ret_1d.abs() >= min_abs_ret) & (d.rel_volume >= min_rel_vol)].copy()
    hit["direction"] = np.where(hit.ret_1d > 0, "up", "down")
    if "sector_rel_ret" in hit:
        hit["sector_driven"] = hit.sector_rel_ret.abs() < 0.5 * hit.ret_1d.abs()
    for q in ("has_news", "had_earnings", "estimate_change", "short_interest_high", "peers_not_reacted"):
        hit[q] = pd.NA  # to be filled by Phase 3/4 enrichment; never guessed
    return hit.sort_values("ret_z", key=abs, ascending=False)
