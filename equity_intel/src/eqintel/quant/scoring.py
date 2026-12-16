"""Opportunity score = w1*M + w2*F + w3*C + w4*S + w5*R, each component 0-100 (cross-sectional percentile).
Weights are config, default equal; they must be calibrated on a training period and frozen
(see calibrate_weights) - never tuned on the evaluation window."""
import numpy as np
import pandas as pd

COMPONENTS = ["M", "F", "C", "S", "R"]
DEFAULT_WEIGHTS = {c: 0.2 for c in COMPONENTS}


def pct_score(s: pd.Series, higher_is_better=True) -> pd.Series:
    r = s.rank(pct=True) * 100
    return r if higher_is_better else 100 - r


def score(components: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """components: index=security_id, columns subset of M,F,C,S,R (0-100, NaN = unavailable).
    Missing components are re-weighted (not zero-filled) and reported via `coverage`."""
    w = pd.Series(weights or DEFAULT_WEIGHTS)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("weights must sum to 1")
    c = components.reindex(columns=COMPONENTS)
    avail = c.notna()
    ww = avail.mul(w, axis=1)
    total = (c.fillna(0) * ww).sum(axis=1) / ww.sum(axis=1)
    out = c.copy()
    out["score"] = total
    out["coverage"] = ww.sum(axis=1)  # share of weight actually backed by data
    return out


def calibrate_weights(components_panel: pd.DataFrame, fwd_ret: pd.Series, train_mask: pd.Series) -> dict:
    """Weights ∝ positive mean rank-IC of each component on TRAIN rows only (index: (date, security_id))."""
    ics = {}
    tr = components_panel[train_mask]
    for c in COMPONENTS:
        if c not in tr:
            ics[c] = 0.0; continue
        ic = tr[c].groupby(level=0).apply(lambda x: x.corr(fwd_ret.reindex(x.index), method="spearman")).mean()
        ics[c] = max(float(ic), 0.0) if not np.isnan(ic) else 0.0
    tot = sum(ics.values())
    return {c: (v / tot if tot else 1 / len(COMPONENTS)) for c, v in ics.items()}
