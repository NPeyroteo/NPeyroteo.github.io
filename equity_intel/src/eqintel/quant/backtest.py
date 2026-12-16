"""Backtesting with explicit protections: signal at t is traded at t+1 (lag), costs + slippage,
liquidity cap, walk-forward splits, and the metrics required by the spec."""
import numpy as np
import pandas as pd


def metrics(ret: pd.Series, periods=252, bench: pd.Series | None = None, turnover: float | None = None) -> dict:
    r = ret.dropna()
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    ann = eq.iloc[-1] ** (periods / len(r)) - 1
    vol = r.std() * np.sqrt(periods)
    down = r[r < 0].std() * np.sqrt(periods)
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    out = {"cagr": ann, "vol": vol, "sharpe": r.mean() / r.std() * np.sqrt(periods) if r.std() else np.nan,
           "sortino": r.mean() * periods / down if down else np.nan, "max_drawdown": dd.min(),
           "calmar": ann / abs(dd.min()) if dd.min() < 0 else np.nan, "win_rate": (r > 0).mean(),
           "profit_factor": gains / losses if losses else np.inf}
    if turnover is not None:
        out["turnover"] = turnover
    if bench is not None:
        b = bench.reindex(r.index).fillna(0)
        out["excess_cagr"] = ann - ((1 + b).cumprod().iloc[-1] ** (periods / len(r)) - 1)
    return out


def run(signal: pd.DataFrame, returns: pd.DataFrame, top_frac=0.1, lag=1, cost_bps=5.0, slippage_bps=5.0,
        liquidity: pd.DataFrame | None = None, max_weight=0.05) -> dict:
    """signal/returns: wide DataFrames (index=date, columns=security_id). Long top decile, equal-weight.
    Weights decided on date t are applied from t+lag (default 1) -> no look-ahead.
    liquidity: optional wide $ADV; names with NaN/0 ADV are not tradable."""
    sig = signal.reindex_like(returns)
    if liquidity is not None:
        sig = sig.where(liquidity.reindex_like(returns) > 0)
    rank = sig.rank(axis=1, pct=True)
    pick = rank >= (1 - top_frac)
    w = pick.div(pick.sum(axis=1).replace(0, np.nan), axis=0).clip(upper=max_weight).fillna(0)
    w = w.shift(lag).fillna(0)  # <- the look-ahead guard
    gross = (w * returns.fillna(0)).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(0)
    net = gross - turn * (cost_bps + slippage_bps) / 1e4
    return {"returns": net, "gross": gross, "turnover": float(turn.mean()), "weights": w}


def walk_forward_splits(dates, train_len, test_len, embargo=5):
    """Expanding-window walk-forward with embargo between train and test."""
    dates = pd.DatetimeIndex(dates).sort_values()
    i = train_len
    while i + embargo + test_len <= len(dates):
        yield dates[:i], dates[i + embargo:i + embargo + test_len]
        i += test_len


def shuffle_placebo(signal: pd.DataFrame, returns: pd.DataFrame, n=50, seed=0, **kw) -> pd.Series:
    """Sharpe of the strategy when the cross-section is randomly permuted each date: a skill-free null."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = signal.copy()
        s.loc[:, :] = np.apply_along_axis(rng.permutation, 1, signal.values)
        out.append(metrics(run(s, returns, **kw)["returns"]).get("sharpe", np.nan))
    return pd.Series(out)
