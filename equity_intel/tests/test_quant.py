import numpy as np
import pandas as pd
import pytest
from eqintel.quant import scanner, backtest, scoring, risk


def synth(n_days=400, n_sec=60, seed=1, alpha=0.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    z = rng.normal(size=n_sec)  # latent "quality" known ex-ante
    r = rng.normal(0.0003, 0.01, (n_days, n_sec)) + alpha * z
    ret = pd.DataFrame(r, index=dates, columns=[f"S{i}" for i in range(n_sec)])
    return ret, pd.DataFrame(np.tile(z, (n_days, 1)), index=dates, columns=ret.columns)


def test_signal_lag_blocks_lookahead():
    ret, _ = synth()
    perfect = ret.copy()  # signal = today's return => pure look-ahead if traded same day
    same = backtest.run(perfect, ret, lag=0, cost_bps=0, slippage_bps=0, max_weight=1)
    lagged = backtest.run(perfect, ret, lag=1, cost_bps=0, slippage_bps=0, max_weight=1)
    assert metrics_sharpe(same) > 10 and abs(metrics_sharpe(lagged)) < 3


def metrics_sharpe(res):
    return backtest.metrics(res["returns"])["sharpe"]


def test_skill_detected_and_beats_placebo():
    ret, z = synth(alpha=0.002)
    res = backtest.run(z, ret, top_frac=0.2, cost_bps=1, slippage_bps=1, max_weight=1)
    placebo = backtest.shuffle_placebo(z, ret, n=20, top_frac=0.2, cost_bps=1, slippage_bps=1, max_weight=1)
    assert metrics_sharpe(res) > placebo.quantile(0.95)


def test_costs_reduce_returns():
    ret, z = synth(alpha=0.002)
    noisy = z + np.random.default_rng(0).normal(0, 1, z.shape)  # high turnover signal
    a = backtest.run(noisy, ret, cost_bps=0, slippage_bps=0, max_weight=1)
    b = backtest.run(noisy, ret, cost_bps=20, slippage_bps=20, max_weight=1)
    assert b["returns"].sum() < a["returns"].sum() and b["turnover"] > 0


def test_walk_forward_no_overlap():
    for tr, te in backtest.walk_forward_splits(pd.bdate_range("2020-01-01", periods=300), 100, 50, embargo=5):
        assert tr.max() < te.min() and (te.min() - tr.max()).days >= 5


def test_metrics_keys():
    m = backtest.metrics(pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 500)))
    assert {"sharpe", "sortino", "calmar", "max_drawdown", "win_rate", "profit_factor"} <= m.keys()


def test_scanner_detects_dislocation_without_future_data():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2023-01-02", periods=120)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.005, 120))
    vol = np.full(120, 1e6)
    close[100] *= 1.09; close[100:] = close[100:] * 1  # +9% day
    vol[100] = 6e6
    df = pd.DataFrame({"security_id": "X", "date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": vol})
    f = scanner.features(df)
    d = scanner.dislocations(f, dates[100])
    assert len(d) == 1 and d.iloc[0].direction == "up" and pd.isna(d.iloc[0].has_news)
    # truncating the future must not change today's features
    f2 = scanner.features(df.iloc[:101])
    assert f.iloc[100].ret_z == pytest.approx(f2.iloc[100].ret_z)


def test_score_reweights_missing_and_validates():
    c = pd.DataFrame({"M": [90, 50], "F": [80, np.nan]}, index=["A", "B"])
    s = scoring.score(c, {"M": 0.5, "F": 0.5, "C": 0, "S": 0, "R": 0})
    assert s.loc["B", "score"] == 50 and s.loc["B", "coverage"] == 0.5
    with pytest.raises(ValueError):
        scoring.score(c, {"M": 0.5, "F": 0.2, "C": 0, "S": 0, "R": 0})


def test_risk_limits_and_var():
    w = pd.Series({"A": 0.06, "B": 0.04, "C": 0.04}); sec = pd.Series({"A": "T", "B": "T", "C": "E"})
    assert len(risk.check_limits(w, sec, max_name=0.05, max_sector=0.08)) == 2
    assert risk.historical_var_es(pd.Series(np.random.default_rng(0).normal(0, 0.01, 2000)))["ES"] > 0.015
