import numpy as np
import pandas as pd


def historical_var_es(ret: pd.Series, alpha=0.05) -> dict:
    r = ret.dropna()
    var = -np.quantile(r, alpha)
    return {"VaR": var, "ES": -r[r <= -var].mean() if (r <= -var).any() else var}


def exposures(weights: pd.Series, sector: pd.Series) -> pd.Series:
    return weights.groupby(sector.reindex(weights.index)).sum().sort_values(ascending=False)


def check_limits(weights: pd.Series, sector: pd.Series, max_name=0.05, max_sector=0.30) -> list[str]:
    """Verifiable limits: returns list of breaches (empty = OK)."""
    out = [f"name {k} {v:.1%} > {max_name:.0%}" for k, v in weights.items() if v > max_name + 1e-12]
    out += [f"sector {k} {v:.1%} > {max_sector:.0%}" for k, v in exposures(weights, sector).items() if v > max_sector + 1e-12]
    return out


def portfolio_vol(weights: pd.Series, returns: pd.DataFrame, periods=252) -> float:
    cov = returns[weights.index].cov() * periods
    return float(np.sqrt(weights @ cov @ weights))
