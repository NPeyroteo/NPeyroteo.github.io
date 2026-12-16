"""Data quality engine. Each check writes rows to quality_issue; returns counts."""
from .db import utcnow


def _issue(con, check, sev, eid, detail):
    con.execute("INSERT INTO quality_issue(detected_at,check_name,severity,entity_id,detail) VALUES (?,?,?,?,?)",
                (utcnow(), check, sev, eid, detail))


def check_prices(con, max_gap_days=7, max_abs_return=0.5):
    import pandas as pd
    n = 0
    for (eid,) in con.execute("SELECT DISTINCT entity_id FROM price_daily").fetchall():
        df = pd.read_sql_query("SELECT date,open,high,low,close,volume FROM price_daily WHERE entity_id=? ORDER BY date",
                               con, params=(eid,))
        bad = df[(df.high < df[["open", "close", "low"]].max(axis=1)) | (df.low > df[["open", "close", "high"]].min(axis=1))
                 | (df.close <= 0)]
        for d in bad.date:
            _issue(con, "ohlc_inconsistent", "error", eid, f"{d}: OHLC/negative price violation"); n += 1
        d = pd.to_datetime(df.date)
        for i in (d.diff().dt.days > max_gap_days).to_numpy().nonzero()[0]:
            _issue(con, "price_gap", "warn", eid, f"gap before {df.date[i]}"); n += 1
        ret = df.close.pct_change().abs()
        for i in ret[ret > max_abs_return].index:
            _issue(con, "extreme_return", "warn", eid, f"{df.date[i]}: |ret|={ret[i]:.0%} (split? bad tick?)"); n += 1
    con.commit()
    return n


def check_fundamentals(con, tol=0.02):
    """Accounting identity: assets = liabilities + equity (within tol), per filing/period."""
    n = 0
    rows = con.execute("""
      SELECT a.entity_id, a.period_end, a.filed_at, a.value AS assets, l.value AS liab, e.value AS eq
      FROM fundamental a
      JOIN fundamental l ON l.entity_id=a.entity_id AND l.period_end=a.period_end AND l.filed_at=a.filed_at AND l.metric='total_liabilities'
      JOIN fundamental e ON e.entity_id=a.entity_id AND e.period_end=a.period_end AND e.filed_at=a.filed_at AND e.metric='total_equity'
      WHERE a.metric='total_assets'""").fetchall()
    for r in rows:
        if r["assets"] and abs(r["assets"] - r["liab"] - r["eq"]) / abs(r["assets"]) > tol:
            _issue(con, "balance_identity", "warn", r["entity_id"],
                   f"{r['period_end']} (filed {r['filed_at']}): A={r['assets']:.0f} vs L+E={r['liab']+r['eq']:.0f}"); n += 1
    con.commit()
    return n


def check_coverage(con, required=("revenue", "net_income", "total_assets")):
    n = 0
    for (eid,) in con.execute("SELECT entity_id FROM entity WHERE entity_type='company'").fetchall():
        have = {r[0] for r in con.execute("SELECT DISTINCT metric FROM fundamental WHERE entity_id=?", (eid,))}
        miss = [m for m in required if m not in have]
        if have and miss:
            _issue(con, "missing_metrics", "info", eid, "missing: " + ",".join(miss)); n += 1
    con.commit()
    return n


def reconcile_prices(con, tol=0.01):
    """Cross-vendor reconciliation: flag closes differing >tol between two sources."""
    rows = con.execute("""SELECT a.entity_id,a.date,a.close c1,b.close c2,a.source_id s1,b.source_id s2
      FROM price_daily a JOIN price_daily b ON a.entity_id=b.entity_id AND a.date=b.date AND a.source_id<b.source_id""").fetchall()
    n = 0
    for r in rows:
        if r["c1"] and abs(r["c1"] - r["c2"]) / r["c1"] > tol:
            _issue(con, "vendor_mismatch", "warn", r["entity_id"], f"{r['date']}: {r['s1']}={r['c1']} vs {r['s2']}={r['c2']}"); n += 1
    con.commit()
    return n


def run_all(con):
    return {"prices": check_prices(con), "fundamentals": check_fundamentals(con),
            "coverage": check_coverage(con), "reconcile": reconcile_prices(con)}
