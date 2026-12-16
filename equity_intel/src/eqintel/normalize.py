"""Map XBRL us-gaap tags to canonical metrics (first match wins per filing/period)."""

CANONICAL = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "total_equity": ["StockholdersEquity"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "inventory": ["InventoryNet"],
    "op_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "d_and_a": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization"],
}
TAG_TO_METRIC = {t: m for m, tags in CANONICAL.items() for t in tags}
_PRIORITY = {t: i for m, tags in CANONICAL.items() for i, t in enumerate(tags)}


def period_type(form, fp, start, end):
    if start is None:
        return "instant"
    return "FY" if fp == "FY" else "Q"


def parse_companyfacts(payload: dict):
    """SEC companyfacts JSON -> list of fundamental rows (without entity_id/source/ingested_at).
    Keeps the full restatement history (one row per filing) for point-in-time use."""
    rows = {}
    facts = payload.get("facts", {}).get("us-gaap", {})
    for tag, body in facts.items():
        metric = TAG_TO_METRIC.get(tag)
        if not metric:
            continue
        for unit, items in body.get("units", {}).items():
            for it in items:
                if "end" not in it or "filed" not in it or it.get("val") is None:
                    continue
                ptype = period_type(it.get("form"), it.get("fp"), it.get("start"), it["end"])
                if ptype == "Q" and it.get("start"):  # keep only ~quarterly durations
                    from datetime import date
                    d = (date.fromisoformat(it["end"]) - date.fromisoformat(it["start"])).days
                    if not 60 <= d <= 120:
                        continue
                key = (metric, it["end"], ptype, it["filed"])
                prio = _PRIORITY[tag]
                if key not in rows or prio < rows[key][0]:
                    rows[key] = (prio, dict(metric=metric, period_end=it["end"], period_type=ptype,
                                            value=float(it["val"]), unit=unit, filed_at=it["filed"],
                                            form=it.get("form"), accession=it.get("accn")))
    return [r for _, r in rows.values()]
