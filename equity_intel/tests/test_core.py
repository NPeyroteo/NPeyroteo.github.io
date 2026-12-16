import sqlite3
import pandas as pd
import pytest
from eqintel import db, entities, quality, graph, normalize, book_adapter
from eqintel.ingest import prices, fred, edgar


@pytest.fixture
def con():
    return db.connect(":memory:")


def test_entity_resolution_by_any_identifier(con):
    a = entities.get_or_create(con, "Apple Inc", {"cik": "320193", "ticker": "AAPL"}, "sec_edgar")
    b = entities.get_or_create(con, "APPLE INC.", {"cik": "0000320193"}, "sec_edgar")
    assert a == b
    assert entities.find(con, "ticker", "aapl") == a


COMPANYFACTS = {"entityName": "ACME", "facts": {"us-gaap": {
    "Assets": {"units": {"USD": [{"end": "2023-12-31", "val": 100, "filed": "2024-02-01", "form": "10-K", "accn": "a1", "fp": "FY"}]}},
    "Liabilities": {"units": {"USD": [{"end": "2023-12-31", "val": 60, "filed": "2024-02-01", "form": "10-K", "accn": "a1", "fp": "FY"}]}},
    "StockholdersEquity": {"units": {"USD": [{"end": "2023-12-31", "val": 10, "filed": "2024-02-01", "form": "10-K", "accn": "a1", "fp": "FY"}]}},
    "Revenues": {"units": {"USD": [
        {"start": "2023-01-01", "end": "2023-12-31", "val": 50, "filed": "2024-02-01", "form": "10-K", "accn": "a1", "fp": "FY"},
        {"start": "2023-01-01", "end": "2023-12-31", "val": 52, "filed": "2024-08-01", "form": "10-K/A", "accn": "a2", "fp": "FY"},
        {"start": "2023-01-01", "end": "2023-09-30", "val": 40, "filed": "2023-11-01", "form": "10-Q", "accn": "q3", "fp": "Q3"}]}},
}}}


def test_companyfacts_keeps_restatements_and_drops_ytd(con):
    rows = normalize.parse_companyfacts(COMPANYFACTS)
    rev = [r for r in rows if r["metric"] == "revenue"]
    assert {(r["filed_at"], r["value"]) for r in rev} == {("2024-02-01", 50.0), ("2024-08-01", 52.0)}  # 9-month YTD dropped


def test_fundamental_store_and_balance_identity(con):
    eid = entities.get_or_create(con, "ACME", {"cik": "1"}, "sec_edgar")
    edgar.store_facts(con, eid, COMPANYFACTS)
    assert quality.check_fundamentals(con) == 1  # 100 != 60+10
    assert quality.check_coverage(con) == 1       # net_income missing


def test_price_quality_checks(con):
    eid = entities.get_or_create(con, "X", {"ticker": "X"}, "manual")
    csv = "Date,Open,High,Low,Close,Volume\n2024-01-02,10,11,9,10,100\n2024-01-03,10,9,9,10,100\n2024-02-20,10,30,9,25,100\n"
    prices.store_prices(con, eid, prices.parse_ohlcv_csv(csv))
    n = quality.check_prices(con)
    checks = {r[0] for r in con.execute("SELECT check_name FROM quality_issue")}
    assert {"ohlc_inconsistent", "price_gap", "extreme_return"} <= checks and n >= 3


def test_vendor_reconciliation(con):
    eid = entities.get_or_create(con, "X", {"ticker": "X"}, "manual")
    now = db.utcnow()
    for src, c in (("stooq", 100.0), ("finra", 110.0)):
        con.execute("INSERT INTO price_daily VALUES (?,?,?,?,?,?,?,?,?,?)", (eid, "2024-01-02", c, c, c, c, c, 1, src, now))
    assert quality.reconcile_prices(con) == 1


def test_relationship_requires_source_and_valid_pct(con):
    a = entities.get_or_create(con, "A", {"ticker": "A"}, "manual")
    b = entities.get_or_create(con, "B", {"ticker": "B"}, "manual")
    with pytest.raises(ValueError):
        graph.add_relationship(con, a, b, "supplier_of", "manual", "", "2024-01-01", 0.9)
    with pytest.raises(sqlite3.IntegrityError):
        graph.add_relationship(con, a, b, "owns", "manual", "doc", "2024-01-01", 0.9, ownership_pct=150)
    with pytest.raises(sqlite3.IntegrityError):
        graph.add_relationship(con, a, b, "owns", "manual", "doc", "2024-01-01", 1.5)


def test_supply_chain_downstream(con):
    ids = [entities.get_or_create(con, n, {"ticker": n}, "manual") for n in "ABCD"]
    for x, y, conf in ((0, 1, 0.9), (1, 2, 0.8), (2, 3, 0.2)):
        graph.add_relationship(con, ids[x], ids[y], "supplier_of", "manual", "10-K", "2024-01-01", conf)
    assert graph.downstream(con, ids[0]) == {ids[1], ids[2]}  # low-confidence edge excluded


def test_fred_parse_and_source_flags(con):
    assert fred.parse_observations({"observations": [{"date": "2024-01-01", "value": "."}, {"date": "2024-01-02", "value": "5.3"}]}) == [("2024-01-01", None), ("2024-01-02", 5.3)]
    assert any(b["source_id"] == "stooq" for b in __import__("eqintel.sources", fromlist=["x"]).commercial_blockers(con))


def test_license_registry_import(con, tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("id,fonte,series_exemplo,uso_crisisradar,frequencia,historico_gratis,licenca_resumo,edicao_publica,verificacao,url,nota\n"
                 "fred_ice,FRED ICE,x,x,d,x,reproducao proibida,nao,2026-12-10,http://x,n\n"
                 "sec_edgar,SEC,x,x,d,x,dominio publico,sim,2026-12-10,http://y,n\n")
    assert book_adapter.import_license_registry(con, str(p)) == 2
    r = con.execute("SELECT commercial_use FROM source WHERE source_id='cr_fred_ice'").fetchone()[0]
    assert r == "no"
