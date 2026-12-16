"""SEC EDGAR companyfacts ingestion. Requires declared User-Agent (SEC fair-access policy)."""
import time
import requests
from ..db import utcnow
from ..entities import get_or_create
from ..normalize import parse_companyfacts
from .base import run_log

SRC = "sec_edgar"
BASE = "https://data.sec.gov"


def _get(url, ua):
    r = requests.get(url, headers={"User-Agent": ua}, timeout=30)
    r.raise_for_status()
    time.sleep(0.12)  # stay well under 10 req/s
    return r.json()


def store_facts(con, entity_id, payload):
    now = utcnow()
    rows = parse_companyfacts(payload)
    con.executemany(
        "INSERT OR IGNORE INTO fundamental(entity_id,metric,period_end,period_type,value,unit,filed_at,form,accession,source_id,ingested_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [(entity_id, r["metric"], r["period_end"], r["period_type"], r["value"], r["unit"], r["filed_at"],
          r["form"], r["accession"], SRC, now) for r in rows])
    con.commit()
    return len(rows)


def ingest_company(con, cik, user_agent):
    cik10 = str(int(cik)).zfill(10)
    with run_log(con, SRC) as st:
        payload = _get(f"{BASE}/api/xbrl/companyfacts/CIK{cik10}.json", user_agent)
        eid = get_or_create(con, payload.get("entityName", cik10), {"cik": cik10}, SRC)
        st["rows"] = store_facts(con, eid, payload)
    return eid


def ingest_universe(con, user_agent, limit=None):
    """Seed the entity master from SEC's ticker->CIK map, then optionally pull facts."""
    with run_log(con, SRC) as st:
        data = _get("https://www.sec.gov/files/company_tickers.json", user_agent)
        for i, v in enumerate(data.values()):
            if limit and i >= limit:
                break
            get_or_create(con, v["title"], {"cik": v["cik_str"], "ticker": v["ticker"]}, SRC, country="US")
            st["rows"] += 1
