import argparse, os, json
from .db import connect
from . import quality
from .sources import commercial_blockers


def main(argv=None):
    p = argparse.ArgumentParser("eqintel")
    p.add_argument("--db", default="eqintel.db")
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("seed-universe"); u.add_argument("--limit", type=int)
    f = sub.add_parser("edgar"); f.add_argument("cik")
    m = sub.add_parser("fred"); m.add_argument("series", nargs="*")
    sub.add_parser("quality")
    sub.add_parser("licenses")
    a = p.parse_args(argv)
    con = connect(a.db)
    ua = os.environ.get("EQINTEL_USER_AGENT")
    if a.cmd in ("seed-universe", "edgar") and not ua:
        p.error("set EQINTEL_USER_AGENT='YourCompany contact@example.com' (SEC fair-access policy)")
    if a.cmd == "seed-universe":
        from .ingest.edgar import ingest_universe; ingest_universe(con, ua, a.limit)
    elif a.cmd == "edgar":
        from .ingest.edgar import ingest_company; ingest_company(con, a.cik, ua)
    elif a.cmd == "fred":
        from .ingest.fred import ingest_series, DEFAULT_SERIES
        key = os.environ.get("FRED_API_KEY") or p.error("set FRED_API_KEY")
        for s in a.series or DEFAULT_SERIES: ingest_series(con, s, key)
    elif a.cmd == "quality":
        print(json.dumps(quality.run_all(con)))
    elif a.cmd == "licenses":
        print(json.dumps(commercial_blockers(con), indent=1))
