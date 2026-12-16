"""Adapter to the existing 'Book' (jarvis-infra/book): reuse its ISIN-keyed, point-in-time
armazem.db instead of re-ingesting. Opens the Book DB read-only; never writes to it."""
import csv
import sqlite3
from .db import utcnow
from .entities import get_or_create

SRC = "book"


def open_book(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def import_entities(con, book):
    """titulos(isin,ticker,cik,nome,pais) -> entity + identifiers."""
    n = 0
    for isin, ticker, cik, nome, pais in book.execute("SELECT isin,ticker,cik,nome,pais FROM titulos"):
        ids = {"isin": isin}
        if cik: ids["cik"] = cik
        if ticker: ids["ticker"] = ticker
        get_or_create(con, nome or ticker or isin, ids, "manual", country=pais); n += 1
    return n


def import_prices(con, book, isin, entity_id):
    now = utcnow()
    rows = book.execute("SELECT data,abertura,maximo,minimo,fecho,fecho_aj,volume FROM precos WHERE isin=?", (isin,)).fetchall()
    con.executemany("INSERT OR REPLACE INTO price_daily VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(entity_id, *r, "stooq", now) for r in rows])  # TODO: register Book's real price source
    con.commit()
    return len(rows)


def import_license_registry(con, csv_path):
    """Load CrisisRadar's licencas_fontes.csv into our source registry (verification dates kept in notes)."""
    n = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pub = (r.get("edicao_publica") or "").strip().lower()
            commercial = "yes" if pub == "sim" else ("no" if pub.startswith("nao") else "verify")
            con.execute(
                "INSERT OR REPLACE INTO source(source_id,name,url,license,commercial_use,redistribution,notes) VALUES (?,?,?,?,?,?,?)",
                ("cr_" + r["id"], r["fonte"], r.get("url") or "-", r.get("licenca_resumo") or "?", commercial,
                 "yes" if pub == "sim" else ("no" if commercial == "no" else "verify"),
                 f"verificado {r.get('verificacao')}; {r.get('nota','')}"))
            n += 1
    con.commit()
    return n


def load_price_panel(book, start="2010-01-01", end="2023-12-31", min_days=500):
    """Long OHLCV frame from the Book, keyed by ISIN (security_id). `end` defaults to 2023-12-31:
    alpha-engine's 2024-2026 holdout is locked, so research code must not read past it."""
    import pandas as pd
    df = pd.read_sql_query(
        "SELECT isin AS security_id, data AS date, abertura AS open, maximo AS high, minimo AS low, "
        "fecho_aj AS close, volume FROM precos WHERE data>=? AND data<=? AND isin NOT LIKE 'TK:%'",
        book, params=(start, end), parse_dates=["date"])
    n = df.groupby("security_id")["date"].transform("count")
    return df[n >= min_days]
