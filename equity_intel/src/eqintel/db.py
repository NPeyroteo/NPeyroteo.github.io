import sqlite3
from importlib import resources
from datetime import datetime, timezone


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: str = ":memory:") -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    sql = resources.files("eqintel").joinpath("schema.sql").read_text()
    con.executescript(sql)
    from .sources import register_default_sources
    register_default_sources(con)
    return con
