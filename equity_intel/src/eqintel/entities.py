"""Entity master: one internal id, many external identifiers."""
from .db import utcnow


def normalize_id(id_type: str, value: str) -> str:
    v = str(value).strip().upper()
    if id_type == "cik":
        v = v.lstrip("0").zfill(10)
    return v


def get_or_create(con, legal_name, identifiers: dict, source_id, country=None, sector=None):
    """Resolve by any known identifier (cik/lei/isin first, ticker last); create if unseen."""
    order = ["lei", "cik", "isin", "figi", "companies_house", "ticker"]
    for t in order:
        if t in identifiers:
            r = con.execute("SELECT entity_id FROM entity_identifier WHERE id_type=? AND id_value=?",
                            (t, normalize_id(t, identifiers[t]))).fetchone()
            if r:
                eid = r["entity_id"]
                break
    else:
        cur = con.execute("INSERT INTO entity(legal_name,country,sector,created_at) VALUES (?,?,?,?)",
                          (legal_name, country, sector, utcnow()))
        eid = cur.lastrowid
    for t, v in identifiers.items():
        con.execute("INSERT OR IGNORE INTO entity_identifier(entity_id,id_type,id_value,source_id) VALUES (?,?,?,?)",
                    (eid, t, normalize_id(t, v), source_id))
    con.commit()
    return eid


def find(con, id_type, value):
    r = con.execute("SELECT entity_id FROM entity_identifier WHERE id_type=? AND id_value=?",
                    (id_type, normalize_id(id_type, value))).fetchone()
    return r["entity_id"] if r else None
