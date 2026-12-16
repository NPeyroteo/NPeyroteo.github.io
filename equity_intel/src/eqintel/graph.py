"""Financial relationship graph. No source document => no edge."""
from .db import utcnow


def add_relationship(con, a, b, rel_type, source_id, source_document, disclosed_at,
                     confidence, exposure_usd=None, ownership_pct=None):
    if not source_document:
        raise ValueError("relationship requires a verifiable source_document")
    cur = con.execute(
        "INSERT INTO relationship(entity_a,entity_b,rel_type,exposure_usd,ownership_pct,source_id,source_document,disclosed_at,confidence)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (a, b, rel_type, exposure_usd, ownership_pct, source_id, source_document, disclosed_at, confidence))
    con.commit()
    return cur.lastrowid


def neighbors(con, entity_id, min_confidence=0.0):
    return [dict(r) for r in con.execute(
        "SELECT * FROM relationship WHERE (entity_a=? OR entity_b=?) AND confidence>=?", (entity_id, entity_id, min_confidence))]


def downstream(con, entity_id, rel_type="supplier_of", depth=3, min_confidence=0.5):
    """Entities reachable via A --rel_type--> B chains (e.g. who a supplier feeds)."""
    seen, frontier = {entity_id}, [entity_id]
    for _ in range(depth):
        nxt = []
        for e in frontier:
            for r in con.execute("SELECT entity_b FROM relationship WHERE entity_a=? AND rel_type=? AND confidence>=?",
                                 (e, rel_type, min_confidence)):
                if r[0] not in seen:
                    seen.add(r[0]); nxt.append(r[0])
        frontier = nxt
    seen.discard(entity_id)
    return seen
