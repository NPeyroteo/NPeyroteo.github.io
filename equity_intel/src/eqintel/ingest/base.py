import contextlib
from ..db import utcnow


@contextlib.contextmanager
def run_log(con, source_id):
    cur = con.execute("INSERT INTO ingestion_run(source_id,started_at,status) VALUES (?,?,'running')", (source_id, utcnow()))
    rid = cur.lastrowid
    state = {"rows": 0}
    try:
        yield state
        con.execute("UPDATE ingestion_run SET status='ok',finished_at=?,rows_written=? WHERE run_id=?", (utcnow(), state["rows"], rid))
    except Exception as e:
        con.execute("UPDATE ingestion_run SET status='failed',finished_at=?,error=? WHERE run_id=?", (utcnow(), str(e)[:500], rid))
        raise
    finally:
        con.commit()
