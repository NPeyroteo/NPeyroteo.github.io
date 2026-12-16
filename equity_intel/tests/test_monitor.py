import json, sqlite3
from eqintel import db
from eqintel.monitor import collect, render


def test_collect_and_render_survive_missing_probes(tmp_path):
    con = db.connect(str(tmp_path / "e.db")); con.execute("INSERT INTO ingestion_run(source_id,started_at,status,rows_written) VALUES ('fred','2026-12-16T00:00:00Z','ok',7)")
    con.commit(); con.close()
    s = collect.collect({"repo": str(tmp_path), "book_db": str(tmp_path / "missing.db"), "eqintel_db": str(tmp_path / "e.db"), "log_dirs": [str(tmp_path)]})
    assert s["git"]["error"] and s["book"]["error"]          # failures are data, not crashes
    assert s["eqintel_db"]["recent_runs"][0]["rows"] == 7
    page = render.render(s)
    assert "Roteiro do produto" in page and "indisponível" in page
    json.dumps(s)


def test_render_escapes_html():
    s = {"generated_at": "x", "processes": [{"pid": "1", "elapsed": "0", "cpu": "0", "mem": "0", "cmd": "<script>alert(1)</script>"}], "roadmap": {"phases": []}}
    assert "<script>alert" not in render.render(s)


def test_book_freshness_readonly(tmp_path):
    p = tmp_path / "b.db"; c = sqlite3.connect(p)
    c.executescript("create table titulos(isin);create table precos(data);create table fundamentos(entregue);create table revisoes(data);insert into precos values('2026-12-15');")
    c.commit(); c.close()
    assert collect.book_freshness(str(p))["precos_last_date"] == "2026-12-15"
