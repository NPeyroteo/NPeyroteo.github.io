"""Collects machine + project status into one JSON-able dict. Every probe is best-effort:
a failing probe yields {"error": ...} and never breaks the dashboard. Read-only everywhere."""
import json, os, platform, shutil, subprocess, sqlite3, time
from datetime import datetime, timezone
from pathlib import Path


def _run(cmd, cwd=None, timeout=20):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def probe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}


def git_status(repo):
    if not (Path(repo) / ".git").exists():
        return {"error": "not a git repo"}
    return {"branch": _run(["git", "branch", "--show-current"], repo),
            "dirty_files": len([l for l in _run(["git", "status", "--porcelain"], repo).splitlines() if l]),
            "commits": [dict(zip(("sha", "when", "msg"), l.split("|", 2)))
                        for l in _run(["git", "log", "-8", "--pretty=%h|%cr|%s"], repo).splitlines() if "|" in l]}


def system():
    du = shutil.disk_usage(str(Path.home()))
    load = os.getloadavg() if hasattr(os, "getloadavg") else (None,) * 3
    return {"host": platform.node(), "os": platform.platform(), "python": platform.python_version(),
            "disk_free_gb": round(du.free / 1e9, 1), "disk_used_pct": round(du.used / du.total * 100, 1),
            "load_1_5_15": [round(x, 2) if x is not None else None for x in load]}


def processes(patterns=("python", "pytest", "book", "alpha", "eqintel")):
    out = _run(["ps", "-axo", "pid,etime,pcpu,pmem,command"])
    rows = []
    for l in out.splitlines()[1:]:
        low = l.lower()
        if any(p in low for p in patterns) and "ps -axo" not in low:
            parts = l.split(None, 4)
            if len(parts) == 5:
                rows.append({"pid": parts[0], "elapsed": parts[1], "cpu": parts[2], "mem": parts[3], "cmd": parts[4][:140]})
    return rows[:25]


def launchd(label_substr="jarvis"):
    out = _run(["launchctl", "list"])
    if out.startswith("ERROR"):
        return {"error": out}
    jobs = []
    for l in out.splitlines()[1:]:
        p = l.split("\t")
        if len(p) == 3 and label_substr in p[2]:
            jobs.append({"label": p[2], "pid": None if p[0] == "-" else p[0], "last_exit": p[1],
                         "state": "running" if p[0] != "-" else ("ok" if p[1] == "0" else "failed")})
    return jobs


def book_freshness(book_db):
    c = sqlite3.connect(f"file:{book_db}?mode=ro", uri=True)
    q = lambda s: c.execute(s).fetchone()[0]  # noqa: E731
    return {"db_mb": round(os.path.getsize(book_db) / 1e6), "titulos": q("select count(*) from titulos"),
            "precos_rows": q("select count(*) from precos"), "precos_last_date": q("select max(data) from precos"),
            "fundamentos_last_filed": q("select max(entregue) from fundamentos"),
            "revisoes_last": q("select max(data) from revisoes")}


def eqintel_db(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    runs = [dict(zip(("source", "started", "status", "rows"), r)) for r in c.execute(
        "select source_id,started_at,status,rows_written from ingestion_run order by run_id desc limit 10")]
    issues = [dict(zip(("check", "severity", "n"), r)) for r in c.execute(
        "select check_name,severity,count(*) from quality_issue group by 1,2 order by 3 desc")]
    return {"recent_runs": runs, "quality_issues": issues}


def tail_logs(dirs, n=12, max_files=6):
    files = []
    for d in dirs:
        files += [p for p in Path(d).expanduser().glob("*.log") if p.is_file()]
    files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:max_files]
    return [{"file": str(p.name), "age_min": round((time.time() - p.stat().st_mtime) / 60),
             "tail": p.read_text(errors="replace").splitlines()[-n:]} for p in files]


def json_file(path):
    return json.loads(Path(path).expanduser().read_text())


def collect(cfg: dict) -> dict:
    """cfg keys (all optional): repo, book_db, eqintel_db, log_dirs, smoke_glob_dir, roadmap."""
    here = Path(__file__).parent
    out = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "system": probe(system), "processes": probe(processes),
           "launchd": probe(launchd),
           "roadmap": probe(lambda: json_file(cfg.get("roadmap") or here / "roadmap.json"))}
    if cfg.get("repo"): out["git"] = probe(lambda: git_status(cfg["repo"]))
    if cfg.get("book_db"): out["book"] = probe(lambda: book_freshness(os.path.expanduser(cfg["book_db"])))
    if cfg.get("eqintel_db"): out["eqintel_db"] = probe(lambda: eqintel_db(os.path.expanduser(cfg["eqintel_db"])))
    if cfg.get("log_dirs"): out["logs"] = probe(lambda: tail_logs(cfg["log_dirs"]))
    if cfg.get("results_dir"):
        d = Path(cfg["results_dir"]).expanduser()
        out["results"] = probe(lambda: [{"file": p.name, "data": json.loads(p.read_text())}
                                        for p in sorted(d.glob("*.json"))[-5:]])
    return out
