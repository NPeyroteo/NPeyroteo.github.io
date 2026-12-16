"""Self-contained HTML dashboard (no external assets). Auto-refreshes when served locally."""
import html, json

CSS = """:root{--bg:#0e1117;--card:#161b22;--ink:#e6edf3;--mut:#8b949e;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--acc:#58a6ff;--line:#30363d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif}
header{padding:18px 24px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px}
h1{font-size:18px;margin:0}h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);margin:0 0 10px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;padding:18px 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.wide{grid-column:1/-1}
.kpi{display:flex;gap:18px;flex-wrap:wrap}.kpi div b{display:block;font-size:20px}.kpi span{color:var(--mut);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:500}.pill{padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid currentColor}
.ok,.done{color:var(--ok)}.warn,.doing{color:var(--warn)}.bad,.failed{color:var(--bad)}.todo{color:var(--mut)}
.bar{height:8px;background:#21262d;border-radius:4px;overflow:hidden;margin:4px 0 8px}.bar i{display:block;height:100%;background:var(--ok)}
pre{margin:0;white-space:pre-wrap;color:var(--mut);font-size:12px;max-height:160px;overflow:auto}.err{color:var(--bad)}.small{color:var(--mut);font-size:12px}"""

e = html.escape


def _pill(state):
    cls = {"running": "doing", "ok": "ok", "failed": "failed"}.get(state, state)
    return f'<span class="pill {cls}">{e(str(state))}</span>'


def _err(d):
    return f'<div class="err">indisponível: {e(d["error"])}</div>' if isinstance(d, dict) and "error" in d else None


def _roadmap(rm):
    if (x := _err(rm)): return x
    out, tot, done = [], 0, 0
    for ph in rm["phases"]:
        items = ph["items"]; d = sum(1 for _, s in items if s == "done"); tot += len(items); done += d
        out.append(f'<div><b>Fase {ph["id"]} — {e(ph["name"])}</b> <span class="small">{d}/{len(items)}</span>'
                   f'<div class="bar"><i style="width:{100*d/len(items):.0f}%"></i></div>'
                   + "".join(f'<div class="{s}">{ {"done":"✓","doing":"●","todo":"○"}[s]} {e(t)}</div>' for t, s in items) + "</div>")
    return f'<div class="kpi"><div><b>{100*done//max(tot,1)}%</b><span>concluído ({done}/{tot})</span></div></div><br>' + "".join(out)


def _table(rows, cols):
    if not rows: return '<span class="small">sem dados</span>'
    return "<table><tr>" + "".join(f"<th>{e(c)}</th>" for c in cols) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{e(str(r.get(c,'')))}</td>" for c in cols) + "</tr>" for r in rows) + "</table>"


def render(s: dict, refresh_seconds=0) -> str:
    cards = []
    sy = s.get("system", {})
    if not _err(sy):
        cards.append(f'<div class="card"><h2>Máquina</h2><div class="kpi"><div><b>{e(str(sy.get("disk_free_gb")))} GB</b><span>disco livre ({sy.get("disk_used_pct")}% usado)</span></div>'
                     f'<div><b>{e(str(sy.get("load_1_5_15")))}</b><span>carga 1/5/15 min</span></div></div>'
                     f'<p class="small">{e(str(sy.get("host")))} · {e(str(sy.get("os")))} · python {e(str(sy.get("python")))}</p></div>')
    if "book" in s:
        b = s["book"]
        cards.append('<div class="card"><h2>Book (dados)</h2>' + (_err(b) or
            f'<div class="kpi"><div><b>{b["precos_last_date"]}</b><span>último preço</span></div><div><b>{b["fundamentos_last_filed"]}</b><span>último facto XBRL entregue</span></div></div>'
            f'<p class="small">{b["titulos"]} títulos · {b["precos_rows"]:,} preços · {b["db_mb"]} MB · revisões até {b["revisoes_last"]}</p>') + "</div>")
    lj = s.get("launchd") or []
    cards.append('<div class="card"><h2>Rotinas agendadas (launchd)</h2>' + (_err(lj) or
        _table([{**j, "state": j["state"]} for j in lj], ["label", "state", "pid", "last_exit"])) + "</div>")
    cards.append('<div class="card"><h2>Processos em curso</h2>' + (_err(s.get("processes")) or _table(s.get("processes", []), ["pid", "elapsed", "cpu", "mem", "cmd"])) + "</div>")
    if "git" in s:
        g = s["git"]
        cards.append('<div class="card"><h2>Desenvolvimento (git)</h2>' + (_err(g) or
            f'<p><b>{e(g["branch"])}</b> · {g["dirty_files"]} ficheiros por gravar</p>' + _table(g["commits"], ["sha", "when", "msg"])) + "</div>")
    if "eqintel_db" in s:
        q = s["eqintel_db"]
        cards.append('<div class="card"><h2>Ingestão e qualidade</h2>' + (_err(q) or
            _table(q["recent_runs"], ["source", "started", "status", "rows"]) + "<br>" + _table(q["quality_issues"], ["check", "severity", "n"])) + "</div>")
    for r in (s.get("results") or []) if isinstance(s.get("results"), list) else []:
        cards.append(f'<div class="card"><h2>Resultado: {e(r["file"])}</h2><pre>{e(json.dumps(r["data"], indent=1, ensure_ascii=False)[:2500])}</pre></div>')
    cards.append(f'<div class="card wide"><h2>Roteiro do produto</h2>{_roadmap(s.get("roadmap"))}</div>')
    if s.get("logs") and not _err(s["logs"]):
        cards.append('<div class="card wide"><h2>Registos recentes</h2>' + "".join(
            f'<p><b>{e(l["file"])}</b> <span class="small">há {l["age_min"]} min</span></p><pre>{e(chr(10).join(l["tail"]))}</pre>' for l in s["logs"]) + "</div>")
    meta = f'<meta http-equiv="refresh" content="{refresh_seconds}">' if refresh_seconds else ""
    return (f'<!doctype html><html lang="pt"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">{meta}'
            f'<title>Equity Intelligence — Monitor</title><style>{CSS}</style><header><h1>Equity Intelligence Engine · Monitor</h1>'
            f'<span class="small">atualizado {e(s.get("generated_at",""))}</span></header><main>{"".join(cards)}</main></html>')
