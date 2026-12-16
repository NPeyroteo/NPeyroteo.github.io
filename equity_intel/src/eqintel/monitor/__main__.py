"""python -m eqintel.monitor --out DIR [--repo R] [--book-db P] [--eqintel-db P] [--log-dir D]... [--results-dir D] [--loop SEC] [--serve PORT]"""
import argparse, json, threading, time, functools, http.server
from pathlib import Path
from .collect import collect
from .render import render


def build(a):
    cfg = {"repo": a.repo, "book_db": a.book_db, "eqintel_db": a.eqintel_db, "log_dirs": a.log_dir, "results_dir": a.results_dir}
    s = collect({k: v for k, v in cfg.items() if v})
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "status.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    (out / "index.html").write_text(render(s, refresh_seconds=60 if a.serve else 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="~/jarvis/dados/eqintel/monitor")
    p.add_argument("--repo"); p.add_argument("--book-db"); p.add_argument("--eqintel-db"); p.add_argument("--results-dir")
    p.add_argument("--log-dir", action="append"); p.add_argument("--loop", type=int, default=0); p.add_argument("--serve", type=int, default=0)
    a = p.parse_args()
    build(a)
    if a.serve:  # bind to localhost only: the dashboard shows local paths and process names
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(Path(a.out).expanduser()))
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.serve), h)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"http://127.0.0.1:{a.serve}")
    while a.loop:
        time.sleep(a.loop); build(a)
    if a.serve and not a.loop:
        while True: time.sleep(3600)


if __name__ == "__main__":
    main()
