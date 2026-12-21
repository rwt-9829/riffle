"""Riffle: a local web app for the postflop solver. Everything runs on this machine.

    python3 -m server.app            # then open http://127.0.0.1:8765
"""
import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

from . import config, presets, report, solver
from .hands import GRID
from .policy import Solve

LOADED = OrderedDict()
LOADED_LOCK = threading.Lock()


def loaded(solve_id):
    with LOADED_LOCK:
        if solve_id in LOADED:
            LOADED.move_to_end(solve_id)
            return LOADED[solve_id]
        item = Solve(solver.directory(solve_id))
        LOADED[solve_id] = item
        while len(LOADED) > 12:
            LOADED.popitem(last=False)
        return item


def summary(solve_id, cached):
    if not cached:
        with LOADED_LOCK:
            LOADED.pop(solve_id, None)
    s = loaded(solve_id)
    view = s.view("")
    usual = config.FEW[s.street]
    change = None
    if s.locks and s.info.get("origin"):
        # The root view carries the EV of the player to act; the two EVs add up to the pot.
        try:
            first, now = view["player"], view["summary"][view["player"]].get("ev")
            was = loaded(s.info["origin"]).view("")["summary"][first].get("ev")
            if now is not None and was is not None:
                change = [round(now - was, 2) if q == first else round(was - now, 2) for q in (0, 1)]
        except (OSError, KeyError, ValueError):
            pass
    return dict(usual=usual, few=(s.method.get("iterations") or 0) < usual, lock_change=change,
                id=solve_id, cached=cached, street=s.street, board=s.board, wall_s=s.info["wall_s"],
                seconds=s.info.get("seconds"), target=s.info.get("iterations"), updates=s.method.get("iterations"),
                parent=s.info.get("parent"),
                history=s.info.get("history"), has_ev=s.values is not None,
                flop_ev=s.values is not None and (s.dir / "ev-nodes.bin").is_file(),
                scope="full" if s.method["method"] == "profile" else "street", tree=s.game["abstraction"],
                root=s.root, view=view, locks=sorted(s.locks), origin=s.info.get("origin"))


def get(path, q):
    one = lambda k, d="": q.get(k, [d])[0]
    if path == "/api/presets":
        return dict(presets=presets.load(), trees=presets.TREES, grid=GRID, default_seconds=config.DEFAULT_SECONDS,
                    min_seconds=config.MIN_SECONDS, max_seconds=config.MAX_SECONDS, max_iterations=config.MAX_ITERATIONS, threads=config.THREADS)
    if path == "/api/solve":
        return summary(one("id"), True)
    if path == "/api/progress":
        return dict(iterations=solver.progress())
    if path == "/api/node":
        return loaded(one("id")).view(one("path"), [f for f in one("filter").split(",") if f])
    if path == "/api/accuracy":
        return dict(result=solver.judge(solver.directory(one("id"))))
    if path == "/api/export":
        s = loaded(one("id"))
        if one("format") == "csv":
            return ("text/csv", s.csv(one("path")).encode(), f"{s.board}-{one('path').replace(' ', '_') or 'root'}.csv")
        return ("application/json", json.dumps(s.export()).encode(), f"{s.board}.json")
    raise KeyError("Not found")


def post(path, body):
    if path == "/api/solve":
        return summary(*solver.solve(body))
    if path == "/api/deal":
        return summary(*solver.deal(body.get("id"), body.get("path"), body.get("card"), body.get("seconds"),
                                    bool(body.get("fresh")), body.get("iterations")))
    if path == "/api/lock":
        return summary(*solver.lock(body.get("id"), body.get("set") or {}, body.get("clear") or [], body.get("seconds"),
                                    body.get("iterations"), bool(body.get("fresh"))))
    if path == "/api/report":
        return report.report(body.get("id"), body.get("path"), body.get("seconds"), body.get("iterations"),
                             bool(body.get("stop")), body.get("start", True) is not False)
    raise KeyError("Not found")


def answer(work):
    """Run a request and give (status, result). A result is JSON data, or (content type, bytes, file name) for a download."""
    try:
        return 200, work()
    except (solver.SolveError, KeyError, ValueError) as e:
        return 400, dict(error=str(e.args[0] if e.args else "Invalid request"))
    except Exception as e:  # keep the app alive and show the reason
        return 500, dict(error=f"{type(e).__name__}: {e}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, status, kind, data, name=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(data)

    def reply(self, work):
        status, result = answer(work)
        if isinstance(result, tuple):
            return self.send(status, *result)
        self.send(status, "application/json", json.dumps(result).encode())

    def local(self):
        """Only this machine's browser may call the API (blocks other sites' pages and DNS rebinding)."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        ok = host in ("127.0.0.1", "localhost") and (not origin or urlparse(origin).hostname in ("127.0.0.1", "localhost"))
        if not ok:
            self.send(403, "application/json", b'{"error": "Local access only"}')
        return ok

    def do_GET(self):
        if not self.local():
            return
        url = urlparse(self.path)
        if url.path.startswith("/api/"):
            return self.reply(lambda: get(url.path, parse_qs(url.query)))
        name = "index.html" if url.path == "/" else url.path.lstrip("/")
        file = (config.WEB / name).resolve()
        if config.WEB not in file.parents or not file.is_file():
            return self.send(404, "text/plain", b"Not found")
        self.send(200, mimetypes.guess_type(file.name)[0] or "application/octet-stream", file.read_bytes())

    def do_POST(self):
        if not self.local():
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(size)) if 0 < size < 4_000_000 else None
        except ValueError:
            body = None
        if not isinstance(body, dict) or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.send(400, "application/json", b'{"error": "Expected a JSON object"}')
        self.reply(lambda: post(urlparse(self.path).path, body))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="Open the browser")
    a = p.parse_args()
    for needed in (config.ENGINE / ("build/fast30/nlhe/fullcfr/build/fullcfr" + config.EXE), config.EQUITY_TOOL, config.EV_TOOL):
        if not needed.is_file():
            raise SystemExit(f"Missing {needed}. Start the app with ./run.sh, which builds it.")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Riffle on {url} ({config.THREADS} threads). Ctrl-C to stop.")
    if a.open:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
