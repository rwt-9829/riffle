"""Drive a built app through every kind of solve, to check a package before it is published.

    python desktop/smoke.py path/to/Riffle[.exe]
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from urllib import request
from urllib.error import HTTPError

RANGES = [{"AA": 1, "KK": 1, "AKs": 0.5, "QJs": 1, "T9s": 1, "76s": 1, "55": 1},
          {"77": 1, "AQs": 1, "KQs": 1, "JTs": 1, "98s": 1, "QQ": 0.5, "A5s": 1}]
SPOT = dict(board="AsKd7c", pot=2000, stack=9000, ranges=RANGES)

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
base = f"http://127.0.0.1:{port}"


def ok(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    try:
        with request.urlopen(request.Request(base + path, data, {"Content-Type": "application/json"}), timeout=600) as r:
            return json.loads(r.read())
    except HTTPError as e:
        raise AssertionError((path, e.code, e.read().decode(errors="replace"))) from None


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
    app = subprocess.Popen([sys.argv[1], "--serve", str(port)], env=dict(os.environ, SOLVER_DATA_DIR=data))
    try:
        for _ in range(600):
            assert app.poll() is None, "the app stopped while starting"
            try:
                request.urlopen(base + "/", timeout=2).read()
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("the app never answered")
        start = time.time()
        flop = ok("/api/solve", dict(SPOT, seconds=2.0))
        root = ok(f"/api/node?id={flop['id']}&path=")
        assert root["has_ev"] and abs(sum(x["freq"] for x in root["actions"]) - 1) < 1e-3
        print("flop", flop["updates"], "iterations, EV shown")
        k = len(root["actions"])
        locked = ok("/api/lock", dict(id=flop["id"], set={"": {c["hand"]: [0.] * (k - 1) + [1.] for c in root["combos"]}}, seconds=2.0))
        assert abs(ok(f"/api/node?id={locked['id']}&path=")["actions"][-1]["freq"] - 1) < 1e-3
        print("flop lock held")
        turn = ok("/api/deal", dict(id=flop["id"], path="x x", card="2c", seconds=1.0))
        view = ok(f"/api/node?id={turn['id']}&path=")
        assert turn["street"] == "turn" and view["has_ev"]
        k = len(view["actions"])
        held = ok("/api/lock", dict(id=turn["id"], set={"": {"AA": [0.] * (k - 1) + [1.]}}, seconds=1.0))
        assert ok(f"/api/node?id={held['id']}&path=")["locked"]
        print("turn solve and turn lock")
        river = ok("/api/deal", dict(id=turn["id"], path="x x", card="9d", seconds=1.0))
        assert river["street"] == "river"
        print("river solve")
        # The spot the page opens with: full ranges, which go to R315.
        meta = ok("/api/presets")
        presets = meta["presets"]
        first = next((x for x in presets if x["id"] == "6max-250-BTN-srp"), presets[0])
        wide = ok("/api/solve", dict(board="Ks7h2d", pot=first["pot"], stack=first["stack"], ranges=first["ranges"], seconds=meta["default_seconds"]))
        assert abs(sum(x["freq"] for x in ok(f"/api/node?id={wide['id']}&path=")["actions"]) - 1) < 1e-3
        print("opening spot", wide["updates"], "iterations")
        # A wide three-bet pot goes to the sampling solver, which prices every flop action.
        three = next(x for x in presets if x["id"].endswith("3bp"))
        deep = ok("/api/solve", dict(board="Ks7h2d", pot=three["pot"], stack=three["stack"], ranges=three["ranges"], seconds=meta["default_seconds"]))
        assert ok(f"/api/node?id={deep['id']}&path=")["has_ev"] and "flop_gain_pct" in ok(f"/api/accuracy?id={deep['id']}")["result"]
        print("three-bet pot", deep["updates"], "iterations, EV shown")
        print(f"all checks passed in {time.time() - start:.0f} s")
    finally:
        app.terminate()
        app.wait()
