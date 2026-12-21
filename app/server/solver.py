"""Run the research solver as a subprocess and keep its outputs by query."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time

from . import config
from .hands import GRID, parse_board
from .presets import DEFAULT_TREE

LOCK = threading.Lock()
STREET = {3: "flop", 4: "turn", 5: "river"}
TREE_KEYS = {"bet_sizes", "raise_sizes", "max_raises", "allin", "allin_threshold_pct", "allin_max_pot_pct"}


class SolveError(ValueError):
    pass


def directory(solve_id):
    if not (isinstance(solve_id, str) and len(solve_id) == 20 and all(c in "0123456789abcdef" for c in solve_id)):
        raise SolveError("Unknown solve")
    path = config.DATA / "solves" / solve_id
    if not (path / "policy.json").is_file():
        raise SolveError("Unknown solve")
    return path


def limit_of(seconds, iterations):
    """Stop after a time budget, or after a fixed iteration count however long that takes."""
    if iterations is not None:
        if isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= config.MAX_ITERATIONS:
            raise SolveError(f"Iteration count must be a whole number from 1 to {config.MAX_ITERATIONS}")
        return dict(iterations=iterations)
    try:
        value = float(seconds if seconds is not None else config.DEFAULT_SECONDS)
    except (TypeError, ValueError):
        raise SolveError("Time budget must be a number") from None
    if not config.MIN_SECONDS <= value <= config.MAX_SECONDS:
        raise SolveError(f"Time budget must be {config.MIN_SECONDS} to {config.MAX_SECONDS} seconds")
    return dict(seconds=round(value, 1))


def sizes(values, name):
    if (not isinstance(values, list) or len(values) > 6
            or any(type(v) not in (int, float) or not 1 <= v <= 1000 for v in values)):
        raise SolveError(f"{name}: up to 6 sizes between 1 and 1000 percent of pot")
    return sorted(set(values))


def tree_of(tree):
    out = {}
    for street in ("flop", "turn", "river"):
        row = dict(DEFAULT_TREE[street], **((tree or {}).get(street) or {}))
        if set(row) - TREE_KEYS:
            raise SolveError(f"Unknown tree option {sorted(set(row) - TREE_KEYS)[0]}")
        row["bet_sizes"] = sizes(row["bet_sizes"], f"{street} bets")
        row["raise_sizes"] = sizes(row["raise_sizes"], f"{street} raises")
        if type(row["max_raises"]) is not int or not 0 <= row["max_raises"] <= 1000:
            raise SolveError("max_raises must be a whole number")
        row["allin"] = bool(row["allin"])
        out[street] = row
    return out


def range_of(side, board):
    if not isinstance(side, dict):
        raise SolveError("Each range is a map from hand to weight")
    out = {}
    for hand, w in side.items():
        combo = isinstance(hand, str) and len(hand) == 4 and len(parse_cards(hand)) == 2
        if (hand not in GRID and not combo) or type(w) not in (int, float) or not 0 <= w <= 1:
            raise SolveError(f"Invalid range entry {hand!r}")
        if w > 0:
            out[hand] = round(float(w), 9)
    if not out:
        raise SolveError("Both ranges need at least one hand")
    return out


def parse_cards(text):
    try:
        cards = [text[i:i + 2] for i in range(0, len(text), 2)]
        from .hands import CARDS
        return cards if set(cards) <= set(CARDS) and len(set(cards)) == len(cards) else []
    except TypeError:
        return []


def query_of(request):
    """Validate a setup from the UI and turn it into the solver's query."""
    try:
        board = parse_board(request.get("board"))
    except ValueError as e:
        raise SolveError(str(e)) from None
    pot, stack = request.get("pot"), request.get("stack")
    if type(pot) is not int or type(stack) is not int or not 1 <= pot <= 10_000_000 or not 1 <= stack <= 10_000_000:
        raise SolveError("Pot and stack are whole chip counts (100 chips = 1 big blind)")
    ranges = request.get("ranges")
    if not isinstance(ranges, list) or len(ranges) != 2:
        raise SolveError("Expected an out-of-position and an in-position range")
    return dict(
        root=dict(street=STREET[len(board)], board="".join(board), pot_start=pot, commit=[0, 0],
                  stack=[stack, stack], to_act=0, bb=100, sb=50),
        ranges=[range_of(side, board) for side in ranges], abstraction=tree_of(request.get("tree")))


PROGRESS = config.DATA / "progress"


def progress():
    """Iterations done by the solve that is running, or None before the solver reports any."""
    try:
        return int(PROGRESS.read_text())
    except (OSError, ValueError):
        return None


def run(script, args, timeout, locks=None, live=False):
    # The packaged app has no separate Python: it starts itself again with --script (desktop/main.py).
    python = [sys.executable, "--script"] if config.FROZEN else [sys.executable]
    command = [*python, *map(str, script), *map(str, args), "--threads", str(config.THREADS)]
    env = dict(os.environ, APP_LOCKS=str(locks) if locks else "", SOLVER_PROGRESS=str(PROGRESS) if live else "")
    try:
        done = subprocess.run(command, cwd=config.ENGINE, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise SolveError("The solver did not finish in time") from None
    if done.returncode:
        lines = [x for x in done.stderr.strip().splitlines() if x.strip()]
        why = lines[-1].split(": ", 1)[-1] if lines else "The solver failed"
        if why.startswith("Expecting value"):
            # The engine ran out of time before its first accuracy check and reported no result.
            why = "The time budget is too short for this spot on this computer. Give it more time."
        raise SolveError(why)
    return done.stdout


def engine_judge(path):
    locks = path / "app-locks.bin"
    return json.loads(run([config.ENGINE / "query30.py"], [path, "--judge"], 180,
                          locks if locks.is_file() else None).strip().splitlines()[-1])


def execute(target, source, limit, full=True, locks=None):
    """A solve of the whole remaining hand gives EVs and a measured exploitability. Fall back to this street only,
    where the search script picks the engine for the spot."""
    start = time.perf_counter()
    last = None
    try:
        for extra in ((["--full-profile"], []) if full else ([],)):
            shutil.rmtree(target, ignore_errors=True)
            PROGRESS.unlink(missing_ok=True)
            try:
                if "iterations" in limit:
                    stop, timeout = ["--steps", limit["iterations"]], config.ITERATION_TIMEOUT
                else:
                    stop, timeout = ["--seconds", limit["seconds"]], limit["seconds"] + 60
                run([config.APP / "server/search.py", config.ENGINE], [target, *source, *stop, *extra], timeout, locks, live=True)
                break
            except SolveError as e:
                last = e
        else:
            shutil.rmtree(target, ignore_errors=True)
            raise last
    finally:
        PROGRESS.unlink(missing_ok=True)
    meta = dict(**limit, wall_s=round(time.perf_counter() - start, 3), created=time.time())
    (target / "app.json").write_text(json.dumps(meta))
    if (target / "average.state").is_file():
        # Flop EVs come from the judge's exit values, so run it now (well under a second on these small games).
        try:
            r = engine_judge(target)
            (target / "app-judge.json").write_text(json.dumps(
                dict(exploitability_pct=r["exploitability_pct"], gains_pct=r["gains_pct"], ev=r["ev"])))
        except SolveError:
            pass
    prune()
    return meta


def judge(path):
    """The engine's own best-response check. Only defined when the whole remaining hand was solved."""
    out = path / "app-judge.json"
    if out.is_file():
        return json.loads(out.read_text())
    candidate = json.loads((path / "candidate.json").read_text())
    result = None
    if candidate["method"] == "profile":
        with LOCK:
            if out.is_file():
                return json.loads(out.read_text())
            try:
                r = engine_judge(path)
                result = dict(exploitability_pct=r["exploitability_pct"], gains_pct=r["gains_pct"], ev=r["ev"])
            except SolveError as e:
                result = dict(error=str(e))
    elif (path / "ev.json").is_file():
        # Not exploitability: what each seat gains by changing only its flop play against fixed later streets.
        ev = json.loads((path / "ev.json").read_text())
        result = dict(flop_gain_pct=[ev[seat]["flop_only_gain_pct_pot"] for seat in ("oop", "ip")])
    out.write_text(json.dumps(result))
    return result


FULL_FLOP_PAIRS = 10_000


def hands_in(side):
    return sum(1 if len(h) == 4 else 6 if len(h) == 2 else 4 if h[2] == "s" else 12 for h in side)


def wants_full(query):
    """On the flop a complete solve only converges in seconds for narrow ranges. Later streets always try it."""
    if query["root"]["street"] != "flop":
        return True
    a, b = map(hands_in, query["ranges"])
    return a * b <= FULL_FLOP_PAIRS


def solve(request):
    query = query_of(request)
    limit = limit_of(request.get("seconds"), request.get("iterations"))
    full = wants_full(query)
    text = json.dumps(dict(query=query, full=full, values=4, **limit), sort_keys=True)
    solve_id = hashlib.sha256(text.encode()).hexdigest()[:20]
    target = config.DATA / "solves" / solve_id
    with LOCK:
        cached = (target / "app.json").is_file() and not request.get("fresh")
        if not cached:
            pending = config.DATA / "queries" / f"{solve_id}.json"
            pending.parent.mkdir(parents=True, exist_ok=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            pending.write_text(json.dumps(query))
            meta = execute(target, ["--query", pending], limit, full)
            meta.update(query=pending.name, full=full)
            (target / "app.json").write_text(json.dumps(meta))
    return solve_id, cached


def deal(parent_id, path, card, seconds, fresh=False, iterations=None):
    """Solve the next street after a line of the parent that ends the street."""
    parent = directory(parent_id)
    limit = limit_of(seconds, iterations)
    if not isinstance(path, str) or not isinstance(card, str) or len(parse_cards(card)) != 1:
        raise SolveError("Expected a line and one card")
    if not all(t in ("x", "c") or (t[:1] == "b" and t[1:].isdigit()) for t in path.split()):
        raise SolveError("Invalid line")
    history = f"{path} /{card}"
    solve_id = hashlib.sha256(json.dumps([parent_id, history, limit.get("seconds", limit)]).encode()).hexdigest()[:20]
    target = config.DATA / "solves" / solve_id
    with LOCK:
        cached = (target / "app.json").is_file() and not fresh
        if not cached:
            meta = execute(target, ["--parent", parent, "--history", history], limit)
            meta.update(parent=parent_id, history=history)
            (target / "app.json").write_text(json.dumps(meta))
    return solve_id, cached


def lock(base_id, changes, clear, seconds, iterations=None, fresh=False):
    """Solve again with some decisions of this street held at a given strategy.

    changes: {line: {hand: [probability per action]}}. Hands that are not named keep what they play in the base
    solve. Locks already on the base solve stay unless their line is in clear."""
    from . import locks as tables
    base = directory(base_id)
    info = json.loads((base / "app.json").read_text())
    limit = limit_of(seconds, iterations)
    wanted = tables.merge(base, changes, clear)
    origin_id = info.get("origin", base_id)
    origin = json.loads((directory(origin_id) / "app.json").read_text()) if wanted else None
    if not wanted:
        return origin_id, True
    if origin.get("parent"):
        source = ["--parent", directory(origin["parent"]), "--history", origin["history"]]
    else:
        source = ["--query", config.DATA / "queries" / origin.get("query", f"{origin_id}.json")]
        if not source[1].is_file():
            raise SolveError("Solve this spot again before locking it")
    text = json.dumps([origin_id, tables.digest(wanted), limit], sort_keys=True)
    solve_id = hashlib.sha256(text.encode()).hexdigest()[:20]
    target = config.DATA / "solves" / solve_id
    with LOCK:
        cached = (target / "app.json").is_file() and not fresh
        if not cached:
            street = json.loads((base / "game.json").read_text())["root"]["street"]
            pending = config.DATA / "queries" / f"{solve_id}.locks"
            tables.write(pending, wanted, street)
            # A locked flop is priced like any wide flop: every flop action against fixed later play.
            full = street != "flop" and origin.get("full", True)
            try:
                meta = execute(target, source, limit, full, pending)
                tables.keep(target, wanted, pending)
            except (SolveError, OSError) as e:
                shutil.rmtree(target, ignore_errors=True)
                raise SolveError(str(e)) from None
            finally:
                pending.unlink(missing_ok=True)
            meta.update(origin=origin_id, **{k: origin[k] for k in ("parent", "history") if k in origin})
            (target / "app.json").write_text(json.dumps(meta))
    return solve_id, cached


def prune():
    root = config.DATA / "solves"
    old = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for path in old[:max(0, len(old) - config.KEEP_SOLVES)]:
        shutil.rmtree(path, ignore_errors=True)
