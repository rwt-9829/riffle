"""Runout report: the next street solved for every card that can come, one row per card."""
import hashlib
from itertools import permutations
import json
import shutil
import threading

from . import config, solver
from .hands import CARDS
from .policy import Solve

JOBS = {}
GUARD = threading.Lock()


def orbits(board):
    """Cards that are the same card up to suits the board does not tell apart: {card: representative}."""
    seen = {board[i:i + 2] for i in range(0, len(board), 2)}
    same = {}
    for perm in permutations("cdhs"):
        swap = dict(zip("cdhs", perm))
        if {c[0] + swap[c[1]] for c in seen} == seen:
            for c in CARDS:
                if c not in seen:
                    same.setdefault(c, set()).add(c[0] + swap[c[1]])
    return {c: min(group, key=CARDS.index) for c, group in same.items()}


def row(card, solve_id):
    s = Solve(solver.directory(solve_id))
    v = s.view("")
    p = v["player"]
    ev = v["summary"][p].get("ev")
    values = [None, None]
    if ev is not None:
        values[p], values[1 - p] = ev, round(v["pot"] - ev, 2)
    return dict(card=card, player=p, bet=round(sum(a["freq"] for a in v["actions"] if a["kind"] != "check"), 4), equity=[x["equity"] for x in v["summary"]], ev=values,
                actions=[dict(label=a["label"], kind=a["kind"], freq=round(a["freq"], 4)) for a in v["actions"]],
                iterations=s.method.get("iterations"))


def run(job, parent, path, limit):
    try:
        for card in job["order"]:
            if job["stop"]:
                break
            try:
                if card in job["rows"] and "error" not in job["rows"][card]:
                    continue
                solve_id, cached = solver.deal(parent, path, card, limit.get("seconds"), False, limit.get("iterations"))
                done = row(card, solve_id)
                if not cached:  # a solved street is far larger than its row; opening the card solves it again
                    shutil.rmtree(solver.directory(solve_id), ignore_errors=True)
            except Exception as e:  # one card that fails must not lose the others
                done = dict(card=card, error=str(e.args[0] if e.args else e))
            job["rows"][card] = done
            job["file"].parent.mkdir(parents=True, exist_ok=True)
            job["file"].write_text(json.dumps(job["rows"]))
    finally:
        job["running"] = False


def report(parent, path, seconds, iterations=None, stop=False, start=True):
    limit = solver.limit_of(seconds, iterations)
    s = Solve(solver.directory(parent))
    if not isinstance(path, str) or s.street == "river":
        raise solver.SolveError("A report needs a line that ends the flop or the turn")
    key = (parent, path, tuple(sorted(limit.items())))
    file = config.DATA / "reports" / (hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20] + ".json")
    with GUARD:
        job = JOBS.get(key)
        if job is None and (start or file.is_file()):
            same = orbits(s.board)
            job = JOBS[key] = dict(same=same, order=sorted(set(same.values()), key=CARDS.index), file=file,
                                   rows=json.loads(file.read_text()) if file.is_file() else {}, running=False, stop=False)
        if stop and job:
            job["stop"] = True
        elif start and not job["running"] and any("error" in job["rows"].get(c, {"error": 1}) for c in job["order"]):
            job.update(running=True, stop=False)
            threading.Thread(target=run, args=(job, parent, path, limit), daemon=True).start()
    if job is None:
        return dict(running=False, total=0, done=0, cards=[])
    rows = dict(job["rows"])
    cards = [dict(rows[r], card=c, of=r) for c, r in job["same"].items() if r in rows]
    good = [c for c in cards if "error" not in c]

    def metric(value):
        xs = [(value(c), c["card"]) for c in good]
        if not xs or any(x is None for x, _ in xs):
            return None
        ranked = sorted(xs, key=lambda t: -t[0])
        return dict(mean=round(sum(x for x, _ in xs) / len(xs), 4), low=ranked[-1][0], high=ranked[0][0],
                    highest=[dict(card=c, value=x) for x, c in ranked[:5]],
                    lowest=[dict(card=c, value=x) for x, c in ranked[:-6:-1]])

    return dict(metrics=dict(equity=[metric(lambda c, q=q: c["equity"][q]) for q in (0, 1)],
                             ev=[metric(lambda c, q=q: c["ev"][q]) for q in (0, 1)],
                             bet=metric(lambda c: c.get("bet"))),
                running=job["running"], total=len(job["order"]), done=sum(c in rows for c in job["order"]), cards=cards,
                street="turn" if s.street == "flop" else "river")
