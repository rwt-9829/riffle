"""Spend half the search budget on each of two menus and mix the flop realization plans."""

import argparse
from array import array
from pathlib import Path
import sys
import time

from bridge import convert
from ranges import HANDS, flop
from run import checked_game, digest, read, resource, solve, write

MENUS = ("seventy", "wide")


def blend(nodes, a, b):
    # At a decision reached after our own action, condition the probability
    # of using each menu on the probability of that earlier action. The
    # opponent's choices do not reveal which menu we drew.
    n = len(HANDS)
    ones = [1.0] * n
    reach = {"": ((ones, ones), (ones, ones))}
    out = array("f")
    for node in nodes:
        hist = node["key"].split("|")[1]
        player = node["player"]
        before = reach.pop(hist)
        own, opp = before[player], before[1 - player]
        if len(out) != node["offset"]:
            raise ValueError("Unexpected action order")
        for action in node["actions"]:
            off = len(out)
            sa, sb = a[off : off + n], b[off : off + n]
            after = ([w * q for w, q in zip(own[0], sa)], [w * q for w, q in zip(own[1], sb)])
            out.extend(
                (x + y) / (u + v) if u + v else (s + t) * 0.5
                for x, y, u, v, s, t in zip(*after, *own, sa, sb, strict=True)
            )
            reach[(hist + " " + action).strip()] = (after, opp) if player == 0 else (opp, after)
    if len(out) != len(a) or len(a) != len(b):
        raise ValueError("Wrong component size")
    return out


def mixture(d, game, threads=16, seconds=4.3, steps=(10000, 10000)):
    d.mkdir()
    write(d / "game.json", game)
    start = time.perf_counter()
    parts, actions = [], []
    for menu, cap in zip(MENUS, steps, strict=True):
        child = d / menu
        solve(child, game, menu, threads, seconds / 2, cap, batch=True, river_rate=0.35)
        if checked_game(child) != game:
            raise ValueError("Changed game")
        parts.append(read(child / "candidate.json"))
        actions.append(read(child / "policy.json"))
    if actions[0] != actions[1]:
        raise ValueError("Flop action spaces do not agree")
    write(d / "policy.json", actions[0])
    (d / "policy.bin").write_bytes(replay(d).tobytes())
    convert(d, reverse=True)
    cost = dict(
        end_to_end_s=time.perf_counter() - start,
        cpu_s=sum(c["cost"]["cpu_s"] for c in parts),
        rss_bytes=max(c["cost"]["rss_bytes"] for c in parts),
        driver_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )
    write(
        d / "candidate.json",
        dict(
            method="average",
            threads=threads,
            seconds=seconds,
            iterations=sum(c["iterations"] for c in parts),
            cost=cost,
            batch=True,
            factor=False,
            river_rate=0.35,
            rivers=2,
            inputs={f: digest(d / f) for f in ("game.json", "policy.json", "policy.bin")},
        ),
    )
    print(d, [c["iterations"] for c in parts], cost)


def replay(d):
    for menu in MENUS:
        if checked_game(d / menu) != read(d / "game.json") or read(d / menu / "policy.json") != read(
            d / "policy.json"
        ):
            raise ValueError("Incompatible component")
    return blend(
        read(d / "policy.json")["nodes"], *(array("f", (d / m / "policy.bin").read_bytes()) for m in MENUS)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--line", default="100-3bp")
    p.add_argument("--board", default="2c8cJc")
    p.add_argument("--steps", nargs=2, type=int, default=(10000, 10000))
    p.add_argument("--seconds", type=float, default=4.3)
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    if min(a.steps) < 1 or not 0 <= a.seconds < 5 or not 1 <= a.threads <= 64:
        p.error("Invalid iteration, time or thread budget")
    mixture(a.directory, flop(a.line, a.board), a.threads, a.seconds, a.steps)
