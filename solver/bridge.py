"""Exchange the current-street policy between fullcfr and the all-card NLHE judge."""
from array import array
import json
import math
import os
from pathlib import Path
import subprocess

from ranges import CARDS, HANDS


def executable(path):
    """Use the same physical file for preflight, hashing and process launch."""
    if os.name == "nt" and not path.suffix:
        return path.with_suffix(".exe")
    return path


BUILD = Path(os.getenv("R23_BUILD", Path(__file__).resolve().parent / "build")).resolve()
FULLCFR = executable(BUILD / "nlhe/fullcfr/build/fullcfr")
NATIVE = BUILD / "nlhe/cpp/build"
NS = 91 * 16


def slot(hand):
    a, b = map(CARDS.index, hand)
    ra, sa = divmod(a, 4)
    rb, sb = divmod(b, 4)
    return 16 * (rb * (rb + 1) // 2 + ra) + sa * 4 + sb


SLOTS = tuple(map(slot, HANDS))


def layout(directory, config="game.json"):
    raw = subprocess.check_output([FULLCFR, config, "flop_nodes=1"], cwd=directory)
    return [json.loads(line) for line in raw.splitlines()]


def convert(directory, reverse=False, *, in_memory=False):
    """No interpolation. Require the same actions, ordering, actor and history for each decision."""
    game = json.loads((directory / "game.json").read_text())
    board = game["root"]["board"]
    if reverse:
        meta = json.loads((directory / "policy.json").read_text())
        nodes = {n["key"]: n for n in meta["nodes"]}
        if meta["root"] != game["root"] or meta["abstraction"]["flop"] != game["abstraction"]["flop"]:
            raise ValueError("Flop game mismatch")
    else:
        meta = dict(game, version=1, scope="current_street", nodes=[])
    source = directory / ("policy.bin" if reverse else "grid.bin")
    target = directory / ("grid.bin" if reverse else "policy.bin")
    data = array("f")
    data.frombytes(source.read_bytes())
    out = array("f")
    read = 0
    rows = layout(directory)
    if not reverse:
        def signature(entries):
            return [(r["hist"], r["player"], [a for a, _ in r["children"]]) for r in entries]
        if signature(rows) != signature(layout(directory, "solve.json")):
            raise ValueError("Search and evaluation flop trees differ")
    for row in rows:
        key = board + "|" + row["hist"]
        actions = [a for a, _ in row["children"]]
        if reverse:
            node = nodes.pop(key)
            if actions != node["actions"] or row["player"] != node["player"]:
                raise ValueError(f"Action mismatch at {key}")
            offset = node["offset"]
            read += len(actions) * len(HANDS)
        else:
            meta["nodes"].append(dict(key=key, actions=actions, player=row["player"], offset=len(out)))
            offset = read
            read += len(actions) * NS
        total = [0.] * len(HANDS)
        for _ in actions:
            if reverse:
                row_data = array("f", [0.]) * NS
                for i, s in enumerate(SLOTS):
                    row_data[s] = data[offset+i]
                    total[i] += row_data[s]
                offset += len(HANDS)
            else:
                row_data = array("f", (data[offset+s] for s in SLOTS))
                for i, x in enumerate(row_data):
                    total[i] += x
                offset += NS
            if not all(0 <= x <= 1.000001 for x in row_data):
                raise ValueError(f"Invalid probability at {key}")
            out.extend(row_data)
        if any(abs(x-1) > 1e-6 or not math.isfinite(x) for x in total):
            raise ValueError(f"Invalid policy sum at {key}")
    if read != len(data) or (reverse and nodes):
        raise ValueError("Unexpected policy size")
    if in_memory:
        return out
    target.write_bytes(out.tobytes())
    if not reverse:
        (directory / "policy.json").write_text(json.dumps(meta))
