"""Node locks: strategies the user fixes at decisions of the solved street."""
import hashlib
import json
import shutil
import struct

import numpy as np

from .hands import CARDS, GRID, HAND_CARDS, LABELS
from .policy import N, SLOTS, Solve

INDEX = {h: i for i, h in enumerate(LABELS)}
CLASS = {}
for _i, (_a, _b) in enumerate(HAND_CARDS):
    _x, _y = CARDS[_b], CARDS[_a]
    _name = _x[0] + _y[0] + ("" if _x[0] == _y[0] else "s" if _x[1] == _y[1] else "o")
    CLASS.setdefault(_name, []).append(_i)
assert set(CLASS) == set(GRID)


def load(directory):
    """{line: [action][hand]} of a locked solve, or {}."""
    file = directory / "app-locks.npz"
    if not file.is_file():
        return {}
    with np.load(file) as data:
        lines = json.loads(str(data["lines"]))
        return {line: data[f"t{i}"] for i, line in enumerate(lines)}


def suit_maps(board):
    """Hand permutations from relabelling suits in ways that leave the board as it is."""
    from itertools import permutations
    cards = {board[i:i + 2] for i in range(0, len(board), 2)}
    out = []
    for perm in permutations("cdhs"):
        swap = dict(zip("cdhs", perm))
        if {c[0] + swap[c[1]] for c in cards} != cards:
            continue
        move = [CARDS.index(c[0] + swap[c[1]]) for c in CARDS]
        pair = {tuple(sorted(h)): i for i, h in enumerate(HAND_CARDS)}
        out.append(np.array([pair[tuple(sorted((move[a], move[b])))] for a, b in HAND_CARDS]))
    return out


def merge(base, changes, clear):
    from .solver import SolveError
    solve = Solve(base)
    out = {k: v for k, v in load(base).items() if k not in set(clear or [])}
    if not isinstance(changes, dict) or len(changes) > 64:
        raise SolveError("Expected the decisions to lock")
    for line, hands in changes.items():
        node = solve.nodes.get(line)
        if node is None or not isinstance(hands, dict):
            raise SolveError(f"'{line}' is not a decision on this street")
        table = np.array(out[line] if line in out else solve.probs(line), dtype=float)
        k = table.shape[0]
        for hand, mix in hands.items():
            rows = [INDEX[hand]] if hand in INDEX else CLASS.get(hand)
            ok = isinstance(mix, list) and len(mix) == k and all(type(x) in (int, float) and x >= 0 for x in mix)
            if rows is None or not ok or not sum(mix) > 0:
                raise SolveError(f"Invalid locked strategy for {hand!r}")
            table[:, rows] = (np.array(mix, dtype=float) / sum(mix))[:, None]
        if solve.street == "flop":
            # The flop solver treats hands that differ only by unused suits as one hand, so they must play alike.
            maps = suit_maps(solve.board)
            table = sum(table[:, m] for m in maps) / len(maps)
        total = table.sum(0)
        table = np.where(total > 0, table / np.where(total > 0, total, 1), 1 / k)
        out[line] = table.astype("<f4")
    return out


def digest(tables):
    h = hashlib.sha256()
    for line in sorted(tables):
        h.update(line.encode() + b"\0" + np.round(tables[line], 5).astype("<f4").tobytes())
    return h.hexdigest()


def write(path, tables, street):
    """The file the solver binaries read (engine/locks.h)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<i", len(tables)))
        for line, table in tables.items():
            k = table.shape[0]
            if street == "flop":
                rows = np.full((k, 91 * 16), 1 / k, dtype="<f4")
                rows[:, SLOTS] = table
            else:
                rows = table
            total = rows.astype(np.float64).sum(0)
            rows = (rows / total).astype("<f4")
            f.write(struct.pack("<i", len(line.encode())) + line.encode() + struct.pack("<ii", k, rows.shape[1]))
            f.write(np.ascontiguousarray(rows, dtype="<f4").tobytes())


def keep(target, tables, pending):
    """Store the locks with the solve, after checking that the solver really played them."""
    from .solver import SolveError
    meta = json.loads((target / "policy.json").read_text())
    game = json.loads((target / "game.json").read_text())
    board = game["root"]["board"]
    data = np.memmap(target / "policy.bin", dtype="<f4", mode="r")
    nodes = {h: n for n in meta["nodes"] for b, h in [n["key"].split("|", 1)] if b == board}
    live = np.array(game["ranges"], dtype=float) > 0
    for line, table in tables.items():
        node = nodes.get(line)
        k = table.shape[0]
        if node is None or len(node["actions"]) != k:
            raise SolveError("The locked decision is not in the solved tree")
        got = np.array(data[node["offset"]:node["offset"] + k * N]).reshape(k, N)
        use = live[node["player"]]
        if use.any() and np.abs(got[:, use] - table[:, use]).max() > 2e-3:
            raise SolveError("This spot cannot be locked: the solver did not keep the locked strategy")
    lines = list(tables)
    np.savez(target / "app-locks.npz", lines=json.dumps(lines), **{f"t{i}": tables[l] for i, l in enumerate(lines)})
    shutil.copyfile(pending, target / "app-locks.bin")
