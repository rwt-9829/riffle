"""Checks on a query's root and ranges, shared by the solver scripts."""
import math


RANKS, SUITS = "23456789TJQKA", "cdhs"
STREETS = ("preflop", "flop", "turn", "river")
BOARD_LEN = {"preflop": 0, "flop": 6, "turn": 8, "river": 10}
ROOT_KEYS = ("street", "board", "pot_start", "commit", "stack", "to_act", "last_raise", "num_raises", "sb", "bb")


class Refusal(Exception):
    """A query or setting this interface refuses."""


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def is_num(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)) and math.isfinite(x)


def check_root(rt):
    """The root's shape (SPEC's exchange-format root of integers), so that no malformed root reaches t3_route."""
    if not isinstance(rt, dict):
        raise Refusal("root must be an object")
    extra = sorted(set(rt) - set(ROOT_KEYS))
    if extra:
        raise Refusal(f"root: unknown keys {extra}")
    st = rt.get("street")
    if st not in STREETS:
        raise Refusal("root.street must be one of preflop, flop, turn, river")
    if st == "preflop":
        raise Refusal("preflop is not supported by this interface (deferred by the owner)")
    b = rt.get("board")
    if not isinstance(b, str) or len(b) != BOARD_LEN[st]:
        raise Refusal(f"root.board: a {st} board is a string of {BOARD_LEN[st] // 2} cards (e.g. 'Ks7d2c')")
    cards = [b[i:i + 2] for i in range(0, len(b), 2)]
    if any(c[0] not in RANKS or c[1] not in SUITS for c in cards) or len(set(cards)) != len(cards):
        raise Refusal(f"root.board {b!r}: cards are rank 2..A (23456789TJQKA) + suit (cdhs), distinct")
    if not (is_int(rt.get("pot_start")) and rt["pot_start"] >= 0):
        raise Refusal("root.pot_start: an integer >= 0")
    for k in ("commit", "stack"):
        v = rt.get(k)
        if not (isinstance(v, list) and len(v) == 2 and all(is_int(x) and x >= 0 for x in v)):
            raise Refusal(f"root.{k}: two integers >= 0")
    if rt.get("to_act") not in (0, 1) or isinstance(rt.get("to_act"), bool):
        raise Refusal("root.to_act: 0 or 1")
    for k in ("last_raise", "num_raises", "sb", "bb"):
        if k in rt and not (is_int(rt[k]) and rt[k] >= 0):
            raise Refusal(f"root.{k}: an integer >= 0")
    return st


def check_ranges(rg):
    if rg == "uniform":
        return
    if not (isinstance(rg, list) and len(rg) == 2 and all(isinstance(r, list) and len(r) == 1326 for r in rg)):
        raise Refusal("ranges: 'uniform' or two lists of 1326 weights")
    if not all(is_num(w) and w >= 0 for r in rg for w in r):
        raise Refusal("ranges: every weight a finite number >= 0")
