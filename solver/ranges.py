"""Build postflop games from public HU chart weights and a per-street betting menu."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

SOURCE = "https://solvepoker.app/_app/immutable/chunks/Dzwm_3dJ.js"
DIGEST = "dfd26cc5160534c13d6b3c2fe90a505c9c2840a6bf58e281d8fdce408be54e2c"
DATA = Path(__file__).with_name("ranges.json")
RANKS = "23456789TJQKA"
CARDS = [rank + suit for rank in RANKS for suit in "cdhs"]
HANDS = list(combinations(CARDS, 2))
# A bit per physical hand. This tests exact support even in very rare lines.
WITH = {c:sum(1<<i for i,h in enumerate(HANDS) if c in h) for c in CARDS}
DISJOINT = [~(WITH[x]|WITH[y]) for x,y in HANDS]
# The grid runs AA..A2s in row one and AKo..22 in the lower triangle.
GRID = [(a + b if a == b else a + b + "s" if i < j else b + a + "o")
        for i, a in enumerate(RANKS[::-1]) for j, b in enumerate(RANKS[::-1])]


def hand_class(hand):
    (low, s), (high, t) = hand
    return high + low + ("" if low == high else "s" if s == t else "o")


def compile_charts(raw):
    """Parse only the pinned data literal, without executing any downloaded code."""
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unrecognized chart file")
    body = raw.decode().split("=", 1)[1].split(";export")[0]
    body = re.sub(r'([\[,:])(-?)\.', r'\1\g<2>0.', body)
    body = re.sub(r'([{,])(\w+):', r'\1"\2":', body).replace("!1", "false").replace("!0", "true")
    result = {}
    for depth, chart in json.loads(body)["byDepth"].items():
        spots = {x["key"]: x for x in chart["spots"]}

        def action(key, field):
            freq = spots[key][field]
            if len(freq) != 169 or any(not 0 <= f <= 100 for f in freq):
                raise ValueError("Invalid conditional action mix")
            return freq

        def weights(*choices):
            w = [1.] * 169
            for key, field in choices:
                w = [x * f / 100 for x, f in zip(w, action(key, field))]
            return {h: round(x, 9) for h, x in zip(GRID, w) if x}

        # Each player's reach includes only that player's previous choices. Use the
        # non-jam 4-bet. The jam has no follow-up postflop game.
        lines = {
            "srp": ("SRP", weights(("3BP", "b")), weights(("SRP", "a"))),
            "3bp": ("3BP", weights(("3BP", "a")), weights(("SRP", "a"), ("4BP", "b"))),
            "4bp": ("4BP", weights(("3BP", "a"), ("5BP", "b")), weights(("SRP", "a"), ("4BP", "a"))),
            "limp": (None, weights(("VS_LIMP", "b")), weights(("SRP", "b"))),
            "iso": ("VS_LIMP", weights(("VS_LIMP", "a")), weights(("SRP", "b"), ("VS_LIMP_RAISE", "b"))),
        }
        for name, (key, oop, ip) in lines.items():
            put_in = int(round(spots[key]["sizeTo"] * 100)) if key else 100
            result[f"{depth}-{name}"] = dict(depth_bb=int(depth), put_in=put_in, oop=oop, ip=ip)
    return result


def menu(overrides=None):
    """Resolve partial per-street overrides against the full benchmark tree."""
    tree = {street: dict(bet_sizes=bets, raise_sizes=[70], max_raises=1000,
                         allin=True, allin_threshold_pct=75, allin_max_pot_pct=300)
            for street, bets in (("flop", [30, 70, 130]), ("turn", [70, 130]), ("river", [30, 70, 130, 250]))}
    if overrides is None:
        return tree
    if not isinstance(overrides, dict) or overrides.keys() - tree.keys():
        raise ValueError("Expected a tree object with flop, turn or river entries")
    for street, changes in overrides.items():
        row = tree[street]
        if not isinstance(changes, dict) or changes.keys() - row.keys():
            raise ValueError(f"Expected {street} settings from {', '.join(row)}")
        row.update(changes)
        # Match cpp/query_contract.h. Empty lists can disable a class of sizes.
        if type(row["allin"]) is not bool:
            raise ValueError(f"{street}.allin must be true or false")
        for field, limit in (("max_raises", 1_000_000), ("allin_threshold_pct", 100),
                             ("allin_max_pot_pct", 1_000_000)):
            if type(row[field]) is not int or not 0 <= row[field] <= limit:
                raise ValueError(f"{street}.{field} must be an integer from 0 to {limit}")
        for field, passive in (("bet_sizes", 1), ("raise_sizes", 2)):
            sizes = row[field]
            if not isinstance(sizes, list) or any(type(x) is not int or not 1 <= x <= 100_000 for x in sizes):
                raise ValueError(f"{street}.{field} must be a list of integer pot percentages from 1 to 100000")
            row[field] = sorted(set(sizes))
            # fullcfr uses 32-bit action masks. Leave room for check or fold/call and a possible shove.
            if len(row[field]) + passive + row["allin"] > 32:
                raise ValueError(f"{street}.{field} could exceed the 32-action limit")
    return tree


def read_tree(path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key in betting tree")
        return result

    tree = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(tree, dict):
        raise ValueError("Expected a JSON object for the betting tree")
    return menu(tree)


def flop(line, board, tree=None):
    row = json.loads(DATA.read_text())[line]
    cards = [board[i:i+2] for i in range(0, len(board), 2)]
    if len(cards) != 3 or len(set(cards)) != 3 or not set(cards) <= set(CARDS):
        raise ValueError("Expected three distinct flop cards")
    stack = row["depth_bb"] * 100 - row["put_in"]
    ranges = [[row[p].get(hand_class(h), 0) if set(cards).isdisjoint(h) else 0
               for h in HANDS] for p in ("oop", "ip")]
    root = dict(street="flop", board=board, pot_start=row["put_in"] * 2,
                commit=[0, 0], stack=[stack, stack], to_act=0, sb=50, bb=100,
                last_raise=100, num_raises=0)
    return dict(root=root, ranges=ranges, abstraction=menu(tree))


if __name__ == "__main__":
    charts = compile_charts(Path(sys.argv[1]).read_bytes())
    DATA.write_text(json.dumps(charts, separators=(",", ":")) + "\n")
