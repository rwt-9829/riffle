"""Preflop spots shipped with the solver branch, as starting points for a query."""
import json

from .config import ENGINE

LINES = {"srp": "Single-raised pot", "3bp": "3-bet pot", "4bp": "4-bet pot", "limp": "Limped pot", "iso": "Iso-raised pot"}
DEFAULT_TREE = {
    street: dict(bet_sizes=bets, raise_sizes=[70], max_raises=1000, allin=True,
                 allin_threshold_pct=75, allin_max_pot_pct=300)
    for street, bets in (("flop", [30, 70, 130]), ("turn", [70, 130]), ("river", [30, 70, 130, 250]))
}
TREES = [
    dict(id="standard", label="Standard", tree=DEFAULT_TREE),
    dict(id="simple", label="Simple (one size)", tree={
        s: dict(DEFAULT_TREE[s], bet_sizes=[66], raise_sizes=[70], max_raises=1) for s in DEFAULT_TREE}),
    dict(id="small-big", label="Small and big", tree={
        s: dict(DEFAULT_TREE[s], bet_sizes=[33, 100], raise_sizes=[70]) for s in DEFAULT_TREE}),
]


def load():
    out = []
    heads_up = json.loads((ENGINE / "ranges.json").read_text())
    for key, row in heads_up.items():
        depth, line = key.split("-")
        stack = row["depth_bb"] * 100 - row["put_in"]
        out.append(dict(id="hu-" + key, format="Heads-up", depth_bb=row["depth_bb"], line=line,
                        label=f"{depth}bb {LINES[line]}", oop_name="BB", ip_name="SB (button)", pot=row["put_in"] * 2, stack=stack, ranges=[row["oop"], row["ip"]]))
    six = json.loads((ENGINE / "sixmax29.json").read_text())
    for key, lines in six.items():
        size, pos = key.split("-")
        for line, ranges in lines.items():
            put = int(size) * {"srp": 1, "3bp": 5, "4bp": 10}[line]
            out.append(dict(id=f"6max-{key}-{line}", format="6-max", depth_bb=100, line=line,
                            label=f"{pos} opens {int(size) / 100:g}bb vs BB, {LINES[line]}",
                            oop_name="BB", ip_name=pos, pot=2 * put + 50, stack=10000 - put, ranges=ranges))
    return out
