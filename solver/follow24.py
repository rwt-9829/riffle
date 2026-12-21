"""Turn and river holdouts starting from the three policies sent for re-solving."""

import argparse
from pathlib import Path

from continuations import run
from run import checked_game, child_game, read, write

ZERO = "x b2496 c /9h"  # first choice on turn 4 had zero IP reach

# Each row names a frozen parent, then one path per street.
PATHS = [
    ("24-3bp-0", "b600 c /9h", "x b2240 c /5s"),
    ("24-3bp-0", "x x /Ac", "x x /Ts"),
    ("24-pair-forest", "x x /As", "x x /3d"),
    ("24-pair-forest", "x b150 c /3s", "x b560 c /Kc"),
    ("24-pair-forest", "x b150 b710 c /6h", "x x /9h"),
    ("24-srp-matrix", "x x /Qs", "x x /2d"),
    ("24-srp-matrix", "x b350 c /Qd", "x b1560 c /Jc"),
    ("24-srp-matrix", "x b650 c /9s", "x b1260 c /Js"),
]


def cases():
    for i, (flop, t, r) in enumerate(PATHS):
        turn = f"24-turn-{i}"
        yield (flop, turn, t, "turn")
        yield (turn, f"24-river-{i}", r, "river")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["turn", "river", "judge"])
    p.add_argument("--threads", type=int, default=8, help="Offline judge threads")
    a = p.parse_args()
    if a.stage == "river":
        source = a.root / "24-turn-4"
        if source.exists():
            original = child_game(source, ZERO)
            if sum(original["ranges"][1]) == 0:
                z = a.root / "24-zero"
                z.mkdir(exist_ok=True)
                write(z / "game.json", original)
                write(
                    z / "source.json",
                    dict(
                        parent=source.name,
                        path=ZERO,
                        inputs=read(source / "candidate.json")["inputs"],
                        status="zero reach",
                    ),
                )
    for src, dest, path, street in cases():
        parent, d = a.root / src, a.root / dest
        if a.stage not in (street, "judge"):
            continue
        if a.stage == street and not d.exists():
            turn = street == "turn"
            run(
                d,
                "--method",
                "exact" if turn else "robust",
                "--parent",
                parent,
                "--path",
                path,
                "--threads",
                "16" if turn else "1",
                "--seconds",
                "4.15",
            )
        game = checked_game(d)
        if game["root"]["street"] != street or read(d / "source.json") != dict(
            parent=src, path=path, inputs=read(parent / "candidate.json")["inputs"]
        ):
            raise ValueError(f"Wrong posterior in {d}")
        if a.stage != "judge":
            continue
        if not (d / "result.json").exists():
            run(d, "--judge", "native", "--iters", "500", "--threads", str(a.threads))
        if street == "river":
            for node in read(d / "policy.json")["nodes"]:
                moves = node["key"].split("|")[1].split()
                if len(moves) in (1, 2) and moves[-1].startswith("b") and (len(moves) == 1 or moves[0] == "x"):
                    run(d, "--judge", "native", "--node", " ".join(moves), "--threads", "1")


if __name__ == "__main__":
    main()
