"""Reproduce the 100bb SRP follow-up panel on a frozen As Kd 7c profile."""
import argparse
from pathlib import Path
import subprocess
import sys

from run import checked_game, read

# One check and one called bet at every requested size. Include a check-raise.
PATHS = [
    ("srp-xx2h", "x x /2h", "xx9h", "x x /9h"),
    ("srp-308s", "x b150 c /8s", "70Qs", "x b560 c /Qs"),
    ("srp-70Qh", "x b350 c /Qh", "130Jd", "x b1560 c /Jd"),
    ("srp-1309s", "x b650 c /9s", "xx3s", "x x /3s"),
    ("srp-xr5d", "x b150 b710 c /5d", "xxAc", "x x /Ac"),
]
FRESH = [
    ("srp-xx2h", "x x /2h", "xxKh", "x x /Kh"),
    ("srp-308s", "x b150 c /8s", "70Tc", "x b560 c /Tc"),
    ("srp-70Qh", "x b350 c /Qh", "1305s", "x b1560 c /5s"),
    ("srp-1309s", "x b650 c /9s", "xx7d", "x x /7d"),
    ("srp-xr5d", "x b150 b710 c /5d", "xx4c", "x x /4c"),
]


def run(d, *args):
    subprocess.run([sys.executable, Path(__file__).with_name("run.py"), d, *args], check=True)


def transition(parent, d, path, method="exact"):
    if d.exists():
        checked_game(d)
        source = read(d/"source.json")
        if source != dict(parent=parent.name, path=path, inputs=read(parent/"candidate.json")["inputs"]):
            raise ValueError(f"{d} was computed from another policy or path")
        if not (d/"result.json").exists():
            run(d, "--judge", "native")
        return
    run(d, "--method", method, "--parent", parent, "--path", path, "--judge", "native",
        "--threads", "8" if method == "exact" else "1")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flop", type=Path)
    p.add_argument("--river", choices=["exact", "explore", "control", "robust"], default="exact")
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args()
    root = checked_game(a.flop)["root"]
    if (root["board"], root["pot_start"], root["stack"]) != ("AsKd7c", 500, [9750, 9750]):
        p.error("Expected the 100bb pot after a 2.5bb open and a call")
    for name, turn_path, suffix, river_path in (FRESH if a.fresh else PATHS):
        turn = a.flop.parent/name
        river = a.flop.parent/(name+"-"+suffix+("" if a.river == "exact" else "-"+a.river))
        transition(a.flop, turn, turn_path)
        transition(turn, river, river_path, a.river)
        # Test the first response to every sizing by both players.
        policies = read(river/"policy.json")["nodes"]
        for n in policies:
            hist = n["key"].split("|")[1]
            if (hist.startswith("x b") and len(hist.split()) == 2) or (hist.startswith("b") and " " not in hist):
                run(river, "--judge", "native", "--node", hist)


if __name__ == "__main__":
    main()
