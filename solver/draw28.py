"""Reproduce the rank exclusions, stratified flop draw and frozen commands for Round 28."""
import json
from pathlib import Path
import random
import re

from ranges import CARDS
from run import digest
from timed27 import arguments

EXCLUDE = """
ablation25 assembly27 average27 calibration26 calls27 composed27 compression27
deepturn27 follow24 grouped26 holdout26 horizon27 leads27 packed25 posterior27
profiles25 protected27 refined26 replies25 results river27 rivers24 round24
round25 round26 round27 switches26 turn26 turn27
""".split()
CONFIGS = ["prior.json", "shifts26.json", "calls27.json", "equity26.json"]
INPUTS = ["prior.bin", "prior.json", "forest/tree.bin", "calls27.json", "shifts26.json",
          "equity26.json", "run.py", "timed27.py", "build/nlhe/fullcfr/build/fullcfr"]
ROOT = Path(__file__).resolve().parent
SEED = 2026121428


def excluded_ranks():
    old = set()
    for f in [name + ".csv" for name in EXCLUDE] + CONFIGS:
        boards = re.findall(r"(?:[2-9TJQKA][cdhs]){3}", (ROOT / f).read_text())
        old.update("".join(sorted(b[::2])) for b in boards)
    return old


def draw():
    used = excluded_ranks()
    rng = random.Random(SEED)
    wanted = ["two-tone", "rainbow", "paired", "monotone"]
    choices = {}
    while len(choices) < len(wanted):
        board = "".join(rng.sample(CARDS, 3))
        ranks = "".join(sorted(board[::2]))
        if ranks in used or len(set(ranks)) == 1:
            continue
        if len(set(ranks)) == 2:
            kind = "paired"
        else:
            kind = {1: "monotone", 2: "two-tone", 3: "rainbow"}[len(set(board[1::2]))]
        if kind not in choices:
            choices[kind] = board
            used.add(ranks)
    return {k: choices[k] for k in wanted}


def settings():
    result = {}
    for stack, trial in [("50", "pair-calls"), ("100", "srp-long")]:
        args = arguments(trial, 16)
        args[args.index("--board") + 1] = "BOARD"
        result[stack] = args
    return result


if __name__ == "__main__":
    print(json.dumps(dict(seed=SEED, flops=draw(), settings=settings(),
                          inputs={p: digest(ROOT / p) for p in INPUTS}), indent=2))
