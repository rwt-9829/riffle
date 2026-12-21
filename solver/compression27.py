"""Optional reduction of IP's opening bet support after an OOP check."""

from bridge import layout, NS, SLOTS
from ranges import CARDS, HANDS


def opening_mass(game, grid, oop, responses):
    """Unnormalized action masses given blockers and the OOP check."""
    ranges = game["ranges"]
    blocked = dict.fromkeys(CARDS, 0.)
    reach = [grid[oop+s]*w for s,w in zip(SLOTS, ranges[0], strict=True)]
    for w,(a,b) in zip(reach,HANDS,strict=True):
        blocked[a] += w
        blocked[b] += w
    total = sum(reach)
    counts = [0.] * len(responses)
    for (a,b),s,r,w in zip(HANDS,SLOTS,reach,ranges[1],strict=True):
        mass = w*max(0., total - blocked[a] - blocked[b] + r)
        for j,idx in enumerate(responses):
            counts[j] += mass*grid[idx+s]
    return counts


def merge(grid, responses, counts, threshold):
    """Keep check and every bet with at least this fraction of the most frequent bet's reach.

    The omitted hands are redistributed in the same proportions as the
    surviving range. This preserves the ratio of aggregate frequencies
    between any two retained actions.
    """
    if not 0 < threshold <= 1 or len(counts) != len(responses) or not counts:
        raise ValueError("Expected an opening menu and a fraction in (0, 1]")
    cutoff = threshold*max(counts[1:], default=0.)
    remove = [j for j,c in enumerate(counts) if j and c < cutoff]
    if not remove:
        return []
    shares = [0. if j in remove else c for j,c in enumerate(counts)]
    total = sum(shares)
    for h in SLOTS:
        residual = sum(grid[responses[j]+h] for j in remove)
        for j,off in enumerate(responses):
            if j in remove:
                grid[off+h] = 0.
            else:
                grid[off+h] += residual*shares[j]/total
    return remove


def compress(d, game, grid, threshold):
    offsets, off = {}, 0
    for n in layout(d):
        actions = [a for a,_ in n["children"]]
        if n["hist"] in ("", "x"):
            if n["player"] != len(n["hist"]) or not actions or actions[0] != "x":
                raise ValueError("Expected a check before each opening bet menu")
            offsets[n["hist"]] = (actions, [off+i*NS for i in range(len(actions))])
        off += len(actions)*NS
    if off != len(grid):
        raise ValueError("Unexpected policy length")
    moves, responses = offsets["x"]
    counts = opening_mass(game, grid, offsets[""][1][0], responses)
    removed = merge(grid, responses, counts, threshold)
    return [moves[j] for j in removed]


def coverage(root, threshold):
    """Quantify support changes on independent flop games with longer, approximate search targets."""
    from array import array
    from calibration26 import BOARDS, HOLDOUT, examples, inputs
    import numpy as np
    for stack, board in BOARDS+HOLDOUT:
        d = root/f"{stack}-{board}"
        _, w, _, target, quick = examples(d,stack,board)["x"]
        game, _ = inputs(stack,board)
        grid = array("f",(d/"short").read_bytes())
        omitted = compress(d,game,grid,threshold)
        live = np.array(game["ranges"][1])>0
        pred = np.asarray(grid).reshape(-1,NS)[4:8,SLOTS].T[live]
        w = w/w.sum()
        def distance(x):
            return round(float(.5*w@np.abs(x-target).sum(axis=1)),7)
        excluded = [i for i,a in enumerate(("x","b150","b350","b650")) if a in omitted]
        yield dict(stack=stack,board=board,split="extra" if (stack,board) in HOLDOUT else "development",
                   threshold=threshold,omitted=" ".join(omitted),initial_tv=distance(quick),
                   compressed_tv=distance(pred),target_mass_omitted=round(float((w@target)[excluded].sum()),7))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from panel24 import write_csv

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,help="Round 26 distill26 directory")
    p.add_argument("--threshold",type=float,default=.16)
    p.add_argument("--csv",type=Path,default=Path("compression27.csv"))
    a = p.parse_args()
    write_csv(a.csv,list(coverage(a.root,a.threshold)))
