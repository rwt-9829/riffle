"""Improve the bounds with extra locked or unrestricted best responses."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from bridge import convert, FULLCFR
from run import checked_game, digest, measure, read, write


def signature(d, seat):
    if seat not in (0, 1):
        raise ValueError("Invalid seat")
    checked_game(d)
    grid = sha256(convert(d, reverse=True, in_memory=True).tobytes()).hexdigest()
    if grid != digest(d / "grid.bin") or grid != read(d / "reference.command")["substituted_grid"]:
        raise ValueError("Stale flop")
    return grid


def arguments(d, seat, threads, iters, retain=False, float_reference=None):
    base = read(d / f"lock{seat}.command")["args"]
    skip = {"threads", "iters", "eval_every", "ev", "exits", "gamma_t", "gamma_r", "keep_average"}
    replacement = []
    if float_reference:
        if float_reference.resolve().parent != d.resolve().parent or checked_game(float_reference) != checked_game(d):
            raise ValueError("Expected another reference in the same game and parent directory")
        source = read(float_reference / "reference.command")
        if (not {"half=0", "groups=0", "siso=1", "kr=48", "kf=48", "save_regrets=regrets"} <= set(source["args"])
                or not {"groups=0", "siso=1", "direct=1"} <= set(base) or not retain):
            raise ValueError("Expected a per-hand lock with retained averages and a 32-bit checkpoint")
        skip.update(("half", "load_regrets"))
        replacement = ["half=0", f"load_regrets=../{float_reference.name}/regrets"]
    if retain:
        # Carry over the unrestricted regrets, including the free seat's flop.
        # The supplied policy is stored separately and stays locked.
        skip.update(("regret_scale", "regret_scale_flop"))
    args = [token for token in base if token.split("=")[0] not in skip]
    if args[0] != "game.json" or f"lock={seat}" not in args or "load_flop=grid.bin" not in args:
        raise ValueError("Wrong locked game")
    # The later-street regret tables include the reference iteration count.
    # Weight recent strategies more heavily. Only the locked strategy is
    # needed for its opponent's unrestricted best response.
    return args + replacement + [
        f"avgp={seat}",
        "ev=0",
        f"threads={threads}",
        f"iters={iters}",
        f"eval_every={max(1, iters // 4)}",
        *(("gamma_t=8", "gamma_r=8", "keep_average=1") if retain else ("gamma_t=14", "gamma_r=14")),
    ]


def extra(d, seat):
    tag = f"upper{seat}"
    cmd = read(d / f"{tag}.command")
    (iters,) = (int(s.split("=")[1]) for s in cmd["args"] if s.startswith("iters="))
    retained = "keep_average=1" in cmd["args"]
    expected = {read(d / f"lock{seat}.command")["binary_sha256"]}
    cost = read(d / f"{tag}.cost")
    source = None
    if "float_reference" in cost:
        source = d.parent / cost["float_reference"]
        if digest(source / "reference.command") != cost["reference_sha256"]:
            raise ValueError("32-bit reference changed")
        expected.add(cost["binary_sha256"])
    if retained:
        reference = d.parent / read(d / "reference.command")["shared_reference"] / "retained.command"
        if reference.is_file():
            expected.add(read(reference)["binary_sha256"])
    if (
        cmd["args"] != arguments(d, seat, cmd["threads"], iters, retained, source)
        or cmd["binary_sha256"] not in expected
        or cmd["overrides"]
    ):
        raise ValueError("Upper bound command changed")
    grid = signature(d, seat)
    if cost.get("grid_sha256") != grid:
        raise ValueError("Upper bound policy changed")
    lines = [json.loads(s) for s in (d / f"{tag}.out").read_text().splitlines()]
    (setup,) = (x["setup"] for x in lines if "setup" in x)
    (locked,) = (
        x["setup"] for x in map(json.loads, (d / f"lock{seat}.out").read_text().splitlines()) if "setup" in x
    )
    for k in ("rows", "nodes", "hands", "lock", "kt", "kr", "groups", "siso", "tied_units"):
        if setup[k] != locked[k]:
            raise ValueError("Upper bound search changed the tree")
    if (setup["lock"], setup["kt"], setup["kr"]) != (seat, 49, 48):
        raise ValueError("Incomplete best response")
    pot = checked_game(d)["root"]["pot_start"]
    checks = [x for x in lines if "br" in x]
    if checks[-1]["iter"] != iters or any(
        x["pot"] != pot or x["br"][seat] != 0 or not math.isfinite(x["br"][1 - seat]) for x in checks
    ):
        raise ValueError("Bad upper bound checkpoints")
    return min(x["br"][1 - seat] for x in checks)


def refined(d, base):
    br = list(base["br"])
    for seat in range(2):
        if (d / f"upper{seat}.cost").exists():
            br[seat] = min(br[seat], extra(d, seat))
    pot = checked_game(d)["root"]["pot_start"]
    hi = math.ceil(((sum(br) - pot) * 50 / pot + base["margin_pct"]) * 1e4) / 1e4
    return dict(base, br=br, U_pct_padded=hi)


def reference_args(threads, iters):
    return [
        "game.json",
        f"threads={threads}",
        "groups=0",
        "half=1",
        "siso=1",
        "gamma=4",
        "kr=48",
        "kf=48",
        f"iters={iters}",
        f"eval_every={max(1, iters // 4)}",
        "ev=1",
        "batch=1",
        "exact_ai=1",
        "load_regrets=regrets",
    ]


def continuation(d, tag):
    if not (d / f"{tag}.cost").exists():
        return []
    cmd = read(d / f"{tag}.command")
    (iters,) = (int(s.split("=")[1]) for s in cmd["args"] if s.startswith("iters="))
    lines = [json.loads(line) for line in (d / f"{tag}.out").read_text().splitlines()]
    (setup,) = (r["setup"] for r in lines if "setup" in r)
    (original,) = (
        r["setup"] for r in map(json.loads, (d / "reference.out").read_text().splitlines()) if "setup" in r
    )
    if (
        cmd["args"] != reference_args(cmd["threads"], iters) + (["keep_average=1"] if tag == "retained" else [])
        or cmd["overrides"]
        or (setup["lock"], setup["kt"], setup["kr"]) != (-1, 49, 48)
        or any(original[k] != setup[k] for k in ("lock", "groups", "nodes", "rows", "hands", "siso"))
    ):
        raise ValueError("Changed unrestricted continuation")
    pot = checked_game(d)["root"]["pot_start"]
    rows = [x for x in lines if "br" in x]
    if rows[-1]["iter"] != iters or any(
        r["pot"] != pot
        or abs(sum(r["ev"]) - pot) > 1e-5 * pot
        or any(not math.isfinite(v) or v < ev - 1e-5 * pot for v, ev in zip(r["br"], r["ev"], strict=True))
        for r in rows
    ):
        raise ValueError("Invalid reference continuation")
    return rows


def unrestricted(d):
    return continuation(d, "late") + continuation(d, "retained")


def search(d, seat, threads, iters, retain=False, float_reference=None):
    tag = f"upper{seat}"
    if (d / f"{tag}.cost").exists():
        raise ValueError("Already ran the extra evaluation")
    grid = signature(d, seat)
    args = arguments(d, seat, threads, iters, retain, float_reference)
    if float_reference:
        from screen import checkpoint
        checkpoint(float_reference, read(float_reference / "reference.command"))
    cost, _ = measure(d, tag, FULLCFR, args, threads)
    if signature(d, seat) != grid:
        raise ValueError("Grid changed during upper bound search")
    if float_reference:
        cost.update(float_reference=float_reference.name, reference_sha256=digest(float_reference / "reference.command"),
                    binary_sha256=digest(FULLCFR))
    write(d / f"{tag}.cost", dict(cost, grid_sha256=grid))
    return extra(d, seat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seat", type=int, choices=[0, 1])
    mode.add_argument("--unrestricted", action="store_true", help="Use the ungrouped 16-bit reference directory")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--float-reference", type=Path, help="Restart a direct lock from an ungrouped 32-bit checkpoint")
    p.add_argument(
        "--retain", action="store_true", help="Accumulate river strategies even at zero opponent reach"
    )
    p.add_argument("--iters", type=int, default=720)
    a = p.parse_args()
    if a.threads < 1 or a.iters < 1:
        p.error("Expected positive threads and iterations")
    if a.float_reference and (a.unrestricted or not a.retain):
        p.error("--float-reference requires a retained per-hand lock")
    if a.unrestricted:
        tag = "retained" if a.retain else "late"
        args = read(a.run / "reference.command")["args"]
        if not {"groups=0", "half=1", "siso=1"}.issubset(args) or (a.run / f"{tag}.cost").exists():
            p.error("Use an ungrouped 16-bit reference without an existing continuation")
        checked_game(a.run)
        args = reference_args(a.threads, a.iters) + (["keep_average=1"] if a.retain else [])
        measure(a.run, tag, FULLCFR, args, a.threads)
        print(a.run, continuation(a.run, tag)[-1])
        return
    print(a.run, a.seat, search(a.run, a.seat, a.threads, a.iters, a.retain, a.float_reference))


if __name__ == "__main__":
    main()
