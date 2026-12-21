"""Repeat just one full-tree street lock, or verify a previously solved identical one."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from branch29 import initial_pot
from bridge import convert, layout, NS
from panel25 import reference_checks
from ranges import flop
from run import checked_game, digest, FULLCFR, measure, read, reference_error
from screen import recover, reports, Screen
from timed25 import GAMES
from suits93 import asymmetry as suit_difference

# Warm-start checkpoint, EV reference, locked iterations, half-precision regrets.
SETTINGS = {
    "pair": ("ref25-next", "ref25-final32", 1600, 0),
    "srp": ("ref26-srp-final", "ref26-srp-final", 1200, 1),
}


def setup(d):
    game = checked_game(d, benchmark=True)
    key = next((k for k in SETTINGS if game == flop(*GAMES[k])), None)
    if key is None:
        raise ValueError("Expected the benchmark ranges and full tree")
    start, reference, steps, half = SETTINGS[key]
    return game, d.parent / start, d.parent / reference, steps, half


def seat_policy(d, p):
    """Recover all action probabilities in the native order, including off-path rows."""
    if p not in (0, 1):
        raise ValueError("Expected OOP or IP")
    checked_game(d)
    data = convert(d, reverse=True, in_memory=True)
    rows, start = [], 0
    for n in layout(d):
        end = start + NS * len(n["children"])
        if n["player"] == p:
            rows.append(data[start:end].tobytes())
        start = end
    # One seat can have no choices left at a mid-street query.
    if start != len(data) or start == 0:
        raise ValueError("Incomplete policy")
    return b"".join(rows)


def arguments(p, warm, steps, half, threads, *, skip_zero=False, renew=False, share=True, stop_br=None, every=None):
    if every is None:
        every = (100 if renew else 400) if half else steps//3
    if stop_br is not None:
        if renew or len(stop_br) != 2:
            raise ValueError('Early decisions require the unchanged training schedule')
        every = 64
    later = 4 if renew else 8
    args = ["game.json", f"threads={threads}", "groups=0", f"half={half}", "gamma=4", "kr=48", "kf=48",
            f"iters={steps}", f"eval_every={every}", "ev=1", f"lock={p}", "load_flop=grid.bin",
            f"siso={int(share)}", "dsplit=0", "exact_ai=1", "batch=1", f"load_regrets=../{warm.name}/regrets",
            f"exits=counter{p}", "direct=1", f"gamma_t={later}", f"gamma_r={later}", "keep_average=1", "packed=1"]
    if half:
        args.append("wide_average=24")
    if skip_zero:
        args.append("skip_locked_zero=1")
    if stop_br is not None:
        args.append('stop_lock=' + ','.join(str(x) for x in stop_br))
    if renew:
        # Retain the warm policy ratios but adapt their scale and clocks
        # to a new first street. Change no best-response arithmetic.
        if not half or steps%100:
            raise ValueError("Expected 100-step checkpoints with the packed half tables")
        args+=["regret_scale=0.03125","beta=0.25"]
    return args


def schedule(d, steps):
    game, warm, _, default, half = setup(d)
    steps = default if steps is None else steps
    if steps < default:
        raise ValueError("Extra iterations can only extend the benchmark re-solve")
    return game, warm, steps, half


def run(d, p, threads=16, *, skip_zero=False, steps=None):
    solve_lock(d, p, threads, *schedule(d, steps), skip_zero=skip_zero)


def solve_lock(d, p, threads, game, warm, steps, half, *, skip_zero, renew=False, decide=False, every=None):
    if p not in (0, 1) or checked_game(d) != game:
        raise ValueError("Expected one locked player and the full benchmark game")
    tag = f"lock{p}"
    if (d / (tag + ".command")).exists():
        raise ValueError("Lock already exists. Use a new directory for a repeat.")
    convert(d, reverse=True)
    grid = digest(d / "grid.bin")
    *_, groups, split, bits = recover(warm, d, require_direct=True)
    if (groups, split, bits) != (0, 0, half):
        raise ValueError("Incompatible starting checkpoint")
    # A symmetric reference need not have a symmetric candidate. In that
    # case every physical turn gets independent regrets and strategy averages.
    share = suit_difference(d, p, game) == 0
    pair = reference_checks(warm, game)[-1]['br'] if decide else None
    args = arguments(p, warm, steps, half, threads, skip_zero=skip_zero, renew=renew, share=share, stop_br=pair, every=every)
    cost, lines = measure(d, tag, FULLCFR, args, threads)
    if digest(d / "grid.bin") != grid or checked_game(d) != game:
        raise ValueError("Lock changed during re-solve")
    print(d, p, cost, lines[-1], flush=True)


def verify(d, p, original=None, *, skip_zero=False, steps=None):
    """A different opposing profile does not enter a one-seat lock."""
    return verify_lock(d, p, *schedule(d, steps), original=original, skip_zero=skip_zero)


def verify_decision(rows, steps, pot, pair, p):
    """Validate the entire stopping history against the unrestricted reference."""
    if not rows or p not in (0, 1) or steps < 1 or reference_error(pot, pair) > .01:
        raise ValueError('Missing evidence or inaccurate reference')
    next_step = min(64, steps)
    for j, row in enumerate(rows):
        if row['iter'] != next_step:
            raise ValueError('Missing physical checkpoint')
        lower = 100*(pot-pair[1-p]-row['lbr'][p])/pot
        upper = 100*(pair[p]+row['br'][1-p]-pot)/pot
        if not all(map(math.isfinite, (lower, upper))) or lower > upper + .001:
            raise ValueError('Inconsistent early decision bounds')
        at_cap = next_step == steps
        stopped = row.get('stopped', False)
        # Native thresholds leave room for printing the chip values. Accept
        # either decision at a last-bit tie only if the padded bound resolves.
        if stopped and (at_cap or not (lower >= .220009 or upper <= .179801)):
            raise ValueError('Unjustified early decision')
        if not (at_cap or stopped) and (lower > .220011 or upper < .179799):
            raise ValueError('Skipped decisive check')
        if (at_cap or stopped) != (j == len(rows)-1):
            raise ValueError('Missing or extra lock evidence')
        next_step = min(2*next_step, steps)


def verify_lock(d, p, game, warm, steps, half, *, original=None, skip_zero, renew=False, decide=False, every=None):
    src = original or d
    result = verify_lock_rows(d, p, game, warm, steps, half, steps, original=original,
                              skip_zero=skip_zero, renew=renew, decide=decide, every=every)
    return dict(result, cost=read(src / f"lock{p}.cost"))


def verify_lock_rows(d, p, game, warm, steps, half, end, *, original=None, skip_zero, renew=False, decide=False, every=None):
    """Verify saved checkpoints, retaining the original command and planned work."""
    if end != steps and (renew or decide or not every or not 0 < end < steps or end % every):
        raise ValueError("Expected a complete fixed-interval checkpoint")
    if checked_game(d) != game:
        raise ValueError("Changed evaluation game")
    src = original or d
    policy = seat_policy(d, p)
    if checked_game(src) != game or policy != seat_policy(src, p):
        raise ValueError(f"The game or locked seat changed between {src} and {d}")
    if convert(src, reverse=True, in_memory=True).tobytes() != (src / "grid.bin").read_bytes():
        raise ValueError("Lock grid differs from the exported policy")
    meta = read(src / "reference.command")
    if (meta["shared_reference"] != warm.name or meta["substituted_grid"] != digest(src / "grid.bin")
            or any(digest(warm / file) != sha for file, sha in meta["files"].items())
            or reports(src / "reference.out") != reference_checks(warm, game)):
        raise ValueError("Starting game or inherited checkpoint changed")
    tag = f"lock{p}"
    cmd = read(src / (tag + ".command"))
    pair = reference_checks(warm, game)[-1]['br'] if decide else None
    share = "siso=1" in cmd["args"]
    if cmd["overrides"] or cmd["args"] != arguments(p, warm, steps, half, cmd["threads"],
                                                     skip_zero=skip_zero, renew=renew, share=share, stop_br=pair, every=every):
        raise ValueError("Lock settings changed")
    lines = list(map(json.loads, (src / (tag + ".out")).read_text().splitlines()))
    (info,) = (r["setup"] for r in lines if "setup" in r)
    asymmetry = [r["flop_asymmetry"] for r in lines if "flop_asymmetry" in r]
    (expected,) = (r["setup"] for r in map(json.loads, (warm / "reference.out").read_text().splitlines())
                   if "setup" in r)
    if share:
        if (len(asymmetry) != 1 or not asymmetry[0][p] <= 1.e-6 or
                not suit_difference(src, p, game) <= 1.e-6 or info["siso"] != expected["siso"]):
            raise ValueError("Locked policy breaks the claimed suit symmetry")
    elif asymmetry or info["siso"] != [1, 0]:
        raise ValueError("Expected every turn to be independent")
    if skip_zero:
        (counts,) = (r for r in lines if "skipped_turn_deals" in r)
        if not 0 <= counts["skipped_turn_deals"] <= counts["turn_deals"]:
            raise ValueError("Invalid support counts")
    rows = [r for r in lines if "br" in r]
    if renew and [r["iter"] for r in rows]!=list(range(100,steps+1,100)):
        raise ValueError("Missing renewed response checkpoint")
    pot = initial_pot(game)
    if decide:
        verify_decision(rows, steps, pot, pair, p)
    if ((info["lock"], info["kt"], info["kr"], info["groups"]) != (p, 49, 48, 0)
            or any(info[k] != expected[k] for k in ("nodes", "hands", "rows"))
            or (not decide and rows[-1]["iter"] != end)
            or (end != steps and [r["iter"] for r in rows] != list(range(every, end+1, every)))
            or any(r["pot"] != pot or not abs(sum(r["ev"])-pot) < pot*1.e-5 for r in rows)):
        raise ValueError("Incomplete lock or mismatched tree")
    # Check every bound against an independent integration of the exact flop
    # probabilities, including earlier iterations that may tighten the interval.
    for row in rows:
        counter = Screen(src, step=row["iter"], tag=tag, prefix=f"counter{p}")
        br = counter.values(src / "grid.bin", 7)[p]
        if not abs(br - row["lbr"][p]) < 1.e-5*pot:
            raise ValueError("Constrained BR does not match the locked policy")
    return dict(source=src.name, sha256=sha256(policy).hexdigest(), rows=rows)


def summarize(pot, reference, checks, locks):
    """Combine bounds from distinct strategies only when each is a valid independent bound."""
    scale = 100 / pot
    loss, free, locked = {}, {}, {}
    gap = reference_error(pot, reference["br"])
    value = [min(r["br"][p] for r in checks) for p in (0, 1)]
    if gap > .01 or any(row["pot"] != pot for row in checks):
        raise ValueError("Require a full reference at or below 0.01%")
    for p, data in locks.items():
        records = data["rows"]
        loss[p] = scale*(reference["ev"][p] - records[-1]["ev"][p])
        free[p] = min(r["br"][1-p] for r in records)
        locked[p] = min(r["lbr"][p] for r in records)
        if not free[p]+locked[p] >= pot - 1.e-5*pot:
            raise ValueError("Inconsistent lock values")
        value[1-p] = min(value[1-p], free[p])
    result = {"ref_gap_pct": round(gap, 8)}
    def add(name, estimate, lower, upper, pad):
        lo = max(0, math.floor((lower-pad)*1.e4)/1.e4)
        hi = math.ceil((upper+pad)*1.e4)/1.e4
        if hi < lo:
            raise ValueError("Empty best-response interval")
        result.update({name+"_resolved_pct": round(estimate, 6), name+"_lower_pct": lo,
                       name+"_upper_pct": hi, name+"_status": "pass" if hi < .2 else
                       "miss" if lo >= .2 else "unresolved"})
    for p, data in locks.items():
        name = ("oop", "ip")[p]
        result[name+"_lock"] = data["source"]
        result[name+"_sha256"] = data["sha256"]
        add(name, loss[p], scale*(pot-value[1-p]-locked[p]), scale*(value[p]+free[p]-pot), .02)
    if set(locks) == {0, 1}:
        ev = sum(locks[p]["rows"][-1]["ev"][p] for p in (0, 1))
        add("mean", .5*scale*(pot-ev), .5*scale*(pot-sum(locked.values())),
            .5*scale*(sum(free.values())-pot), .01)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("seat", type=int, choices=(0,1))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--steps",type=int,help="Extend the re-solve to this many iterations")
    parser.add_argument("--skip-zero",action="store_true",
                        help="Skip training below exactly unreachable flop paths. Evaluation stays exhaustive.")
    a = parser.parse_args()
    run(a.directory, a.seat, a.threads,skip_zero=a.skip_zero,steps=a.steps)
