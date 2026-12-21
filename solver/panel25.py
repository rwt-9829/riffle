"""Recompute fixed screens and check both independent locks for the timed CPU searches."""
import argparse
from array import array
from functools import lru_cache
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from ablation25 import rows as ablations
from branch29 import initial_pot
from bridge import convert
from packed25 import cases as packed_cases
from panel24 import write_csv
from ranges import flop
from replies25 import rows as replies
from report import archive, records
from run import (FOREST, PRIOR, REFERENCE_PCT, active_menu, checked_game, digest, judge_precision, paired_verdict,
                 read, reference_error, seat_intervals, verdict)
from screen import Screen, completed, reports
from tighten import refined, unrestricted
from timed25 import GAMES, TRIALS, arguments

COUNTERS = {"pair": "24-pair-forest", "srp": "24-srp-matrix", "mono": "24-mono-wide"}
LOCKS = {"mono-vr": "ref24-mono", "mono-full": "ref24-float", "pair-both": "ref25-full", "pair-two": "ref25-full",
         "srp-warm": "ref24-srp", "srp-mix": "ref24-srp", "draw-full": "native", "mono-rate": "ref24-float",
         "shallow-full": "native", "clubs-full": "native"}
BASELINES = {"clubs": "ref25-clubs", "shallow": "ref25-shallow", "draw": "ref25-draw",
             "mono": "ref25-float", "pair": "ref25-final32", "srp": "ref25-srp"}


def native_digest(d):
    # sl.cpp profile_street_digest hashes one raw float word at a time.
    # The flop bridge writes every action in native tree order.
    h = 1469598103934665603
    for word in array("I", (d / "policy.bin").read_bytes()):
        h = ((h ^ word) * 1099511628211) & ((1 << 64) - 1)
    return f"{h:016x}"


def reference_checks(d, game):
    if checked_game(d) != game:
        raise ValueError(f"Different game or range in {d}")
    cmd = read(d / "reference.command")
    args = dict(x.split("=", 1) for x in cmd["args"][1:])
    (setup,) = (r["setup"] for r in map(json.loads, (d / "reference.out").read_text().splitlines()) if "setup" in r)
    checks = reports(d / "reference.out")
    if (cmd["args"][0] != "game.json" or (setup["lock"], setup["kt"], setup["kr"]) != (-1, 49, 48)
            or args["kf"] != "48" or "lock" in args or setup["groups"] != int(args["groups"])
            or not completed(args, checks) or cmd["overrides"]
            or any(x["pot"] != initial_pot(game) or abs(sum(x["ev"]) - x["pot"]) > 1e-5*x["pot"]
                   or not abs(reference_error(x["pot"], x["br"]) - x["expl_pct"]) <= 6e-6
                   or any(v < e - 1e-5*x["pot"] for v, e in zip(x["br"], x["ev"], strict=True)) for x in checks)):
        raise ValueError(f"Incomplete reference in {d}")
    return checks


def paired(root, d, candidate, name, extras, partial, baseline, *, precision_run=False,
           packed_run=None, comparison=None):
    (record,) = records(d, "flop")
    result = read(d / "result.json")
    if precision_run:
        if name != "pair-two":
            raise ValueError("Wrong Round 25 repeat")
        packed_run = ("ref25-next", 768, 0)
    ref = packed_run[0] if packed_run else LOCKS[name]
    if packed_run and ((result["iters"], result["half"]) != packed_run[1:] or result["groups"] or
                       not result.get("packed") or read(d / "candidate.json") != candidate):
        raise ValueError("Wrong policy or precision in the additional lock pair")
    costs = list(result["costs"])
    if ref != "native":
        meta = read(d / "reference.command")
        if (ref != result["reference_source"] or meta["shared_reference"] != ref
                or any(digest(root / ref / k) != v for k, v in meta["files"].items())
                or digest(d / "grid.bin") != meta["substituted_grid"]
                or convert(d, reverse=True, in_memory=True).tobytes() != (d / "grid.bin").read_bytes()):
            raise ValueError("The inherited reference or frozen grid changed")
        direct = result["groups"] == 0
        ref_rows = reference_checks(root / ref, checked_game(d))
        if reports(d / "reference.out") != ref_rows:
            raise ValueError("Recorded reference differs from original")
        cache = Screen(root / ref)
        fixed = cache.compare(d)["fixed_pct"]
        for p in range(2):
            spec = read(d / f"lock{p}.command")
            args = spec["args"]
            lines = list(map(json.loads, (d / f"lock{p}.out").read_text().splitlines()))
            (asymmetry,) = (x["flop_asymmetry"] for x in lines if "flop_asymmetry" in x)
            wanted = {"kr=48", "kf=48", "load_flop=grid.bin", f"lock={p}", f"groups={result['groups']}",
                      f"iters={result['iters']}", "ev=1", f"load_regrets=../{ref}/regrets", "siso=1",
                      f"half={result['half']}", f"dsplit={result['dsplit']}"}
            if (not wanted.issubset(args) or ("direct=1" in args) != direct or spec["overrides"]
                    or ("packed=1" in args) != bool(packed_run)
                    or asymmetry[p] > 1e-6 or reports(d / f"lock{p}.out")[-1]["iter"] != result["iters"]
                    or args[0] != "game.json" or abs(fixed[p]-result["paired_policy_losses"]["seats"][p]["fixed_loss_pct"]) > 1e-6):
                raise ValueError("Invalid lock or fixed substitution")
            if packed_run:
                counter = Screen(d, tag=f"lock{p}", prefix=f"counter{p}")
                if abs(counter.values(d / "grid.bin", 7)[p] - counter.ref["lbr"][p]) > 1e-5 * counter.pot:
                    raise ValueError("Cached and direct constrained best responses disagree")
        pot = checked_game(d)["root"]["pot_start"]
        lo = 50 * (pot - sum(result["constrained"])) / pot - result["margin_pct"]
        hi = 50 * (sum(result["br"]) - pot) / pot + result["margin_pct"]
        if (result["margin_pct"] != .01 or max(0, math.floor(lo * 1e4) / 1e4) != result["L_pct_padded"]
                or math.ceil(hi * 1e4) / 1e4 != result["U_pct_padded"]):
            raise ValueError("Invalid best-response interval")
        if name == "mono-vr" and (not partial or (d / "upper0.cost").exists()):
            costs.append(read(d / "upper0.cost"))
            result = refined(d, result)
    elif result["evaluator"] != "nlhe_sl":
        raise ValueError("Expected native re-solves")
    else:
        cfg = read(d / "judge.json")
        game = checked_game(d)
        if (any(cfg[k] != v for k, v in game.items()) or cfg["evaluation_abstraction"] != active_menu(game)
                or native_digest(d) != result["street_digest"]
                or cfg["profile"] != "policy" or not cfg["paired_policy_losses"] or "node" in cfg):
            raise ValueError("Wrong native evaluation game")
    # A new free-game reference changes both the fixed comparison and the
    # EV origin. It cannot change the game or the value of a frozen lock.
    original, widths = judge_precision(d, result)
    source = root / (comparison or BASELINES[name.split("-")[0]])
    if partial and not (source / "reference.cost").exists():
        source = None
    if source:
        checks = reference_checks(source, checked_game(d))
        reference = checks[-1]
        expl = reference_error(reference["pot"], reference["br"])
        fixed = baseline(source.name).compare(d)["fixed_pct"]
        if source.name != ref:
            costs.append(read(source / "reference.cost"))
        extras = [*extras, *checks]
    else:
        expl = original
    intervals = seat_intervals(d, result, extras)
    status = paired_verdict(candidate, result, intervals)
    # In a constant-sum game the two unrestricted seat EVs sum to the pot.
    # The measured mean depends only on the two final locked profiles.
    pot = checked_game(d)["root"]["pot_start"]
    locked = [seat["resolved_ev_chips"] for seat in result["paired_policy_losses"]["seats"]]
    mean = 50 * (pot - sum(locked)) / pot
    row = dict(judge=ref, original_ref_gap_pct=round(original, 8), baseline=source.name if source else ref,
               ref_gap_pct=round(expl, 8), ref_nashconv_pct=round(2*expl, 8), ref_ready=expl <= REFERENCE_PCT,
               mean_resolved_pct=round(mean, 6), lower_pct=record["lower_pct"], upper_pct=result["U_pct_padded"],
               mean_status=verdict(candidate, result),
               bound_status=status, status=status if expl <= REFERENCE_PCT else "needs tighter reference",
               judge_cpu_s=round(sum(v["cpu_s"] for v in costs), 4),
               judge_peak_bytes=max(v["rss_bytes"] for v in costs))
    for p, (seat, (lo, hi)) in enumerate(zip(("oop", "ip"), intervals, strict=True)):
        for measure in ("fixed", "resolved"):
            field = f"{seat}_{measure}_pct"
            row["original_" + field] = record[field]
        if source:
            row[f"{seat}_fixed_pct"] = round(fixed[p], 6)
            row[f"{seat}_resolved_pct"] = round(100*(reference["ev"][p] - locked[p])/pot, 6)
        else:
            for measure in ("fixed", "resolved"):
                row[f"{seat}_{measure}_pct"] = record[f"{seat}_{measure}_pct"]
        row[f"{seat}_lock_width_pct"] = round(widths[p], 8)
        row[f"{seat}_lower_pct"] = lo
        row[f"{seat}_upper_pct"] = hi
    return row


def rows(root, partial=False):
    @lru_cache(None)
    def opponent(d, seat=None):
        return Screen(root / d) if seat is None else Screen(root / d, tag=f"lock{seat}", prefix=f"counter{seat}")

    for name in [*TRIALS, "mono-vr"]:
        d = root / ("25-" + name)
        key = name.split("-")[0]
        game = checked_game(d)
        c = read(d / "candidate.json")
        cost = c["cost"]
        driver = read(d / "driver.json")
        training = read(d / "solve.json")
        sizes = training["abstraction"]
        if (game != flop(*GAMES[key]) or driver["whole_s"] < cost["end_to_end_s"]
                or driver["args"] != arguments(name, c["threads"]) or c["seconds"] != 4.5
                or training["ranges"] != game["ranges"] or training["root"] != game["root"]
                or sizes["flop"] != game["abstraction"]["flop"]
                or any(sizes[st]["bet_sizes"] != bets for st, bets in c.get("search_bets", {}).items())
                or ("prior_sha256" in c and digest(FOREST) != c["prior_sha256"])
                or read(d / "solve.cost") != {k: cost[k] for k in ("cpu_s", "rss_bytes", "wall_s")}
                or json.loads((d / "solve.out").read_text().splitlines()[-1])["iter"] != c["iterations"]):
            raise ValueError(f"Timed solve changed in {name}")
        row = dict(run=d.name, line=GAMES[key][0], board=GAMES[key][1],
                   spr=min(game["root"]["stack"])/game["root"]["pot_start"], method=c["method"],
                   turn_bets=" ".join(map(str, sizes["turn"]["bet_sizes"])),
                   river_bets=" ".join(map(str, sizes["river"]["bet_sizes"])),
                   river_rate=c.get("river_rate", 0), opponent_mix=c.get("opponent_mix", 0),
                   checkdown=c.get("checkdown", 0), variance_seed=c.get("variance_seed", False),
                   forecast_at=c.get("forecast_at", 0) if c.get("forecast_used") else 0,
                   gamma=c.get("gamma", 10), iterations=c["iterations"], threads=c["threads"],
                   seconds=round(cost["end_to_end_s"], 6), whole_s=round(driver["whole_s"], 6),
                   cpu_s=round(cost["cpu_s"], 6), rss_bytes=cost["rss_bytes"]+cost["driver_rss_bytes"],
                   policy_sha256=c["inputs"]["policy.bin"], status="screen only")
        if key in COUNTERS:
            ref = opponent("ref24-" + key)
            fixed = ref.compare(d)["fixed_pct"]
            grid = convert(d, reverse=True, in_memory=True)
            losses = []
            for seat in (0, 1):
                counter = opponent(COUNTERS[key], seat)
                if counter.game != game:
                    raise ValueError("Counter trained in wrong game")
                ev = counter.values(grid, 0)[seat]
                losses.append(100*(ref.ref["ev"][seat] - ev) / ref.pot)
            row.update(screen_mean_pct=round(sum(fixed)/2, 6), old_counter_mean_pct=round(sum(losses)/2, 6))
            if key in ("pair", "mono"):
                source = "ref25-full" if key == "pair" else "ref25-float"
                if not partial or (root / source / "reference.cost").exists():
                    later = opponent(source).compare(d)["fixed_pct"]
                    row["refined_screen_mean_pct"] = round(sum(later)/2, 6)
        if name in LOCKS and (not partial or (d / "result.json").exists()):
            extra = []
            if key == "mono":
                extra += unrestricted(root / "ref24-mono")
                for source in ("ref24-mono", "ref24-float", "ref25-float"):
                    if not partial or (root / source / "reference.cost").exists():
                        extra += reference_checks(root / source, game)
            if key == "pair":
                for source in ("ref25-deep", "ref25-short", "ref25-next", "ref25-paired32"):
                    if not partial or (root / source / "reference.cost").exists():
                        extra += reference_checks(root / source, game)
            values = paired(root, d, c, name, extra, partial, opponent)
            if name == "pair-two" and (not partial or (root / "25-pair-tight/result.json").exists()):
                # Keep the earlier search as a check. The newly trained
                # opponents play against exactly the same frozen policy.
                for k in ("judge", "mean_resolved_pct", "lower_pct", "upper_pct", "judge_cpu_s", "judge_peak_bytes"):
                    row["first_" + k] = values[k]
                values = paired(root, root / "25-pair-tight", c, name, extra, partial, opponent, precision_run=True)
            row.update(values)
            if driver["whole_s"] >= 5:
                row.update(status="budget miss", mean_status="budget miss")
        yield row


def package(root, path):
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name in [*TRIALS, "mono-vr"]:
            archive(root / ("25-" + name), z)
        archive(root / "25-pair-tight", z)
        for f in sorted((root / "25-pair-tight").glob("counter?.768.*.*")):
            z.write(f, f.relative_to(root))
        # The large profile tables are reproducible at fixed update counts
        # with profile25.py. Save the SHA-256 digests and both evaluations.
        for name in ("25-profile50", "25-profile100"):
            archive(root / name, z)
        for name, _, _ in packed_cases():
            archive(root / name, z)
        trials = root / "judge25/dcfr"
        for f in sorted(trials.glob("*/*.out")):
            if f.name == "run.out":
                for name in ("run.command", "run.out", "run.cost", "game.json"):
                    path = f.parent / name
                    z.write(path, path.relative_to(root))
        for f in sorted(trials.glob("*.patch")):
            z.write(f, f.relative_to(root))
        for name in dict.fromkeys([*COUNTERS.values(), "ref24-float", "ref24-mono", "ref24-pair",
                                  "ref24-srp", "ref25-full", "ref25-float", "ref25-deep", "ref25-short", "ref25-next",
                                  "ref25-paired32", *BASELINES.values()]):
            d = root / name
            archive(d, z)
            if name.startswith("ref"):
                z.write(d / "average", (d / "average").relative_to(root))
            for prefix in ("counter0", "counter1") if name.startswith("24-") else ("ref",):
                tag = "reference" if prefix == "ref" else "lock" + prefix[-1]
                step = reports(d / (tag + ".out"))[-1]["iter"]
                for f in sorted(d.glob(f"{prefix}.{step}.*.*")):
                    z.write(f, f.relative_to(root))
        for name in ("lift_1", "coarse_cont", "f4_1", "f4_0", "f4_q"):
            for f in sorted((root / "judge25" / name).glob("job.*")):
                if f.suffix in {".out", ".cost", ".command"}:
                    z.write(f, f.relative_to(root))
        for log in ("speed25/benchmark25.json", "speed25/rescale/rescale.json", "judge25/replies.patch", "judge25/turn/test.patch",
                    "judge25/freeze.log", "judge25/replay.log", "ref25-pair/reference.command",
                    "ref25-pair/reference.out"):
            z.write(root / log, log)
        for teacher in read(PRIOR.with_suffix(".json"))["sources"]:
            d = root / "prior" / teacher["board"]
            if checked_game(d) != flop("50-srp", teacher["board"]) or digest(d/"policy.bin") != teacher["teacher"]["inputs"]["policy.bin"]:
                raise ValueError("Training policy changed")
            for name in ("candidate.json", "game.json", "policy.bin", "policy.json"):
                z.write(d / name, (d / name).relative_to(root))
        return list(ablations(root, z)), list(replies(root, z))


def check_replays(root, data):
    expected = {r["run"][3:]: (r["iterations"], r["policy_sha256"]) for r in data if r.get("judge")}
    for file, keys in [("freeze.log", LOCKS.keys() - {"srp-mix"}), ("replay.log", LOCKS.keys() - {"mono-vr"})]:
        lines = (root / "judge25" / file).read_text().splitlines()
        actual = {}
        for line in lines:
            name, steps, threads, sha = line.split()
            if threads != "2" or name in actual:
                raise ValueError("Invalid replay log")
            actual[name] = (int(steps), sha)
        if actual != {k: expected[k] for k in keys}:
            raise ValueError("Policy replay mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--csv", type=Path, default=Path("round25.csv"))
    p.add_argument("--archive", type=Path)
    p.add_argument("--ablation", type=Path, default=Path("ablation25.csv"))
    p.add_argument("--replies", type=Path, default=Path("replies25.csv"))
    a = p.parse_args()
    data = list(rows(a.root))
    check_replays(a.root, data)
    write_csv(a.csv, data)
    matched, response = package(a.root, a.archive) if a.archive else (list(ablations(a.root)), list(replies(a.root)))
    write_csv(a.ablation, matched)
    write_csv(a.replies, response)
    print(len(data), "policies,", len(LOCKS) + 1, "pairs of re-solves")
