"""Time all-street CFR on the same 100bb four-bet flops with two independent changes."""
import argparse
from pathlib import Path
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time

from panel24 import write_csv
from ranges import CARDS, flop
from run import checked_game, profile_digest, read, write
from screen import reports


def cases():
    # Reverse the order on alternate boards. No per-board selection.
    controls = ("AsKd7c", "Td9d6s", "Qs9h3d", "7c7h2d", "2c8cJc", "8h6s5d")
    # Apply the chosen settings unchanged on a separate random sample.
    boards = list(controls)
    ranks = {tuple(sorted(b[::2])) for b in controls}
    rng = random.Random(20261213)
    while len(boards) < len(controls) + 16:
        board = "".join(rng.sample(CARDS, 3))
        key = tuple(sorted(board[::2]))
        if key not in ranks:
            boards.append(board)
            ranks.add(key)
    for i, board in enumerate(boards):
        variants = {"plain": [], "beta": ["--beta", "0.25"], "packed": ["--packed"],
                    "both": ["--packed", "--beta", "0.25"]}
        for name in reversed(variants) if i % 2 else variants:
            if board not in controls and name != "both":
                continue
            params = ["--method", "profile", "--line", "100-4bp", "--board", board,
                      "--threads", "16", "--seconds", "4.45", *variants[name]]
            group = "direct" if board in controls else "random"
            yield f"25-{group}-{board}-{name}", board, params


def run(root, replay, sample_only=False, *, trials=cases, replay_threads=None):
    root.mkdir(parents=True, exist_ok=True)
    for name, board, args in trials():
        if sample_only and not name.startswith("25-random-"):
            continue
        original = root / name
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            d = Path(tmp) / name
            if replay:
                args[args.index("--seconds")+1] = "0"
                if replay_threads:
                    args[args.index("--threads")+1] = str(replay_threads)
                args += ["--steps", str(read(original / "candidate.json")["iterations"])]
            cmd = [sys.executable, str(Path(__file__).with_name("run.py")), str(d)]
            start = time.perf_counter()
            subprocess.run([*cmd, *args], check=True, stdout=subprocess.DEVNULL)
            elapsed = time.perf_counter() - start
            write(d / "driver.json", dict(whole_s=elapsed, args=args))
            threads = args[args.index("--threads")+1]
            subprocess.run([*cmd, "--judge", "profile", "--threads", threads], check=True, stdout=subprocess.DEVNULL)
            direct = read(d / "profile-result.json")
            if replay:
                expected = read(original / "profile-result.json")
                if any(direct[k] != expected[k] for k in ("inputs", "ev", "br", "deviations_pct")):
                    raise ValueError(f"Full profile or score changed on replay in {name}")
            else:
                # Keep the digest and regenerate at the recorded update count.
                shutil.copytree(d, original, ignore=shutil.ignore_patterns("average.state"))
            print(name, read(d / "candidate.json")["iterations"], round(elapsed, 3),
                  round(direct["exploitability_pct"], 6), flush=True)


def rows(root, *, trials=cases):
    for name, board, args in trials():
        d = root / name
        c = read(d / "candidate.json")
        timing = read(d / "driver.json")
        direct = read(d / "profile-result.json")
        cost = c["cost"]
        game = checked_game(d, benchmark=True)
        (score,) = reports(d / "profile.out")
        checks = list(map(json.loads, (d / "profile.out").read_text().splitlines()))
        (setup,) = (line["setup"] for line in checks if "setup" in line)
        parts = direct["deviations_pct"]
        if [x["gain_pct"] for x in checks if "gain_pct" in x] != [parts]:
            raise ValueError(f"Stored deviations differ from the judge output in {d}")
        solve = read(d / "solve.command")["args"]
        judge = read(d / "profile.command")["args"]
        packed = "--packed" in args
        grouped = int("--grouped" in args)
        refine = int(args[args.index("--refine")+1]) if "--refine" in args else 0
        shared = int(grouped and not refine)
        seconds = float(args[args.index("--seconds")+1])
        solve_log = list(map(json.loads,(d / "solve.out").read_text().splitlines()))
        training = next(r for r in reversed(solve_log) if "iter" in r)
        refinement = [r["refinement"] for r in solve_log if "refinement" in r]
        if refine:
            if (not grouped or refinement != [c.get("refinement")] or refinement[0]["steps"] != refine
                    or not 0 <= refinement[0]["wall_s"] <= cost["wall_s"] or f"refine={refine}" not in solve
                    or not {"groups=0", "siso=0"} <= set(judge) or setup["siso"][1] != 0):
                raise ValueError(f"Unexpected per-hand refinement in {d}")
        elif refinement or c.get("refinement") or any(x.startswith("refine=") for x in solve):
            raise ValueError(f"Unexpected extra refinement step in {d}")
        line = args[args.index("--line")+1]
        if shared and setup["siso"][1]:
            (check,) = (r["xcheck"] for r in checks if "xcheck" in r)
            if check["br"] != score["br"] or not all(
                    abs(a-b)<score["pot"]*1e-6 for a,b in zip(check["br"],check["br_physical"],strict=True)):
                raise ValueError(f"Suit symmetry disagrees with physical replay in {d}")
            score["br"] = check["br_physical"]
        beta = 0.25 if "--beta" in args else 0
        gains = [100*(x-y)/score["pot"] for x, y in zip(score["br"], score["ev"], strict=True)]
        if (game != flop(line, board) or read(d / "solve.json") != game or c["method"] != "profile"
                or timing["args"] != args or score["pot"] != game["root"]["pot_start"] or score["iter"] != 0
                or (setup["lock"], setup["kt"], setup["kr"], setup["groups"]) != (-1, 49, 48, shared)
                or bool(c.get("grouped")) != bool(grouped)
                or (shared and not {"xcheck=1","siso=1","groups=1"} <= set(judge))
                or (grouped and not {"lazy=0.065","lazy_max=3"} <= set(solve))
                or (c["threads"], c["seconds"]) != (16, seconds)
                or training["iter"] != c["iterations"]
                or direct["inputs"] != c["inputs"] or direct["gains_pct"] != gains
                or any(score[k] != direct[k] for k in ("br", "ev"))
                or not abs(sum(score["ev"])-score["pot"]) < 1e-5*score["pot"]
                or not 0 <= parts["river_only"] <= parts["turn_and_river"] <= parts["anywhere"]
                or not abs(sum(gains)/2 - parts["anywhere"]) < 1e-5
                or not {f"groups={grouped}", f"direct={1-grouped}", f"siso={grouped}", "kr=48", "kf=48", f"time_s={seconds}", "threads=16",
                        "gamma=4", "avg_river=1", "save_state=average.state"} <= set(solve)
                or not {"iters=0", "load_state=average.state", "ev=2"} <= set(judge)
                or any(k.startswith(("packed=", "beta=", "lazy", "refine=")) for k in judge)
                or c.get("packed", False) != packed or ("packed=1" in solve) != packed
                or c.get("beta", 0) != beta or ("beta=0.25" in solve) != bool(beta)
                or timing["whole_s"] < cost["end_to_end_s"]):
            raise ValueError(f"Inconsistent profile comparison in {d}")
        state = d / "average.state"
        if state.exists() and profile_digest(state, refine, 8) != c["inputs"]["average.state"]:
            raise ValueError("Changed full strategy")
        row = dict(run=name, line=line, board=board, packed=packed, beta=beta, iterations=c["iterations"],
                   seconds=round(timing["whole_s"], 6), rss_bytes=cost["rss_bytes"]+cost["driver_rss_bytes"],
                   oop_gain_pct=round(gains[0], 6), ip_gain_pct=round(gains[1], 6),
                   full_profile_pct=round(sum(gains)/2, 6), state_sha256=c["inputs"]["average.state"],
                   flop_sha256=c["inputs"]["policy.bin"])
        if grouped:
            row.update(river_only_pct=parts["river_only"], turn_and_river_pct=parts["turn_and_river"])
        if refine:
            row.update(steps=refine, refine_s=refinement[0]["wall_s"], train_s=training["solve_s"],
                       state_digest=row.pop("state_sha256"))
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true")
    action.add_argument("--replay", action="store_true")
    p.add_argument("--csv", type=Path, default=Path("packed25.csv"))
    a = p.parse_args()
    if a.run or a.replay:
        run(a.root, a.replay)
    write_csv(a.csv, list(rows(a.root)))
