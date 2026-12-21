"""Diagnose SRP replies against saved opponents. None of these screens establishes a pass."""
from pathlib import Path

from panel24 import write_csv
from run import checked_game, digest, read
from screen import Screen


def trials(root, key, old, new):
    candidates = [old, new, "25-pair-two", "25-pair-small"] if key == "pair" else [old, new, "25-srp-small", "25-srp-mix"]
    for name in candidates:
        yield name, read(root / name / "candidate.json")["iterations"], root / name / "grid.bin"
    n = read(root / new / "candidate.json")["iterations"]
    for variant in ("condition=1", "condition=0.5", "condition=-0.5", "explore=0.01", "explore=0.05", "scale", "feature",
                    "beta=0.25", "beta=-0.25"):
        d = root / "judge25" / (key + variant)
        args = read(d / "job.command")["args"]
        if read(d / "game.json") != read(root / new / "solve.json") or "time_s=0" not in args:
            raise ValueError(f"Different search game or premature time limit in {d}")
        if variant == "scale":
            if f"iters={3*n}" not in args or any(a.startswith("forecast_at=") for a in args):
                raise ValueError("Invalid update schedule")
            for step in [n//2, n, 2*n, 3*n]:
                yield "unprojected", step, d / ("grid.bin" if step == 3*n else f"grid.bin.it{step}")
        else:
            setting = "prior=../../prior25features/repro/distribution.bin" if variant == "feature" else variant
            if setting not in args or f"iters={n}" not in args:
                raise ValueError(f"Changed experiment in {d}")
            yield variant, n, d / "grid.bin"
    if key == "srp":
        for d in sorted((root / "judge25/turn").glob("k*")):
            args = dict(x.split("=", 1) for x in read(d / "job.command")["args"][1:])
            if read(d / "game.json") != read(root / new / "solve.json") or args["time_s"] != "0":
                raise ValueError("Unexpected turn sampling experiment")
            label = f"{args['kt']} turns"
            if args["turncv"] == "1":
                label += " equity"
            if args["turn_baseline"] == "1":
                label += " learned"
            if "lazy" in args:
                label += " cached"
            yield label, int(args["iters"]), d / "grid.bin"
        return
    for name, turn, river, raises in [
        ("both", [70, 130], 100, 1), ("raise", [100], 100, 2), ("thin", [70], 130, 1),
        ("large", [130], 70, 1), ("cheap", [70], 70, 2),
    ]:
        d = root / "judge25" / ("menu-" + name)
        game = read(root / new / "solve.json")
        game["abstraction"]["turn"]["bet_sizes"] = turn
        game["abstraction"]["river"].update(bet_sizes=[river], max_raises=raises)
        args = read(d / "job.command")["args"]
        if (read(d / "game.json") != game or not {"time_s=0", "snaps=230,300", "iters=401",
                                                  "forecast_at=230"} <= set(args)):
            raise ValueError("Unexpected continuation menu or update schedule")
        label = f"turn {' '.join(map(str, turn))} river {river}" + (" raise" if raises == 2 else "")
        for step in (230, 300, 401):
            yield label, step, d / ("grid.bin" if step == 401 else f"grid.bin.it{step}")


def rows(root, archive=None, partial=False):
    for key, old, new in (("pair", "24-pair-forest", "25-pair-both"), ("srp", "24-srp-matrix", "25-srp-warm")):
        ref = Screen(root / ("ref25-full" if key == "pair" else "ref24-srp"))
        if any(checked_game(root / name) != ref.game for name in (old, new)):
            raise ValueError("Opponent belongs to another game")
        counters = {}
        opponents = [(old, "24"), (new, "25")]
        if key == "pair":
            opponents.append(("25-pair-two", "25_two"))
        else:
            opponents.append(("25-srp-mix", "25_mix"))
        for name, number in opponents:
            d = root / name
            if partial and not (d / "result.json").exists():
                continue
            pair = [Screen(d, tag=f"lock{p}", prefix=f"counter{p}") for p in (0, 1)]
            counters[number] = pair
            if archive and name != old:
                for p, c in enumerate(pair):
                    for f in sorted(d.glob(f"counter{p}.{c.ref['iter']}.*.*")):
                        archive.write(f, f.relative_to(root))
        for label, count, grid in trials(root, key, old, new):
            if partial and not grid.exists():
                continue
            if archive and root / "judge25" in grid.parents:
                archive.write(grid, grid.relative_to(root))
                if grid.name == "grid.bin":
                    for name in ("job.command", "job.cost", "job.out", "game.json"):
                        f = grid.parent / name
                        archive.write(f, f.relative_to(root))
            score = ref.score(grid)
            gap = {}
            ref.values(grid, 7, gap)
            row = dict(board=ref.game["root"]["board"], profile=label, iterations=count,
                       fixed_mean_pct=round(sum(score["fixed_pct"]) / 2, 6))
            for p, seat, history in [(0, "oop", "x b150"), (1, "ip", "b150")]:
                row[seat + "_regret_pct"] = round(score["flop_regret_pct"][p], 6)
                row[seat + "_vs30_pct"] = round(sum(v for (q, h, _), v in gap.items() if p == q and h == history), 6)
            for number, pair in counters.items():
                loss = sum(ref.ref["ev"][p] - c.values(grid, 0)[p] for p, c in enumerate(pair))
                row[f"counter{number}_mean_pct"] = round(50 * loss / ref.pot, 6)
            yield dict(row, path=str(grid.relative_to(root)), grid_sha256=digest(grid))


if __name__ == "__main__":
    import sys
    write_csv(Path("replies25.csv"), list(rows(Path(sys.argv[1]))))
