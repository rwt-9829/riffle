"""Index matched-work river-sampling experiments against the frozen full-tree opponents."""

import argparse
import csv
import json
from pathlib import Path

from bridge import FULLCFR
from run import digest, measure, read, write
from screen import Screen

# Reuse exactly the same search tree as each named candidate.
SAMPLES = [
    ("pair", "24-fixed-matrix", 2, 360),
    ("pair", "24-fixed-matrix", 1, 480),
    ("srp", "24-srp-matrix", 2, 233),
    ("srp", "24-srp-matrix", 1, 320),
    ("mono", "24-3bp-0", 2, 550),
]


def rows(root, archive=None, generate=False):
    for label, method, rivers, n in SAMPLES:
        original = root / method
        ref = Screen(root / ("ref24-" + label))
        d = root / (("trial-vr-" if rivers == 2 else "trial-one-") + label)
        game = read(original / "solve.json")
        if generate:
            d.mkdir()
            write(d / "solve.json", game)
        if (
            read(d / "solve.json") != game
            or game["root"] != ref.game["root"]
            or game["ranges"] != ref.game["ranges"]
        ):
            raise ValueError("Wrong game for river comparison")
        if archive:
            archive.write(d / "solve.json", d.name + "/solve.json")
        for rate in [0.35, 0, 1] if rivers == 2 else [0.35, 0]:
            tag = f"r{rate}"
            args = [
                k
                for k in read(original / "solve.command")["args"]
                if k.split("=")[0] not in ("threads", "time_s", "save_flop", "iters")
            ]
            args[args.index("kr=2")] = f"kr={rivers}"
            args.extend(
                [
                    "threads=3",
                    f"iters={n}",
                    f"save_flop={tag}",
                    f"river_rate={rate}",
                    f"snaps={n // 2},{3 * n // 4}",
                ]
            )
            if generate:
                measure(d, tag, FULLCFR, args, 3)
            if read(d / f"{tag}.command")["args"] != args:
                raise ValueError("Changed experiment settings")
            cost = read(d / f"{tag}.cost")
            last = json.loads((d / f"{tag}.out").read_text().splitlines()[-1])
            if last["iter"] != n:
                raise ValueError("Incomplete trial")
            if archive:
                for suffix in (".cost", ".command", ".out", "", f".it{n // 2}", f".it{3 * n // 4}"):
                    archive.write(d / (tag + suffix), d.name + "/" + tag + suffix)
            for step in (n // 2, 3 * n // 4, n):
                path = d / (tag if step == n else f"{tag}.it{step}")
                result = ref.score(path)
                yield dict(
                    template=method,
                    samples=rivers,
                    rate=rate,
                    iterations=step,
                    cpu_s=round(cost["cpu_s"], 4) if step == n else "",
                    solver_rss_bytes=cost["rss_bytes"] if step == n else "",
                    oop_fixed_pct=round(result["fixed_pct"][0], 6),
                    ip_fixed_pct=round(result["fixed_pct"][1], 6),
                    mean_fixed_pct=round(sum(result["fixed_pct"]) / 2, 6),
                    grid_sha256=digest(path),
                )


def index(root, file, archive=None, generate=False):
    data = list(rows(root, archive, generate))
    with file.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    print(len(data), "fixed-opponent river-sampling measurements")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--csv", type=Path, default=Path("rivers24.csv"))
    p.add_argument(
        "--generate", action="store_true", help="Generate new trials alongside the original candidates"
    )
    a = p.parse_args()
    index(a.root, a.csv, generate=a.generate)
