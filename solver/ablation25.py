"""Check the speed and accuracy of the sampled check-down baseline at equal work."""
import argparse
import json
from pathlib import Path

from bridge import FULLCFR
from panel24 import write_csv
from run import checked_game, digest, measure, read, write
from screen import Screen

# Two iteration counts and three averaging exponents from each search.
TEMPLATES = {
    "pair": ("24-pair-forest", 340, 450),
    "srp": ("24-srp-matrix", 200, 270),
    "mono": ("24-mono-wide", 480, 630),
}
SETTINGS = [(1, 2), (0, 2), (1, 1), (1.4, 2), (0.7, 2)]


def arguments(template, final, snap, weight, rivers):
    args = read(template / "solve.command")["args"][1:]
    overrides = dict(kr=rivers, threads=3, time_s=0, iters=final, save_flop="flop")
    out = ["game.json"]
    for arg in args:
        key, value = arg.split("=", 1)
        value = value.replace("../../forest/", "../../../forest/")
        out.append(f"{key}={overrides.get(key, value)}")
    return out + [f"checkdown={weight}", f"snaps={snap}", "gammas=4,20"]


def rows(root, archive=None, generate=False):
    refs = {k: Screen(root / ("ref24-" + k)) for k in TEMPLATES}
    for weight, rivers in SETTINGS:
        for key, (name, snap, final) in TEMPLATES.items():
            template = root / name
            ref = refs[key]
            if checked_game(template) != ref.game:
                raise ValueError("Wrong reference for " + name)
            args = arguments(template, final, snap, weight, rivers)
            d = root / "study25" / f"{key}-{weight}-{rivers}"
            game = read(template / "solve.json")
            if generate:
                d.mkdir(parents=True)
                write(d / "game.json", game)
                measure(d, "job", FULLCFR, args, 3)
            if read(d / "game.json") != game or read(d / "job.command")["args"] != args:
                raise ValueError(f"Trial changed in {d}")
            stats = read(d / "job.cost")
            if json.loads((d / "job.out").read_text().splitlines()[-1])["iter"] != final:
                raise ValueError("Incomplete trial")
            if archive:
                for f in sorted(d.iterdir()):
                    if f.name.startswith("flop") or f.name in {"job.command", "job.cost", "job.out", "game.json"}:
                        archive.write(f, f.relative_to(root))
            for step in (snap, final):
                for gamma in (10, 4, 20):
                    filename = "flop" + (f".g{gamma}" if gamma != 10 else "")
                    path = d / (filename if step == final else f"{filename}.it{step}")
                    fixed = ref.score(path)["fixed_pct"]
                    yield dict(template=name, checkdown=weight, rivers=rivers, steps=step, gamma=gamma,
                               oop_fixed_pct=round(fixed[0], 6), ip_fixed_pct=round(fixed[1], 6),
                               mean_fixed_pct=round(sum(fixed)/2, 6),
                               cpu_s=round(stats["cpu_s"], 6) if step == final and gamma == 10 else "",
                               solver_rss_bytes=stats["rss_bytes"] if step == final and gamma == 10 else "",
                               grid_sha256=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--csv", type=Path, default=Path("ablation25.csv"))
    a = parser.parse_args()
    write_csv(a.csv, list(rows(a.root, generate=a.generate)))
