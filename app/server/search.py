"""Run one engine search without the ten-second limit of the engine's own command line."""
import argparse
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument("engine", type=Path)
p.add_argument("directory", type=Path)
source = p.add_mutually_exclusive_group(required=True)
source.add_argument("--query", type=Path)
source.add_argument("--parent", type=Path)
p.add_argument("--history")
p.add_argument("--threads", type=int, required=True)
p.add_argument("--seconds", type=float, default=0)
p.add_argument("--steps", type=int)
p.add_argument("--full-profile", action="store_true")
a = p.parse_args()
if not (a.seconds > 0 or a.steps and a.steps > 0):
    p.error("Give a time budget or an iteration count")

# The app's own build takes node locks on the turn and river. Without it, the research build.
own = a.engine / "build/app-lock"
os.environ.setdefault("R23_BUILD", str(own if (own / "nlhe/cpp/build/nlhe_solve").is_file() else a.engine / "build/fast30"))
sys.path.insert(0, str(a.engine))
import query30  # noqa: E402

game = query30.from_parent(a.parent, a.history) if a.parent else query30.load_query(a.query)


def wide_single_raised(game):
    """Whether this is the kind of flop the research single-raised solver was built for: an unopened single-raised pot whose betting tree is
    too large for the exact tables. Deep stacks relative to the pot stand for single-raised; three-bet and
    four-bet pots keep the established solver."""
    import plan59
    r = game["root"]
    if a.parent or a.full_profile or r["street"] != "flop" or r["commit"] != [0, 0] or r["to_act"] != 0:
        return False
    if min(r["stack"]) < 8 * r["pot_start"]:
        return False
    scaled = plan59.scale_ranges(game)
    return all(plan59.working_set(scaled, tables=plan59.size_of(scaled, reuse=reuse)) >= plan59.TABLE_BUDGET for reuse in (True, False))


def research(game, binary, method):
    """The single-raised flop search (R212 and R315 share one recipe) with the given program. A fixed iteration
    count gives the same strategy every run; without one it runs for the whole time budget."""
    import direct119  # registers the "pay32" argument set
    from anchor106 import request
    from laptop400 import export
    from run import checked_game, digest, measure, write
    steps = a.steps or 10000
    cfg, args = request(game, a.directory, None, 0., steps, [6] * ((steps + 7) // 8), a.threads, 1, "pay32", "full")
    args.remove("pay115=1")
    args[args.index("time_s=0")] = f"time_s={0. if a.steps else a.seconds}"
    a.directory.mkdir(parents=True)
    write(a.directory / "game.json", game)
    write(a.directory / "solve.json", cfg)
    cost, logs = measure(a.directory, "solve", binary, args, a.threads)
    export(a.directory, game, cfg, logs, orbit95=True)
    files = {f: digest(a.directory / f) for f in ("game.json", "solve.json", "policy.bin", "policy.json")}
    write(a.directory / "candidate.json", dict(method=method, cost=cost, inputs=files, iterations=logs[-1]["iter"],
                                               custom_tree=game["abstraction"]))
    checked_game(a.directory)


# The newest research program that is installed. R212 stays as the fallback for a build without R315.
wide = next(((a.engine / f"build/{x}/nlhe/fullcfr/build/fullcfr", x) for x in ("r315", "r212")
             if (a.engine / f"build/{x}/nlhe/fullcfr/build/fullcfr").is_file()), None)
if not os.environ.get("APP_LOCKS") and wide and wide_single_raised(game):
    research(game, *wide)
    sys.exit(0)
values = a.engine / "build/app-ev/nlhe/fullcfr/build/fullcfr"
if game["root"]["street"] == "flop" and not a.full_profile and values.is_file():
    # Automatic solver selection, then one pass that prices every flop action against the final later-street play.
    import ev63
    import plan59
    ev63.ENGINE = values
    # The engine takes its EV pass out of the time limit (0.75 s, or a quarter of a short limit).
    # Add that back so the whole budget goes to solving and EV is computed afterwards.
    seconds = a.seconds + 0.75 if a.seconds >= 2.25 else a.seconds * 4 / 3
    plan59.automatic(a.directory, game, a.threads, seconds, a.steps, ev=True)
else:
    query30.search(a.directory, game, a.threads, a.seconds, a.steps, full=a.full_profile)
if a.parent:
    inputs = query30.read(a.parent / "candidate.json")["inputs"]
    query30.write(a.directory / "source.json", dict(history=a.history, parent=a.parent.name, inputs=inputs))
