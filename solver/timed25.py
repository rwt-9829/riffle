"""Time one CPU search at a time, including interpreter startup and policy conversion."""
from pathlib import Path
import argparse
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from run import read, write, checked_game, digest

# The draw board is a separate three-bet game, with no tuning on its results.
GAMES = {
    "pair": ("50-srp", "7c7h2d"),
    "srp": ("100-srp", "AsKd7c"),
    "mono": ("100-3bp", "2c8cJc"),
    "draw": ("50-3bp", "Td9d6s"),
    "shallow": ("100-4bp", "AsKd7c"),
    "clubs": ("100-4bp", "2c8cJc"),
}

TRIALS = {
    "pair-control": "forest --factor --checkdown 1 --gamma 20",
    "pair-warm": "forest --factor --variance-seed --forecast-at 300",
    "pair-both": "forest --factor --checkdown 1 --variance-seed --forecast-at 270",
    "pair-wide": "wide --factor --checkdown 1",
    "srp-control": "matrix --factor --checkdown 0.7 --gamma 20",
    "srp-warm": "transfer --factor --variance-seed --forecast-at 165",
    "srp-both": "transfer --factor --checkdown 1 --variance-seed --forecast-at 135",
    "srp-equity": "matrix --factor --checkdown 1",
    "mono-control": "wide --checkdown 1",
    "mono-full": "matrix-full --checkdown 1",
    "draw-full": "matrix-full --factor --checkdown 1",
    "pair-two": "forest --factor --turn-bets 70 130 --checkdown 1 --variance-seed --forecast-at 150",
    "pair-two-plain": "forest --factor --turn-bets 70 130 --variance-seed --forecast-at 180",
    "pair-small": "forest --factor --turn-bets 70 --river-bets 130 --checkdown 1 --variance-seed --forecast-at 240",
    "srp-two": "transfer --factor --turn-bets 70 130 --variance-seed --forecast-at 100",
    "srp-small": "transfer --factor --turn-bets 70 --river-bets 130 --variance-seed --forecast-at 150",
    "mono-rate": "wide --river-rate 0.35",
    "shallow-full": "matrix-full --factor --checkdown 1",
    "clubs-full": "matrix-full --factor --checkdown 1",
    "srp-mix": "transfer --factor --variance-seed --forecast-at 165 --opponent-mix 0.05",
}


def arguments(name, threads):
    line, board = GAMES[name.split("-")[0]]
    if name == "mono-vr":  # Original round 24 driver
        return ["--line", line, "--board", board, "--method", "wide", "--threads", str(threads),
                "--seconds", "4.5", "--steps", "10000", "--batch", "--river-rate", "0.35"]
    return ["--line", line, "--board", board, "--batch", "--threads", str(threads),
            "--seconds", "4.50", "--method", *TRIALS[name].split()]


def trial(root, name, threads=16, *, prefix="25-", settings=arguments):
    d = root / (prefix + name)
    args = settings(name, threads)
    script = Path(__file__).with_name("run.py")
    start = time.perf_counter()
    subprocess.run([sys.executable, str(script), str(d), *args], check=True, stdout=subprocess.DEVNULL)
    elapsed = time.perf_counter() - start
    write(d / "driver.json", dict(args=args, whole_s=elapsed))
    checked_game(d)
    candidate = read(d / "candidate.json")
    cost = candidate["cost"]
    print(name, candidate["iterations"], round(elapsed, 4),
          cost["rss_bytes"] + cost["driver_rss_bytes"], candidate.get("forecast_used", ""), flush=True)


def replay(root, name, threads, *, prefix="25-", settings=arguments):
    """Replay at a fixed update count, ignoring elapsed time."""
    original = root / (prefix + name)
    checked_game(original)
    count = read(original / "candidate.json")["iterations"]
    args = settings(name, threads)
    args[args.index("--seconds") + 1] = "0"
    if "--steps" in args:
        args[args.index("--steps") + 1] = str(count)
    else:
        args.extend(["--steps", str(count)])
    with TemporaryDirectory() as temp:
        d = Path(temp) / "run"
        subprocess.run([sys.executable, str(Path(__file__).with_name("run.py")), str(d), *args],
                       check=True, stdout=subprocess.DEVNULL)
        if (read(d / "candidate.json")["iterations"] != count or checked_game(original) != checked_game(d)
                or digest(d / "policy.bin") != digest(original / "policy.bin")):
            raise ValueError(f"Policy replay differs on {name}")
        print(name, count, threads, digest(d / "policy.bin"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trials", nargs="*")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--replay", action="store_true", help="Check the existing policies at fixed iteration counts")
    args = parser.parse_args()
    for name in args.trials or TRIALS:
        (replay if args.replay else trial)(args.root, name, args.threads)
