"""Cold starts and fixed-count policy replays for the single-raised flop searches."""
import argparse
from pathlib import Path

from timed25 import trial, replay
from timed26 import arguments as previous
from run import FULLCFR, measure, read

CONTROLS = {"pair": "pair-deadline", "srp": "srp-equity"}
MODES = {
    "checked": ("checked", 0),
    "merge": ("oop", .16),
    "posterior": ("posterior", 0),
    "compact": ("posterior", .16),
    "combined": ("checked", .16),
    "average": ("posterior-avg", .16),
    "defense": ("oop", .16),
    "both": ("posterior-avg", .16),
}
TRIALS = {f"{game}-{mode}": source for mode in MODES for game,source in CONTROLS.items()}
TRIALS.update({f"{game}-calls": source for game,source in CONTROLS.items()})
TRIALS["srp-long"] = CONTROLS["srp"]
LONG = (330,216)


def settings(name):
    if name.endswith("-calls") or name=="srp-long":
        return MODES["merge" if name.startswith("pair-") else "combined"]
    return MODES[name.split("-",1)[1]]


def arguments(name, threads):
    args = previous(TRIALS[name], threads)
    args[args.index("--seconds") + 1] = "4.70" if name.startswith("pair-") and name!="pair-checked" else "4.50"
    if name=="srp-long":
        args[args.index("--steps")+1] = str(LONG[0])
        args[args.index("--forecast-at")+1] = str(LONG[1])
        args[args.index("--seconds")+1] = "4.65"
    correction, threshold = settings(name)
    args[args.index("--calibrated") + 1] = correction
    if name.split("-",1)[1] in ("defense","both"):
        args.append("--select-leads")
    if name.endswith("-calls") or name=="srp-long":
        args.append("--shift-to-calls")
    if threshold:
        args += ["--merge-below", str(threshold)]
    return args


def raw_args(spec, count):
    """Independent replay of the native solve before adjustment, outside the timer."""
    opts = dict(arg.split("=",1) for arg in spec["args"][1:])
    del opts["ip_features"]
    opts.update(threads=2,iters=count,time_s=0,save_flop="raw.bin")
    return ["solve.json",*[f"{k}={v}" for k,v in opts.items()]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trials", nargs="*")
    parser.add_argument("--threads", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--audit-raw",action="store_true",
                      help="After timing srp-long, repeat the native solve without adjustments for panel27.py")
    a = parser.parse_args()
    for name in a.trials or TRIALS:
        (replay if a.replay else trial)(a.root, name, a.threads, prefix="27-", settings=arguments)
        if name=="srp-long" and a.audit_raw:
            d = a.root/"27-srp-long"
            count = read(d/"candidate.json")["iterations"]
            measure(d,"raw",FULLCFR,raw_args(read(d/"solve.command"),count),2)
