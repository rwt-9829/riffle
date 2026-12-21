"""Cheap policy comparisons against an offline full-tree opponent. A screen cannot certify a pass."""

from array import array
import argparse
import json
import os
from operator import mul
from pathlib import Path
import shutil
import struct

from branch29 import initial_pot
from bridge import FULLCFR, NS, convert, layout
from run import checked_game, digest, measure, read, reference_error, write


def reports(path):
    return [
        row
        for line in path.read_text().splitlines()
        if line.startswith("{")
        if "br" in (row := json.loads(line))
    ]


def completed(args, checks):
    """Accept a reference at the cap or at a verified, full-game stopping check."""
    if not checks:
        return False
    end = checks[-1]
    cap = int(args["iters"])
    if "stop_gap" not in args:
        return end["iter"] == cap and not any(x.get("stopped") for x in checks)
    gap = float(args["stop_gap"])
    step = int(args["eval_every"])
    full = dict(kr="48", kf="48", groups="0", direct="1", batch="1", exact_ai="1",
                ev="1", dsplit="0", exits="ref", save_regrets="regrets", save_flop="average")
    if (not 0 < gap <= .01 or step <= 0 or not 0 < end["iter"] <= cap or "lock" in args or
            any(args.get(k) != v for k, v in full.items()) or
            any(x.get("stopped") for x in checks[:-1]) or
            [x["iter"] for x in checks] != [*range(step, end["iter"], step), end["iter"]]):
        return False
    if end["iter"] == cap:
        return not end.get("stopped")
    return (end.get("stopped") is True and end["iter"] % step == 0 and
            reference_error(end["pot"], end["br"]) <= gap)


def checkpoint(source, spec):
    """Older runs only have the dimension and layout checks in the native loader."""
    path = source / "regrets"
    if not path.is_file() or ("regrets_sha256" in spec and digest(path) != spec["regrets_sha256"]):
        raise ValueError(f"Missing or changed regrets in {source}")
    return path


def reference(d, source, groups=0, split=0, iters=1200, every=200, threads=12, batch=False, half=True,
              expand=None, scale=1.0, resume=None, direct=False, save=False, *, packed=False, wide_average=False,
              beta=None, stop_gap=None):
    if groups not in (0, 1) or split not in (0, 1, 2) or (split and not groups):
        raise ValueError("Bad river grouping")
    game = checked_game(source)
    if game["root"]["street"] != "flop":
        raise ValueError("Need a flop policy")
    if not expand and scale != 1.0:
        raise ValueError("Only expanded regrets can be scaled")
    if direct and groups:
        raise ValueError("Direct training requires separate river hands")
    parent = expand or resume
    if wide_average not in (False, True, 24, 32):
        raise ValueError("Choose 24 or 32 bits for wide averages")
    if (wide_average and not half) or ((packed or wide_average) and not (direct or parent)):
        raise ValueError("Use direct per-hand traversal for packed payoffs and half regrets for wide_average")
    if parent:
        if groups or checked_game(parent) != game or (expand and (resume or not half or not 0 < scale <= 1)):
            raise ValueError("Expected the same game, ungrouped output and 16-bit tables for expansion")
        spec = read(parent / "reference.command")
        flags = dict(x.split("=", 1) for x in spec["args"][1:])
        promote = resume and not half and flags.get("half") == "1"
        expected = dict(groups=str(int(bool(expand))), half="1" if promote else str(int(half)), siso="1", kr="48", kf="48",
                        save_regrets="regrets")
        if (any(flags.get(k) != v for k, v in expected.items()) or flags["dsplit"] not in ("0", "1", "2")
                or (resume and flags["dsplit"] != "0") or "lock" in flags or spec["overrides"]
                or "shared_reference" in spec
                or not completed(flags, reports(parent / "reference.out"))):
            raise ValueError("Expected a completed reference with compatible saved regrets")
        # Store one portable relative spelling in the reference command.
        inherited = Path(os.path.relpath(checkpoint(parent, spec).resolve(), d.resolve())).as_posix()
    d.mkdir()
    for f in ("game.json", "policy.json", "policy.bin", "candidate.json"):
        shutil.copyfile(source / f, d / f)
    convert(d, reverse=True)
    args = [
        "game.json",
        f"threads={threads}",
        f"groups={groups}",
        f"dsplit={split}",
        f"half={int(half)}",
        "gamma=8" if expand else "gamma=4",
        "kr=48",
        "kf=48",
        f"iters={iters}",
        f"eval_every={every}",
        "ev=1",
        "siso=1",
        "fixed_flop=grid.bin",
        "exits=ref",
        *([] if resume and not save else ["save_regrets=regrets"]),
        "save_flop=average",
    ]
    if batch or parent or direct:
        args.extend(["batch=1", "exact_ai=1"])
    if expand:
        args.extend(["factor_ai=1", "direct=1", "load_regrets=" + inherited,
                     "expand_split=" + flags["dsplit"], f"regret_scale={scale}"])
    elif resume:
        args.extend(["direct=1", "load_regrets=" + inherited])
        if promote:
            args.append("promote=1")
    elif direct:
        args.append("direct=1")
    if packed:
        args.append("packed=1")
    if wide_average:
        args.append("wide_average=24" if wide_average == 24 else "wide_average=1")
    if beta is not None:
        args.append(f"beta={beta}")
    if stop_gap is not None:
        if not (0 < stop_gap <= .01 and direct and not parent and every > 0):
            raise ValueError("Early stopping requires a direct unrestricted reference at 0.01% or better")
        args.append(f"stop_gap={stop_gap}")
    cost, _ = measure(d, "reference", FULLCFR, args, threads)
    if stop_gap is not None and not completed(dict(x.split("=",1) for x in args[1:]), reports(d/"reference.out")):
        raise ValueError("Incomplete or insufficiently precise reference")
    check = Screen(d)
    if not resume or save:
        spec = read(d / "reference.command")
        spec["regrets_sha256"] = digest(d / "regrets")
        write(d / "reference.command", spec)
    print(d, cost, check.ref)


def recover(source, candidate, *, require_direct=False):
    """Re-evaluate one seat at a time against a completed, shared opponent."""
    cache = Screen(source)
    if source.resolve() == candidate.resolve() or checked_game(candidate) != cache.game:
        raise ValueError("Use a separate reference for exactly the same game")
    spec = read(source / "reference.command")
    args = dict(k.split("=", 1) for k in spec["args"][1:])
    if require_direct and (args["groups"] != "0" or args["dsplit"] != "0"):
        raise ValueError("Direct river training needs an ungrouped reference")
    checkpoint(source, spec)
    rows = [json.loads(line) for line in (source / "reference.out").read_text().splitlines()]
    (setup,) = (r for r in rows if "setup" in r)
    if (
        spec["args"][0] != "game.json"
        or args["exits"] != "ref"
        or args["kf"] != "48"
        or args["kr"] != "48"
        or args["siso"] != "1"
        or args["half"] not in ("0", "1")
        or not completed(args, [r for r in rows if "br" in r])
        or setup["setup"]["lock"] != -1
    ):
        raise ValueError("Invalid unrestricted search or incomplete run")
    # The candidate's own strategy probabilities at each decision are
    # substituted here. The two locked games still require fresh solves.
    fixed = cache.values(candidate / "grid.bin", 0)
    records = [
        setup,
        *[r for r in rows if "br" in r],
        *[dict(fixed_player=p, fixed_ev=v) for p, v in enumerate(fixed)],
    ]
    name = "ref." + str(cache.ref["iter"])
    files = [
        "game.json",
        "reference.command",
        "reference.out",
        *(name + s for s in (".0.0", ".1.0", ".0.7", ".1.7")),
    ]
    spec.update(
        shared_reference=source.name,
        files={f: digest(source / f) for f in files},
        substituted_grid=digest(candidate / "grid.bin"),
    )
    cost = read(source / "reference.cost")
    write(candidate / "reference.command", spec)
    write(candidate / "reference.cost", cost)
    (candidate / "reference.out").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
    return cost, records, int(args["groups"]), int(args["dsplit"]), int(args["half"])


class Screen:
    """For a fixed opponent, integrate any flop realization plan over the exit payoffs.

    mode 0 follows the reference later. Mode 7 best-responds after the flop.
    The latter value upper-bounds what each fixed-flop player can guarantee.
    Each exit includes opponent reach, both private card blockers, and chance.
    """

    def __init__(self, d, step=None, tag="reference", prefix="ref"):
        self.game = checked_game(d)
        self.pot = initial_pot(self.game)
        self.ref = [row for row in reports(d / f"{tag}.out") if step is None or row["iter"] == step][-1]
        if self.ref["pot"] != self.pot or abs(sum(self.ref["ev"]) - self.pot) > 1e-5 * self.pot:
            raise ValueError("Unexpected reference EVs")
        self.nodes = {}
        self.size = 0
        for n in layout(d):
            self.nodes[n["flop_node"]] = (n, self.size)
            self.size += NS * len(n["children"])
        self.data = {}
        for mode in (7, 0):
            for p in (0, 1):
                path = d / f"{prefix}.{self.ref['iter']}.{p}.{mode}"
                with path.open("rb") as f:
                    w = array("f")
                    w.fromfile(f, NS)
                    (z,) = struct.unpack("=d", f.read(8))
                    raw = array("f", f.read())
                if len(raw) != self.size - NS * (len(self.nodes) - 1) or not z > 0:
                    raise ValueError("Invalid exit cache")
                self.data[p, mode] = w, z, raw
        # Check hand mapping, DFS order and card normalization against direct BR.
        if any(abs(a - b) > 1e-5 * self.pot for a, b in zip(self.values(None, 7), self.ref["br"])):
            raise ValueError("Cached and direct best responses disagree")
        # Check the fixed-continuation cache too. Unrestricted runs record
        # direct substitutions only at the last checkpoint. A lock game
        # supplies a direct EV for its frozen seat at every checkpoint.
        if tag in ("lock0", "lock1"):
            p = int(tag[-1])
            expected = {p: self.ref["ev"][p]}
        elif tag == "reference" and step is None:
            rows = map(json.loads, (d / "reference.out").read_text().splitlines())
            expected = {r["fixed_player"]: r["fixed_ev"] for r in rows if "fixed_player" in r}
            if set(expected) != {0, 1}:
                raise ValueError("Missing direct reference substitution")
        else:
            expected = {}
        if expected:
            recovered = self.values(d / "grid.bin", 0)
            if any(not abs(recovered[p] - ev) <= 1e-5 * self.pot for p, ev in expected.items()):
                raise ValueError("Cached and direct policy evaluations disagree")

    def values(self, grid, mode, breakdown=None, *, root_rows=None):
        if root_rows is not None and breakdown is not None:
            raise ValueError("Action contributions require the ordinary value traversal")
        policy = array("f", grid.read_bytes()) if isinstance(grid, Path) else grid
        if policy is not None and len(policy) != self.size:
            raise ValueError("Unexpected flop grid size")
        result = []
        for p in range(2):
            weights, z, exits = self.data[p, mode]
            pos = 0

            def value(node, reach):
                nonlocal pos
                if node < 0:
                    pos += NS
                    return exits[pos - NS : pos]
                n, off = self.nodes[node]
                mine = n["player"] == p
                rows = []
                for _, child in n["children"]:
                    action = policy[off : off + NS] if mine and policy is not None else None
                    off += NS
                    cr = reach
                    if action is not None and breakdown is not None:
                        cr = list(map(mul, reach, action))
                    row = value(child, cr)
                    if action is not None and breakdown is None:
                        row = list(map(mul, action, row))
                    rows.append(row)
                if node == 0 and root_rows is not None:
                    # A separate vector per root action, including that action's
                    # probability when this seat is following the supplied grid.
                    root_rows[p] = {action: row for (action, _), row in zip(n["children"], rows, strict=True)}
                if mine and policy is None:
                    return list(map(max, zip(*rows)))
                if mine and breakdown is not None:
                    # Regret vs an unrestricted flop best response, charged at
                    # the candidate's own reach up to the deviating action.
                    best = list(map(max, zip(*rows)))
                    off -= len(rows) * NS
                    for (a, _), row in zip(n["children"], rows):
                        regret = sum(
                            weight * frequency * (b - v)
                            for weight, frequency, b, v in zip(reach, policy[off : off + NS], best, row)
                        )
                        breakdown[p, n["hist"], a] = regret / z * 100 / self.pot
                        off += NS
                    return best
                return list(map(sum, zip(*rows)))

            result.append(sum(a * b for a, b in zip(weights, value(0, weights))) / z)
        return result

    def compare(self, d):
        if checked_game(d) != self.game:
            raise ValueError("Game or ranges changed")
        return self.score(convert(d, reverse=True, in_memory=True))

    def score(self, grid):
        def diff(a, b):
            return [100 * (u - v) / self.pot for u, v in zip(a, b)]

        fixed = self.values(grid, 0)
        br = self.values(grid, 7)
        return dict(
            fixed_pct=diff(self.ref["ev"], fixed), flop_regret_pct=diff(self.ref["br"], br), constrained=br
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("candidates", type=Path, nargs="*")
    p.add_argument("--source", type=Path, help="Generate a new reference using this candidate's game")
    p.add_argument("--groups", type=int, default=0)
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--beta", type=float, help="DCFR discount exponent for negative regrets")
    p.add_argument("--iters", type=int, default=1200)
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--step", type=int)
    p.add_argument("--float", action="store_true", help="Use 32-bit river tables, unpacking 16-bit regrets on resume")
    p.add_argument("--batch", action="store_true")
    p.add_argument("--direct", action="store_true", help="Train ungrouped references with direct per-hand payoffs")
    p.add_argument("--packed", action="store_true", help="Evaluate four terminals at a time during direct training")
    p.add_argument("--wide-average", nargs="?", type=int, choices=(24,32), default=False, const=32,
                   help="Keep 24- or 32-bit river averages with 16-bit regrets (default when set is 32)")
    p.add_argument("--expand", type=Path, help="Resume a grouped reference with one column per legal hand and runout")
    p.add_argument("--resume", type=Path, help="Continue a per-hand reference for additional bounds")
    p.add_argument("--save", action="store_true", help="Save new regrets after --resume for later locks or further updates")
    p.add_argument("--scale", type=float, default=1.0, help="Scale inherited regrets and counts on expansion")
    p.add_argument("--breakdown", action="store_true")
    a = p.parse_args()
    if (a.expand or a.resume) and not a.source:
        p.error("A checkpoint needs --source to check the target game")
    if a.source:
        reference(a.directory, a.source, a.groups, a.split, a.iters, a.every, a.threads, a.batch, not a.float,
                  a.expand, a.scale, a.resume, a.direct, a.save, packed=a.packed, wide_average=a.wide_average,
                  beta=a.beta)
    cache = Screen(a.directory, a.step)
    print("Reference", cache.ref)
    for d in a.candidates:
        score = cache.compare(d)
        print(d, score)
        if a.breakdown:
            gaps = {}
            cache.values(convert(d, reverse=True, in_memory=True), 7, gaps)
            for k, v in sorted(gaps.items(), key=lambda kv: -kv[1])[:12]:
                print(k, round(v, 6))
