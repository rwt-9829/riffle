"""Verify and index a frozen run panel. All scores are percentage points of pot."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from continuations import PATHS, FRESH
from run import FOREST, PRIOR, active_menu, checked_game, digest, paired_verdict, read, seat_intervals, verdict

FLOPS = [
    "paired-100-ak7", "paired-50-pair", "matrix-50-pair", "cold-50-pair", "cold16-50-pair",
    "equity-50-pair", "rich-50-pair", "fast-50-pair",
    "sampled-50-pair", "matched-50-pair", "vr-50-pair", "center-50-pair", "delay-50-pair",
    "devin-100-3bp", "matrix-100-3bp", "compact-100-3bp",
    "4bp-ak7-wzr0", "4bp-ak7-matrix", "smoke-shallow", "smoke-burn", "4bp-mono-matrix",
    "4bp-ak7-full", "srp-ak7-fv4", "devin-50-pair",
]


def panel():
    for name in FLOPS:
        yield "flop", name
    for name, _, _, _ in PATHS:
        yield "turn", name
    for sample, paths in (("initial", PATHS), ("additional", FRESH)):
        for name, _, river, _ in paths:
            for method in ("control", "explore", "robust", "exact"):
                if sample == "additional" and method == "exact":
                    continue
                suffix = "" if method == "exact" else "-" + method
                yield sample, name + "-" + river + suffix
    yield "iteration check", "srp-xx2h-xx9h-precise"


def verify_judge(d, game, result, tag):
    pair = result.get("paired_policy_losses")
    if result["evaluator"] == "fullcfr":
        if digest(d/"grid.bin") != result["grid_sha256"]:
            raise ValueError(f"Stale grid in {d}")
        if pair:
            rows = [json.loads(s) for s in (d/"reference.out").read_text().splitlines()]
            ref = [x for x in rows if "ev" in x][-1]
            fixed = {x["fixed_player"]: x["fixed_ev"] for x in rows if "fixed_player" in x}
            if ref["expl_pct"] != pair["reference_gap_pct"]:
                raise ValueError(f"Stale reference gap in {d}")
        for p in range(2):
            rows = [json.loads(s) for s in (d/f"lock{p}.out").read_text().splitlines()]
            setup, = (x["setup"] for x in rows if "setup" in x)
            if (setup["lock"] != p or setup["kt"] != 49 or setup["kr"] != 48
                    or setup["nodes"] != result["tree"]["nodes"] or result["tree"]["leaf"]):
                raise ValueError(f"Invalid counter-strategy tree in {d}")
            if (min(x["br"][1-p] for x in rows if "br" in x) != result["br"][p] or
                    min(x["lbr"][p] for x in rows if "lbr" in x) != result["constrained"][p]):
                raise ValueError(f"Wrong best response in {d}")
            if pair:
                detail = pair["seats"][p]
                value = [x["ev"][p] for x in rows if "ev" in x][-1]
                pot = game["root"]["pot_start"]
                if (detail["player"] != p or detail["resolved_ev_chips"] != value
                        or detail["baseline_ev_chips"] != ref["ev"][p] or detail["fixed_ev_chips"] != fixed[p]
                        or 100 * (ref["ev"][p] - fixed[p]) / pot != detail["fixed_loss_pct"] or
                        100 * (ref["ev"][p] - value) / pot != detail["resolved_loss_pct"]):
                    raise ValueError(f"Wrong paired loss in {d}")
        return
    raw = read(d/f"{tag}.out")
    if result.get("status") == "zero reach":
        if "zero joint reach mass" not in raw.get("error", ""):
            raise ValueError("Unexplained missing result")
        return
    for k in ("street_digest", "pot", "L_pct_padded", "U_pct_padded"):
        if raw[k] != result[k]:
            raise ValueError(f"Stale {k} in {d}/{tag}")
    if pair != raw.get("paired_policy_losses"):
        raise ValueError(f"Wrong paired loss in {d}")
    if not raw["evaluable"] or len(raw["locks"]) != 2 or not all(
            x["lock_identical"] and x["supplied_digest"] == x["lock_digest"] for x in raw["locks"]):
        raise ValueError(f"Bad lock in {d}/{tag}")
    if tag == "judge":
        if sum(x["locked_nodes"] for x in raw["locks"]) != len(read(d/"policy.json")["nodes"]):
            raise ValueError(f"Incomplete lock in {d}")
        for st, m in active_menu(game).items():
            if raw["evaluation_abstraction"][st] != m:
                raise ValueError(f"Different {st} in {d}")


def records(d, sample):
    game = checked_game(d, benchmark=True)
    root = game["root"]
    candidate = read(d/"candidate.json")
    if "prior_sha256" in candidate and candidate["prior_sha256"] != digest(FOREST if candidate["method"] in ("forest", "transfer") else PRIOR):
        raise ValueError(f"Different policy prior for {d}")
    c = candidate["cost"]
    source = read(d/"source.json") if (d/"source.json").is_file() else {}
    if source and source["inputs"] != read(d.parent/source["parent"]/"candidate.json")["inputs"]:
        raise ValueError(f"Wrong parent policy for {d}")
    files = [d/"result.json"] + sorted(d.glob("at-*.result.json"))
    if sample in ("initial", "additional") and len(files) != 9:
        raise ValueError(f"Expected all eight first responses for {d}")
    for f in files:
        r = read(f)
        verify_judge(d, game, r, "judge" if f.name == "result.json" else f.name.split(".")[0])
        pair = r.get("paired_policy_losses", {})
        costs = r.get("costs", [])
        row = dict(run=d.name, panel=sample, street=root["street"], board=root["board"],
                   root_spr=round(min(root["stack"])/root["pot_start"], 5),
                   path=source.get("path", ""), probe=r.get("node") or "", method=candidate["method"],
                   iterations=candidate["iterations"], threads=candidate["threads"],
                   solve_seconds=round(c["end_to_end_s"], 6), solve_cpu_seconds=round(c["cpu_s"], 6),
                   solver_rss_bytes=c["rss_bytes"],
                   driver_rss_bytes=c.get("driver_rss_bytes", ""), judge=r["evaluator"],
                   judge_seconds=round(sum(x["wall_s"] for x in costs), 4) if costs else "",
                   judge_rss_bytes=max((x["rss_bytes"] for x in costs), default=""),
                   ref_gap_pct=pair.get("reference_gap_pct", ""), lower_pct=r.get("L_pct_padded", ""),
                   upper_pct=r.get("U_pct_padded", ""), mean_status=verdict(candidate, r),
                   policy_sha256=candidate["inputs"]["policy.bin"])
        if pair:
            intervals = seat_intervals(d, r)
            row["paired_status"] = paired_verdict(candidate, r, intervals)
            for label, details, interval in zip(("oop", "ip"), pair["seats"], intervals, strict=True):
                row[label+"_fixed_pct"] = round(details["fixed_loss_pct"], 6)
                row[label+"_resolved_pct"] = round(details["resolved_loss_pct"], 6)
                row[label+"_lower_pct"], row[label+"_upper_pct"] = interval
        yield row


def archive(d, z, *, skip_stems=()):
    # Keep the exact policy floats and judge outputs. Strip machine-local path
    # prefixes from model metadata and retain the original checksum for audit.
    host = str(Path(__file__).resolve().parent).encode()
    candidate = read(d/"candidate.json")
    for f in sorted(d.iterdir()):
        if not f.is_file() or f.suffix not in {".json", ".bin", ".out", ".cost", ".command"}:
            continue
        if f.name in ("candidate.json", "testchild.json") or f.stem in skip_stems:
            continue
        data = f.read_bytes()
        if f.suffix != ".bin":
            data = data.replace(host + b"/", b"")
        if f.name == "policy.json" and data != f.read_bytes():
            candidate["host_policy_json_sha256"] = candidate["inputs"]["policy.json"]
            candidate["inputs"]["policy.json"] = sha256(data).hexdigest()
        if f.name == "source.json":
            source = json.loads(data)
            parent = json.loads(z.read(source["parent"] + "/candidate.json"))
            source["inputs"] = parent["inputs"]
            data = json.dumps(source, sort_keys=True).encode()
        z.writestr(d.name + "/" + f.name, data)
    z.writestr(d.name + "/candidate.json", json.dumps(candidate, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--csv", type=Path, default=Path("results.csv"))
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    rows = [row for sample, name in panel() for row in records(args.root/name, sample)]
    for filename in ("replays.json", "limited.json"):
        for check in read(args.root/filename):
            original = read(args.root/check["name"]/"candidate.json")
            replay = check["candidate"]
            if (original["iterations"] != replay["iterations"] or
                    original["inputs"]["game.json"] != replay["inputs"]["game.json"] or
                    original["inputs"]["policy.bin"] != replay["inputs"]["policy.bin"]):
                raise ValueError(f"Different strategy on replay of {check['name']}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.archive:
        with ZipFile(args.archive, "w", ZIP_DEFLATED, compresslevel=6) as z:
            for _, name in panel():
                archive(args.root/name, z)
            for filename in ("replays.json", "limited.json", "rates.json", "prior/validation.json",
                             "fast-study/isolated_results.log", "fast-study/sumarmzip.patch",
                             "sparse-study/results.log", "sparse-study/batch4.patch"):
                z.write(args.root/filename, filename)
            for name in ("probe", "center"):
                folder = args.root/name
                if len(list(folder.glob("*.out"))) != 12:
                    raise ValueError(f"Expected four boards by three seeds in {folder}")
                for f in sorted(folder.iterdir()):
                    if f.suffix in {".out", ".json", ".cost", ".command"}:
                        z.write(f, name+"/"+f.name)
    print(f"Verified {len(rows)} scores and zero-reach records in {len(list(panel()))} run directories.")


if __name__ == "__main__":
    main()
