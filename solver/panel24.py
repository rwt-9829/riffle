"""Verify frozen policies, calculate the fixed-opponent screen and index full paired results."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from average import MENUS as COMPONENTS, replay
from bridge import convert
from report import archive, records
from follow24 import cases, ZERO
from river_trials import index as index_rivers
from run import FOREST, PRIOR, checked_game, child_game, digest, paired_verdict, read, seat_intervals, verdict
from screen import Screen
from tighten import refined, unrestricted

# Each group shares one reference trained independently of the candidates.
PANEL = {
    "ref24-float": ["24-3bp-1"],
    "ref24-mono": [
        "devin-100-3bp",
        "long-3bp-matrix",
        "long-3bp-tied",
        "24-mono-seventy",
        "24-mono-wide",
        "24-3bp-0",
        "24-vr-plain-full",
        "24-vr-full",
        "24-vr-seventy",
        "24-vr-wide",
        "24-menu-average",
    ],
    "ref24-pair": [
        "devin-50-pair",
        "fast-50-pair",
        *(
            f"24-{group}-{model}"
            for group in ("pair", "fixed")
            for model in ("forest", "equity", "rich", "matrix")
        ),
        "24-pair-70",
        "24-vr-pair-matrix",
        "24-vr-pair-forest",
        *(f"24-cost-{method}{rep}" for rep in ("", "2") for method in ("dense", "batch", "both")),
    ],
    "ref24-srp": [
        "paired-100-ak7",
        "long-srp",
        *(f"24-srp-{m}" for m in ("70", "matrix", "wide", "transfer")),
        "24-vr-srp",
    ],
}


def rows(root):
    for ref, names in PANEL.items():
        cache = Screen(root / ref)
        extra_refs = unrestricted(root / ref)
        for name in names:
            d = root / name
            game = checked_game(d, benchmark=True)
            if game != cache.game:
                raise ValueError(name)
            c = read(d / "candidate.json")
            cost = c["cost"]
            if c["method"] == "average" and replay(d).tobytes() != (d / "policy.bin").read_bytes():
                raise ValueError("Wrong mixture of component policies")
            if "prior_sha256" in c:
                table = FOREST if c["method"] in ("forest", "transfer") else PRIOR
                if c["prior_sha256"] != digest(table):
                    raise ValueError("Policy prior changed")
            score = cache.compare(d)
            driver = d / "driver.json"
            row = dict(
                run=name,
                board=game["root"]["board"],
                spr=min(game["root"]["stack"]) / cache.pot,
                method=c["method"],
                batch=c.get("batch", False),
                factor=c.get("factor", False),
                river_rate=c.get("river_rate", 0),
                iterations=c["iterations"],
                threads=c["threads"],
                seconds=round(cost["end_to_end_s"], 6),
                with_interpreter_s=round(read(driver)["whole_s"], 6) if driver.exists() else "",
                cpu_s=round(cost["cpu_s"], 6),
                rss_bytes=cost["rss_bytes"] + cost.get("driver_rss_bytes", 0),
                policy_sha256=digest(d / "policy.bin"),
                reference=ref,
                ref_gap_pct=cache.ref["expl_pct"],
                status=verdict(c, None),
            )
            for i, seat in enumerate(("oop", "ip")):
                row[seat + "_fixed_pct"] = round(score["fixed_pct"][i], 6)
                row[seat + "_flop_regret_pct"] = round(score["flop_regret_pct"][i], 6)
                if name in ("24-pair-forest", "24-pair-70"):
                    opponent = Screen(root / "24-pair-forest", tag=f"lock{i}", prefix=f"counter{i}")
                    against = opponent.values(convert(d, reverse=True, in_memory=True), 0)[i]
                    if name == "24-pair-forest" and abs(against - opponent.ref["ev"][i]) > 1e-5 * cache.pot:
                        raise ValueError("Incorrect substitution against the forest counter-strategy")
                    row[seat + "_vs_forest_counter_chips"] = round(against, 6)
            if (d / "result.json").exists() and read(d / "result.json").get("reference_source") == ref:
                (record,) = records(d, "flop")
                cmd = read(d / "reference.command")
                if cmd["substituted_grid"] != digest(d / "grid.bin") or any(
                    digest(root / ref / key) != value for key, value in cmd["files"].items()
                ):
                    raise ValueError(f"Cached files or lock changed in {name}")
                for key in ("ref_gap_pct", "oop_fixed_pct", "ip_fixed_pct"):
                    if row[key] != record[key]:
                        raise ValueError(f"Fixed opponent changed in {name}")
                result = refined(d, read(d / "result.json"))
                intervals = seat_intervals(d, result, extra_refs)
                row.update(
                    status=paired_verdict(c, result, intervals),
                    mean_status=verdict(c, result),
                    lower_pct=result["L_pct_padded"],
                    upper_pct=result["U_pct_padded"],
                    original_upper_pct=record["upper_pct"],
                    additional_ref_gap_pct=min((s["expl_pct"] for s in extra_refs), default=""),
                )
                for seat, (lo, hi) in zip(("oop", "ip"), intervals, strict=True):
                    row[seat + "_resolved_pct"] = record[seat + "_resolved_pct"]
                    row[seat + "_lower_pct"] = lo
                    row[seat + "_upper_pct"] = hi
                    row[seat + "_original_upper_pct"] = record[seat + "_upper_pct"]
            yield row


def later(root):
    for src, name, path, street in cases():
        d = root / name
        source = read(d / "source.json")
        if source["parent"] != src or source["path"] != path or child_game(root / src, path) != checked_game(d):
            raise ValueError(f"Wrong continuation in {d}")
        data = list(records(d, "follow-up"))
        expected = {""}
        if street == "river":
            for n in read(d / "policy.json")["nodes"]:
                hist = n["key"].split("|")[1]
                if hist and (
                    hist.startswith("x b") and len(hist.split()) == 2 or hist.startswith("b") and " " not in hist
                ):
                    expected.add(hist)
        if len(data) != len(expected) or {r["probe"] for r in data} != expected:
            raise ValueError(f"Missing or extra response tests for {d}")
        yield from data
    source = read(root / "24-zero/source.json")
    original = read(root / "24-zero/game.json")
    if (
        source["path"] != ZERO
        or source["parent"] != "24-turn-4"
        or source["inputs"] != read(root / "24-turn-4/candidate.json")["inputs"]
        or any(original["ranges"][1])
        or original != child_game(root / "24-turn-4", ZERO)
    ):
        raise ValueError("Inconsistent zero-reach follow-up")
    yield dict(
        run="24-zero",
        panel="follow-up",
        street="river",
        board=original["root"]["board"],
        path=ZERO,
        mean_status="zero reach",
    )


def write_csv(file, data):
    with file.open("w", newline="") as out:
        fields = list(dict.fromkeys(k for row in data for k in row))
        w = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--csv", type=Path, default=Path("round24.csv"))
    p.add_argument("--archive", type=Path)
    p.add_argument("--later", type=Path, default=Path("follow24.csv"))
    p.add_argument("--rivers", type=Path, default=Path("rivers24.csv"))
    a = p.parse_args()
    data = list(rows(a.root))
    follow = list(later(a.root))
    write_csv(a.csv, data)
    write_csv(a.later, follow)
    if a.archive:
        with ZipFile(a.archive, "w", ZIP_DEFLATED) as z:
            for ref, names in PANEL.items():
                for d in [a.root / name for name in [ref, *names]]:
                    archive(d, z)
                    if d.name == "24-pair-forest":
                        n = read(d / "result.json")["iters"]
                        for f in d.glob(f"counter?.{n}.*"):
                            z.write(f, f"{d.name}/{f.name}")
                    if d.name == "24-menu-average":
                        for part in COMPONENTS:
                            for f in (d / part).iterdir():
                                if f.is_file() and f.suffix in (".json", ".bin", ".out", ".command", ".cost"):
                                    z.write(f, f"{d.name}/{part}/{f.name}")
                for f in (a.root / ref).glob("ref.*"):
                    z.write(f, ref + "/" + f.name)
            for _, name, _, _ in cases():
                archive(a.root / name, z)
            for f in (a.root / "24-zero").glob("*.json"):
                z.write(f, "24-zero/" + f.name)
            index_rivers(a.root, a.rivers, z)
    else:
        index_rivers(a.root, a.rivers)
    print(
        sum(r["mean_status"] != "zero reach" for r in follow),
        "later-street checks,",
        sum(r["mean_status"] == "zero reach" for r in follow),
        "zero reach",
    )
    print(len(data), "screens verified,", sum("mean_status" in r for r in data), "paired tests")


if __name__ == "__main__":
    main()
