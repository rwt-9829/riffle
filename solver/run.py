"""Run one cold CPU solve, freeze the policy, then judge it in the target game."""
import argparse
from copy import deepcopy
import tempfile
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

if os.name == 'nt':
    import windows_usage as resource
else:
    import resource

from bridge import BUILD, NATIVE, FULLCFR, convert, executable
from ranges import flop, menu, read_tree

SAMPLED_TURN = ("matrix16", "vr16", "center16", "delay16")
WARM = ("equity", "rich", "forest", "transfer")
MENUS = ("wide", "seventy")
MATRIX = ("matrix", "matrix-full", *MENUS, *SAMPLED_TURN, *WARM)
FOREST = Path(__file__).resolve().parent / "forest/tree.bin"
FOREST_SHA = "9148c1bf9ed33de78ee3d4e5d28a45605dd742547cf869edf3d49b9640d591dd"
PRIOR = Path(__file__).resolve().parent / "prior.bin"
CALIBRATION = Path(__file__).resolve().parent / "shifts26.json"
IP_COEFFICIENTS = Path(__file__).resolve().parent / "equity26.json"
POSTERIOR = IP_COEFFICIENTS.with_name("posterior27.json")
IP_MODELS = {"equity": IP_COEFFICIENTS, "blend": IP_COEFFICIENTS,
             "checked": IP_COEFFICIENTS, "posterior": POSTERIOR,
             "posterior-avg": POSTERIOR.with_name("average27.json")}
CALIBRATIONS = ("oop", "bias", *IP_MODELS)
LEADS = IP_COEFFICIENTS.with_name("leads27.json")
CALLS = IP_COEFFICIENTS.with_name("calls27.json")
DCFR = ("full", "lean", "tied", "profile", *MATRIX)
# The two engines report half the sum of the two best-response gains.
# A lock's gap_pct instead measures the full width of its value interval.
REFERENCE_PCT = 0.01


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def driver_peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def profile_digest(path, refined, threads):
    if not refined:
        return digest(path)
    # A refined profile can exceed 1 GB. Hash fixed-size leaves in parallel,
    # then hash the ordered concatenation of the 32-byte digests.
    from concurrent.futures import ThreadPoolExecutor
    block = 4 * 1024 * 1024
    with path.open("rb") as state:
        fd = state.fileno()
        size = os.fstat(fd).st_size
        pread = getattr(os, "pread", None)

        def leaf(offset):
            count = min(block, size-offset)
            data = state.read(count) if pread is None else pread(fd, count, offset)
            if len(data) != count:
                raise ValueError("Truncated strategy file")
            return sha256(data).digest()

        offsets = range(0, size, block)
        if pread is None:
            # Windows lacks pread. Read leaves in order through the same handle.
            hashes = b"".join(map(leaf, offsets))
        else:
            with ThreadPoolExecutor(min(8,threads)) as pool:
                hashes = b"".join(pool.map(leaf, offsets))
    return "sha256-4MiB:" + sha256(hashes).hexdigest()


def input_path(path, directory):
    # An output directory may live on a different Windows volume from the model.
    try:
        return os.path.relpath(path, directory)
    except ValueError:
        if os.path.splitdrive(path)[0].lower() == os.path.splitdrive(directory)[0].lower():
            raise
        return os.path.abspath(path)


def native_peak_bytes(rows):
    # fullcfr prints the process high-water mark rounded to 0.001 decimal
    # GB. Use the upper edge of that rounding interval for memory planning.
    peak = 0
    for row in rows:
        if isinstance(row, dict):
            peak = max(peak, int(row.get("peak_rss_bytes", 0)))
            if row.get("peak_rss_gb", 0) > 0:
                peak = max(peak, round(row["peak_rss_gb"] * 1000) * 1_000_000 + 500_000)
    return peak


def measure(directory, name, binary, args, threads, overrides=None, *, launcher=None):
    binary = executable(binary)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NLHE_", "OMP_"))}
    env.update(OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="false")
    env.update(overrides or {})
    spec = dict(binary=binary.name, binary_sha256=digest(binary), args=args, threads=threads,
                overrides=overrides or {})
    if launcher is not None:
        spec['launcher'] = Path(launcher).name
    write(directory / f"{name}.command", spec)
    out = directory / f"{name}.out"
    err = directory / f"{name}.err"
    with out.open("w") as stdout, err.open("w") as stderr:
        start = time.perf_counter()
        argv = [binary, *args] if launcher is None else [launcher, binary, *args]
        with subprocess.Popen(argv, cwd=directory, env=env, stdout=stdout, stderr=stderr) as child:
            if os.name == 'nt':
                usage = resource.child_usage(child)
            else:
                _, status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
        wall = time.perf_counter() - start
    if child.returncode:
        raise RuntimeError(f"{name} failed ({child.returncode}): {out.read_text()[-350:]} {err.read_text()[-350:]}")
    stats = dict(wall_s=wall, cpu_s=usage.ru_utime+usage.ru_stime,
                 rss_bytes=usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024))
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.startswith("{")]
    if os.name == "nt":
        stats["rss_bytes"] = max(stats["rss_bytes"], native_peak_bytes(rows))
    write(directory / f"{name}.cost", stats)
    return stats, rows


def devin_spec(game, method, threads, seconds):
    sys.path.insert(0, str(BUILD / "nlhe/bench_r11/unified_engine"))
    import unified_solver as u
    dispatch = u.cm.select_mode(game, seconds, threads, max_rss_gb=2e9 / (1024**3))
    hybrid = "srp_hyb_w05_s3_zr50_fv5"
    mode = dict(fv4="srp_riverleaf_v4", fv5="srp_riverleaf_v5", hybrid=hybrid,
                r22=hybrid, devin=dispatch["mode"])[method]
    binary, cfg, env = u.build_solve_spec(game, mode, threads, seconds, "policy", u.NET_MAP['fv4_graft_wide'])
    if mode == hybrid:
        env["NLHE_HYBRID_W_ZR"] = "-1.0" if method == "hybrid" else "0.0"
    return Path(binary), cfg, env, dict(dispatch, selected=mode)


def check_policy(meta, game, method):
    street = game["root"]["street"]
    if meta["root"] != game["root"] or meta["abstraction"][street] != game["abstraction"][street]:
        raise ValueError("Wrong root or betting menu in policy")
    if method == "profile" and street != "flop":
        if "scope" in meta or meta["abstraction"] != active_menu(game):
            raise ValueError("Expected the full remaining game")
    elif meta.get("scope") != "current_street":
        raise ValueError("Expected the current street in policy")


def ip_shifts(grid, indices, coefficients, path):
    """Return the IP response to a check, averaging suit-equivalent hands."""
    from array import array
    from bridge import NS, SLOTS
    descriptors = array("f", path.read_bytes())
    if len(descriptors) != 8*NS or len(coefficients) != 4:
        raise ValueError("Unexpected IP feature dimensions")
    groups = {}
    for h in SLOTS:
        t = descriptors[h*8:(h+1)*8]
        if t[7] < 0:
            continue
        p = [grid[i+h] for i in indices]
        x = [1., *(a-1/3 for a in p), *(a-.5 for a in t[:3]), *(3*a for a in t[3:7])]
        q = [(a+1e-5)*math.exp(sum(u*v for u,v in zip(x,c,strict=True)))
             for a,c in zip(p,coefficients,strict=True)]
        total = sum(q)
        groups.setdefault(int(t[7]), []).append((h, [v/total for v in q]))
    if not groups:
        raise ValueError("No live IP hands")
    result = {}
    for group in groups.values():
        mean = [sum(col)/len(group) for col in zip(*(v for h,v in group))]
        result.update((h,mean) for h,_ in group)
    return result


def calibrate(d, weights, grid, *, coefficients=None, features=None, blend=False, after_check=False, oop_only=False,
              unprojected=None, leads=(), call_fractions=None):
    """Apply fitted opening logit shifts in the same action order as the tree."""
    from bridge import NS, SLOTS, layout
    off = 0
    todo = dict(weights)
    for node in layout(d):
        actions = [a for a,_ in node["children"]]
        shifts = todo.pop(node["hist"], None)
        if shifts is not None:
            if set(shifts) != set(actions) or not all(0 < x < math.inf for x in shifts.values()):
                raise ValueError("Invalid calibration or mismatched actions")
            if call_fractions and node["hist"] in call_fractions:
                share = call_fractions[node["hist"]]
                if (node["player"] != 1 or len(actions)!=3 or actions[:2]!=["f","c"]
                        or not actions[2].startswith("b") or not 0 <= share <= 1):
                    raise ValueError("Expected a single raise after the lead")
                for h in SLOTS:
                    amount = share*grid[off+2*NS+h]
                    grid[off+NS+h] += amount
                    grid[off+2*NS+h] -= amount
                off += len(actions)*NS
                continue
            # Changing the frequency of an IP raise against a lead can
            # expose the original response to a re-raise. Keep that sequence
            # together when correcting decisions after an OOP check.
            if (node["player"] == 1 and node["hist"] not in leads
                    and (oop_only or (after_check and node["hist"] != "x"))):
                off += len(actions)*NS
                continue
            entries = [(off + i*NS, shifts[a]) for i,a in enumerate(actions)]
            ip = {}
            if coefficients is not None and node["hist"] == "x":
                if node["player"] != 1 or set(actions) != set(coefficients):
                    raise ValueError("Unexpected IP opening menu")
                if unprojected is not None:
                    # The forecast clips negative probabilities. Learn the
                    # correction on the entire average for this decision only.
                    if len(unprojected) != len(grid):
                        raise ValueError("Flop averages have different lengths")
                    for i,_ in entries:
                        for h in SLOTS:
                            grid[i+h] = unprojected[i+h]
                ip = ip_shifts(grid, [i for i,_ in entries], [coefficients[a] for a in actions], features)
            for hand in SLOTS:
                probs = [(grid[i+hand] + 1e-5)*w for i,w in entries]
                if hand in ip:
                    if blend:
                        z = sum(probs)
                        probs = [p/z + q for p,q in zip(probs,ip[hand],strict=True)]
                    else:
                        probs = ip[hand]
                total = sum(probs)
                for (i,_),v in zip(entries, probs):
                    grid[i+hand] = v/total
        off += len(actions)*NS
    if todo or len(weights) != 7 or off != len(grid):
        raise ValueError("Calibration requires the seven opening responses")
    return grid


def solve(d, game, method, threads=8, seconds=4.2, steps=10000, *, batch=False, factor=False,
          river_rate=0, rivers=2, checkdown=0, gamma=None, variance_seed=False, forecast_at=0,
          turn_bets=None, river_bets=None, opponent_mix=0, packed=False, beta=None,
          split_later=False, river_raise=False, seed_weight=1, grouped=False, calibrated=False, refine=0, merge_below=0,
          select_leads=False, shift_to_calls=False, profile_target=None):
    tree = game["abstraction"]
    if tree != menu(tree):
        raise ValueError("Expected a complete betting tree with sorted, distinct sizes")
    if method in WARM and tree["flop"] != menu()["flop"]:
        raise ValueError("The opening prior requires the benchmark flop menu. Use matrix-full for a custom flop")
    if select_leads and shift_to_calls:
        raise ValueError("Choose only one correction to IP's response to a lead")
    if (select_leads or shift_to_calls) and calibrated not in ("oop","checked","posterior","posterior-avg"):
        raise ValueError("Lead selection applies to a calibration that preserves IP's responses to leads")
    if merge_below and (method not in MATRIX or not 0 < merge_below <= 1):
        raise ValueError("Opening compression needs a matrix search and a fraction in (0, 1]")
    if calibrated and (calibrated not in (True, *CALIBRATIONS) or method not in ("forest", "transfer")):
        raise ValueError("Calibration requires the forest or transfer search")
    if (batch or factor) and method not in MATRIX:
        raise ValueError("Batched turns and factored equity require a matrix search")
    if (river_rate or rivers != 2) and (method not in MATRIX or not 0 <= river_rate <= 1 or not 1 <= rivers <= 48):
        raise ValueError("River sampling options need a matrix search, a rate in [0,1] and 1 to 48 draws")
    if checkdown and (method not in MATRIX or not 0 < checkdown <= 2):
        raise ValueError("The check-down baseline requires a matrix search and a weight between 0 and 2")
    if gamma is not None and (method not in DCFR or not 0 <= gamma <= 100):
        raise ValueError("Use a DCFR averaging exponent between 0 and 100")
    if beta is not None and (method not in DCFR or not -10 <= beta <= 10):
        raise ValueError("Use a DCFR negative regret exponent between -10 and 10")
    native_profile = method == "profile" and game["root"]["street"] != "flop"
    if profile_target is not None and (not native_profile or not 0 < profile_target < math.inf):
        raise ValueError("A positive profile target requires a turn or river profile")
    if packed and (method != "profile" or native_profile):
        raise ValueError("Packed river payoffs require a full profile starting on the flop")
    if grouped and (method != "profile" or native_profile or packed):
        raise ValueError("Grouped river strategies require a flop profile without packed payoffs")
    if refine and (not grouped or refine < 0):
        raise ValueError("Positive refinement steps need a grouped flop profile")
    if variance_seed and method not in WARM:
        raise ValueError("Variance scaling requires an opening prior")
    if seed_weight != 1 and (not variance_seed or not 0 < seed_weight <= 100):
        raise ValueError("Use --variance-seed with a positive prior weight up to 100")
    if (split_later or river_raise) and method not in ("matrix", *WARM):
        raise ValueError("The later-street simplifications need a matrix or warm-start search")
    if split_later and (max(len(turn_bets or []), len(river_bets or [])) != 2):
        raise ValueError("Use two sizes on at least one later street and at most two on each")
    if opponent_mix and (method not in MATRIX or not 0 < opponent_mix <= 1):
        raise ValueError("Opening exploration requires a matrix search and a fraction between zero and one")
    if forecast_at and (method not in MATRIX or not (20 if method in WARM else 1) <= forecast_at < steps):
        raise ValueError("Choose a snapshot after the warm start and before the final update")
    sizes = {k: list(v) for k, v in (("turn", turn_bets), ("river", river_bets)) if v is not None}
    for street, bets in sizes.items():
        if (method not in ("matrix", *WARM) or not bets or bets != sorted(set(bets))
                or not set(bets) <= {100, *game["abstraction"][street]["bet_sizes"]}):
            raise ValueError("Use a matrix or prior search with ordered target sizes or a pot bet")
    d.mkdir(parents=True, exist_ok=False)
    write(d / "game.json", game)
    start = time.perf_counter()
    if method in ("devin", "fv4", "fv5", "hybrid", "r22"):
        binary, cfg, env, route = devin_spec(game, method, threads, seconds)
        write(d / "dispatch.json", route)
        if "net_flop" in cfg:
            cfg["net_flop"] = input_path(cfg["net_flop"], d.resolve())
            leaf = cfg["flop_expand"]
            leaf["net_turn_end"] = input_path(leaf["net_turn_end"], d.resolve())
        write(d / "solve.json", cfg)
        cost, lines = measure(d, "solve", binary, ["solve.json"], threads, env)
        iterations = lines[-1]["iterations"]
    elif native_profile:
        # A turn or river fits in the native per-hand solver. Export all rows
        # and use the independent, zero-update import pass for the final score.
        cfg = dict(game, abstraction=active_menu(game), threads=threads, export="policy",
                   no_eval=True, time_budget_s=seconds, iterations=steps, eval_every=4,
                   gamma=4 if gamma is None else gamma, beta=0 if beta is None else beta)
        if profile_target is not None:
            cfg.update(no_eval=False, eval_every=64, target_pct=profile_target)
        write(d / "solve.json", cfg)
        cost, lines = measure(d, "solve", NATIVE/"nlhe_solve", ["solve.json"], threads)
        iterations = lines[-1]["iterations"]
    elif method in ("exact", "precise", "explore", "control", "robust"):
        if game["root"]["street"] not in ("turn", "river"):
            raise ValueError("Use the limited-memory flop search")
        cfg = dict(game, mode="exact", target_pct=0.05, threads=threads, export="policy",
                   export_street_only=True, time_budget_s=seconds, iterations=5000)
        if method == "precise":
            cfg.update(target_pct=0.001, iterations=12000)
        if method in ("explore", "control", "robust"):
            if game["root"]["street"] != "river":
                raise ValueError("Opening exploration is a river experiment")
            cfg.update(target_pct=0, iterations=12000 if method == "robust" else 2800,
                       open_mix=0 if method == "control" else 0.004,
                       reset_pow4=False, gamma=4)
        write(d / "solve.json", cfg)
        cost, lines = measure(d, "solve", NATIVE/"nlhe_node", ["solve.json"], threads)
        iterations = lines[-1]["iterations"]
    elif method in DCFR:
        search = deepcopy(game)
        if method not in ("full", "matrix-full", "profile"):
            for st in ("turn", "river"):
                search["abstraction"][st].update(bet_sizes=[100], max_raises=2 if st=="turn" else 1,
                                                  allin=False)
                if method == "tied":
                    search["abstraction"][st]["raise_sizes"] = [100]
        if method == "wide":
            search["abstraction"]["turn"]["bet_sizes"] = [70, 130]
        if method == "seventy":
            for st in ("turn", "river"):
                search["abstraction"][st].update(bet_sizes=[70], max_raises=2)
        for street, bets in sizes.items():
            search["abstraction"][street]["bet_sizes"] = bets
        if split_later:
            search["split_later"] = True
        if river_raise:
            search["abstraction"]["river"]["max_raises"] = 2
        write(d / "solve.json", search)
        args = ["solve.json", f"threads={threads}", "avg_river=0", "eval_every=-1",
                f"kr={rivers}", "kf=1", "seed=1", f"iters={steps}", f"time_s={seconds}", "save_flop=grid.bin"]
        if method == "profile":
            # Save every street. A grouped profile shares some river tables
            # but still defines a distribution for every hand and board.
            tree_stats = json.loads(subprocess.check_output([executable(NATIVE / "tree_stats"), "game.json"],
                                                            cwd=d, stderr=subprocess.DEVNULL))
            # Each legal flop hand is live on 47 * 46 ordered runouts.
            # Two float tables per action give a conservative lower bound.
            live = min(sum(w > 0 for w in side) for side in game["ranges"])
            minimum = live * 47 * 46 * tree_stats["action_rows"][2] * 8
            if (not grouped or refine) and minimum >= 2_000_000_000:
                raise ValueError(f"Full per-hand river tables alone need at least {minimum:,} bytes. "
                                 "Use matrix-full to compute the current street in this tree.")
            args = ["solve.json", f"threads={threads}", f"groups={int(grouped)}", f"direct={int(not grouped)}", "avg_river=1",
                    "eval_every=-1", "kr=48", "kf=48", f"siso={int(grouped)}", "exact_ai=1", "batch=1",
                    f"gamma={gamma if gamma is not None else 4}", f"iters={steps}", f"time_s={seconds}",
                    "save_state=average.state", "save_flop=grid.bin"]
            if packed:
                args.append("packed=1")
            if grouped:
                # Revisit low-reach entries at least once every three passes.
                # The separate per-hand judge never uses the training cache.
                args.extend(["lazy=0.065", "lazy_max=3"])
                if refine:
                    args.append(f"refine={refine}")
        elif method in SAMPLED_TURN:
            args.extend([f"gamma={gamma if gamma is not None else 4}", "kt=16", "siso=0"])
        else:
            args.extend([f"gamma={gamma if gamma is not None else 10}", "siso=1"])
        if method in MATRIX:
            args.append("exact_ai=1")
        if beta is not None:
            args.append(f"beta={beta}")
        if batch:
            args.append("batch=1")
        if factor:
            args.append("factor_ai=1")
        if river_rate:
            args.append(f"river_rate={river_rate}")
        if checkdown:
            args.append(f"checkdown={checkdown}")
        if variance_seed:
            args.append("variance_seed=1")
        if seed_weight != 1:
            args.append(f"seed_weight={seed_weight}")
        if forecast_at:
            args.append(f"forecast_at={forecast_at}")
        if opponent_mix:
            args.append(f"opponent_mix={opponent_mix}")
        if method in WARM:
            board = game["root"]["board"]
            model = read(PRIOR.with_suffix(".json"))
            line = "100-srp" if method == "transfer" else "50-srp"
            if (game != flop(line, board, tree) or digest(PRIOR) != model["sha256"] or
                    any(sorted(board[::2]) == sorted(s["board"][::2]) for s in model["sources"])):
                raise ValueError("Warm start requires a compatible SRP and held-out flop ranks")
            table = FOREST if method in ("forest", "transfer") else PRIOR
            if method == "transfer":
                args.append("transfer=1")
            if table == FOREST and digest(table) != FOREST_SHA:
                raise ValueError("Unrecognized action forest")
            if calibrated:
                model = read(CALIBRATION)[line]
                if any(sorted(board[::2]) == sorted(b[::2]) for b in model["boards"]):
                    raise ValueError("Calibration requires a held-out flop")
                calibration_sha = digest(CALIBRATION)
                leads = ()
                call_fractions = None
                if shift_to_calls:
                    calls = read(CALLS)
                    if any(sorted(board[::2]) == sorted(b[::2]) for b in calls["boards"]):
                        raise ValueError("Call shifts require a held-out flop")
                    call_fractions = calls["fractions"]
                    if set(call_fractions) != {h for h in model["weights"] if h.startswith("b")}:
                        raise ValueError("Unrecognized lead sizes in the call model")
                if select_leads:
                    selection = read(LEADS)[line]
                    if any(sorted(board[::2]) == sorted(b[::2]) for b in selection["boards"]):
                        raise ValueError("Lead selection requires a held-out flop")
                    leads = selection["actions"]
                    if not all(h.startswith("b") and h in model["weights"] for h in leads):
                        raise ValueError("Unexpected lead response in selection")
                if calibrated in IP_MODELS:
                    args.append("ip_features=features.bin")
                if calibrated == "posterior-avg":
                    args.append("save_unprojected=unprojected.bin")
            args.extend(["prior=" + input_path(table, d.resolve()), f"rich={int(method == 'rich')}"])
        if method in ("vr16", "center16"):
            args.append("turn_baseline=1")
        if method == "center16":
            args.append("turn_center=1")
        if method == "delay16":
            args.append("flop_delay=3")
        if method == "tied":
            args.extend(["rtie=0.98", "ttie=0.99"])
        cost, lines = measure(d, "solve", FULLCFR, args, threads)
        iterations = next(row["iter"] for row in reversed(lines) if "iter" in row)
        if refine:
            (refinement,) = (x["refinement"] for x in lines if "refinement" in x)
            if refinement["steps"] != refine or not 0 <= refinement["wall_s"] <= cost["wall_s"]:
                raise ValueError("Unexpected river refinement")
        if calibrated or merge_below:
            from array import array
            file = d / "grid.bin"
            grid = array("f", file.read_bytes())
        if calibrated:
            coefficients = read(IP_MODELS[calibrated])[line] if calibrated in IP_MODELS else None
            avg = array("f",(d/"unprojected.bin").read_bytes()) if calibrated=="posterior-avg" else None
            calibrate(d, model["weights"], grid, coefficients=coefficients,
                      features=d/"features.bin", blend=calibrated=="blend",
                      after_check=calibrated in ("checked","posterior","posterior-avg"),
                      oop_only=calibrated=="oop", unprojected=avg, leads=leads, call_fractions=call_fractions)
        if merge_below:
            from compression27 import compress
            removed = compress(d, game, grid, merge_below)
        if calibrated or merge_below:
            file.write_bytes(grid.tobytes())
        convert(d)
    else:
        raise ValueError(method)
    if method == "profile" and not native_profile:
        state = profile_digest(d / "average.state", refine, threads)
    meta = read(d / "policy.json")
    check_policy(meta, game, method)
    if method in ("explore", "robust"):
        # Older builds can silently miss new experiment knobs. Check the
        # actual delivered opening rows, not just the command line.
        from array import array
        policy = array("f", (d/"policy.bin").read_bytes())
        for n in meta["nodes"]:
            if n["key"].split("|")[1] not in ("", "x"):
                continue
            p = n["player"]
            na = len(n["actions"])
            for i, mass in enumerate(game["ranges"][p]):
                if mass and min(policy[n["offset"] + 1326*a + i] for a in range(na)) < cfg["open_mix"]/na - 1e-6:
                    raise ValueError("Exported opening probability below requested exploration floor")
    record = dict(method=method, iterations=iterations, seconds=seconds, threads=threads, cost=cost,
                  inputs={f: digest(d/f) for f in ["game.json", "policy.json", "policy.bin"]})
    if profile_target is not None:
        record["profile_target_pct"] = profile_target
    if method == "profile" and not native_profile:
        record["inputs"]["average.state"] = state
    if tree != menu():
        record["custom_tree"] = tree
    if method in WARM:
        record["prior_sha256"] = digest(table)
    if merge_below:
        record.update(merge_below=merge_below, omitted_openings=removed)
    if calibrated:
        if shift_to_calls:
            record.update(call_fractions=call_fractions,call_model_sha256=digest(CALLS))
        if select_leads:
            record.update(lead_selection_sha256=digest(LEADS),selected_leads=leads)
        if calibrated == "oop":
            record["oop_only"] = True
        record["calibration_sha256"] = calibration_sha
        if calibrated in IP_MODELS:
            record["ip_coefficients_sha256"] = digest(IP_MODELS[calibrated])
            record["features_sha256"] = digest(d/"features.bin")
            if calibrated in ("checked","posterior","posterior-avg"):
                record["after_check"] = True
            if calibrated in ("posterior","posterior-avg"):
                record["posterior"] = True
            if calibrated == "posterior-avg":
                record["unprojected_sha256"] = digest(d/"unprojected.bin")
            if calibrated == "blend":
                record["blend"] = True
    if batch or factor:
        record.update(batch=batch, factor=factor)
    if river_rate or rivers != 2:
        record.update(river_rate=river_rate, rivers=rivers)
    if checkdown:
        record["checkdown"] = checkdown
    if gamma is not None:
        record["gamma"] = gamma
    if beta is not None:
        record["beta"] = beta
    if packed:
        record["packed"] = True
    if grouped:
        record["grouped"] = True
    if refine:
        record["refinement"] = refinement
    if variance_seed:
        record["variance_seed"] = True
    if seed_weight != 1:
        record["seed_weight"] = seed_weight
    if split_later:
        record["split_later"] = True
    if river_raise:
        record["river_raise"] = True
    if forecast_at:
        record.update(forecast_at=forecast_at, forecast_used=iterations > forecast_at)
    if sizes:
        record["search_bets"] = sizes
    if opponent_mix:
        record["opponent_mix"] = opponent_mix
    # Large native profiles can peak while decoding the policy or hashing it.
    cost["end_to_end_s"] = time.perf_counter() - start
    cost["driver_rss_bytes"] = driver_peak()
    write(d / "candidate.json", record)
    print(d, method, iterations, cost, flush=True)


def checked_game(d, *, benchmark=False):
    candidate = read(d / "candidate.json")
    for f in ("policy.bin", "policy.json", "game.json"):
        if digest(d/f) != candidate["inputs"][f]:
            raise ValueError(f"{f} changed since solve")
    game = read(d / "game.json")
    tree = candidate.get("custom_tree", menu())
    if benchmark and tree != menu():
        raise ValueError("Custom games are outside the benchmark panel")
    if (set(game) != {"ranges", "root", "abstraction"} or tree != menu(tree)
            or game["abstraction"] != tree):
        raise ValueError("Expected only the full target game")
    check_policy(read(d/"policy.json"), game, candidate.get("method"))
    return game


def bounds(d, iters, threads=8, mode="bounds", source=None, regret_scale=1.0, *, direct=False, packed=False):
    game = checked_game(d)
    if game["root"]["street"] != "flop":
        raise ValueError("Use the native judge off the flop")
    # Always decode the policy again. Both locks consume exactly the same data.
    convert(d, reverse=True)
    grid = digest(d / "grid.bin")
    br, constrained, costs = [], [], []
    stats = json.loads(subprocess.check_output([executable(NATIVE / "tree_stats"), "game.json"], cwd=d,
                                               stderr=subprocess.DEVNULL))
    paired = mode == "paired-iso"
    pot = game["root"]["pot_start"]
    if source and not paired:
        raise ValueError("A cached reference is for paired-iso only")
    if direct and not source:
        raise ValueError("Direct river training needs an ungrouped reference")
    if packed and not direct:
        raise ValueError("Packed lock training requires per-hand river strategies")
    if regret_scale != 1.0 and (not source or not 0 <= regret_scale <= 1.0):
        raise ValueError("Discounting later regrets requires a reference and a scale in [0,1]")
    seats = []
    groups, split, half = 1, 0, 1
    every = max(1, iters//3) if source else iters if paired else max(1,iters//2)
    for seat in ([-1, 0, 1] if paired else [0, 1]):
        args = ["game.json", f"threads={threads}", f"groups={groups}", f"half={half}", "gamma=4", "kr=48", "kf=48",
                f"iters={iters}", f"eval_every={every}"]
        if paired:
            args.append("ev=1")
        if seat < 0:
            args.append("fixed_flop=grid.bin")
        else:
            args.extend([f"lock={seat}", "load_flop=grid.bin"])
        if mode in ("iso", "lazy", "paired-iso"):
            args.append("siso=1")
        if mode == "lazy":
            # Cache low-reach continuation values during counter-strategy
            # training only. br_deal and br_entry always visit physical cards.
            args.extend(["lazy=0.03", "lazy_joint=1"])
        if source and seat < 0:
            from screen import recover
            cost, lines, groups, split, half = recover(source, d, require_direct=direct)
        else:
            if source:
                args.extend([f"dsplit={split}", "exact_ai=1", "batch=1"])
                if not direct:
                    args.append("regret_scale_flop=0")
                args.extend(["load_regrets=" + input_path(source.resolve()/"regrets", d.resolve()),
                             f"exits=counter{seat}"])
                if direct:
                    # Inherit the free player's flop regrets too. The lock is stored separately.
                    args.extend(["direct=1", "gamma_t=8", "gamma_r=8", "keep_average=1"])
                    if packed:
                        args.append("packed=1")
                    for flag in read(d / "reference.command")["args"]:
                        if flag in ("wide_average=1", "wide_average=24"):
                            args.append(flag)
                if regret_scale != 1.0:
                    args.append(f"regret_scale={regret_scale}")
            cost, lines = measure(d, "reference" if seat < 0 else f"lock{seat}", FULLCFR, args, threads)
        setup, = (row["setup"] for row in lines if "setup" in row)
        last = [row for row in lines if "br" in row][-1]
        if (setup["lock"] != seat or setup["kt"] != 49 or setup["kr"] != 48 or
                setup["nodes"] != stats["nodes"] or list(map(sum, setup["rows"])) != stats["action_rows"] or
                last["pot"] != pot or (last["iter"] != iters and not (source and seat < 0))
                or digest(d/"grid.bin") != grid or checked_game(d) != game):
            raise ValueError("Counter-strategy search changed the game or lock")
        print(d, seat, last, cost, flush=True)
        costs.append(cost)
        if paired and abs(sum(last["ev"]) - pot) > 1e-5 * pot:
            raise ValueError("Policy EVs do not sum to the pot")
        if seat < 0:
            reference = last
            fixed = {x["fixed_player"]: x["fixed_ev"] for x in lines if "fixed_player" in x}
            continue
        if paired:
            baseline = reference["ev"][seat]
            value = last["ev"][seat]
            seats.append(dict(player=seat, baseline_ev_chips=baseline, fixed_ev_chips=fixed[seat],
                              resolved_ev_chips=value, fixed_loss_pct=100*(baseline-fixed[seat])/pot,
                              resolved_loss_pct=100*(baseline-value)/pot))
        br.append(min(x["br"][1-seat] for x in lines if "br" in x))
        constrained.append(min(x["lbr"][seat] for x in lines if "lbr" in x))
    pad = 0.01
    lo = (pot-sum(constrained))*50/pot
    hi = (sum(br)-pot)*50/pot
    if not all(math.isfinite(x) for x in br+constrained) or hi < -pad or lo > hi + 2*pad:
        raise ValueError("Inconsistent bounds")
    result = dict(L_pct_padded=max(0, math.floor((lo-pad)*1e4)/1e4), U_pct_padded=math.ceil((hi+pad)*1e4)/1e4,
                  br=br, constrained=constrained, margin_pct=pad, iters=iters, costs=costs, grid_sha256=grid,
                  evaluator="fullcfr", tree=stats)
    if paired:
        result["paired_policy_losses"] = dict(reference_gap_pct=reference["expl_pct"], seats=seats)
    if source:
        result.update(reference_source=source.name, reference_iters=reference["iter"], groups=groups, dsplit=split, half=half)
        if packed:
            result["packed"] = True
    write(d / "result.json", result)
    print(d, result, flush=True)


def active_menu(game):
    streets = list(menu())
    return {s: game["abstraction"][s] for s in streets[streets.index(game["root"]["street"]):]}


def child_game(d, path):
    """Use the native evaluator's posterior update, including both blockers."""
    game = checked_game(d)
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        out = Path(tmp).resolve()
        cfg = dict(game, abstraction=read(d/"policy.json")["abstraction"], profile=str((d/"policy").resolve()),
                   next_street=dict(out=str(out), nodes=[path]))
        write(out / "request.json", cfg)
        _, rows = measure(out, "next", NATIVE/"nlhe_sl", ["request.json"], 1)
        next_game = read(out/"next_0.json")
        if (next_game["source"]["profile_street_digest"] != rows[-1]["street_digest"] or
                next_game["source"]["node"] != path):
            raise ValueError("Posterior provenance mismatch")
        # Only the current street determines these posteriors. Start a fresh
        # full-menu game even if the parent used a reduced continuation.
        return dict(root=next_game["root"], ranges=next_game["ranges"], abstraction=game["abstraction"])


def native(d, iters, threads=8, paired=False, node=None, *, reference_target=REFERENCE_PCT,
           lock_target=2*REFERENCE_PCT):
    game = checked_game(d)
    if paired and (node or game["root"]["street"] != "flop"):
        raise ValueError("The published two-stage comparison starts at the flop root")
    profile = read(d/"policy.json")
    profile_menu = profile["abstraction"]
    cfg = dict(game, abstraction=profile_menu, profile="policy", iterations=iters, stop_gap_pct=0.04, threads=threads,
               recompute_river_policy=True, thresholds=[0.2], reset_pow4=False,
               first_check=50, check_every=50, reach_split_thresholds=[])
    if node:
        if any(profile_menu[s] != m for s, m in active_menu(game).items()):
            raise ValueError("Internal-node judge requires a full-menu profile")
        cfg.update(node=node)
    elif profile.get("scope") == "current_street":
        cfg.update(evaluation_abstraction=active_menu(game))
    elif profile_menu != active_menu(game):
        raise ValueError("Expected a complete profile on the evaluation menu")
    if paired:
        if not (0 < reference_target < math.inf and 0 < lock_target < math.inf):
            raise ValueError("Invalid native judge stopping targets")
        cfg.update(paired_policy_losses=True, reference_iterations=iters,
                   reference_target_pct=reference_target, stop_gap_pct=lock_target)
    tag = "judge" if node is None else "at-"+sha256(node.encode()).hexdigest()[:16]
    write(d / f"{tag}.json", cfg)
    try:
        cost, lines = measure(d, tag, NATIVE/"nlhe_sl", [f"{tag}.json"], threads)
    except RuntimeError:
        if not node or "zero joint reach mass" not in (d/f"{tag}.out").read_text():
            raise
        result = dict(evaluator="nlhe_sl", node=node, status="zero reach")
        write(d/f"{tag}.result.json", result)
        print(d, result, flush=True)
        return result
    j = lines[-1]
    if not node:
        evaluated = j["evaluation_abstraction"] if "evaluation_abstraction" in cfg else profile_menu
        if any(evaluated[s] != m for s, m in active_menu(game).items()):
            raise ValueError("Incomplete judge menu")
        root_nodes = sum(n["key"].split("|")[0] == game["root"]["board"] for n in profile["nodes"])
        if sum(x["locked_nodes"] for x in j["locks"]) != root_nodes:
            raise ValueError("Lock did not cover every current-street decision")
    if (not j["evaluable"] or [x["player"] for x in j["locks"]] != [0, 1] or
            any(not x["lock_identical"] or x["lock_digest"] != x["supplied_digest"] for x in j["locks"])
            or checked_game(d) != game):
        raise ValueError("Missing or altered policy lock")
    result = {k:j[k] for k in ("L_pct_padded","U_pct_padded","margin_pct","street_digest","pot")}
    result.update(costs=[cost], evaluator="nlhe_sl", node=node, iters=iters)
    if paired:
        result["paired_policy_losses"] = j["paired_policy_losses"]
    write(d / ("result.json" if not node else f"{tag}.result.json"), result)
    print(d, node, result, flush=True)
    return result


def reference_error(pot, br):
    """Raw exploitability (% pot). Use both responses from one unrestricted profile."""
    if len(br) != 2 or not (0 < pot < math.inf and all(math.isfinite(x) for x in br)):
        raise ValueError("Invalid reference best responses")
    value = 50 * (sum(br) - pot) / pot
    if value < -1e-5:
        raise ValueError("Inconsistent reference best responses")
    return max(0.0, value)


def profile_score(d, threads):
    """Direct exploitability of both complete policies. No training in the judge."""
    game = checked_game(d)
    candidate = read(d / "candidate.json")
    if candidate["method"] != "profile":
        raise ValueError("Expected a saved all-street profile from --method profile")
    if game["root"]["street"] != "flop":
        cfg = dict(game, abstraction=active_menu(game), evaluate_profile="policy", iterations=0, threads=threads)
        write(d / "profile.json", cfg)
        cost, (value,) = measure(d, "profile", NATIVE/"nlhe_solve", ["profile.json"], threads)
        if value["iter"] or value["renormalized"]:
            raise ValueError("The judge must use the exact saved probabilities without further training")
        return direct_result(d, candidate, game, cost, value)
    fingerprint = profile_digest(d/"average.state", candidate.get("refinement"), threads)
    if read(d / "solve.json") != game or fingerprint != candidate["inputs"]["average.state"]:
        raise ValueError("The saved all-street profile or the flop game changed")
    # Import the exact delivered flop floats. The engine's import mode 2
    # releases both seats before either best response runs.
    convert(d, reverse=True)
    # A refined export has its own row per hand, including all suit copies.
    grouped = int(candidate.get("grouped", False) and not candidate.get("refinement"))
    args = ["game.json", f"threads={threads}", f"groups={grouped}", "kr=48", "kf=48", f"siso={grouped}",
            "load_state=average.state", "lock=2", "load_flop=grid.bin", "iters=0", "ev=2"]
    if grouped:
        args.append("xcheck=1")
    cost, rows = measure(d, "profile", FULLCFR, args, threads)
    (cfg,) = (x["setup"] for x in rows if "setup" in x)
    (value,) = (x for x in rows if "br" in x)
    (parts,) = (x["gain_pct"] for x in rows if "gain_pct" in x)
    if (cfg["lock"], cfg["groups"], cfg["kt"], cfg["kr"], value["iter"]) != (-1, grouped, 49, 48, 0):
        raise ValueError("Expected a full-card evaluation without training or action locks")
    if grouped and cfg["siso"][1]:
        # Independently replay every suit copy on its own physical board.
        (check,) = (x["xcheck"] for x in rows if "xcheck" in x)
        if check["br"] != value["br"] or not all(
                abs(a-b) < value["pot"]*1e-6 for a,b in zip(check["br"],check["br_physical"],strict=True)):
            raise ValueError("Suit remapping disagrees with the physical best response")
        value["br"] = check["br_physical"]
    return direct_result(d, candidate, game, cost, value, parts)


def direct_result(d, candidate, game, cost, value, parts=None):
    pot = game["root"]["pot_start"]
    gains = [100*(b-v)/pot for b, v in zip(value["br"], value["ev"], strict=True)]
    score = sum(gains) / 2
    if (value["pot"] != pot or not abs(sum(value["ev"])-pot) < 1e-5*pot
            or not all(math.isfinite(g) and g >= -0.001 for g in gains)
            or (parts is not None and not abs(score-parts["anywhere"]) < 1e-5)
            or not abs(score-reference_error(pot, value["br"])) < 0.001):
        raise ValueError("Incomplete profile or inconsistent best responses")
    result = dict(exploitability_pct=score, gains_pct=gains, nashconv_pct=sum(gains),
                  deviations_pct=parts, ev=value["ev"], br=value["br"], inputs=candidate["inputs"], cost=cost)
    write(d / "profile-result.json", result)
    return result


def judge_precision(d, result):
    """Return unrestricted exploitability and both locked game value interval widths."""
    if result["evaluator"] == "nlhe_sl":
        raw = read(d / "judge.out")
        pot = raw["pot"]
        br = raw["reference"]["checks"][-1][1:3]
        widths = [100 * (x["m_chips"] + x["br_lambda_chips"] - pot) / pot for x in raw["locks"]]
    else:
        rows = map(json.loads, (d / "reference.out").read_text().splitlines())
        ref = [x for x in rows if "br" in x][-1]
        br, pot = ref["br"], ref["pot"]
        widths = [100 * (m + c - pot) / pot for m, c in zip(result["br"], result["constrained"], strict=True)]
    expl = reference_error(pot, br)
    reported = result["paired_policy_losses"]["reference_gap_pct"]
    if (not abs(expl - reported) <= 6e-6 or len(widths) != 2
            or any(not -1e-5 <= x < math.inf for x in widths)):
        raise ValueError("Inconsistent judge precision")
    return expl, [max(0, x) for x in widths]


def seat_intervals(d, result, extra_refs=()):
    """Independent per-player bounds for the two-stage flop experiment."""
    if "paired_policy_losses" not in result:
        return None
    if result["evaluator"] == "nlhe_sl":
        detail = read(d/"judge.out")["flop_diagnostic_reference"]
        return [x["e_SL_pct_padded"] for x in detail["per_player"]]
    rows = (json.loads(line) for line in (d/"reference.out").read_text().splitlines())
    refs = [row for row in rows if "br" in row]
    pot = refs[-1]["pot"]
    refs.extend(extra_refs)
    if any(row["pot"] != pot for row in refs):
        raise ValueError("Inconsistent reference checkpoints")
    # Each reference checkpoint is a separate opponent, hence each
    # unrestricted best response independently bounds the same game value.
    upper = [min(row["br"][p] for row in refs) for p in range(2)]
    if result.get("reference_source"):
        # The other seat's final locked profile is also a legal opponent.
        # Neither seat can lose more than the sum of both nonnegative losses.
        upper = [min(upper[p], result["br"][1-p]) for p in range(2)]
    intervals = []
    for p in range(2):
        # Game value in [P - BR(other), BR(p)]. The value of playing
        # this fixed flop lies in [P - BR(free), BR(constrained)].
        lo = 100*(pot - upper[1-p] - result["constrained"][p])/pot
        hi = 100*(upper[p] + result["br"][p] - pot)/pot
        pad = 2*result["margin_pct"]
        intervals.append([max(0, math.floor((lo-pad)*1e4)/1e4), math.ceil((hi+pad)*1e4)/1e4])
    return intervals


def verdict(candidate, result):
    cost = candidate["cost"]
    if not (0 < cost["end_to_end_s"] < 5 and 0 < cost["rss_bytes"] + cost.get("driver_rss_bytes", 0) < 2_000_000_000):
        return "budget miss"
    if not result:
        return "unjudged"
    if result.get("status") == "zero reach":
        return "zero reach"
    lo, hi = result["L_pct_padded"], result["U_pct_padded"]
    if not 0 <= lo <= hi or not math.isfinite(hi):
        raise ValueError("Invalid bounds")
    return "pass" if hi < 0.2 else "miss" if lo >= 0.2 else "unresolved"


def paired_verdict(candidate, result, intervals):
    """Both individual seats must clear the threshold in a paired benchmark."""
    if intervals is None:
        return "unpaired"
    if len(intervals) != 2:
        raise ValueError("The paired benchmark needs two seat intervals")
    mean = verdict(candidate, result)
    statuses = [verdict(candidate, dict(L_pct_padded=lo, U_pct_padded=hi)) for lo, hi in intervals]
    if mean in ("budget miss", "miss") or "miss" in statuses:
        return "budget miss" if mean == "budget miss" else "miss"
    return "pass" if mean == "pass" and statuses == ["pass", "pass"] else "unresolved"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--threads", type=int)
    p.add_argument("--seconds", type=float)
    p.add_argument("--steps", type=int, help="Optional DCFR search cap for matched-work comparisons")
    p.add_argument("--profile-target", type=float,
                   help="Check full turn or river exploitability every 64 updates and stop below this %% of pot")
    p.add_argument("--method", choices=["devin", "fv4", "fv5", "hybrid", "r22", *DCFR, "exact", "precise",
                                        "explore", "control", "robust"])
    p.add_argument("--batch", action="store_true", help="Parallelize independent turn subgames across flop histories")
    p.add_argument("--factor", action="store_true", help="Factor turn all-in payoffs by rank and flush-relevant suits")
    p.add_argument("--river-rate", type=float, default=0, help="Update rate for the river chance baseline (0 disables it)")
    p.add_argument("--rivers", type=int, default=2, help="Non-flush river units sampled per turn")
    p.add_argument("--checkdown", type=float, default=0, help="Weight of the exact check-down baseline")
    p.add_argument("--gamma", type=float, help="Exponent for weighting the timed DCFR strategy average")
    p.add_argument("--beta", type=float, help="Exponent for discounting negative regrets in DCFR (default 0)")
    p.add_argument("--packed", action="store_true", help="Train a profile with four single-precision river payoffs at once")
    p.add_argument("--grouped", action="store_true", help="Share river strategies and cache low-reach training values in a full flop profile")
    p.add_argument("--refine", type=int, default=0,
                   help="After grouped training, run this many per-hand river refinement steps. Allow time beyond --seconds")
    p.add_argument("--variance-seed", action="store_true", help="Scale prior regrets by observed advantage variation")
    p.add_argument("--select-leads", action="store_true",
                   help="Also adjust IP responses to leads where shifts improved both validation groups")
    p.add_argument("--shift-to-calls", action="store_true",
                   help="Move a fitted fraction of IP raises to calls against a lead, preserving folds")
    p.add_argument("--merge-below", type=float, default=0,
                   help="Merge IP bets used less than this fraction of its most common bet after an OOP check")
    p.add_argument("--calibrated", nargs="?", const="bias", choices=CALIBRATIONS,
                   help="Adjust opening weights. Oop changes only OOP responses. Checked and posterior "
                        "keep the CFR responses to leads. Posterior predicts the range after each action")
    p.add_argument("--seed-weight", type=float, default=1, help="Multiplier on variance-scaled opening regrets")
    p.add_argument("--split-later", action="store_true",
                   help="For two turn sizes use the larger after check-check. For two river sizes use the larger in position")
    p.add_argument("--river-raise", action="store_true", help="Keep one raise on the river during simplified search")
    p.add_argument("--forecast-at", type=int, default=0, help="Project the change since this earlier DCFR snapshot")
    p.add_argument("--opponent-mix", type=float, default=0, help="Fraction of uniform play in opponent opening reaches during CFR")
    p.add_argument("--turn-bets", type=int, nargs="+", help="Turn sizes for a simplified search only, in percent pot")
    p.add_argument("--river-bets", type=int, nargs="+", help="River sizes for a simplified search only, in percent pot")
    p.add_argument("--line", default="100-srp")
    p.add_argument("--board", default="AsKd7c")
    p.add_argument("--tree", type=Path, help="JSON file overriding the target flop, turn or river menu for a new game")
    p.add_argument("--parent", type=Path)
    p.add_argument("--path", help="Street transition from parent, e.g. 'x b150 c /8s'")
    p.add_argument("--node", help="Judge the existing policy below this same-street history")
    p.add_argument("--judge", choices=["native","paired","bounds","iso","lazy","paired-iso","profile"])
    p.add_argument("--reference-target", type=float, help="Native paired stopping target in %% pot (default 0.01)")
    p.add_argument("--lock-target", type=float, help="Native paired locked value width in %% pot (default 0.02)")
    p.add_argument("--reference", type=Path, help="Reuse a completed screen.py reference and its later-street regrets")
    p.add_argument("--direct", action="store_true", help="Re-solve per hand from an ungrouped reference, keeping all regrets")
    p.add_argument("--regret-scale", type=float, default=1.0, help="Scale the reference's later regrets and counts")
    p.add_argument("--iters", type=int, help="Offline update cap per solve (2,000 for paired, otherwise 400)")
    a = p.parse_args()
    if a.iters is None:
        a.iters = 2000 if a.judge == "paired" else 400
    if a.threads is None:
        a.threads = 4 if a.method == "devin" else 8
    if a.seconds is None:
        a.seconds = 4.1 if a.method == "devin" else 4.2
    if not a.method and not a.judge:
        p.error("Choose --method for a new solve or --judge for an existing solve")
    if a.packed and a.method != "profile" and not (a.direct and a.method is None):
        p.error("--packed requires --method profile or a new --direct lock on a saved policy")
    if a.grouped and (a.method != "profile" or a.packed or a.parent):
        p.error("--grouped requires --method profile on the flop, without --packed")
    if a.refine and (not a.grouped or a.refine < 0):
        p.error("--refine requires --grouped and a positive step count")
    if a.calibrated and a.method not in ("forest","transfer"):
        p.error("--calibrated requires --method forest or transfer")
    if a.beta is not None and a.method not in DCFR:
        p.error("--beta applies only to a new DCFR search")
    if (a.select_leads or a.shift_to_calls or a.merge_below or a.split_later or a.river_raise or a.seed_weight != 1) and not a.method:
        p.error("Search settings require a new solve with --method")
    if a.judge == "profile" and a.method not in (None, "profile"):
        p.error("Only --method profile saves all later strategies for direct best responses")
    if a.tree and (not a.method or a.parent):
        p.error("--tree starts a new flop game. Judges and later streets inherit the saved tree")
    if a.steps is not None and (a.steps < 1 or a.method not in DCFR):
        p.error("--steps requires a positive DCFR search cap")
    if a.profile_target is not None and (not a.parent or a.method!="profile" or not 0<a.profile_target<math.inf):
        p.error("--profile-target requires --method profile, a parent and a positive percentage")
    if bool(a.parent) != bool(a.path) or a.parent and a.method not in ("exact", "precise", "explore", "control", "robust", "profile"):
        p.error("Use --parent together with --path and a turn or river method")
    if a.reference and a.judge != "paired-iso":
        p.error("--reference requires --judge paired-iso")
    for target in (a.reference_target, a.lock_target):
        if target is not None and (a.judge != "paired" or not 0 < target < math.inf):
            p.error("Stopping targets require --judge paired and positive percentages")
    if a.direct and not a.reference:
        p.error("--direct requires an ungrouped --reference")
    if a.regret_scale != 1.0 and (not a.reference or not 0 <= a.regret_scale <= 1.0):
        p.error("--regret-scale requires --reference and a number from zero to one")
    if a.node and a.judge != "native":
        p.error("--node needs the native judge")
    if not 1 <= a.threads <= 64 or not (0 < a.seconds < 5 or a.steps and a.seconds == 0) or a.iters < 1:
        p.error("Invalid threads, seconds or iteration cap")
    d = a.directory
    if a.method:
        try:
            tree = read_tree(a.tree) if a.tree else None
        except (OSError, ValueError) as error:
            p.error(f"--tree {error}")
        game = child_game(a.parent, a.path) if a.parent else flop(a.line, a.board, tree)
        solve(d, game, a.method, a.threads, a.seconds, a.steps or 10000, batch=a.batch, factor=a.factor,
              river_rate=a.river_rate, rivers=a.rivers, checkdown=a.checkdown, gamma=a.gamma,
              variance_seed=a.variance_seed, forecast_at=a.forecast_at, turn_bets=a.turn_bets, river_bets=a.river_bets,
              opponent_mix=a.opponent_mix, packed=a.packed, beta=a.beta, split_later=a.split_later,
              river_raise=a.river_raise, seed_weight=a.seed_weight, grouped=a.grouped,
              calibrated=a.calibrated, refine=a.refine, merge_below=a.merge_below,
              select_leads=a.select_leads, shift_to_calls=a.shift_to_calls, profile_target=a.profile_target)
        if a.parent:
            write(d/"source.json", dict(parent=a.parent.name, path=a.path,
                  inputs=read(a.parent/"candidate.json")["inputs"]))
    if a.judge == "profile":
        result = profile_score(d, a.threads)
        print("Direct best-response gains (% pot, OOP and IP)", result["gains_pct"])
        print(f'Full-strategy exploitability {result["exploitability_pct"]:.6f}% pot')
        return
    if a.judge in ("bounds", "iso", "lazy", "paired-iso"):
        bounds(d, a.iters, a.threads, a.judge, a.reference, a.regret_scale, direct=a.direct,
               packed=a.packed and a.method is None)
    elif a.judge:
        native(d, a.iters, a.threads, a.judge == "paired", a.node,
               reference_target=a.reference_target or REFERENCE_PCT, lock_target=a.lock_target or 2*REFERENCE_PCT)
    if not a.node:
        result = read(d/"result.json") if (d/"result.json").exists() else None
        candidate = read(d/"candidate.json")
        if result and "paired_policy_losses" in result:
            intervals = seat_intervals(d, result)
            expl, widths = judge_precision(d, result)
            print(f"Unrestricted reference exploitability {expl:.7f}% pot, NashConv {2*expl:.7f}% pot")
            print("Locked value interval widths (% pot, OOP and IP)", widths)
            if expl > REFERENCE_PCT:
                print(f"Diagnostic EV losses only. The reference exceeds {REFERENCE_PCT}% exploitability.")
            print("Per-seat re-solve bounds (% pot, OOP and IP)", intervals)
            print("Paired test", paired_verdict(candidate, result, intervals)
                  if expl <= REFERENCE_PCT else "needs tighter reference")
        print("Two-seat mean", verdict(candidate, result))


if __name__ == "__main__":
    main()
