"""python -m unittest from app/. Solver checks are skipped when the engine is not built."""
import io
import json
import unittest
from unittest import mock

import numpy as np

import time

from server import categories, config, policy, presets, report, solver
from server.hands import GRID, HANDS, LABELS, parse_board
from server.policy import Solve, compatible_mass

BUILT = (config.ENGINE / "build/fast30/nlhe/fullcfr/build/fullcfr").is_file() and config.EV_TOOL.is_file()
SPOT = dict(board="AsKd7c2c9d", pot=2000, stack=9000, seconds=1.0,
            ranges=[{"AA": 1, "KK": 1, "AKs": 0.5, "QJs": 1, "T9s": 1, "76s": 1, "55": 1},
                    {"77": 1, "AQs": 1, "KQs": 1, "JTs": 1, "98s": 1, "QQ": 0.5, "A5s": 1}])


class Validation(unittest.TestCase):
    def test_grid(self):
        self.assertEqual((len(GRID), len(set(GRID)), len(HANDS)), (169, 169, 1326))
        self.assertEqual((GRID[0], GRID[1], GRID[13], GRID[168]), ("AA", "AKs", "AKo", "22"))
        self.assertEqual(len(set(LABELS)), 1326)

    def test_categories(self):
        def of(board, hand):
            made, draws = categories.classify(board)
            i = LABELS.index(hand)
            return categories.MADE[made[i]], categories.DRAWS[draws[i]]
        for board, hand, expected in [
                ("AsKd7c", "AhAd", ("Set", "No draw")), ("AsKd7c", "AhQh", ("Top pair", "No draw")),
                ("AsKd7c", "KhQh", ("Middle pair", "No draw")), ("AsKd7c", "Kh7h", ("Two pair", "No draw")),
                ("AsKd7c", "QhJh", ("No made hand", "Gutshot")), ("AsKd7c", "QsJs", ("No made hand", "Gutshot")),
                ("Th5h7h", "AhKh", ("Flush", "No draw")), ("Th5h7h", "9s8s", ("No made hand", "Open-ended")),
                ("Th5h7h", "9h8s", ("No made hand", "Combo draw")), ("Th5h7h", "AhKs", ("Ace high", "Flush draw")),
                ("Th5h7h", "JsJd", ("Overpair", "No draw")), ("Th5h2c", "AsKs", ("Ace high", "No draw")),
                ("Ts5s2c", "AsKs", ("Ace high", "Flush draw")), ("Ts5h2c", "AsKs", ("Ace high", "Backdoor flush")),
                ("7s7d2c", "Ah7h", ("Trips", "No draw")), ("7s7d2c", "2h2d", ("Full house", "No draw")),
                ("9s8d7c", "JhTh", ("Straight", "No draw")), ("9s8d7c2h", "JhTh", ("Straight", "No draw")),
                ("AsAd7c7d2c", "KhQh", ("No made hand", "No draw")), ("AsAd7c7d2c", "Ah3h", ("Full house", "No draw")),
                ("KsQsJsTs2d", "AhKh", ("Straight", "No draw")), ("KsQsJsTs2d", "As3h", ("Quads or better", "No draw")),
                ("9s8s7s6s5s", "AhAd", ("Ace high", "No draw")), ("9s8s7s6s5s", "Ts2h", ("Quads or better", "No draw"))]:
            self.assertEqual(of(board, hand), expected, (board, hand))
        made, draws = categories.classify("AsKd7c")
        self.assertEqual((made[LABELS.index("AsAh")], sum(1 for m in made if m >= 0)), (-1, 1176))

    def test_board(self):
        self.assertEqual(len(parse_board("AsKd7c")), 3)
        for bad in ("AsKd", "AsAsKd", "AsKd7x", "AsKd7c2c9d8h", None):
            with self.assertRaises(ValueError):
                parse_board(bad)

    def test_query(self):
        q = solver.query_of(SPOT)
        self.assertEqual((q["root"]["street"], q["root"]["pot_start"], q["root"]["stack"]), ("river", 2000, [9000, 9000]))
        self.assertEqual(q["abstraction"]["river"]["bet_sizes"], presets.DEFAULT_TREE["river"]["bet_sizes"])
        for change in (dict(pot=0), dict(pot=1.5), dict(stack="100"), dict(ranges=[{}, {"AA": 1}]),
                       dict(ranges=[{"AA": 2}, {"KK": 1}]), dict(ranges=[{"AKx": 1}, {"KK": 1}]),
                       dict(tree=dict(flop=dict(bet_sizes=[0]))), dict(tree=dict(flop=dict(bogus=1)))):
            with self.assertRaises(solver.SolveError, msg=change):
                solver.query_of({**SPOT, **change})
        self.assertEqual(solver.limit_of(60, None), dict(seconds=60.0))
        self.assertEqual(solver.limit_of(60, 250), dict(iterations=250))
        for bad in ((0, None), (1e9, None), ("x", None), (5, 0), (5, 2.5), (5, "9"), (5, True)):
            with self.assertRaises(solver.SolveError):
                solver.limit_of(*bad)
        with self.assertRaises(solver.SolveError):
            solver.directory("../../etc/passwd")

    def test_mode(self):
        wide = solver.query_of({**SPOT, "board": "AsKd7c", "ranges": [{h: 1 for h in GRID}] * 2})
        narrow = solver.query_of({**SPOT, "board": "AsKd7c"})
        self.assertFalse(solver.wants_full(wide))
        self.assertTrue(solver.wants_full(narrow))
        self.assertTrue(solver.wants_full(solver.query_of(SPOT)))

    def test_presets(self):
        items = presets.load()
        self.assertGreater(len(items), 10)
        for p in items:
            solver.query_of(dict(board="AsKd7c", pot=p["pot"], stack=p["stack"], ranges=p["ranges"]))


@unittest.skipUnless(BUILT, "solver not built")
class Solving(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.id, _ = solver.solve(SPOT)
        cls.solve = Solve(solver.directory(cls.id))

    def test_cache(self):
        self.assertEqual(solver.solve(SPOT), (self.id, True))

    def test_view(self):
        v = self.solve.view("")
        self.assertTrue(v["has_ev"])
        self.assertAlmostEqual(sum(a["freq"] for a in v["actions"]), 1, places=3)
        self.assertEqual(len(v["grids"][0]), 169)
        for c in v["combos"]:
            self.assertAlmostEqual(sum(c["strategy"]), 1, places=2)
            self.assertAlmostEqual(c["ev"], sum(p * e for p, e in zip(c["strategy"], c["action_ev"])), delta=0.6)

    def test_ev_matches_engine(self):
        judged = solver.judge(solver.directory(self.id))
        v = self.solve.view("")
        self.assertAlmostEqual(v["summary"][0]["ev"], judged["ev"][0], delta=1)
        self.assertAlmostEqual(judged["ev"][0] + judged["ev"][1], SPOT["pot"], delta=1)
        self.assertLess(judged["exploitability_pct"], 1)

    def test_navigation_and_export(self):
        v = self.solve.view("")
        step = next(a for a in v["actions"] if a["next"]["type"] == "node")
        child = self.solve.view(step["next"]["path"])
        self.assertEqual(child["player"], 1)
        with self.assertRaises((KeyError, ValueError)):
            self.solve.view("b1")
        rows = self.solve.csv("").splitlines()
        self.assertEqual(rows[0].split(",")[:4], ["hand", "class", "weight", "equity"])
        self.assertEqual(len(rows) - 1, len(v["combos"]))
        out = json.loads(json.dumps(self.solve.export()))
        self.assertEqual(set(out["nodes"][0]["ev"]), set(out["nodes"][0]["strategy"]))

    def test_flop_values(self):
        """A flop-only solve prices its actions against fixed later play, at every flop decision."""
        with mock.patch.object(solver, "FULL_FLOP_PAIRS", 0):   # as for wide ranges: this street only
            fid, _ = solver.solve(dict(SPOT, board="AsKd7c", seconds=2.0))
        s = Solve(solver.directory(fid))
        self.assertEqual(s.method["method"] == "profile", False)
        root = s.view("")
        after = s.view(root["actions"][0]["next"]["path"])
        self.assertTrue(root["has_ev"] and after["has_ev"])
        other = json.loads((s.dir / "ev.json").read_text())["ip"]["ev_chips"]
        self.assertAlmostEqual(root["summary"][0]["ev"] + other, root["pot"], delta=root["pot"] * 1e-3)
        self.assertIn("flop_gain_pct", solver.judge(s.dir))

    def test_deal(self):
        flop = dict(SPOT, board="AsKd7c", seconds=2.0)
        fid, _ = solver.solve(flop)
        s = Solve(solver.directory(fid))
        first = s.view("")["actions"][0]
        path = next(a["next"]["path"] for a in s.view(first["next"]["path"])["actions"] if a["next"]["type"] == "deal")
        with self.assertRaises(solver.SolveError):
            solver.deal(fid, path, "As", 1.0)
        tid, _ = solver.deal(fid, path, "2c", 1.0)
        turn = Solve(solver.directory(tid))
        self.assertEqual((turn.street, turn.board), ("turn", "AsKd7c2c"))
        self.assertTrue(turn.view("")["has_ev"])

    def test_progress(self):
        """The iteration count can be read while a solve runs, a later street takes its own stop setting, and
        nothing is left behind once the solve ends."""
        import threading
        flop = dict(SPOT, board="AsKd7c", seconds=2.0)
        fid, _ = solver.solve(flop)
        s = Solve(solver.directory(fid))
        path = next(a["next"]["path"] for a in s.view(s.view("")["actions"][0]["next"]["path"])["actions"] if a["next"]["type"] == "deal")
        seen, out = [], {}
        for work in (lambda: solver.solve(dict(flop, fresh=True)), lambda: solver.deal(fid, path, "2c", None, True, 3000)):
            worker = threading.Thread(target=lambda: out.update(id=work()[0]))
            worker.start()
            counts = []
            while worker.is_alive():
                counts.append(solver.progress())
                time.sleep(0.02)
            seen.append([c for c in counts if c is not None])
            self.assertIsNone(solver.progress())
        for counts in seen:
            self.assertTrue(counts and counts == sorted(counts) and counts[0] < counts[-1], counts[:20])
        turn = Solve(solver.directory(out["id"]))
        self.assertEqual((turn.info["iterations"], turn.method["iterations"]), (3000, 3000))
        self.assertLessEqual(seen[1][-1], 3000)

    def test_lock(self):
        """A locked decision keeps the given strategy, the rest is solved around it and judged with it held."""
        base = self.solve.view("")
        k = len(base["actions"])
        bet = [0.] * k
        bet[1] = 1.
        for bad in ({"x x x": {"AA": bet}}, {"": {"AA": bet[:-1]}}, {"": {"AA": [0.] * k}}, {"": {"ZZ": bet}},
                    {"": {"AA": [-1.] + bet[1:]}}):
            with self.assertRaises(solver.SolveError):
                solver.lock(self.id, bad, [], 1.0)
        lid, cached = solver.lock(self.id, {"": {"AA": bet, "KsKh": [1.] + [0.] * (k - 1)}}, [], 1.0, fresh=True)
        self.assertFalse(cached)
        self.assertEqual(solver.lock(self.id, {"": {"AA": bet, "KsKh": [1.] + [0.] * (k - 1)}}, [], 1.0), (lid, True))
        self.assertNotEqual(solver.lock(self.id, {"": {"AA": [1.] + [0.] * (k - 1)}}, [], 1.0)[0], lid)
        s = Solve(solver.directory(lid))
        v = s.view("")
        self.assertTrue(v["locked"] and s.locks == {""})
        for c in v["combos"]:
            old = next(x for x in base["combos"] if x["hand"] == c["hand"])["strategy"]
            want = bet if GRID[c["cls"]] == "AA" else [1.] + [0.] * (k - 1) if c["hand"] == "KsKh" else old
            np.testing.assert_allclose(c["strategy"], want, atol=2e-3)
        reply = s.view(v["actions"][1]["next"]["path"])
        self.assertFalse(reply["locked"])
        self.assertAlmostEqual(sum(a["freq"] for a in reply["actions"]), 1, places=3)
        judged = solver.judge(s.dir)
        self.assertAlmostEqual(v["summary"][0]["ev"], judged["ev"][0], delta=1)
        self.assertLess(judged["gains_pct"][1], 1)
        # A second lock keeps the first; clearing both gives the unlocked solve back.
        path = v["actions"][1]["next"]["path"]
        fold = [1.] + [0.] * (len(reply["actions"]) - 1)
        both, _ = solver.lock(lid, {path: {"77": fold}}, [], 1.0)
        self.assertEqual(Solve(solver.directory(both)).locks, {"", path})
        self.assertEqual(solver.lock(both, {}, ["", path], 1.0)[0], self.id)

    def test_flop_lock(self):
        with mock.patch.object(solver, "FULL_FLOP_PAIRS", 0):   # as for wide ranges: this street only
            fid, _ = solver.solve(dict(SPOT, board="AsKd7c", seconds=2.0))
        base = Solve(solver.directory(fid)).view("")
        k = len(base["actions"])
        bet = [0.] * (k - 1) + [1.]
        lid, _ = solver.lock(fid, {"": {c["hand"]: bet for c in base["combos"]}}, [], 2.0, fresh=True)
        s = Solve(solver.directory(lid))
        v = s.view("")
        self.assertAlmostEqual(v["actions"][-1]["freq"], 1, places=3)
        self.assertIsNone(v["actions"][0]["ev"])
        self.assertLess(v["summary"][0]["ev"], base["summary"][0]["ev"] + 1)
        self.assertTrue(s.view(v["actions"][-1]["next"]["path"])["has_ev"])
        self.assertIn("flop_gain_pct", solver.judge(s.dir))

    @unittest.skipUnless((config.ENGINE / "build/r315/nlhe/fullcfr/build/fullcfr").is_file(), "R315 is not built")
    def test_wide_single_raised(self):
        """A wide single-raised flop goes to R315, and a fixed iteration count gives the same strategy every run
        (the exact bytes depend on the compiler and the maths library, so no reference digest is checked)."""
        import hashlib
        from pathlib import Path
        game = json.loads((Path(__file__).parent / "srp-CO-300.json").read_text())   # 100bb single-raised benchmark tree
        r = game["root"]
        spot = dict(board=r["board"], pot=r["pot_start"], stack=r["stack"][0], ranges=game["ranges"])
        sid, _ = solver.solve(dict(spot, iterations=32, fresh=True))
        s = policy.Solve(solver.directory(sid))
        self.assertEqual(s.method["method"], "r315")
        first = hashlib.sha256((s.dir / "policy.bin").read_bytes()).hexdigest()
        sid, _ = solver.solve(dict(spot, iterations=32, fresh=True))
        s = policy.Solve(solver.directory(sid))
        self.assertEqual(hashlib.sha256((s.dir / "policy.bin").read_bytes()).hexdigest(), first)
        view = s.view("")
        self.assertFalse(view["has_ev"])
        self.assertAlmostEqual(sum(a["freq"] for a in view["actions"]), 1, places=3)
        inner = s.view(view["actions"][-1]["next"]["path"])
        self.assertAlmostEqual(sum(a["freq"] for a in inner["actions"]), 1, places=3)
        tid, _ = solver.deal(sid, "x x", "2c", 4.0)
        self.assertTrue(policy.Solve(solver.directory(tid)).view("")["has_ev"])

    def test_analysis(self):
        """The server, not the page, works out groups, filtered totals, curves, strip and range text."""
        s = Solve(solver.directory(self.id))
        plain = s.view("")
        a, p = plain["analysis"], plain["player"]
        self.assertIsNone(a["filter"])
        self.assertTrue(all(c["on"] for c in plain["combos"]))
        weight = sum(c["weight"] for c in plain["combos"])
        for group in a["groups"]:
            self.assertAlmostEqual(sum(r["seats"][p]["w"] for r in group["rows"]), weight, places=2)
            self.assertAlmostEqual(sum(r["seats"][p]["share"] for r in group["rows"]), 1, places=2)
        self.assertEqual((len(a["cells"][0]), len(a["cells"][1]), len(a["action_text"])), (169, 169, len(plain["actions"])))
        self.assertAlmostEqual(sum(x[1] for x in a["strip"]), 1, places=3)
        self.assertEqual(len(a["curves"]), 2)
        row = max(a["groups"][1]["rows"], key=lambda r: r["seats"][p]["w"])
        cut = s.view("", [row["key"]])
        chosen, on = cut["analysis"]["filter"], [c for c in cut["combos"] if c["on"]]
        w = sum(c["weight"] for c in on)
        self.assertEqual((chosen["keys"], chosen["text"]), ([row["key"]], row["label"].lower()))
        self.assertAlmostEqual(chosen["w"], w, places=2)
        self.assertAlmostEqual(chosen["w"], row["seats"][p]["w"], places=2)
        for k, x in enumerate(chosen["mix"]):
            self.assertAlmostEqual(x, sum(c["weight"] * c["strategy"][k] for c in on) / w, places=3)
        self.assertAlmostEqual(chosen["ev"], sum(c["weight"] * c["ev"] for c in on) / w, delta=0.5)
        self.assertTrue(cut["analysis"]["range_text"][p])
        self.assertLess(len(cut["analysis"]["range_text"][p]), len(a["range_text"][p]) + 1)

    def test_report(self):
        """Every card that can come is solved once per suit class; only the rows are kept."""
        same = report.orbits("AsKs7s")
        self.assertEqual((len(same), len(set(same.values()))), (49, 10 + 13))
        self.assertEqual(len(set(report.orbits("Ks7h2d").values())), 49)
        with self.assertRaises(solver.SolveError):
            report.report(self.id, "x x", 1.0)
        tid, _ = solver.deal(solver.solve(dict(SPOT, board="AsKd7c", seconds=2.0))[0], "x x", "2c", 1.0)
        before = {p.name for p in (config.DATA / "solves").iterdir()}
        out = report.report(tid, "x x", 0.5)
        while out["running"]:
            time.sleep(0.2)
            out = report.report(tid, "x x", 0.5, start=False)
        self.assertEqual((out["done"], out["total"], len(out["cards"]), out["street"]), (out["total"], out["total"], 48, "river"))
        self.assertNotIn("2c", [c["card"] for c in out["cards"]])
        for c in out["cards"]:
            self.assertNotIn("error", c)
            self.assertAlmostEqual(sum(a["freq"] for a in c["actions"]), 1, places=3)
            self.assertAlmostEqual(sum(c["equity"]), 1, delta=0.02)
            self.assertAlmostEqual(sum(c["ev"]), SPOT["pot"], delta=1)
        m = out["metrics"]["equity"][0]
        values = [c["equity"][0] for c in out["cards"]]
        self.assertAlmostEqual(m["mean"], sum(values) / len(values), places=3)
        self.assertEqual((m["high"], m["low"], m["highest"][0]["value"]), (max(values), min(values), max(values)))
        self.assertEqual({p.name for p in (config.DATA / "solves").iterdir()}, before)
        report.JOBS.clear()
        again = report.report(tid, "x x", 0.5, start=False)
        self.assertEqual((again["running"], again["done"]), (False, out["total"]))


if __name__ == "__main__":
    unittest.main()
