"""Read a delivered strategy and describe any decision of its street."""
import json
import subprocess

import numpy as np

from .config import EQUITY_TOOL, EV_TOOL
from . import categories
from .hands import CLASS_OF, GRID, HAND_CARDS, HANDS, LABELS

N = len(LABELS)
STREETS = {6: "flop", 8: "turn", 10: "river"}
CLASS_INDEX = np.array(CLASS_OF)
CARD_A = np.array([a for a, _ in HAND_CARDS])
CARD_B = np.array([b for _, b in HAND_CARDS])


def compatible_mass(reach):
    """For each hand, the opponent reach that shares no card with it."""
    per_card = np.zeros(52)
    np.add.at(per_card, CARD_A, reach)
    np.add.at(per_card, CARD_B, reach)
    return reach.sum() - per_card[CARD_A] - per_card[CARD_B] + reach


def equities(board, reach):
    data = np.concatenate(reach).astype("<f4").tobytes()
    out = subprocess.run([str(EQUITY_TOOL), board], input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4").reshape(2, N).astype(float)


def slot(hand):
    """Position of a hand in the engine's 91 x 16 flop layout."""
    a, b = HAND_CARDS[hand]
    return 16 * ((b // 4) * (b // 4 + 1) // 2 + a // 4) + (a % 4) * 4 + b % 4


SLOTS = np.array([slot(h) for h in range(len(HANDS))])


EQ_EDGES = (0.85, 0.7, 0.5, 0.25)
EQ_LABELS = ["85%+", "70 to 85%", "50 to 70%", "25 to 50%", "Under 25%"]


class Solve:
    def __init__(self, directory):
        self.dir = directory
        self.game = json.loads((directory / "game.json").read_text())
        meta = json.loads((directory / "policy.json").read_text())
        self.root = self.game["root"]
        self.board = self.root["board"]
        self.street = STREETS[len(self.board)]
        self.all_nodes = meta["nodes"]
        self.nodes = {h: n for n in meta["nodes"] for b, h in [n["key"].split("|", 1)] if b == self.board}
        self.data = np.memmap(directory / "policy.bin", dtype="<f4", mode="r")
        self.ranges = [np.array(side, dtype=float) * self.available() for side in self.game["ranges"]]
        self.info = json.loads((directory / "app.json").read_text())
        self.method = json.loads((directory / "candidate.json").read_text())
        self._equity = {}
        file = directory / "app-locks.npz"
        self.locks = set(json.loads(str(np.load(file)["lines"]))) if file.is_file() else set()
        self.values = self.action_values()
        self.categories = categories.classify(self.board)

    def action_values(self):
        """Chips won per action and hand at every decision, summed over the opponent's reach. None when later play is unknown."""
        cache = self.dir / "app-ev.npy"
        order = list(self.nodes)
        if cache.is_file():
            flat = np.load(cache)
        else:
            if (self.dir / "average.state").is_file():
                flat = self.exit_values()
            elif (self.dir / "ev-nodes.bin").is_file():
                flat = self.flop_values()
            else:
                flat = self.native_values()
            np.save(cache, flat if flat is not None else np.zeros(0, dtype="<f4"))
        if flat is None or not flat.size:
            return None
        out, pos = {}, 0
        for path in order:
            k = len(self.nodes[path]["actions"])
            out[path] = flat[pos:pos + k * N].reshape(k, N).astype(float)
            pos += k * N
        return out

    def native_values(self):
        r = self.root
        lines = [" ".join(map(str, [self.board, r["pot_start"], *r["commit"], *r["stack"]]))]
        for n in self.all_nodes:
            board, hist = n["key"].split("|", 1)
            lines.append("\t".join([str(n["player"]), str(n["offset"]), " ".join(n["actions"]), board, hist]))
        spec = self.dir / "app-ev.spec"
        spec.write_text("\n".join(lines) + "\n")
        data = np.array(self.game["ranges"], dtype="<f4").tobytes()
        done = subprocess.run([str(EV_TOOL), str(spec), str(self.dir / "policy.bin")], input=data, capture_output=True)
        spec.unlink()
        if done.returncode:
            return None
        return np.frombuffer(done.stdout, dtype="<f4")[2 * N:]

    def flop_values(self):
        """A flop-only solve: the engine prices each flop action against its final turn and river play."""
        ns = 91 * 16
        raw = np.fromfile(self.dir / "ev-nodes.bin", dtype="<f4")
        prior = np.fromfile(self.dir / "ev.bin", dtype="<f4")
        if prior.size < 8 * ns:
            return None
        found, pos = {}, 0

        def visit(path, p):
            # The engine writes a seat's decisions as it leaves them, one seat after the other.
            nonlocal pos
            node = self.nodes.get(path)
            if node is None:
                return
            for a in node["actions"]:
                visit((path + " " + a).strip(), p)
            if node["player"] != p:
                return
            k = len(node["actions"])
            head = raw[pos:pos + 2].view("<i4")
            if head.size != 2 or head[0] != p or head[1] != k or raw.size < pos + 2 + k * ns:
                raise ValueError
            # The engine rescales each side. Convert to this app's range units.
            scaled = prior[4 * (1 - p) * ns:(4 * (1 - p) + 1) * ns][SLOTS].astype(float)
            ratio = self.ranges[1 - p].sum() / scaled.sum()
            found[path] = raw[pos + 2:pos + 2 + k * ns].reshape(k, ns)[:, SLOTS] * ratio
            pos += 2 + k * ns

        try:
            for p in (0, 1):
                visit("", p)
        except ValueError:
            return None
        if pos != raw.size or len(found) != len(self.nodes):
            return None
        return np.concatenate([found[path].ravel() for path in self.nodes]).astype("<f4")

    def exit_values(self):
        """Flop solves keep later streets in the engine's own format. Its judge writes the value at each flop exit."""
        files = [self.dir / f"exit.0.{p}.0" for p in (0, 1)]
        if not all(f.is_file() for f in files):
            return None
        raw = [np.fromfile(f, dtype="<f4") for f in files]
        ns = 91 * 16
        # Each file: the seat's range, a double, then one row per exit in depth-first order.
        scaled = [x[:ns][SLOTS].astype(float) for x in raw]
        exits = [x[ns + 2:].reshape(-1, ns)[:, SLOTS].astype(float) for x in raw]
        found = {}
        for p in (0, 1):
            pos = 0

            def value(path):
                nonlocal pos
                node = self.nodes.get(path)
                if node is None:
                    pos += 1
                    return exits[p][pos - 1]
                rows = np.array([value((path + " " + a).strip()) for a in node["actions"]])
                if node["player"] != p:
                    return rows.sum(0)
                found[path] = rows
                return (rows * self.probs(path)).sum(0)

            value("")
            if pos != len(exits[p]):
                return None
        # The engine rescales each side. Convert to this app's range units.
        ratio = [self.ranges[q].sum() / scaled[q].sum() for q in (0, 1)]
        return np.concatenate([(found[path] * ratio[1 - self.nodes[path]["player"]]).ravel()
                               for path in self.nodes]).astype("<f4")

    def probs(self, path):
        node = self.nodes[path]
        k = len(node["actions"])
        return self.data[node["offset"]:node["offset"] + k * N].reshape(k, N).astype(float)

    def walk(self, path):
        """State and both reaches after the given same-street actions."""
        r = self.root
        state = dict(pot_start=r["pot_start"], commit=list(r["commit"]), stack=list(r["stack"]), to_act=r["to_act"])
        reach = [side.copy() for side in self.ranges]
        cur, steps = "", []
        for token in path.split():
            node = self.nodes.get(cur)
            if node is None or token not in node["actions"]:
                raise KeyError(f"No action {token} after '{cur}'")
            p = node["player"]
            info = describe(token, state, p)
            reach[p] = reach[p] * self.probs(cur)[node["actions"].index(token)]
            apply(token, state, p)
            steps.append(dict(player=p, code=token, label=info["label"]))
            cur = (cur + " " + token).strip()
        return cur, state, reach, steps

    def outcome(self, path, token, state, player):
        child = (path + " " + token).strip()
        if child in self.nodes:
            return dict(type="node", path=child)
        if token == "f":
            return dict(type="fold")
        after = dict(state, commit=list(state["commit"]), stack=list(state["stack"]))
        apply(token, after, player)
        if min(after["stack"]) == 0:
            return dict(type="allin")
        if self.street == "river":
            return dict(type="showdown")
        return dict(type="deal", path=child, street="turn" if self.street == "flop" else "river")

    def equity(self, path, reach):
        if path not in self._equity:
            self._equity[path] = equities(self.board, reach)
        return self._equity[path]

    def analysis(self, p, reach, eq, probs, hand_ev, filters):
        """Everything the page shows beyond the raw strategy: groups, filtered totals, curves and range text."""
        made, draws = (np.asarray(x) for x in self.categories)
        bucket = np.searchsorted(-np.array(EQ_EDGES), -np.asarray(eq), side="right")  # [seat][hand]
        kinds = [("eq", "Equity against the other range", EQ_LABELS), ("made", "Made hands", categories.MADE),
                 ("draw", "Draws", categories.DRAWS if len(self.board) < 10 else [])]
        of = lambda kind, q: bucket[q] if kind == "eq" else made if kind == "made" else draws
        wanted = {}
        for f in filters:
            kind, _, i = f.partition(":")
            if kind not in ("eq", "made", "draw") or not i.isdigit():
                raise ValueError("A filter is eq:N, made:N or draw:N")
            wanted.setdefault(kind, set()).add(int(i))
        live = [reach[q] > 1e-6 for q in (0, 1)]
        on = [live[q] & np.logical_and.reduce([np.isin(of(k, q), sorted(v)) for k, v in wanted.items()] or [True]) for q in (0, 1)]

        def total(q, mask):
            w = reach[q] * mask
            s = float(w.sum())
            out = dict(w=round(s, 3), eq=round(float((w * eq[q]).sum() / s), 4) if s > 0 else None)
            if q == p and s > 0:
                out["mix"] = [round(float(x), 4) for x in (probs * w).sum(1) / s]
                if hand_ev is not None:
                    out["ev"] = round(float((w * hand_ev).sum() / s), 2)
            return out

        whole = [total(q, live[q]) for q in (0, 1)]
        groups = []
        for kind, title, labels in kinds:
            rows = []
            for i, label in enumerate(labels):
                seats = [total(q, live[q] & (of(kind, q) == i)) for q in (0, 1)]
                for q in (0, 1):
                    seats[q]["share"] = round(seats[q]["w"] / whole[q]["w"], 4) if whole[q]["w"] else 0.
                if seats[0]["w"] > 0.0005 or seats[1]["w"] > 0.0005:
                    rows.append(dict(key=f"{kind}:{i}", label=label, picked=i in wanted.get(kind, ()), seats=seats))
            if rows:
                groups.append(dict(kind=kind, title=title, rows=rows, top=max(0.01, *(s["share"] for r in rows for s in r["seats"]))))
        cells = []
        for q in (0, 1):
            w = reach[q] * on[q]
            ws = np.bincount(CLASS_INDEX, w, 169)
            es = np.bincount(CLASS_INDEX, w * eq[q], 169)
            safe = np.where(ws > 0, ws, 1)
            col = [dict(w=round(float(ws[c]), 4), eq=round(float(es[c] / safe[c]), 4) if ws[c] > 0 else None) for c in range(169)]
            if q == p:
                mix = np.stack([np.bincount(CLASS_INDEX, w * row, 169) for row in probs]) / safe
                ev = np.bincount(CLASS_INDEX, w * hand_ev, 169) / safe if hand_ev is not None else None
                for c in range(169):
                    if ws[c] > 0:
                        col[c]["mix"] = [round(float(x), 4) for x in mix[:, c]]
                        if ev is not None:
                            col[c]["ev"] = round(float(ev[c]), 2)
            cells.append(col)
        evs = [c["ev"] for c in cells[p] if c.get("ev") is not None and c["w"] > 0]
        curves, strip = [], []
        for q in (0, 1):
            idx = np.nonzero(live[q])[0]
            idx = idx[np.argsort(eq[q][idx], kind="stable")]
            w = reach[q][idx]
            mid = (np.cumsum(w) - w / 2) / w.sum() if len(idx) else w
            curves.append([[round(float(m), 4), round(float(eq[q][i]), 4), int(CLASS_INDEX[i])] for m, i in zip(mid, idx)])
            if q == p and len(idx):  # strongest first: start, width, equity, passes the filter, action mix
                start = 1 - np.cumsum(w) / w.sum()
                strip = [[round(float(s), 5), round(float(x / w.sum()), 5), round(float(eq[q][i]), 4), bool(on[q][i]),
                          [round(float(y), 4) for y in probs[:, i]]] for s, x, i in zip(start[::-1], w[::-1], idx[::-1])]
        available = np.bincount(CLASS_INDEX, self.available(), 169)

        def text(weights):
            by = np.bincount(CLASS_INDEX, weights, 169)
            parts = []
            for c in range(169):
                x = min(1., by[c] / available[c]) if available[c] else 0.
                if x >= 0.0005:
                    parts.append(GRID[c] if x > 0.9995 else f"{GRID[c]}:{round(float(x), 3):g}")
            return ",".join(parts)

        chosen = None
        if wanted:
            names = [("equity " if k == "eq" else "") + labels[i].lower()
                     for k, _, labels in kinds for i in sorted(wanted.get(k, ())) if i < len(labels)]
            chosen = dict(keys=sorted(filters), text=" + ".join(names), **total(p, on[p]))
        return dict(groups=groups, totals=whole, cells=cells, ev_range=[min(evs), max(evs)] if evs else None,
                    curves=curves, strip=strip, filter=chosen, passes=on,
                    range_text=[text(reach[q] * on[q]) for q in (0, 1)],
                    action_text=[text(reach[p] * on[p] * row) for row in probs])

    def view(self, path, filters=()):
        cur, state, reach, steps = self.walk(path)
        node = self.nodes.get(cur)
        if node is None:
            raise KeyError(f"'{cur}' is not a decision on this street")
        p = node["player"]
        probs = self.probs(cur)
        eq = self.equity(cur, reach)
        mass = [reach[q] * compatible_mass(reach[1 - q]) for q in (0, 1)]
        total = mass[p].sum()
        actions = []
        for i, token in enumerate(node["actions"]):
            info = describe(token, state, p)
            info.update(code=token, freq=float((mass[p] * probs[i]).sum() / total) if total else 0.,
                        next=self.outcome(cur, token, state, p))
            actions.append(info)
        ev = None
        if self.values is not None:
            opp = compatible_mass(reach[1 - p])
            ev = np.divide(self.values[cur], opp, out=np.zeros_like(probs), where=opp > 0)
            for i, info in enumerate(actions):
                # Whole range taking the action, so rarely used actions are not judged on a few hands.
                info["ev"] = round(float((mass[p] * ev[i]).sum() / total), 2) if total else None
        # A lock that never takes an action leaves the play after it unsolved, so that action has no price.
        unpriced = {i for i, info in enumerate(actions) if cur in self.locks and info["freq"] < 1e-4}
        for i in unpriced:
            actions[i]["ev"] = None
        hand_ev = (probs * ev).sum(0) if ev is not None else None
        grids = []
        for q in (0, 1):
            weight = np.bincount(CLASS_INDEX, reach[q], 169)
            live = np.bincount(CLASS_INDEX, reach[q] > 0, 169)
            available = np.bincount(CLASS_INDEX, self.available(), 169)
            eqsum = np.bincount(CLASS_INDEX, reach[q] * eq[q], 169)
            cells = []
            for c in range(169):
                cell = dict(hand=GRID[c], combos=round(float(weight[c]), 4),
                            weight=round(float(weight[c] / available[c]), 4) if available[c] else 0.,
                            equity=round(float(eqsum[c] / weight[c]), 4) if weight[c] else None)
                cells.append(cell)
            if q == p:
                for i in range(len(actions)):
                    part = np.bincount(CLASS_INDEX, reach[q] * probs[i], 169)
                    for c in range(169):
                        cells[c].setdefault("strategy", []).append(
                            round(float(part[c] / weight[c]), 4) if weight[c] else 0.)
                if hand_ev is not None:
                    total_ev = np.bincount(CLASS_INDEX, reach[q] * hand_ev, 169)
                    for c in range(169):
                        cells[c]["ev"] = round(float(total_ev[c] / weight[c]), 2) if weight[c] else None
            grids.append(cells)
        made, draws = self.categories
        extra = self.analysis(p, reach, eq, probs, hand_ev, tuple(filters))
        passes = extra.pop("passes")
        combos = [dict(hand=LABELS[i], cls=CLASS_OF[i], weight=round(float(reach[p][i]), 4), made=made[i], draw=draws[i], on=bool(passes[p][i]),
                       equity=round(float(eq[p][i]), 4), strategy=[round(float(x), 4) for x in probs[:, i]],
                       **(dict(ev=round(float(hand_ev[i]), 2), action_ev=[None if k in unpriced else round(float(x), 2) for k, x in enumerate(ev[:, i])])
                          if ev is not None else {}))
                  for i in np.nonzero(reach[p] > 1e-6)[0]]
        other = [dict(hand=LABELS[i], cls=CLASS_OF[i], weight=round(float(reach[1 - p][i]), 4), made=made[i], on=bool(passes[1 - p][i]),
                      draw=draws[i], equity=round(float(eq[1 - p][i]), 4))
                 for i in np.nonzero(reach[1 - p] > 1e-6)[0]]
        pot = state["pot_start"] + sum(state["commit"])
        summary = [dict(combos=round(float(reach[q].sum()), 2),
                        equity=round(float((mass[q] * eq[q]).sum() / mass[q].sum()), 4) if mass[q].sum() else None)
                   for q in (0, 1)]
        if hand_ev is not None and total:
            summary[p]["ev"] = round(float((mass[p] * hand_ev).sum() / total), 2)
        return dict(path=cur, street=self.street, board=self.board, player=p, pot=pot, commit=state["commit"],
                    stack=state["stack"], bb=self.root.get("bb", 100), history=steps, actions=actions,
                    grids=grids, combos=combos, other=other, summary=summary,
                    made=categories.MADE, draws=categories.DRAWS if len(self.board) < 10 else [], has_ev=ev is not None,
                    locked=cur in self.locks, analysis=extra)

    def available(self):
        cards = {self.board[i:i + 2] for i in range(0, len(self.board), 2)}
        return np.array([not (cards & {h[:2], h[2:]}) for h in LABELS], dtype=float)

    def export(self):
        """Whole-street strategy in a nested layout similar to other solvers' JSON dumps."""
        nodes = []
        for path, node in self.nodes.items():
            _, state, reach, _ = self.walk(path)
            p = node["player"]
            probs = self.probs(path)
            live = np.nonzero(reach[p] > 1e-6)[0]
            extra = {}
            if self.values is not None:
                opp = compatible_mass(reach[1 - p])
                ev = np.divide(self.values[path], opp, out=np.zeros_like(probs), where=opp > 0)
                extra["ev"] = {LABELS[i]: [round(float(x), 2) for x in ev[:, i]] for i in live}
            nodes.append(dict(**extra, 
                path=path, player=p, pot=state["pot_start"] + sum(state["commit"]), stack=state["stack"],
                actions=[dict(describe(t, state, p), code=t) for t in node["actions"]],
                strategy={LABELS[i]: [round(float(x), 5) for x in probs[:, i]] for i in live},
                reach={LABELS[i]: round(float(reach[p][i]), 5) for i in live}))
        return dict(format="flop-cfr-app/1", street=self.street, board=self.board, root=self.root,
                    tree=self.game["abstraction"], players=["OOP", "IP"], nodes=nodes)

    def csv(self, path):
        view = self.view(path)
        names = [a["label"] for a in view["actions"]]
        head = ["hand", "class", "weight", "equity"] + names
        if view["has_ev"]:
            head += ["ev"] + ["ev " + n for n in names]
        rows = [",".join(head)]
        for c in view["combos"]:
            row = [c["hand"], GRID[c["cls"]], c["weight"], c["equity"], *c["strategy"]]
            if view["has_ev"]:
                row += [c["ev"], *c["action_ev"]]
            rows.append(",".join("" if x is None else str(x) for x in row))
        return "\n".join(rows) + "\n"


def describe(token, state, player):
    """A display label for one engine action. Bets are 'bN': raise this street's commitment to N chips."""
    commit, stack = state["commit"], state["stack"]
    pot = state["pot_start"] + sum(commit)
    owed = commit[1 - player] - commit[player]
    if token == "f":
        return dict(kind="fold", label="Fold", amount=0)
    if token == "x":
        return dict(kind="check", label="Check", amount=0)
    if token == "c":
        return dict(kind="call", label="Call", amount=min(owed, stack[player]))
    target = int(token[1:])
    added = target - commit[player]
    allin = added >= stack[player]
    pct = round(100 * (added - owed) / (pot + owed)) if pot + owed else 0
    kind = "allin" if allin else ("raise" if owed else "bet")
    label = "All-in" if allin else f"{'Raise' if owed else 'Bet'} {pct}%"
    return dict(kind=kind, label=label, amount=target, added=added, pct=pct)


def apply(token, state, player):
    commit, stack = state["commit"], state["stack"]
    if token == "c":
        added = min(commit[1 - player] - commit[player], stack[player])
    elif token.startswith("b"):
        added = int(token[1:]) - commit[player]
    else:
        added = 0
    commit[player] += added
    stack[player] -= added
    state["to_act"] = 1 - player
