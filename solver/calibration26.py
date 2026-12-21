"""Can a small correction to the opening logits predict a longer CFR search?"""
import argparse
import os
from pathlib import Path

import numpy as np

from bridge import layout, NS, SLOTS
from panel24 import write_csv
from ranges import CARDS, HANDS, flop
from run import CALIBRATION, IP_COEFFICIENTS, digest, FOREST, FULLCFR, measure, read, write

# Separate from the prior's 16 boards and the two timed flops, including suit permutations.
BOARDS = [(50, "6h6c3s"), (100, "AcQh8d"), (50, "KdTc3s"), (100, "8h8c5d"),
          (50, "TsTd4c"), (100, "QhTd5s"), (50, "9s6h4h"), (100, "Jd8d3c")]
HOLDOUT = [(50, "AcTs3h"), (100, "6c4s4h"), (50, "8c8sQh"), (100, "Tc7h3c")]
S = np.array(SLOTS)
CARD0, CARD1 = np.array([[CARDS.index(c) for c in h] for h in HANDS]).T
FILES = ("game.json", "fast.json", "short", "long", "traits")


def inputs(stack, board):
    full = flop(f"{stack}-srp", board)
    fast = flop(f"{stack}-srp", board)
    fast.update(split_later=True)
    for street, sizes in (("turn", [70,130]), ("river", [30,130])):
        fast["abstraction"][street].update(bet_sizes=sizes, max_raises=2, allin=False)
    return full, fast


def generate(d, stack, board):
    d.mkdir(parents=True)
    full, fast = inputs(stack, board)
    write(d/"game.json", full)
    write(d/"fast.json", fast)
    common = ["threads=1","avg_river=0","eval_every=-1","kr=2","kf=1","seed=1","time_s=0","gamma=10",
              "siso=1","exact_ai=1","batch=1","factor_ai=1","variance_seed=1","rich=0",
              "prior="+os.path.relpath(FOREST,d), "checkdown=1.0" if stack == 50 else "transfer=1"]
    short = (["iters=420","forecast_at=225","seed_weight=18"] if stack == 50 else
             ["iters=260","forecast_at=160","seed_weight=8"])
    measure(d,"fast",FULLCFR,["fast.json",*common,"save_flop=short",*short],1)
    measure(d,"long",FULLCFR,["game.json",*common,f"half={int(stack==100)}","save_flop=long",
                               "seed_weight=1", "iters=768" if stack==50 else "iters=560","snaps=160,320,480"],1)
    measure(d,"equity",FULLCFR,["fast.json","threads=1","avg_river=0","eval_every=-1",
                                 "kr=2","kf=1","siso=1","exact_ai=1","factor_ai=1",
                                 "load_flop=short","write_prior=traits"],1)
    write(d/"hashes.json", {k:digest(d/k) for k in FILES})


def compatible(weights):
    blocked = np.bincount(CARD0,weights,52) + np.bincount(CARD1,weights,52)
    return weights.sum() - blocked[CARD0] - blocked[CARD1] + weights


def examples(d, stack, board):
    game, fast = inputs(stack, board)
    if (read(d/"hashes.json") != {k:digest(d/k) for k in FILES}
            or read(d/"game.json") != game or read(d/"fast.json") != fast):
        raise ValueError(f"Unexpected game or labels in {d}")
    source, target = (np.fromfile(d/f, '=f4').astype(float).reshape(-1,NS) for f in ("short","long"))
    w = np.array(game["ranges"], dtype=float)
    traits = np.fromfile(d/"traits",'=f4').reshape(-1,8+len(source)//2)
    equity = np.zeros((2,len(S),7))
    order = np.argsort(S)
    for player in (0,1):
        live = order[w[player,order]>0]
        equity[player,live] = traits[traits[:,0]==player,1:8]
    w /= w.sum(axis=1,keepdims=True)
    z = w[0] @ compatible(w[1])
    reach = {0:w}
    offset = 0
    result = {}
    for node in layout(d)[:8]:
        player, h = node["player"], node["hist"]
        end = offset+len(node["children"])
        p = source[offset:end,S].T
        y = target[offset:end,S].T
        offset = end
        r = reach[node["flop_node"]]
        joint = r[player]*compatible(r[1-player])/z
        for a, (_,child) in enumerate(node["children"]):
            if child >= 0:
                reach[child] = r.copy()
                reach[child][player] *= y[:,a]
        # The opening lead stays exactly as the search played it.
        if not h:
            continue
        ix = w[player]>0
        x = equity[player,ix]
        feats = np.column_stack((np.ones(ix.sum()), p[ix]-1/3, x[:,:3]-.5, x[:,3:]*3))
        result[h] = (feats, joint[ix], np.log(p[ix]+1e-5), y[ix], p[ix])
    return result


def softmax(logits):
    e = np.exp(logits-logits.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)


def divergence(w, y, pred):
    """Reach-weighted KL in nats from the longer search to the prediction."""
    positive = y > 0
    return float((w[:,None]*y)[positive] @ np.log(y[positive]/pred[positive]) / w.sum())


def fit(others, hist, features):
    # Multinomial regression with the quick policy as a fixed logit offset.
    x,w,base,y,_ = [np.concatenate(q) for q in zip(*(t[hist] for t in others),strict=True)]
    x = x[:, :None if features else 1]
    d, a = x.shape[1], y.shape[1]
    w = w/max(w.sum(),1.e-6)
    b = np.zeros((d,a))
    for _ in range(7):
        p = softmax(base+x@b)
        grad = x.T@(w[:,None]*(p-y)) + .02*b
        h = np.empty((d,a,d,a))
        for i in range(a):
            for j in range(a):
                h[:,i,:,j] = x.T@((w*p[:,i]*((i==j)-p[:,j]))[:,None]*x)
        step = np.linalg.solve(h.reshape(d*a,-1)+.02*np.eye(d*a), grad.ravel()).reshape(d,a)
        b -= step
        if abs(step).max()<1.e-5:
            break
    return b


def compare(data):
    for (stack,board), test in data.items():
        for feature in (False,True):
            for same in (False,True):
                train = [v for (s,b),v in data.items() if b!=board and (s==stack or not same)]
                raw = adjusted = mass = 0
                for h,(x,w,logits,y,p) in test.items():
                    beta = fit(train,h,feature)
                    pred = softmax(logits+x[:,:len(beta)]@beta)
                    if h == "x":
                        before = divergence(w,y,softmax(logits))
                        after = divergence(w,y,pred)
                    raw += .5*(w[:,None]*abs(p-y)).sum()
                    adjusted += .5*(w[:,None]*abs(pred-y)).sum()
                    mass += w.sum()
                yield dict(stack=stack, board=board, inputs="equity+strategy" if feature else "bias",
                           training="same stack" if same else "pooled", train_boards=len(train),
                           tv_before=round(float(raw/mass),8), tv_after=round(float(adjusted/mass),8),
                           ip_check_kl_before=round(before,8), ip_check_kl_after=round(after,8))


def export_shifts(root, data, target, features=None):
    """Fit one logit intercept per action. Inference needs only the multiplier."""
    model, regression = {}, {}
    for stack in (50, 100):
        boards = [b for s, b in data if s == stack]
        train = [data[stack, board] for board in boards]
        shifts = {}
        for n in layout(root / f"{stack}-{boards[0]}")[1:8]:
            hist = n["hist"]
            weights = np.exp(fit(train, hist, False)[0]).tolist()
            shifts[hist] = {a:w for (a,_),w in zip(n["children"], weights, strict=True)}
        model[f"{stack}-srp"] = dict(boards=boards, weights=shifts)
        regression[f"{stack}-srp"] = dict(zip(shifts["x"], fit(train, "x", True).T.tolist(), strict=True))
    write(target, model)
    if features:
        write(features, regression)


def holdout(root, generate_games=False):
    """Check the two deployed models after an OOP check on four more flops."""
    for stack,board in HOLDOUT:
        d = root / f"{stack}-{board}"
        if generate_games:
            generate(d,stack,board)
        x,w,logits,y,_ = examples(d,stack,board)["x"]
        line = f"{stack}-srp"
        actions = [a for a,_ in next(n for n in layout(d) if n["hist"]=="x")["children"]]
        bias = read(CALIBRATION)[line]
        if set(bias["boards"]) != {b for s,b in BOARDS if s==stack}:
            raise ValueError("Unexpected training set")
        b = np.log([bias["weights"]["x"][a] for a in actions])
        feature = np.array([read(IP_COEFFICIENTS)[line][a] for a in actions])
        for name,shift in (("raw",0.), ("bias",b), ("equity",x@feature.T)):
            pred = softmax(logits+shift)
            yield dict(stack=stack,board=board,model=name,
                       ip_check_kl=round(divergence(w,y,pred),8),
                       ip_check_tv=round(float(w @ abs(y-pred).sum(axis=1) / w.sum() / 2),8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--csv",type=Path,default=Path("calibration26.csv"))
    parser.add_argument("--generate",action="store_true")
    parser.add_argument("--export",type=Path,help="Write the fitted multipliers for new flops")
    parser.add_argument("--features",type=Path,help="Also write IP coefficients for the response to a check")
    parser.add_argument("--holdout-csv",type=Path,help="Test both deployed models on four unseen boards")
    a = parser.parse_args()
    boards = BOARDS + HOLDOUT
    held = {"".join(sorted(b[::2])) for _,b in boards}
    prior = read(FOREST.parent.parent/"prior.json")
    if (len(held)!=len(boards) or held.intersection("".join(sorted(b[::2])) for b in
            ["7c7h2d","AsKd7c",*[d["board"] for d in prior["sources"]]])):
        raise ValueError("Repeated rank triple")
    data = {}
    for s,b in BOARDS:
        d = a.root/f"{s}-{b}"
        if a.generate:
            generate(d,s,b)
        data[s,b] = examples(d,s,b)
    write_csv(a.csv,list(compare(data)))
    if a.features and not a.export:
        parser.error("--features requires --export")
    if a.export:
        export_shifts(a.root, data, a.export, a.features)
    if a.holdout_csv:
        write_csv(a.holdout_csv,list(holdout(a.root,a.generate)))
