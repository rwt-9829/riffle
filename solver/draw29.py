"""Sample physical boards independently of the preflop ranges. Keep every deal."""
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import random
import sys

from ranges import CARDS, GRID
from draw28 import excluded_ranks, draw

HERE = Path(__file__).resolve().parent
CHARTS = HERE/'sixmax29.json'
PANEL = HERE/'random29.json'
SEED = 2026121429
POSITIONS = ('LJ','HJ','CO','BTN')
SOURCES = {
    200: ('Cash_100_GTO_2bb', '6859f95c416848e96a4db55f03e315f2b22c19730e8f6ee5780a91897a13a7e4'),
    250: ('Cash_100_GTO', '74e3add615998d17b58e956ae6641844464238e7520d44c65116ceecd84d6e93'),
    300: ('Cash_100_GTO_3bb', '27c4d2e8063bc241209cc0bcaa31dfd97cf0a56821f8ae152e9ea0c72e9e3246'),
}
BASE = 'https://raw.githubusercontent.com/jensbaagaard/poker-practice/449993f78d995c77b72d0bcac418a8507dd6f783/data/openSourcePokerData/'


def compile_charts(folder):
    """Keep the two players' own realization weights along each non-all-in line."""
    charts = {}
    for size, (name, expected) in SOURCES.items():
        data = (folder/(name+'.json')).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'Unexpected chart at {name}')
        table = json.loads(data)
        def reach(*actions):
            for key in actions:
                if set(table[key]) != set(GRID) or any(not 0 <= v <= 1 for v in table[key].values()):
                    raise ValueError(key)
            pairs = {h: prod(table[k][h] for k in actions) for h in GRID}
            return {h:w for h,w in pairs.items() if w}
        for pos in POSITIONS:
            op, three = 'Open'+pos, '3BetBBvs'+pos
            charts[f'{size}-{pos}'] = {
                'srp': [reach('CallBBvs'+pos),reach(op)],
                '3bp': [reach(three),reach(op,'Call 3Bet'+pos+'vsBB')],
                '4bp': [reach(three,'Call 4BetBBvs'+pos),reach(op,'4Bet'+pos+'vsBB')],
            }
    return charts


def panel():
    rng = random.Random(SEED)
    previous = excluded_ranks() | {''.join(sorted(x[::2])) for x in draw().values()}
    games = {}
    for line, repeats in [('4bp',4),('3bp',1),('srp',1)]:
        for i in range(repeats):
            for size in SOURCES:
                if line == '3bp' and size != 300:
                    continue
                for pos in POSITIONS:
                    deal = ''.join(rng.sample(CARDS,5))
                    key = f'{line}-{size}-{pos}-{i}'
                    games[key] = dict(line=line, open=size, ip=pos, deal=deal,
                                      old_ranks=''.join(sorted(deal[:6:2])) in previous)
    return dict(seed=SEED, charts_sha256=sha256(CHARTS.read_bytes()).hexdigest(), games=games)


def query(spec, custom=False):
    size, pos, line = spec['open'],spec['ip'],spec['line']
    put = size*{'srp':1,'3bp':5,'4bp':10}[line]
    # Folded small blind remains in the pot. Two equal 100bb starting stacks.
    root = dict(street='flop', board=spec['deal'][:6], pot_start=2*put+50, commit=[0,0],
                stack=[10000-put]*2, to_act=0, bb=100, sb=50, last_raise=100, num_raises=0)
    ranges = json.loads(CHARTS.read_bytes())[f'{size}-{pos}'][line]
    q = dict(root=root,ranges=ranges)
    if custom:
        q['abstraction'] = {
            'flop': dict(bet_sizes=[25,60,115],raise_sizes=[50,90]),
            'turn': dict(bet_sizes=[60,110],raise_sizes=[65],allin_threshold_pct=80),
            'river': dict(bet_sizes=[25,50,100,200],raise_sizes=[75],allin_max_pot_pct=250),
        }
    return q


if __name__ == '__main__':
    if len(sys.argv) == 2:
        directory = Path(sys.argv[1])
        directory.mkdir(parents=True,exist_ok=True)
        from urllib.request import urlopen
        for name,_ in SOURCES.values():
            target = directory/(name+'.json')
            if not target.exists():
                target.write_bytes(urlopen(BASE+target.name, timeout=30).read())
        print(json.dumps(compile_charts(directory),sort_keys=True,separators=(',',':')))
    else:
        print(json.dumps(panel(),indent=2))
