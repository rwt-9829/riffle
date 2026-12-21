"""Conditional best responses to a saved complete profile, using its four flop-exit tables."""
from array import array
from math import fsum
import struct

from bridge import NS, SLOTS, convert, layout
from ranges import HANDS
from run import checked_game, read


def initial_pot(game):
    r = game['root']
    return r['pot_start'] + sum(r['commit'])


def compatible(a, b):
    # Do the sum over compatible pairs directly. A nearly blocked hand must
    # not acquire artificial positive reach from subtracting large sums.
    opp = [(x,y,b[h]) for (x,y),h in zip(HANDS,SLOTS) if b[h] > 0]
    return fsum(a[h]*fsum(w for c,d,w in opp if c != x and d != x and c != y and d != y)
                for (x,y),h in zip(HANDS,SLOTS) if a[h] > 0)


def decisions(d):
    """Condition the stored strategies up to each decision, then allow all deviations.

    The leaf values already include the opposing hand reach through the flop,
    chance and blockers. Multiply by our own reach only when scoring each node.
    """
    game = checked_game(d)
    pot = initial_pot(game)
    raw = read(d/'profile-result.json')
    grid = convert(d, reverse=True, in_memory=True)
    nodes = {}
    off = 0
    for n in layout(d):
        actions = n['children']
        weights = [grid[off+a*NS:off+(a+1)*NS] for a in range(len(actions))]
        nodes[n['flop_node']] = (n,weights)
        off += NS*len(actions)
    size = off - NS*(len(nodes)-1)
    totals = {}
    for p in (0,1):
        for mode in (0,7):
            with (d/f'exit.0.{p}.{mode}').open('rb') as f:
                start = array('f')
                start.fromfile(f,NS)
                z, = struct.unpack('=d',f.read(8))
                rows = array('f',f.read())
            if (not z > 0 or len(rows) != size or
                    array('f',game['ranges'][p]) != array('f',(start[h] for h in SLOTS))):
                raise ValueError('Invalid range, deal mass or exit table')
            pos = 0
            def visit(i, reach):
                nonlocal pos
                if i < 0:
                    pos += NS
                    return rows[pos-NS:pos]
                n, weights = nodes[i]
                mine = p == n['player']
                children = []
                for (_,child), probs in zip(n['children'],weights,strict=True):
                    after = [u*v for u,v in zip(reach,probs)] if mine else reach
                    values = visit(child,after)
                    if mine and mode == 0:
                        values = [u*v for u,v in zip(values,probs)]
                    children.append(values)
                value = list(map(max if mine and mode == 7 else sum,zip(*children)))
                entry = totals.setdefault(i,{})
                entry[p] = reach
                entry[p,mode] = fsum(u*v for u,v in zip(value,reach))
                return value
            visit(0,start)
            check = raw['br' if mode else 'ev'][p]
            if pos != size or not abs(totals[0][p,mode]/z-check) < pot*1e-5:
                raise ValueError('Full profile and branch replay disagree')
    base = compatible(totals[0][0],totals[0][1])
    if not abs(base/z-1) < 1e-5:
        raise ValueError('Blocker normalization mismatch')
    for i,(n,_) in nodes.items():
        t = totals[i]
        mass = compatible(t[0],t[1])
        row = dict(run=d.name,history=n['hist'],actor=n['player'],initial_pot=pot,reach_pct=100*mass/base,
                   oop_gain_pct=None,ip_gain_pct=None,gap_pct=None)
        if mass:
            ev = [t[p,0]/mass for p in (0,1)]
            gains = [100*(t[p,7]-t[p,0])/(mass*pot) for p in (0,1)]
            if not (abs(sum(ev)-pot) < 1e-4*pot and min(gains)>-1e-3):
                raise ValueError(f"Ill-conditioned payoff at {d.name}, {n['hist']}")
            row.update(oop_gain_pct=gains[0],ip_gain_pct=gains[1],gap_pct=sum(gains)/2)
        yield row
