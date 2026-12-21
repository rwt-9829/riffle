"""Solve a postflop query with arbitrary ranges and an optional custom tree."""
import argparse
from array import array
import json
from math import isfinite
from pathlib import Path
import sys

from bridge import FULLCFR, NATIVE, convert
from ranges import DISJOINT, CARDS, GRID, HANDS, hand_class, menu
from run import (active_menu, checked_game, digest, direct_result, measure, profile_score,
                 read, solve, write)

from checks import check_root, check_ranges, Refusal


def unique(items):
    d = {}
    for k, v in items:
        if k in d:
            raise ValueError(f"Duplicate JSON key {k}")
        d[k] = v
    return d


def expand(side):
    """Sparse hand classes or physical hands. A specific combo overrides its class."""
    if not isinstance(side, dict):
        return side
    weights, combos = {}, {}
    for key, w in side.items():
        if type(w) not in (int, float) or not isfinite(w) or w < 0:
            raise ValueError(f"Invalid weight for {key}")
        if key in GRID:
            weights[key] = w
        elif len(key) == 4 and key[:2] in CARDS and key[2:] in CARDS and key[:2] != key[2:]:
            pair = frozenset([key[:2],key[2:]])
            if pair in combos:
                raise ValueError(f"Duplicate physical hand {key}")
            combos[pair] = w
        else:
            raise ValueError(f"Unknown hand {key}")
    return [combos.get(frozenset(h), weights.get(hand_class(h), 0)) for h in HANDS]


def game_from(q):
    if not isinstance(q, dict) or 'root' not in q or set(q)-{'root','ranges','abstraction','note'}:
        raise ValueError("Expected root, optional ranges, abstraction and note")
    r = dict(q['root']) if isinstance(q['root'], dict) else {}
    check_root(r)
    r.setdefault('sb', 50)
    r.setdefault('bb', 100)
    r.setdefault('last_raise', r['bb'])
    r.setdefault('num_raises', 0)
    p = r['to_act']
    if type(p) is not int:
        raise ValueError("to_act must be an integer seat")
    c, s = r['commit'], r['stack']
    owed = c[1-p]-c[p]
    if (r['bb'] < 1 or r['last_raise'] < r['bb']
            or not 0 < r['pot_start'] + sum(c) or r['pot_start']+sum(c)+sum(s) >= 2**31
            or max(r[k] for k in ('bb','sb','last_raise','num_raises')) > 500_000_000
            or owed < 0 or owed > s[p] or not s[p] or (s[1-p] == 0 and not owed)
            or (not owed and (any(c) or r['num_raises']))
            or (owed and (r['num_raises'] == 0 or (owed != r['last_raise'] and s[1-p] and s[p] > owed)))):
        raise ValueError("Expected a live decision and legal commitments, raise count and last increment")
    ranges = q.get('ranges', 'uniform')
    if isinstance(ranges, list) and len(ranges) == 2:
        ranges = [expand(side) for side in ranges]
    check_ranges(ranges)
    if ranges == 'uniform':
        ranges = [[1]*len(HANDS) for _ in range(2)]
    board = set(r['board'][i:i+2] for i in range(0,len(r['board']),2))
    ranges = [[v if board.isdisjoint(h) else 0 for v,h in zip(side,HANDS,strict=True)] for side in ranges]
    ip = sum(1 << i for i,w in enumerate(ranges[1]) if w > 0)
    if not any(w > 0 and ip & mask for w,mask in zip(ranges[0],DISJOINT,strict=True)):
        raise ValueError("Ranges have no compatible hands on this board")
    tree = menu(q.get('abstraction'))
    # Chip targets are signed 32-bit amounts in the shared game engine.
    total = r['pot_start'] + sum(c) + sum(s)
    max_pct = max((x for street in tree.values() for field in ('bet_sizes','raise_sizes')
                   for x in street[field]),default=0)
    if total + max(r['bb'],r['last_raise'],(total*max_pct+50)//100) >= 2**31:
        raise ValueError("Bet target can overflow the engine's chip units")
    return dict(root=r, ranges=ranges, abstraction=tree)


def load_query(path):
    def number(token):
        x = float(token)
        if abs(x) < sys.float_info.min and (x or any(c in '123456789' for c in token.lower().split('e')[0])):
            raise ValueError("Nonzero query number below normal binary64 range. Rescale the input weights.")
        return x
    return game_from(json.loads(path.read_text(), object_pairs_hook=unique, parse_float=number))


def after(parent, history):
    """Condition on a live same-street history in a frozen policy."""
    game = checked_game(parent)
    root, weights = game['root'], game['ranges']
    nodes = {n['key']:n for n in read(parent/'policy.json')['nodes']}
    key = root['board']+'|'
    if not history.split():
        raise ValueError("Expected at least one action")
    with (parent/'policy.bin').open('rb') as policy:
        for action in history.split():
            p = root['to_act']
            n = nodes[key]
            if (n['player'] != p or action not in n['actions']
                    or not (action=='x' or action.startswith('b'))):
                raise ValueError(f"Expected a nonterminal action at {key}")
            policy.seek(4*(n['offset']+len(HANDS)*n['actions'].index(action)))
            freq = array('f')
            freq.fromfile(policy,len(HANDS))
            weights[p] = [w*q for w,q in zip(weights[p],freq,strict=True)]
            if action != 'x':
                target = int(action[1:])
                root['stack'][p] -= target-root['commit'][p]
                root['last_raise'] = max(root['last_raise'],target-root['commit'][1-p])
                root['commit'][p] = target
                root['num_raises'] += 1
            root['to_act'] = 1-p
            key += ('' if key.endswith('|') else ' ')+action
            if key not in nodes:
                raise ValueError("History must end at a decision on the same street")
    return game_from(game)


def score(d, threads):
    """The legacy profile driver assumes empty commitments in its denominator."""
    game = checked_game(d)
    root = game['root']
    if root['street'] != 'flop' and not any(root['commit']):
        return profile_score(d, threads)
    c = read(d/'candidate.json')
    if c['method'] != 'profile':
        raise ValueError("Direct scoring needs both complete strategies")
    parts = None
    if root['street'] == 'flop':
        if (not c.get('packed') or read(d/'solve.json') != game
                or digest(d/'average.state') != c['inputs']['average.state']):
            raise ValueError("Expected the original per-hand profile and target tree")
        convert(d, reverse=True)
        args = ['game.json', f'threads={threads}', 'groups=0', 'kr=48', 'kf=48', 'siso=0',
                'load_state=average.state','lock=2','load_flop=grid.bin','iters=0','ev=2','exits=exit']
        cost, rows = measure(d, 'profile', FULLCFR, args, threads)
        setup, = [x['setup'] for x in rows if 'setup' in x]
        value, = [x for x in rows if 'br' in x]
        parts, = [x['gain_pct'] for x in rows if 'gain_pct' in x]
        if (setup['lock'],setup['groups'],setup['kt'],setup['kr'],value['iter']) != (-1,0,49,48,0):
            raise ValueError("Expected unrestricted physical best responses")
    else:
        cfg = dict(game, abstraction=active_menu(game), evaluate_profile='policy', iterations=0, threads=threads)
        write(d/'profile.json', cfg)
        cost, (value,) = measure(d,'profile',NATIVE/'nlhe_solve',['profile.json'],threads)
        if value['iter'] or value['renormalized']:
            raise ValueError("Judge changed the saved policy")
    # Only the scalar denominator enters direct_result. The game, both profile
    # imports and the two BR traversals keep the original commitments.
    pot = root['pot_start'] + sum(root['commit'])
    return direct_result(d,c,dict(root=dict(pot_start=pot)),cost,value,parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument('--query', type=Path)
    how.add_argument('--parent', type=Path, help="Re-solve inside an existing street strategy")
    ap.add_argument('--history', help="Path to the new decision, such as 'x b150'")
    how.add_argument('--judge', action='store_true', help="Reload a complete profile and compute both best responses")
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--seconds', type=float, default=4.2)
    ap.add_argument('--steps', type=int, help="Fixed update cap, use --seconds 0 for replay")
    ap.add_argument('--flop-only', action='store_true', help="Return the flop with a sampled continuation")
    a = ap.parse_args()
    if not 1 <= a.threads <= 64 or (a.steps is not None and a.steps < 1) or not (
            0 < a.seconds < 5 or a.steps and a.seconds == 0):
        ap.error("Invalid thread count, update cap or time limit")
    if bool(a.parent) != bool(a.history):
        ap.error("Use --parent and --history together")
    if a.judge:
        print(json.dumps(score(a.directory,a.threads)))
        return
    try:
        game = after(a.parent,a.history) if a.parent else load_query(a.query)
    except (Refusal, ValueError, OSError, OverflowError) as e:
        ap.error(str(e))
    flop = game['root']['street'] == 'flop'
    if a.flop_only and not flop:
        ap.error("--flop-only requires a flop")
    if a.flop_only:
        solve(a.directory,game,'matrix',a.threads,a.seconds,a.steps or 10000,batch=True,checkdown=1)
    else:
        r = game['root']
        # Only fold/call remain when no player can raise. The opponent has
        # no remaining choices, so regret matching settles after the first pass.
        facing_allin = min(r['stack']) == 0 or r['stack'][r['to_act']] == abs(r['commit'][0]-r['commit'][1])
        cap = 32 if facing_allin else 10000
        solve(a.directory,game,'profile',a.threads,a.seconds,a.steps or cap,
              packed=flop,beta=.25,profile_target=None if flop or a.steps else .095)
    if a.parent:
        write(a.directory/'source.json',dict(history=a.history,parent=a.parent.name,
                                           inputs=read(a.parent/'candidate.json')['inputs']))


if __name__ == '__main__':
    main()
