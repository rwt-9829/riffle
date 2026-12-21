"""Display flop profile values and deviations with a fixed training continuation."""
from array import array
import csv
import json
from math import fsum, isfinite
from pathlib import Path
from time import perf_counter

from branch29 import initial_pot
from bridge import NS, SLOTS, executable
from ranges import HANDS
from run import checked_game, digest, read, write

ENGINE = executable(Path(__file__).resolve().parent / 'build/ev63/nlhe/fullcfr/build/fullcfr')
SEATS = ('oop', 'ip')


def export(d, reserve):
    """Report net EV from the query, with each player's gains confined to the flop."""
    start = perf_counter()
    game = checked_game(d)
    pot = initial_pot(game)
    root, = [n for n in read(d/'policy.json')['nodes'] if n['key'].endswith('|')]
    actor, actions = root['player'], root['actions']
    result = [json.loads(s) for s in (d/'solve.out').read_text().splitlines() if s.startswith('{')]
    setup, = [r['setup'] for r in result if 'setup' in r]
    info, = [r['flop_ev'] for r in result if 'flop_ev' in r]
    raw = array('f', (d/'ev.bin').read_bytes())
    policy = array('f', (d/'policy.bin').read_bytes())
    z = info['pair_mass']
    if (len(raw) != (8+len(actions))*NS or info['pot'] != pot or not z > 0 or
            actor != game['root']['to_act'] or game['root']['street'] != 'flop'):
        raise ValueError('EV data and flop query disagree')
    summary = dict(initial_pot=pot, continuation='fixed_last_turn_and_river_strategy',
                   scope='flop-only deviations', reserved_s=reserve, full_game_exploitability_pct=None,
                   training_tree='solve.json', grouped_river=bool(setup['groups']),
                   turn_bets_narrowed=info['narrowed'], combos='ev.csv')
    values = []
    rows = []
    for p, seat in enumerate(SEATS):
        w, mass, v, br = [raw[(4*p+k)*NS:(4*p+k+1)*NS] for k in range(4)]
        live = [i for i,h in enumerate(SLOTS) if w[h] and mass[h]]
        if (array('f', game['ranges'][p]) != array('f', (w[h] for h in SLOTS)) or
                abs(fsum(w[h]*mass[h] for h in SLOTS)/z-1) > 1.e-6):
            raise ValueError('EV ranges or compatible deal mass disagree')
        def expected(row):
            return fsum(w[h]*row[h] for h in SLOTS)/z
        ev, best = expected(v), expected(br)
        if not (isfinite(best) and isfinite(ev) and best >= ev - 1.e-5*pot):
            raise ValueError('Invalid flop deviation payoff')
        values.append(ev)
        summary[seat] = dict(ev_chips=round(ev, 6), ev_pct_pot=round(100*ev/pot, 6),
                             flop_only_gain_pct_pot=round(max(0,100*(best-ev)/pot), 6), hands=len(live))
        for i in live:
            h = SLOTS[i]
            u = v[h] / mass[h]
            act = []
            if p == actor:
                act = [raw[(8+a)*NS+h]/mass[h] for a in range(len(actions))]
                mix = fsum(x*policy[root['offset']+a*len(HANDS)+i] for a,x in enumerate(act))
                if not abs(mix-u) <= 2.e-5*max(pot, *map(abs, act)):
                    raise ValueError('Action EVs do not match the published strategy')
            rows.append((seat, ''.join(HANDS[i]), w[h]*mass[h]/z, u, 100*u/pot, br[h]/mass[h],
                         *(act or ['']*len(actions))))
    if not abs(fsum(values)-pot) < pot*1.e-4:
        raise ValueError('EV conservation check failed')
    with (d/'ev.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seat','combo','deal_probability','ev_chips','ev_pct_pot','flop_only_br_chips',
                         *('ev_'+a+'_chips' for a in actions)])
        writer.writerows(rows)
    write(d/'ev.json', dict(**summary, root_actor=SEATS[actor], physical_turns=49, rivers_per_turn=48,
          native=info, export_s=perf_counter()-start, inputs={k:digest(d/k) for k in
          ('ev.bin', 'ev.csv', 'game.json', 'solve.json', 'policy.bin', 'policy.json', 'solve.command')}))
    return summary
