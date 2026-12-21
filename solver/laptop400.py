"""Run the sampled flop search, preserving the input ranges, flop actions and full evaluation game."""
from time import perf_counter
START = perf_counter()

import argparse
from copy import deepcopy
import json
from math import isfinite
import os
from pathlib import Path
import sys

from laptop72 import policy, audit_budget
from query29 import load_query
from ranges import HANDS, menu
from run import FOREST, FOREST_SHA, checked_game, digest, measure, read, resource, write

HERE = Path(__file__).resolve().parent
DEFAULT = HERE/('windows82/fullcfr.exe' if os.name == 'nt' else 'build/equity80/nlhe/fullcfr/build/fullcfr')
CALIBRATED = HERE/('windows96/fullcfr.exe' if os.name == 'nt' else 'build/calibrated96/nlhe/fullcfr/build/fullcfr')
SEAT_MASK = {'oop':1, 'ip':2, 'both':3}
if os.name!='nt' and not DEFAULT.is_file() and (HERE/'build/laptop78/nlhe/fullcfr/build/fullcfr').is_file():
    DEFAULT = HERE/'build/laptop78/nlhe/fullcfr/build/fullcfr'


def training_game(game, plan):
    """One size for each later street. Only the original target is evaluated."""
    if plan not in ('pot','small','nearest'):
        raise ValueError('Unknown training plan')
    out = deepcopy(game)
    default = menu()
    for st in ('turn','river'):
        s = out['abstraction'][st]
        cap = 2 if st == 'turn' and plan != 'small' else 1
        if s['bet_sizes']:
            if plan == 'pot' and s == default[st]:
                # Match the recorded Windows training game.
                s['bet_sizes'] = [100]
            else:
                target = 70 if plan == 'small' else 100
                s['bet_sizes'] = [min(s['bet_sizes'],key=lambda x:abs(x-target))]
            s['allin'] = False
        if s['raise_sizes']:
            s['raise_sizes'] = [min(s['raise_sizes'],key=lambda x:abs(x-70))]
        s['max_raises'] = min(cap,s['max_raises'])
    return out


def export(d, game, cfg, records, *, orbit95=False):
    # flop_nodes=3 returns the native action order without launching a
    # second process. Only the training turn and river are permitted to differ.
    if any(game[k]!=cfg[k] for k in ('root','ranges')) or game['abstraction']['flop']!=cfg['abstraction']['flop']:
        raise ValueError('Different query or opening actions')
    layout = [r for r in records if 'flop_node' in r]
    offset = 0
    nodes = []
    pending = {0:('',game['root']['to_act'])}
    for row in layout:
        hist,p = pending.pop(row['flop_node'])
        actions = []
        if (row['hist'],row['player'])!=(hist,p) or not row['children']:
            raise ValueError('Invalid flop layout')
        for a,j in row['children']:
            actions.append(a)
            if j >= 0:
                if j in pending: raise ValueError('Duplicate child')
                pending[j] = ((hist+' '+a).strip(),1-p)
        nodes.append(dict(key=game['root']['board']+'|'+hist,player=p,actions=actions,offset=offset))
        offset += len(HANDS)*len(actions)
    if pending:
        raise ValueError('Incomplete flop')
    meta=dict(game,scope='current_street',version=1,nodes=nodes)
    data=policy(d/'grid.bin',meta)
    if orbit95:
        # Average whole strategies after any native correction. Keep the
        # physical grid in sync without requiring a second solver executable.
        from array import array
        from bridge import NS, SLOTS
        from orbit95 import average
        data=average(game,nodes,data)
        grid=array('f',[0.])*(len(data)//len(SLOTS)*NS)
        for i in range(len(data)//len(SLOTS)):
            for j,slot in enumerate(SLOTS):
                grid[i*NS+slot]=data[i*len(SLOTS)+j]
        (d/'grid.bin').write_bytes(grid.tobytes())
    (d/'policy.bin').write_bytes(data.tobytes())
    write(d/'policy.json',meta)
    return len(nodes)


def solve(query, d, *, binary=None, launcher=None, threads=8, steps=400, seed=1,
          pace=7.5, seconds=8.1, plan='pot', turns=3, rivers=2, forest=True,
          river_prior=True, blocks=None, started=None, calibrate91=None, orbit95=False):
    start = perf_counter() if started is None else started
    if not (1<=threads<=64 and 1<=steps<=1000000 and 0<=seed<2**64 and
            isfinite(pace) and isfinite(seconds) and 0<=pace<=seconds and
            1<=turns<=49 and rivers in (1,2,3,4)):
        raise ValueError('Invalid search parameters')
    if (blocks is not None and (seconds or pace or len(blocks)!=(steps+7)//8 or
            any(type(n) is not int or not 1<=n<=49 for n in blocks))):
        raise ValueError('Supply one width per block of eight paired updates without a timer')
    if calibrate91 is not None and calibrate91 not in SEAT_MASK:
        raise ValueError('Select oop, ip or both for R91 calibration')
    if binary is None:
        binary=CALIBRATED if calibrate91 else DEFAULT
    binary = binary.resolve()
    if not binary.is_file():
        raise FileNotFoundError(binary)
    game = load_query(query)
    if game['root']['street']!='flop':
        raise ValueError('Use query30.py for later streets')
    cfg = training_game(game,plan)
    d=d.resolve()
    args = ['solve.json',f'threads={threads}','avg_river=0','eval_every=-1',f'kr={rivers}',
            'kf=1',f'seed={seed}',f'iters={steps}',f'time_s={seconds}','save_flop=grid.bin',
            'gamma=10','siso=0','exact_ai=1','batch=1','factor_ai=1','checkdown=0',
            f'kt={turns}','flop_nodes=3']
    if blocks is not None:
        args.append('turn_blocks='+','.join(map(str,blocks)))
    elif pace:
        args.append(f'pace_s={pace}')
    else:
        # A constant schedule still draws each physical card once per deck.
        if seconds:
            raise ValueError('Timed training requires a positive pace')
        args.append('turn_blocks='+','.join([str(turns)]*((steps+7)//8)))
    root=game['root']
    if (forest and steps>=20 and root['to_act']==0 and not any(root['commit'])
            and game['abstraction']['flop']==menu()['flop']):
        if digest(FOREST)!=FOREST_SHA: raise ValueError('Changed action forest')
        try:
            model=os.path.relpath(FOREST.resolve(),d.resolve())
        except ValueError:  # Separate Windows drives
            model=str(FOREST)
        args += ['auto_prior=1','variance_seed=1','seed_weight=8.0','transfer=1','prior='+model,'rich=0']
    if river_prior:
        args.append('river75=3')
    if calibrate91:
        if root['to_act']!=0 or any(root['commit']):
            raise ValueError('R91 calibration requires an unopened flop')
        args.append('calibrate91='+str(SEAT_MASK[calibrate91]))
    d.mkdir(parents=True)
    write(d/'game.json',game)
    write(d/'solve.json',cfg)
    before=perf_counter()
    cost,records=measure(d,'solve',binary,args,threads,launcher=launcher)
    head,=[r['setup'] for r in records if 'setup' in r]
    work,=[r['turn_budget'] for r in records if 'turn_budget' in r]
    end=records[-1]
    # Wine can return zero for a terminated child's working set. Keep
    # the native high-water reading too, rounding its three decimals up.
    native_floor=max(0,int((end['peak_rss_gb']-.0005)*1e9))
    if cost['rss_bytes']<native_floor:
        cost['rss_bytes']=int((end['peak_rss_gb']+.0005)*1e9)+1
        write(d/'solve.cost',cost)
    done=end['iter']
    if (not 0<done<=steps or (not seconds and done!=steps) or
            (head['threads'],head['kt'],head['kr'],head['lock'],head['groups'])!=(threads,turns,rivers,-1,1)):
        raise ValueError('Unexpected native training result')
    audit_budget(work,done)
    applied=[r['calibrate91'] for r in records if 'calibrate91' in r]
    if applied!=([SEAT_MASK[calibrate91]] if calibrate91 else []):
        raise ValueError('Unexpected native R91 calibration')
    nodes = export(d,game,cfg,records,orbit95=orbit95)
    used=any(r.get('forest_used') for r in records)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    hashes={f:digest(d/f) for f in ('game.json','policy.bin','policy.json')}
    inputs=dict(threads=threads,steps=steps,seed=seed,plan=plan,turns=turns,rivers=rivers,
                forest=forest,river_prior=river_prior)
    if calibrate91: inputs['calibrate91']=calibrate91
    if orbit95: inputs['orbit95']=True
    c=dict(inputs=hashes,method='laptop400',iterations=done,threads=threads,seconds=seconds,
           pace_s=pace,turn_budget=work,forest_used=used,forest_sha256=FOREST_SHA if used else None,
           settings=inputs,custom_tree=game['abstraction'],cost=dict(cost,driver_rss_bytes=rss,
           end_to_end_s=perf_counter()-before))
    write(d/'candidate.json',c)
    checked_game(d)
    driver=dict(query_sha256=digest(query),threads=threads,whole_s=perf_counter()-start)
    write(d/'driver.json',driver)
    return dict(board=game['root']['board'],steps=done,goal=steps,complete=done==steps,
                flop_nodes=nodes,forest=used,turn_visits=work['sampled_turns'],
                min_visits=min(work['visits']),max_visits=max(work['visits']),
                setup_s=head['setup_s'],search_s=end['solve_s'],native_s=round(cost['wall_s'],6),
                driver_s=round(driver['whole_s'],6),peak_bytes=cost['rss_bytes']+rss,
                policy_sha256=hashes['policy.bin'],output=str(d))


def replay(src,d,*,binary=None,launcher=None,started=None):
    c=read(src/'candidate.json')
    checked_game(src)
    audit_budget(c['turn_budget'],c['iterations'])
    settings=dict(c['settings'],steps=c['iterations'],pace=0,seconds=0,blocks=c['turn_budget']['sizes'])
    result=solve(src/'game.json',d,binary=binary,launcher=launcher,started=started,**settings)
    if (result['policy_sha256']!=c['inputs']['policy.bin'] or
            read(d/'candidate.json')['turn_budget']!=c['turn_budget']):
        raise ValueError('The replay differs. Use the original binary, model and settings.')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('query',type=Path,help='Query JSON, or the saved directory with --replay')
    p.add_argument('output',type=Path,help='A new output directory')
    p.add_argument('--binary',type=Path,help='Override the executable selected by the calibration setting')
    p.add_argument('--launcher',type=Path,help='Optional path to Wine on a non-Windows host')
    p.add_argument('--replay',action='store_true',help='Reproduce all draws from the original solve')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--pace',type=float,default=7.5,help='Target native seconds including setup')
    p.add_argument('--seconds',type=float,default=8.1,help='Stop after the first pair crossing this native limit')
    p.add_argument('--plan',choices=('pot','nearest','small'),default='pot')
    p.add_argument('--turns',type=int,default=3,help='Starting turn draws per update')
    p.add_argument('--fixed',action='store_true',help='Keep --turns fixed and disable time limits')
    p.add_argument('--rivers',type=int,default=2,choices=(1,2,3,4))
    p.add_argument('--no-forest',action='store_true')
    p.add_argument('--no-river-prior',action='store_true')
    p.add_argument('--calibrate91',choices=tuple(SEAT_MASK),
                   help='Apply the R91 sparse-search policy correction to selected seats on an unopened flop')
    p.add_argument('--orbit95',action='store_true',
                   help='Average suit-equivalent realization plans after any R91 correction')
    a=p.parse_args()
    if a.replay and (a.calibrate91 or a.orbit95):
        p.error('Replay uses the original calibration and suit averaging settings')
    shared=dict(binary=a.binary,launcher=a.launcher,started=START)
    if a.replay:
        row=replay(a.query,a.output,**shared)
    else:
        row=solve(a.query,a.output,**shared,steps=a.steps,threads=a.threads,seed=a.seed,
                  pace=0 if a.fixed else a.pace,seconds=0 if a.fixed else a.seconds,
                  turns=a.turns,rivers=a.rivers,plan=a.plan,forest=not a.no_forest,
                  river_prior=not a.no_river_prior,calibrate91=a.calibrate91,orbit95=a.orbit95)
    print(json.dumps(row))

