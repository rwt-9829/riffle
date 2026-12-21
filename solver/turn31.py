"""Search large turn trees without storing the river policy or its average."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import math
import subprocess
import sys

from branch29 import initial_pot
from bridge import NATIVE, executable
from run import active_menu, checked_game, digest, measure, read, reference_error, resource, write

BIN = Path(__file__).resolve().parent/'build/turn31'
# Leave room for per-thread traversals, card removal, JSON and export.
TABLE_LIMIT = 3_300_000_000


def memory(game,threads=16):
    n=sum(a>0 or b>0 for a,b in zip(*game['ranges'],strict=True))
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'tree.json'
        write(path,dict(root=game['root'],abstraction=active_menu(game),hands=n))
        stats=json.loads(subprocess.check_output([executable(NATIVE/'tree_stats'),path],stderr=subprocess.DEVNULL))
    a,b,c=stats['action_rows']
    if c or stats['cards_left']!=48:
        raise ValueError('Expected a turn root')
    rows=a+48*b
    # Native exports are dense across all 1326 hands even when training is sparse.
    # Parallel river transitions each use 48 values and three reach/value
    # buffers per hand. A decision with no transition can have at most one
    # all-in call. Both players keep reach and payoff vectors for each.
    transitions=stats['chance']
    allins=stats['decision_by_street'][2]-transitions
    scratch=4*n*(4*allins+(51*transitions if threads>1 else 0))
    return dict(profile=stats['inmemory_bytes'],turn=4*n*(3*a+48*b),scratch=scratch,export=4*1326*rows)


def plan(game,full=False,force=False,threads=16):
    """Use per-hand training on the entire user tree when its regret tables fit."""
    budget=memory(game,threads)
    if full:
        if budget['profile']+budget['scratch']>=TABLE_LIMIT:
            raise ValueError('Full profile exceeds the turn memory budget. Use the default street output.')
        return None
    if not force and budget['profile']+budget['scratch']<TABLE_LIMIT and budget['export']<400_000_000:
        return None
    search=deepcopy(game)
    for cap in (None,2,1,0):
        if cap is not None:
            river=search['abstraction']['river']
            river['max_raises']=min(river['max_raises'],cap)
            budget=memory(search,threads)
        if budget['turn']+budget['scratch']<TABLE_LIMIT:
            return search,budget['turn']
    if threads>1:
        # One worker traverses each card directly without storing a batch.
        return plan(game,force=True,threads=1)
    raise ValueError('The requested turn menu alone exceeds the memory budget')


def solve_turn(d,game,training,threads,seconds,steps):
    start=perf_counter()
    search,size=training
    scratch=memory(search,threads)['scratch']
    if size+scratch>=TABLE_LIMIT:
        threads,scratch=1,memory(search,1)['scratch']
    d.mkdir(parents=True)
    write(d/'game.json',game)
    cfg=dict(search,abstraction=active_menu(search),threads=threads,export='policy',
             no_eval=True,export_street_only=True,iterations=steps,time_budget_s=seconds,
             eval_every=1,gamma=4,beta=.25)
    write(d/'solve.json',cfg)
    cost,lines=measure(d,'solve',BIN/'nlhe_solve',['solve.json'],threads,{'NLHE_TURN_ONLY':'1'})
    data={k:digest(d/k) for k in ('game.json','solve.json','policy.json','policy.bin')}
    if lines[-1]['storage_bytes']>size:
        raise ValueError('Turn storage estimate was too low')
    cost.update(end_to_end_s=perf_counter()-start,driver_rss_bytes=resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    write(d/'candidate.json',dict(inputs=data,iterations=lines[-1]['iterations'],method='turn',
          threads=threads,seconds=seconds,custom_tree=game['abstraction'],table_bytes=size,
          scratch_upper_bytes=scratch,cost=cost))
    checked_game(d)


def judge_turn(d,threads,limit=6400):
    game=checked_game(d)
    policy=read(d/'policy.json')
    if game['root']['street']!='turn' or policy.get('scope')!='current_street':
        raise ValueError('Expected a turn-only export')
    cfg=dict(game,abstraction=policy['abstraction'],evaluation_abstraction=active_menu(game),
             profile='policy',threads=threads,iterations=limit,reference_iterations=limit,first_check=100,
             check_every=100,paired_policy_losses=True,reference_target_pct=.0095,stop_gap_pct=.02,
             thresholds=[.2],reach_split_thresholds=[],reset_pow4=False,compact=False)
    write(d/'judge.json',cfg)
    cost,lines=measure(d,'judge',BIN/'nlhe_sl',['judge.json'],threads)
    result=interpret(d,lines[-1],cost)
    write(d/'result.json',result)
    return result


def interpret(d,j,cost):
    game=checked_game(d)
    policy=read(d/'policy.json')
    supplied=j['provenance']['inputs']['profile']
    pot=initial_pot(game)
    paired=j['paired_policy_losses']
    ref=j['reference']
    gap=reference_error(pot,ref['checks'][-1][1:3])
    if (j['pot']!=pot or not j['evaluable'] or supplied['rows_renormalized'] or
            supplied['bin_sha256']!=digest(d/'policy.bin') or supplied['json_sha256']!=digest(d/'policy.json') or
            any(j['evaluation_abstraction'][s]!=m for s,m in active_menu(game).items()) or
            not gap<=.01 or not abs(paired['reference_gap_pct']-gap)<=1e-5 or
            not abs(sum(ref['ev'])-pot)<1e-5*pot or
            [v['player'] for v in paired['seats']]!=[0,1] or
            [v['player'] for v in j['locks']]!=[0,1] or
            any(not v['lock_identical'] or v['supplied_digest']!=v['lock_digest'] or
                v['locked_nodes']!=sum(n['player']==v['player'] for n in policy['nodes'])
                for v in j['locks'])):
        raise ValueError('Unfinished reference or altered turn lock, menu or pot')
    # Allow a small amount of floating-point error even when all exported
    # action sums happen to be exactly one. Reject inconsistent intervals.
    margin=max(j['margin_pct'],.0001)
    def interval(lo,hi,pad):
        lower=max(0.,math.floor(1e4*(lo-pad))/1e4)
        upper=math.ceil(1e4*(hi+pad))/1e4
        if lower>upper or lo>hi+pad:
            raise ValueError('Inconsistent best-response interval')
        return lower,upper
    for v,lock,bounds in zip(paired['seats'],j['locks'],ref['vstar_chips'],strict=True):
        if (not all(math.isfinite(x) for x in v.values()) or
                not bounds[0]<=bounds[1]+pot*1.e-6 or
                not pot*(1-1e-6)<=lock['m_chips']+lock['br_lambda_chips']<math.inf):
            raise ValueError('Invalid reference values or lock width')
        v['lower_pct'],v['upper_pct']=interval(100*(bounds[0]-lock['br_lambda_chips'])/pot,
                                              100*(bounds[1]+lock['m_chips']-pot)/pot,2*margin)
    lo,hi=interval(50*(pot-sum(v['br_lambda_chips'] for v in j['locks']))/pot,
                   50*(sum(v['m_chips'] for v in j['locks'])-pot)/pot,margin)
    return dict(initial_pot=pot,reference_pct=gap,seats=paired['seats'],
                mean_pct=sum(v['resolved_loss_pct'] for v in paired['seats'])/2,
                mean_lower_pct=lo,mean_upper_pct=hi,margin_pct=margin,judge_cost=cost)
