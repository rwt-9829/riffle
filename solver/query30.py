"""Solve a postflop decision with your ranges and betting tree."""
from time import perf_counter
_CLI_START = perf_counter() if __name__ == '__main__' else None

import argparse
from contextlib import redirect_stdout
import json
from math import ceil,isfinite,sqrt
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

FAST = Path(__file__).resolve().parent / 'build/fast30'
if __name__ == '__main__':
    os.environ.setdefault('R23_BUILD',str(FAST))

from bridge import FULLCFR, convert, executable
from branch29 import initial_pot
from ranges import DISJOINT, menu
from query29 import after, game_from, load_query, score as ordinary_score
from run import resource, checked_game, child_game, digest, direct_result, measure, profile_digest, read, solve, write

# Include space for the driver, game, hand maps, intermediate arrays and export.
COMPACT = executable(FAST.with_name('compact33') / 'nlhe/fullcfr/build/fullcfr')
FEEDBACK = executable(FAST.with_name('feedback34') / 'nlhe/fullcfr/build/fullcfr')
PHASE = executable(FAST.with_name('phase35') / 'nlhe/fullcfr/build/fullcfr')
TABLE_BUDGET = 3_600_000_000
DEFAULT_TIME = 9.2


def from_parent(parent,history):
    actions=history.split()
    if not any(a.startswith('/') for a in actions):
        return after(parent,history)
    # The parent only needs to supply this street. The native handoff
    # computes the exact posterior and strips the newly blocked hands.
    if not actions[-1].startswith('/') or sum(a.startswith('/') for a in actions)!=1:
        raise ValueError('End at the first dealt card, then request the next street')
    return game_from(child_game(parent,' '.join(actions)))


def per_hand_binary(compact=False,feedback=False):
    # The feedback build includes the ordinary compact layout as well.
    if feedback or (compact and not COMPACT.is_file() and FEEDBACK.is_file()):
        return FEEDBACK
    return COMPACT if compact else FULLCFR


def size_of(game,full=False,reuse=False,*,compact=False,feedback=False):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'game.json'
        write(path,game)
        command=[per_hand_binary(compact,feedback),path,'flop_nodes=2',f'avg_river={int(full)}']
        if compact:
            command.extend(['compact=1','groups=0','siso=1'])
        if feedback:
            command.extend(['lazy=0.04','feedback=1'])
        stats=json.loads(subprocess.check_output(command))
        # Cache entries only exist at river transitions. The public node
        # count is a conservative bound, including the per-entry header.
        extra=stats['nodes']*2*49*(1456*4+32) if reuse and not feedback else 0
        return stats['table_bytes']+extra


def working_set(game,full=False,*,tables=None):
    # Two equity matrices per turn card and two more for the entire flop.
    # They include incompatible pairs. Count both asymmetric supports.
    n,m=(sum(w>0 for w in side) for side in game['ranges'])
    return (size_of(game,full) if tables is None else tables)+2*50*4*n*m


def reach_floor(root):
    # The flop kernels use a 1e-30 cutoff for strategy normalization.
    # A uniform split over 32 legal moves keeps a normal reach elsewhere.
    return 2.**-99 if root['street']=='flop' else 2.**-121


def check_mass(root,ranges):
    # Bound one-seat accumulators and even an unconditioned joint
    # weight multiplied by the largest possible pot.
    a,b=map(sum,ranges)
    chips=root['pot_start']+sum(root['commit'])+sum(root['stack'])
    if max(a,b)>2.**56 or a*b*chips>2.**124:
        raise ValueError("Range weights exceed the solver's safe dynamic range")


def check_saved_ranges(d):
    game=read(d/'game.json')
    # At load time only require normal input reaches. A strategy trained
    # below today's floor can still be evaluated against the original game.
    if any(0<x<2.**-126 for side in game['ranges'] for x in side):
        raise ValueError("Unsafe saved range weights. Solve again from the original query.")
    check_mass(game['root'],game['ranges'])


def scale_ranges(game):
    """Keep the probability of every compatible pair, up to a common scale."""
    ranges=game['ranges']
    masks=[sum(1<<i for i,w in enumerate(side) if w) for side in ranges]
    def members(bits):
        while bits:
            bit=bits & -bits
            yield bit.bit_length()-1
            bits-=bit
    # Connected components of the bipartite graph of possible deals. Isolated
    # combos have no opponent. For all ordinary charts this takes one sweep.
    groups=[]
    while masks[0] and masks[1]:
        todo=[masks[0]&-masks[0],0]
        masks[0]^=todo[0]
        group=[[],[]]
        p=0
        while todo[p]:
            for h in members(todo[p]):
                group[p].append(h)
                new=masks[1-p]&DISJOINT[h]
                todo[1-p]|=new
                masks[1-p]^=new
            todo[p]=0
            p=1-p
        if group[1]:
            peak=[max(side[h] for h in ids) for side,ids in zip(ranges,group)]
            groups.append((group,peak,sqrt(peak[0])*sqrt(peak[1])))
    if not groups:
        raise ValueError('Ranges have no compatible hands')
    # Separate components can use reciprocal scales. If each player puts
    # 1-epsilon on the same hand, the two feasible cross-pairs can each
    # have half the total mass, even as epsilon tends to zero.
    scale=max(z for _,_,z in groups)
    out=[[0]*len(side) for side in ranges]
    for group,peak,z in groups:
        for p in (0,1):
            for i in group[p]:
                x=ranges[p][i]
                if len(groups)>1:
                    x=(x/peak[p])*(z/scale)
                elif peak[p]<1e-4 or peak[p]>1e3:
                    x=x/peak[p]
                if not x:
                    raise ValueError("Range weight underflow while scaling compatible hands")
                out[p][i]=x
    # A tiny combo can carry most of the deal probability after blockers.
    # Lift only the affected seat and only as far as the normal margin.
    floor=reach_floor(game['root'])
    for p,side in enumerate(out):
        low=min(x for x in side if x)
        if low<floor:
            scale=low/floor
            out[p]=[x/scale if x else 0 for x in side]
    check_mass(game['root'],out)
    return dict(game,ranges=out)


def search_args(threads,seconds,steps,full=False,reuse=False,*,compact=False,feedback=False,dense_after=0):
    extra=['lazy=0.04','lazy_joint=1','lazy_max=3'] if reuse else []
    if compact:
        extra.append('compact=1')
    if feedback:
        extra.append('feedback=1')
    if dense_after:
        if not reuse or feedback or not compact or not (0<dense_after<=steps or dense_after==-1 and seconds>0):
            raise ValueError('Expected a timed or fixed-step switch from river reuse to dense training')
        extra.append(f'dense_after={dense_after}')
    return ['solve.json',f'threads={threads}','groups=0','direct=1',f'avg_river={int(full)}','eval_every=-1',
            'kr=48','kf=48','siso=1','exact_ai=1','batch=1','gamma=7' if reuse and not dense_after else 'gamma=4',f'iters={steps}',
            f'time_s={seconds}','save_flop=grid.bin','packed=1','beta=0.25'] + extra + (['save_state=average.state'] if full else [])


def judge_args(threads,*,compact=False):
    # Import the delivered floats for both seats, then release both before responding.
    return ['game.json',f'threads={threads}','groups=0','kr=48','kf=48','siso=1','load_state=average.state',
            'lock=2','load_flop=grid.bin','iters=0','ev=2','xcheck=1','exits=exit'] + (['compact=1'] if compact else [])


def packed(d,game,threads,seconds,steps,size,full,reuse=False,*,compact=False,feedback=False,dense_after=0,ev_engine=None):
    start=perf_counter()
    d.mkdir(parents=True)
    for name in ['solve.json','game.json']:
        write(d/name,game)
    if seconds and full:
        # Larger profiles take longer to write. Time the entire process externally as well.
        seconds=round(min(seconds,9.55-size/4e9),5)
    args=search_args(threads,seconds,steps,full,reuse,compact=compact,feedback=feedback,dense_after=dense_after)
    binary=ev_engine or (PHASE if dense_after else per_hand_binary(compact,feedback))
    cost,lines=measure(d,'solve',binary,args,threads)
    convert(d)
    data={k:digest(d/k) for k in ['game.json','policy.json','policy.bin']}
    if full:
        data['average.state']=profile_digest(d/'average.state',True,threads)
    cost.update(end_to_end_s=perf_counter()-start,
                driver_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    record=dict(inputs=data,iterations=lines[-1]['iter'],method='profile' if full else 'street',packed=True,siso=True,
                beta=.25,threads=threads,seconds=seconds,custom_tree=game['abstraction'],table_bytes=size,cost=cost)
    if compact:
        record['compact']=True
    if reuse:
        record['reuse_rivers']=True
    if feedback:
        record['feedback']=True
    if dense_after:
        record['dense_after']=switch_at(lines,dense_after)
    write(d/'candidate.json',record)
    checked_game(d)


def switch_at(lines,requested):
    """Use the exact observed switch for deterministic offline reconstruction."""
    steps=lines[-1]['iter']
    observed=[r['dense_after'] for r in lines if 'dense_after' in r]
    # An iteration cap can stop the search before the midpoint of the timer.
    if not observed and requested==-1:
        return steps
    if len(observed)!=1 or not 0<observed[0]<=steps or requested not in (-1,observed[0]):
        raise ValueError('Invalid switch to dense training')
    return observed[0]


def search(d,game,threads,seconds,steps,sample=False,full=False,street_only=False,reuse=False,opening=None,
           *,balanced=False,compact=False,feedback=False,dense_after=0,prediction=None,preserve=False,ev_engine=None):
    game=scale_ranges(game)
    r=game['root']
    flop=r['street']=='flop'
    facing_allin=min(r['stack'])==0 or r['stack'][r['to_act']]==abs(r['commit'][0]-r['commit'][1])
    cap=steps or (32 if facing_allin else 10000)
    if prediction:
        if not flop or full or sample or street_only or reuse or feedback or dense_after or compact:
            raise ValueError('Regret prediction requires a sampled flop opening')
        opening=opening or 'forest'
    if dense_after:
        if feedback or full or street_only:
            raise ValueError('Early reuse is only implemented for flop-only training')
        reuse=compact=True
    if feedback:
        if full or street_only:
            raise ValueError('Feedback is only implemented for flop-only training')
        reuse=compact=True
    if compact and (not flop or sample or opening):
        raise ValueError('--compact requires a per-hand flop search')
    if flop:
        # Facing a shove already defines the whole remaining strategy.
        full=full or facing_allin
        if opening and not full:
            from prior31 import seeded
            if seeded(d,game,opening,threads,seconds,cap,balanced=balanced,prediction=prediction,preserve=preserve):
                return
        reuse=reuse and not full
        feedback=feedback and reuse
        size=size_of(game,full,reuse,compact=compact,feedback=feedback)
        if reuse and working_set(game,tables=size)>=TABLE_BUDGET:
            reuse=feedback=False
            size=size_of(game,full,compact=compact)
        total=working_set(game,full,tables=size)
        if full and total>=TABLE_BUDGET:
            raise ValueError(f"Full profile needs {total} table and equity bytes. Use the street solver.")
        if (not sample or facing_allin) and total<TABLE_BUDGET:
            packed(d,game,threads,seconds,cap,size,full,reuse,compact=compact,feedback=feedback,
                   dense_after=dense_after if reuse else 0,ev_engine=ev_engine)
            return
        # For a street strategy, keep every action on the requested street.
        # Training the later streets can use a simpler continuation.
        standard=menu()
        if any(game['abstraction'][s]!=standard[s] for s in ('turn','river')):
            # Avoid adding actions that were explicitly disabled or raising
            # a user's cap when a custom future tree requires sampling.
            from prior31 import seeded
            seeded(d,game,None,threads,seconds,cap)
            return
        # The check-down correction needs an exact turn equity product for
        # every river entry. Share those products across interchangeable suits.
        solve(d,game,'matrix',threads,seconds,cap,batch=True,factor=True,checkdown=1.)
    else:
        if sample:
            raise ValueError('--sample requires a flop')
        if r['street']=='turn' and not facing_allin:
            from turn31 import plan, solve_turn
            training=plan(game,full=full,force=street_only,threads=threads)
            if training:
                solve_turn(d,game,training,threads,seconds,cap)
                return
        solve(d,game,'profile',threads,seconds,cap,beta=.25,profile_target=None if steps else .095)


def physical(rows):
    cfg,=[x['setup'] for x in rows if 'setup' in x]
    x,=[dict(x) for x in rows if 'br' in x]
    parts,=[x['gain_pct'] for x in rows if 'gain_pct' in x]
    if (cfg['lock'],cfg['kt'],cfg['kr'],cfg['groups'],x['iter'])!=(-1,49,48,0,0):
        raise ValueError('Incomplete evaluation or active lock')
    if cfg['siso'][1]:
        check,=[r['xcheck'] for r in rows if 'xcheck' in r]
        if (check['br']!=x['br'] or check['iter'] or not all(abs(a-b)<x['pot']*1e-6
                for a,b in zip(x['br'],check['br_physical'],strict=True))):
            raise ValueError('Inconsistent suit permutation')
        x['br']=check['br_physical']
    return x,parts


def street_bound(br,pot):
    """Bound the loss of fixing either first-street policy from one complete profile.

    A player's game value is <= their BR. Even with their street fixed, they
    can still play their recorded continuation and secure pot - opposing BR.
    The two true game values sum to pot, so the same difference bounds the
    SUM of the two losses as well. Include the offline numerical allowances.
    """
    if (not pot>0 or len(br)!=2 or not all(isfinite(v) for v in br)
            or sum(br)<pot*(1-1e-5)):
        raise ValueError('Invalid unrestricted best responses or query pot')
    total=max(0.,100*(sum(br)-pot)/pot)
    mean=ceil((total/2+.01)*1e4)/1e4
    seat=ceil((total+.02)*1e4)/1e4
    return dict(mean_upper_pct=mean,either_seat_upper_pct=seat,
                mean_below_target=mean<.2,both_below_target=seat<.2)


def score(d,threads):
    game=checked_game(d)
    c=read(d/'candidate.json')
    if c['method']!='profile':
        raise ValueError('Flop-only output needs two separate full-tree re-solves')
    if game['root']['street']!='flop' or not c.get('siso'):
        return ordinary_score(d,threads)
    if read(d/'solve.json')!=game or profile_digest(d/'average.state',True,threads)!=c['inputs']['average.state']:
        raise ValueError('Changed tree, ranges or full policy')
    convert(d,reverse=True)
    compact=c.get('compact',False)
    cost,rows=measure(d,'profile',per_hand_binary(compact),judge_args(threads,compact=compact),threads)
    x,parts=physical(rows)
    pot=initial_pot(game)
    return direct_result(d,c,dict(root=dict(pot_start=pot)),cost,x,parts)


def judge(d,threads):
    method=read(d/'candidate.json')['method']
    if method=='profile':
        result=score(d,threads)
        game=checked_game(d)
        if game['root']['street']!='river':
            result['first_street_bound']=street_bound(result['br'],initial_pot(game))
        print(json.dumps(result))
    elif method=='turn':
        from turn31 import judge_turn
        print(json.dumps(judge_turn(d,threads)))
    else:
        from street30 import compare_all
        compare_all([d.resolve()],threads=threads,train=True)


def main():
    start=perf_counter() if _CLI_START is None else _CLI_START
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('directory',type=Path,help='New output directory, or a saved solve for --judge')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--query',type=Path,help='JSON with the starting decision, ranges and betting tree')
    source.add_argument('--parent',type=Path,help='Saved solve for a follow-up decision')
    source.add_argument('--judge',action='store_true',help='Evaluate the saved strategy offline on the full tree')
    p.add_argument('--history',help='Path from the parent, for example "x b1515 c /Qs"')
    p.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 1),help='Worker count, up to 64')
    p.add_argument('--seconds',type=float,default=DEFAULT_TIME,help='Search budget in seconds (default %(default)s)')
    p.add_argument('--ev',action='store_true',help='Include flop EV and gains against fixed later play')
    # Older clients passed this flag for the same automatic search.
    p.add_argument('--auto',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.threads<=64 or not 0<a.seconds<10:
        p.error('Use 1 to 64 threads and a positive search budget below 10 seconds')
    if (a.parent is None)!=(a.history is None) or (a.history is not None and not a.history.strip()):
        p.error('Use --parent and a nonempty --history together')
    if a.judge and a.ev:
        p.error('Use --ev when solving a flop')
    if not FULLCFR.is_file():
        p.error('Build the solver with sh build_solver.sh')
    d=a.directory
    if a.judge or a.parent:
        check_saved_ranges(d if a.judge else a.parent)
    if a.judge:
        judge(d,a.threads)
        return
    from plan59 import automatic
    game=from_parent(a.parent,a.history) if a.parent else load_query(a.query)
    if a.ev and game['root']['street']!='flop':
        p.error('Use --ev when solving a flop')
    lineage=None
    if a.parent:
        lineage=dict(history=a.history,parent=a.parent.name,inputs=read(a.parent/'candidate.json')['inputs'])
    # Keep the response machine-readable even when a native driver logs costs.
    with redirect_stdout(sys.stderr):
        plan=automatic(d,game,a.threads,a.seconds,None,ev=a.ev,started_at=start,source=lineage)
    result=dict(directory=str(d),initial_pot=initial_pot(game),updates=plan['updates'],
                scope='full' if plan['method']=='profile' else game['root']['street']+'-only',
                elapsed_s=plan['elapsed_s'],peak_bytes=plan['peak_bytes'])
    if a.ev:
        result['flop_ev']=plan['flop_ev']
    print(json.dumps(result))


if __name__=='__main__':
    main()
