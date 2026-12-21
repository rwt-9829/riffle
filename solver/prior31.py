"""Sampled flop searches with a legal continuation and optional learned initialization."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

from bridge import FULLCFR, convert, layout
from run import FOREST,FOREST_SHA,checked_game,digest,input_path,measure,resource,write


SIX49=Path(__file__).with_name('six49.bin')
SIX49_SHA='4c0b150eb4e544feb18884bb0fa29e572f88827c4887cbd17a561b5959fef44e'


def prior_sha(mode):
    if mode=='six49':
        return SIX49_SHA
    if mode in ('forest','tilt','product'):
        return FOREST_SHA
    return None


def prediction_path(name):
    root=Path(__file__).resolve().parent
    if name in ('nn','linear','last','ema','zero'):
        return root/'models38'/(name+'.bin')
    if name in ('action','affine'):
        return root/'models40'/(name+'.bin')
    if name=='aggregate':
        return root/'aggregate42.bin'
    raise ValueError('Unknown regret update')


def compatible(game):
    """Check the actual actions, accounting for sizing collisions and shoves."""
    r=game['root']
    if r['street']!='flop' or r['to_act'] or any(r['commit']):
        return False
    with TemporaryDirectory() as td:
        d=Path(td)
        write(d/'game.json',game)
        nodes=layout(d)
    for p in (0,1):
        actions=[[x[0] for x in n['children']] for n in nodes if n['player']==p]
        if (len(actions)<4 or list(map(len,actions[:4]))!=[4,3,3,3] or
                actions[0][0]!='x' or any(a[:2]!=['f','c'] for a in actions[1:4])):
            return False
    return True


def continuation(game,*,deep_pct=0,turn_plan=None,river_targets=(30,130),raise_caps=(2,2)):
    # Keep every flop action. Share the same reduced training tree across
    # the no-prior, forest and adjusted-forest runs.
    cfg=deepcopy(game)
    cfg['split_later']=True
    if turn_plan:
        if turn_plan not in ('both','value','frequency'):
            raise ValueError('Unknown turn plan')
        cfg['wide_turn']=True
    if (not 1<=len(river_targets)<=2 or any(type(x) is not int or x<=0 for x in river_targets)
            or sorted(set(river_targets))!=list(river_targets)):
        raise ValueError('Use one or two increasing training sizes')
    if len(raise_caps)!=2 or any(type(x) is not int or not 0<=x<=2 for x in raise_caps):
        raise ValueError('Expected turn and river training raise limits')
    for st,targets,cap in [('turn',(70,130),raise_caps[0]),('river',river_targets,raise_caps[1])]:
        row=cfg['abstraction'][st]
        row['max_raises']=min(cap,row['max_raises'])
        if row['bet_sizes']:
            row['allin']=False
            if st!='river' or not deep_pct:
                row['bet_sizes']=sorted({min(row['bet_sizes'],key=lambda b:abs(b-goal)) for goal in targets})
        if row['raise_sizes']:
            row['raise_sizes']=[min(row['raise_sizes'],key=lambda b:abs(b-70))]
    if deep_pct:
        cfg['deep_river_spr_pct']=deep_pct
    return cfg


def arguments(d,mode,threads,seconds,steps,*,balanced=False,seed=1,prediction=None,controller=None,preserve=False,
              turn_plan=None,narrow_at=128,split_at=0,fine_bits=None,potential=0,block=32,checkdown=0.,
              strata=0,weight=1.,rivers=2,draw_mode=0):
    if mode not in (None,'none','forest','tilt','product','six49'):
        raise ValueError('Unsupported initialization')
    if controller and (controller not in ('meta38','mass38') or prediction or mode!='forest'):
        raise ValueError('Choose a single supported controller with the forest opening')
    if preserve and not prediction:
        raise ValueError('Preserving positive regrets requires a predictor')
    if prediction and mode in (None,'none'):
        raise ValueError('Regret prediction currently requires a seeded opening')
    if rivers not in (1,2,3,4):
        raise ValueError('Expected between one and four sampled rivers')
    args=['solve.json',f'threads={threads}','avg_river=0','eval_every=-1',f'kr={rivers}','kf=1',f'seed={seed}',
          f'iters={steps}',f'time_s={seconds}','save_flop=grid.bin','gamma=10','siso=1',
          'exact_ai=1','batch=1']
    args.append('factor_ai=1')
    if draw_mode:
        if draw_mode not in (1,2,3) or mode!='forest' or not turn_plan:
            raise ValueError('Alternate chance schedules require the adaptive forest search')
        args.append(f'draw61={draw_mode}')
    if strata or weight!=1:
        if (strata not in (1,4) or not 0<weight<=2 or potential or checkdown or split_at or mode is None
                or turn_plan or prediction or controller or balanced):
            raise ValueError('Invalid centered river control')
        args.extend([f'strata54={strata}',f'weight54={float(weight)}'])
    if split_at or fine_bits:
        if (turn_plan or prediction or controller or balanced or mode!='forest' or
            (split_at and fine_bits) or (fine_bits and fine_bits not in (16,32))):
            raise ValueError('Incompatible hand refinement options')
        if fine_bits:
            args.extend(['groups=0','direct=1','packed=1',f'half={int(fine_bits==16)}'])
        else:
            args.append(f'split47={split_at}')
    if potential or checkdown:
        if (mode!='forest' or turn_plan or controller or prediction or balanced or
                potential not in (0,1,2,3) or block<0 or not 0<=checkdown<=2):
            raise ValueError('Invalid sampled refinement options')
        if potential:
            args.extend([f'potential48={potential}',f'block48={block}'])
        if checkdown:
            args.append(f'checkdown={float(checkdown)}')
    if turn_plan and turn_plan!='both':
        if turn_plan not in ('value','frequency') or narrow_at<2:
            raise ValueError('Unknown turn plan or invalid switch iteration')
        args.extend(['pick_turn=1' if turn_plan=='value' else 'pick_turn=2', f'pick_at={narrow_at}'])
    if mode is None:
        # Ordinary custom query. No model or extrapolation.
        return args+['checkdown=1.0']
    args.append('forecast_at=216')
    if mode!='none':
        if steps<20:
            raise ValueError('The forest initialization requires at least 20 steps')
        model=SIX49 if mode=='six49' else FOREST
        if digest(model)!=prior_sha(mode):
            raise ValueError('Changed action forest')
        # The subprocess resolves its cwd through any symlinks (including
        # macOS /var → /private/var for temporary directories).
        args+=['variance_seed=1','seed_weight=8.0','transfer=1','prior='+input_path(model,d.resolve()),'rich=0']
    if mode=='tilt':
        args+=['consensus=1']
    if mode=='product':
        args.append('product=1')
    if controller:
        args.append(controller+'=1')
    if balanced:
        args+=['latin=1']
    if prediction:
        args+=['fpred=1','prediction='+input_path(Path(prediction).resolve(),d.resolve())]
    if preserve:
        args.append('preserve_positive=1')
    return args


def seeded(d,game,mode,threads,seconds,steps,*,balanced=False,seed=1,deep_pct=0,premium=1.,forecast=216,prediction=None,controller=None,preserve=False,
           turn_plan=None,narrow_at=128,keep_unprojected=False,split_at=0,fine_bits=None,potential=0,block=32,checkdown=0.,
           strata=0,weight=1.,rivers=2,river_targets=(30,130),raise_caps=(2,2),binary=FULLCFR,draw_mode=0):
    """Return False to use the normal search for other action shapes."""
    start=perf_counter()
    if mode is not None and not compatible(game):
        return False
    args=arguments(d,mode,threads,seconds,steps,balanced=balanced,seed=seed,prediction=prediction,
                   controller=controller,preserve=preserve,turn_plan=turn_plan,narrow_at=narrow_at,
                   split_at=split_at,fine_bits=fine_bits,potential=potential,block=block,checkdown=checkdown,
                   strata=strata,weight=weight,rivers=rivers,draw_mode=draw_mode)
    if premium!=1:
        args.append(f'premium={premium}')
    if keep_unprojected:
        args.append('save_unprojected=average')
    if forecast!=216:
        args[args.index('forecast_at=216')]=f'forecast_at={forecast}'
    d.mkdir(parents=True)
    write(d/'game.json',game)
    write(d/'solve.json',continuation(game,deep_pct=deep_pct,turn_plan=turn_plan,river_targets=river_targets,raise_caps=raise_caps))
    cost,lines=measure(d,'solve',binary,args,threads)
    convert(d)
    inputs={f:digest(d/f) for f in ('game.json','solve.json','policy.json','policy.bin')}
    if keep_unprojected:
        inputs['average']=digest(d/'average')
    cost.update(end_to_end_s=perf_counter()-start,driver_rss_bytes=resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    record=dict(method='opening' if mode else 'matrix',prior=mode,inputs=inputs,iterations=lines[-1]['iter'],
        balanced_turns=sum(r.get('balanced_turns',0) for r in lines),
        prior_sha256=prior_sha(mode),threads=threads,seconds=seconds,
        custom_tree=game['abstraction'],cost=cost)
    if prediction:
        record['regret_model_sha256']=digest(prediction)
    if preserve:
        record['preserve_positive']=True
    if controller:
        record['controller']=controller
    if turn_plan:
        record['turn_plan']=turn_plan
        if turn_plan!='both':
            record['narrow_at']=narrow_at
    if potential:
        record['hierarchy']=next(l['potential48'] for l in lines if 'potential48' in l)
    if checkdown:
        record['checkdown']=float(checkdown)
    if strata:
        record['center54']=next(l['center54'] for l in lines if 'center54' in l)
    if split_at:
        record['split']=next((l['split47'] for l in lines if 'split47' in l),None)
    if fine_bits:
        record['fine_bits']=fine_bits
    write(d/'candidate.json',record)
    checked_game(d)
    return True
