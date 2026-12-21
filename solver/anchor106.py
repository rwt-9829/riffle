"""Refine an externally supplied flop policy in a sampled game using a KL penalty."""
import argparse
from pathlib import Path
from math import isfinite

from bridge import convert, layout
from laptop400 import export, training_game
from paired100 import VARIANTS
from run import checked_game, digest, measure, read, write
from students94 import HERE, settings


EXE=HERE/'build/anchor106/nlhe/fullcfr/build/fullcfr'


def request(game,d,src,kl,steps,blocks,threads,seed,variant,plan,adaptive=0.,*,trace=False):
    if (not isfinite(kl) or kl<0 or kl>100 or (kl and not src)
            or not isfinite(adaptive) or not 0<=adaptive<=100 or (adaptive and (kl or not src))
            or not 1<=threads<=64 or not 1<=steps<=1000000 or not 0<=seed<2**64
            or len(blocks)!=(steps+7)//8 or any(not 1<=i<=49 for i in blocks)):
        raise ValueError('Invalid search settings')
    cfg,args=settings(game,'pot',d,threads,seed,blocks,forest=False)
    if plan=='full':cfg=game
    elif plan!='pot':cfg=training_game(game,plan)
    extra=VARIANTS[variant]
    ignore={'auto_prior','variance_seed','seed_weight','transfer','prior','rich','snaps','dump94','iters'}
    ignore.update(s.partition('=')[0] for s in extra)
    args=[s for s in args if s.partition('=')[0] not in ignore]
    args+=[f'iters={steps}',*extra]
    if adaptive:args+=[f'adaptive107={adaptive}']
    if src:args+=['anchor106=anchor.bin',f'kl106={kl}']
    if trace:
        if steps<4:raise ValueError('Need four or more steps to record a trajectory')
        args+=[f'snaps={steps//4},{steps//2}','dump94=features.bin']
    return cfg,args


def solve(game,d,src,kl,steps,blocks,threads=1,seed=1,variant='sharedcv',plan='pot',binary=EXE,adaptive=0.,*,trace=False):
    cfg,args=request(game,d,src,kl,steps,blocks,threads,seed,variant,plan,adaptive,trace=trace)
    d.mkdir(parents=True)
    write(d/'game.json',game)
    write(d/'solve.json',cfg)
    if src:
        if checked_game(src)!=game:raise ValueError('Different anchor game')
        target=[(r['hist'],r['player'],[a for a,_ in r['children']]) for r in layout(d,'solve.json')]
        policy=read(src/'policy.json')
        original=[(n['key'].split('|')[1],n['player'],n['actions']) for n in policy['nodes']]
        if target!=original:raise ValueError('Action order changed')
        # Convert the physical policy again to avoid trusting a stale grid.
        (d/'anchor.bin').write_bytes(convert(src,reverse=True,in_memory=True).tobytes())
    cost,logs=measure(d,'solve',binary.resolve(),args,threads)
    if logs[-1]['iter']!=steps:raise ValueError('Unexpected early stop')
    export(d,game,cfg,logs,orbit95=True)
    report=dict(method='anchor106',custom_tree=game['abstraction'],cost=cost,iterations=steps,
                settings=dict(kl=kl,plan=plan,variant=variant,threads=threads,blocks=blocks,seed=seed),
                anchor=digest(src/'policy.bin') if src else None,
                inputs={name:digest(d/name) for name in ('game.json','policy.bin','policy.json')})
    if adaptive:report['settings']['adaptive']=adaptive
    write(d/'candidate.json',report)
    if checked_game(d)!=game:raise ValueError('Invalid candidate')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('game',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--anchor',type=Path)
    p.add_argument('--adaptive',type=float,default=0.)
    p.add_argument('--kl',type=float,default=0.)
    p.add_argument('--steps',type=int,default=160)
    p.add_argument('--turns',type=int,default=3)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--plan',choices=('pot','small','nearest','full'),default='pot')
    p.add_argument('--variant',choices=VARIANTS,default='sharedcv')
    p.add_argument('--binary',type=Path,default=EXE)
    a=p.parse_args()
    result=solve(read(a.game),a.output,a.anchor,a.kl,a.steps,[a.turns]*((a.steps+7)//8),
                 a.threads,a.seed,a.variant,a.plan,a.binary,a.adaptive)
    print(result)
