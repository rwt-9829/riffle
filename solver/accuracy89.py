"""Probe the accuracy ceiling with more compute and all flop decisions."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

from bridge import convert
from laptop400 import training_game
from laptop72 import policy
from probe73 import game, normalized, KEYS
from run import checked_game, digest, FOREST, FOREST_SHA, measure, read, write
from score78 import screens

HERE = Path(__file__).resolve().parent
EXE = HERE/'build/equity80/nlhe/fullcfr/build/fullcfr'
MODES = ('full','pot','small','cap','direct','exact','all','warm')
CHECKS = (40,80,160,320,640,1280,2560,5120)


def settings(g,mode,d,threads,steps,seed):
    cfg = deepcopy(g)
    if mode in ('pot','small'):
        cfg = training_game(g,mode)
    if mode=='cap':
        for st in ('turn','river'):
            s = cfg['abstraction'][st]
            s['max_raises'] = min(2,s['max_raises'])
    per_hand = mode in ('direct','exact')
    exhaustive = mode in ('all','exact')
    args = ['solve.json',f'threads={threads}','avg_river=0','eval_every=-1',
            'kr=48' if exhaustive else 'kr=8' if per_hand else 'kr=3',
            'kf=48' if exhaustive else 'kf=2', f'seed={seed}', f'iters={steps}',
            'save_flop=grid.bin','gamma=4','beta=0.25','siso=1','exact_ai=1','batch=1',
            'factor_ai=1','kt=49','snaps='+','.join(str(n) for n in CHECKS if n<steps)]
    if per_hand:
        args.extend(['groups=0','direct=1','half=1','packed=1'])
    if mode=='warm':
        if digest(FOREST)!=FOREST_SHA: raise ValueError('Changed opening')
        args += ['auto_prior=1','variance_seed=1','seed_weight=8.0','transfer=1',
                 'prior='+os.path.relpath(FOREST.resolve(),d.resolve()),'rich=0']
    return cfg,args


def train(d,key,mode,threads,steps,seed,binary):
    if (d/'hashes.json').is_file(): return
    start=perf_counter()
    g=game(key)
    cfg,args=settings(g,mode,d,threads,steps,seed)
    d.mkdir(parents=True)
    write(d/'game.json',g)
    write(d/'solve.json',cfg)
    cost,records=measure(d,'solve',binary,args,threads)
    if records[-1]['iter']!=steps:raise ValueError('Incomplete solve')
    convert(d)
    hashes={n:digest(d/n) for n in ('game.json','policy.bin','policy.json')}
    c=dict(method='accuracy89',iterations=steps,settings=dict(game=key,mode=mode,
           seed=seed,threads=threads),custom_tree=g['abstraction'],inputs=hashes,
           cost=dict(cost,end_to_end_s=perf_counter()-start))
    write(d/'candidate.json',c)
    checked_game(d)
    write(d/'hashes.json',{p.name:digest(p) for p in d.iterdir() if p.name!='solve.err'})
    print(d,cost,flush=True)


def inspect(d,key,mode,steps,seed):
    h=read(d/'hashes.json')
    for n,s in h.items():
        if digest(d/n)!=s: raise ValueError(d/n)
    c=read(d/'candidate.json')
    cfg,args=settings(game(key),mode,d,c['settings']['threads'],steps,seed)
    cmd=read(d/'solve.command')
    records=[json.loads(s) for s in (d/'solve.out').read_text().splitlines()]
    head,=[r['setup'] for r in records if 'setup' in r]
    snaps={r['snap']:r['total_s'] for r in records if 'snap' in r}
    done=records[-1]
    if (checked_game(d)!=game(key) or read(d/'solve.json')!=cfg or
            normalized(cmd['args'])!=normalized(args) or cmd['overrides'] or
            c['settings']!=dict(game=key,mode=mode,threads=cmd['threads'],seed=seed) or
            done['iter']!=c['iterations'] or done['iter']!=steps or
            list(snaps)!=[n for n in CHECKS if n<steps] or
            (head['kt'],head['groups'],head['lock'])!=(49,int(mode not in ('direct','exact')),-1) or
            policy(d/'grid.bin',read(d/'policy.json')).tobytes()!=(d/'policy.bin').read_bytes()):
        raise ValueError('Changed solve '+str(d))
    snaps[steps]=c['cost']['wall_s']
    for n,t in snaps.items():
        path=d/('grid.bin' if n==steps else f'grid.bin.it{n}')
        yield dict(game=key,board=game(key)['root']['board'],mode=mode,steps=n,seed=seed,sampled_turns=49*n,
                   native_s=t,nodes=head['nodes'],kr=head['kr'],peak_bytes=c['cost']['rss_bytes'],
                   binary=cmd['binary_sha256'],grid_sha256=digest(path)),path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--games',nargs='+',choices=KEYS,required=True)
    p.add_argument('--modes',nargs='+',choices=MODES,required=True)
    p.add_argument('--train',action='store_true')
    p.add_argument('--binary',type=Path,default=EXE)
    p.add_argument('--steps',type=int,choices=CHECKS[1:],default=640)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--ks-reference',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--csv',type=Path)
    a=p.parse_args()
    rows=[]
    dirs=[]
    for mode in a.modes:
        for key in a.games:
            d=a.root/f'{key}-{mode}-{a.seed}'
            if a.train:train(d,key,mode,a.threads,a.steps,a.seed,a.binary.resolve())
            rows.extend(inspect(d,key,mode,a.steps,a.seed))
            dirs.append(d)
    if a.csv:
        if 'Ks7h2d' in a.games and not a.ks_reference:raise ValueError('Missing reference')
        screens(rows,a.csv,a.ks_reference)
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for d in dirs:
                for n in ['hashes.json',*read(d/'hashes.json')]:
                    z.write(d/n,d.name+'/'+n)


if __name__=='__main__':main()
