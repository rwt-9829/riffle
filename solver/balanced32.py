"""Measure the effect of balancing the river sample at fixed CFR work on single-raised flops."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile,ZIP_DEFLATED

if __name__=='__main__':
    os.environ['R23_BUILD']=str(Path(__file__).resolve().parent/'build/latin32')

from opening31 import timing
from panel24 import write_csv
from prior31 import seeded,arguments,continuation
from query29 import load_query
from run import read,write,digest,reference_error
from screen import Screen
from trial31 import FILES


GAMES={'mono':'ref28-50-monotone','rainbow':'ref26-srp-final','pair':'ref25-final32'}
STEPS=330


def cases(more=False):
    for seed in (range(2,6) if more else (1,)):
        for i,(key,ref) in enumerate(GAMES.items()):
            for prior in (('forest',) if more else ('none','forest')):
                for balanced in ((0,1) if (i+int(prior=='forest')+seed)%2 else (1,0)):
                    suffix=f'-seed{seed}' if more else ''
                    yield f'{key}-{prior}-{balanced}'+suffix,ref,prior,bool(balanced),seed


def train(runs,base,more):
    for name,ref,mode,balanced,seed in cases(more):
        d=runs/name
        src=base/ref/'game.json'
        if d.is_dir():
            continue
        cmd=[str(d),'--query',str(src),'--prior',mode,'--seed',str(seed)]+(['--balanced'] if balanced else [])
        t=perf_counter()
        subprocess.run([sys.executable,Path(__file__).resolve(),*cmd],check=True,timeout=35)
        elapsed=perf_counter()-t
        write(d/'driver.json',dict(whole_s=elapsed,args=cmd,query_sha256=digest(src),threads=16))
        print(name,round(elapsed,5),digest(d/'policy.bin'),flush=True)


def summary(runs,base,more):
    refs={}
    for name,ref,mode,balanced,seed in cases(more):
        d=runs/name
        if ref not in refs:
            refs[ref]=Screen(base/ref)
        q=refs[ref]
        gap=reference_error(q.pot,q.ref['br'])
        row=timing(d)
        spec=read(d/'solve.command')
        c=read(d/'candidate.json')
        def canonical(args):
            return [s if not s.startswith('prior=') else 'prior='+Path(s[6:]).name for s in args]
        if (gap>.01 or row['steps']!=STEPS or c['prior']!=mode or spec['overrides'] or
            read(d/'solve.json')!=continuation(q.game) or digest(d/'solve.json')!=c['inputs']['solve.json']
            or read(d/'driver.json')['query_sha256']!=digest(base/ref/'game.json')
            or canonical(spec['args'])!=canonical(arguments(d,mode,16,0.,STEPS,balanced=balanced,seed=seed))):
            raise ValueError('Unmatched experiments or reference')
        stats=[json.loads(x) for x in (d/'solve.out').read_text().splitlines()]
        n=sum(r.get('balanced_turns',0) for r in stats)
        if bool(n)!=balanced or n>49:
            raise ValueError('Unexpected number of balanced turns')
        result=q.compare(d)
        a,b=result['fixed_pct']
        r,s=result['flop_regret_pct']
        yield dict(**row,reference=ref,ref_pct=round(gap,8),balanced_turns=n,
                   fixed_oop=round(a,7),fixed_ip=round(b,7),fixed_mean=round((a+b)/2,7),
                   constrained_oop=round(r,7),constrained_ip=round(s,7))


def pack(file,runs,base,more):
    with ZipFile(file,'w',ZIP_DEFLATED) as z:
        for name,_,_,_,_ in cases(more):
            for k in FILES:
                z.write(runs/name/k,name+'/'+k)
        for name in GAMES.values():
            src=base/name
            for k in ('game.json','grid.bin','candidate.json','policy.json','policy.bin',
                      'reference.out','reference.command','reference.cost'):
                z.write(src/k,name+'/'+k)
            it=Screen(src).ref['iter']
            for f in sorted(src.glob('ref.'+str(it)+'.*')):
                z.write(f,name+'/'+f.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path)
    p.add_argument('--references',type=Path)
    p.add_argument('--train',action='store_true')
    p.add_argument('--query',type=Path)
    p.add_argument('--prior',choices=('forest','none'))
    p.add_argument('--balanced',action='store_true')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--more-seeds',action='store_true',help='Repeat the forest trials with seeds 2 to 5')
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    refs=a.references or a.runs
    if a.query:
        if not seeded(a.runs,load_query(a.query),a.prior,16,0.,STEPS,balanced=a.balanced,seed=a.seed):
            raise ValueError('Unexpected flop action menu')
    else:
        if a.train:
            train(a.runs,refs,a.more_seeds)
        if a.csv:
            write_csv(a.csv,list(summary(a.runs,refs,a.more_seeds)))
        if a.archive:
            pack(a.archive,a.runs,refs,a.more_seeds)
