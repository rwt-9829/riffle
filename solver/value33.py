"""Test a richer sampled river menu and a correction to betting values in actual flop training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile,ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    os.environ['R23_BUILD']=str(HERE/'build/rich33')

from balanced32 import GAMES
from opening31 import timing
from panel24 import write_csv
from prior31 import seeded,arguments,continuation
from query29 import load_query
from run import read,write,digest,reference_error
from screen import Screen
from trial31 import FILES

# The first three arms use equal update counts. Scale the forecast snapshot
# together with the update cap in the last arm.
ARMS={'base':(330,0,1.,216),'premium':(330,0,1.075,216),
      'deep':(330,575,1.,216),'short':(275,575,1.,180)}


def cases():
    for i,(key,ref) in enumerate(GAMES.items()):
        for mode in ('none','forest'):
            variants=list(ARMS)
            j=(2*i+int(mode=='forest'))%len(variants)
            for arm in variants[j:]+variants[:j]:
                yield f'{key}-{mode}-{arm}',ref,mode,arm


def train(runs,base):
    for name,ref,mode,arm in cases():
        d=runs/name
        if d.is_dir():continue
        src=base/ref/'game.json'
        cmd=[str(d),'--query',str(src),'--mode',mode,'--arm',arm]
        t=perf_counter()
        subprocess.run([sys.executable,Path(__file__).resolve(),*cmd],check=True,timeout=45)
        elapsed=perf_counter()-t
        write(d/'driver.json',dict(whole_s=elapsed,args=cmd,query_sha256=digest(src),threads=16))
        print(name,round(elapsed,5),flush=True)


def summary(runs,base):
    refs={}
    for name,ref,mode,arm in cases():
        d=runs/name
        if ref not in refs:refs[ref]=Screen(base/ref)
        q=refs[ref]
        gap=reference_error(q.pot,q.ref['br'])
        row=timing(d)
        spec=read(d/'solve.command')
        c=read(d/'candidate.json')
        steps,deep_pct,premium,snap=ARMS[arm]
        args=arguments(d,mode,16,0.,steps)
        args[args.index('forecast_at=216')]=f'forecast_at={snap}'
        if premium!=1:args.append(f'premium={premium}')
        def canonical(args):
            return [s if not s.startswith('prior=') else 'prior='+Path(s[6:]).name for s in args]
        if (gap>.01 or row['steps']!=steps or c['prior']!=mode or spec['overrides'] or
            read(d/'solve.json')!=continuation(q.game,deep_pct=deep_pct) or digest(d/'solve.json')!=c['inputs']['solve.json']
            or read(d/'driver.json')['query_sha256']!=digest(base/ref/'game.json')
            or canonical(spec['args'])!=canonical(args)):
            raise ValueError('Unmatched experiments or reference')
        result=q.compare(d)
        a,b=result['fixed_pct']
        r,s=result['flop_regret_pct']
        yield dict(**row,reference=ref,ref_pct=round(gap,8),deep_pct=deep_pct,premium=premium,forecast=snap,
                   fixed_oop=round(a,7),fixed_ip=round(b,7),fixed_mean=round((a+b)/2,7),
                   constrained_oop=round(r,7),constrained_ip=round(s,7),constrained_mean=round((r+s)/2,7))


def pack(file,runs,base):
    with ZipFile(file,'w',ZIP_DEFLATED) as z:
        for name,_,_,_ in cases():
            for k in FILES:z.write(runs/name/k,name+'/'+k)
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
    p.add_argument('--query',type=Path)
    p.add_argument('--mode')
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--train',action='store_true')
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    refs=a.references or a.runs
    if a.query:
        steps,deep_pct,premium,snap=ARMS[a.arm]
        if not seeded(a.runs,load_query(a.query),a.mode,16,0.,steps,deep_pct=deep_pct,premium=premium,forecast=snap):
            raise ValueError('Incompatible query')
    else:
        if a.train:train(a.runs,refs)
        if a.csv:write_csv(a.csv,list(summary(a.runs,refs)))
        if a.archive:pack(a.archive,a.runs,refs)
