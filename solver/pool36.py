"""Paired warm-start experiments with identical downstream CFR on single-raised flops."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile,ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    os.environ['R23_BUILD']=str(HERE/'build/pool36')

from balanced32 import GAMES
from opening31 import timing
from panel24 import write_csv
from prior31 import arguments,continuation
from run import FOREST_SHA,checked_game,digest,read,reference_error,write
from screen import Screen
from trial31 import FILES

# Use the first checkpoint below the cutoff on the continuing 100bb job.
DEEP='ref28-100-monotone-2'
REFS={**GAMES,'deep':DEEP}


def cases():
    for i,(board,ref) in enumerate(REFS.items()):
        for j,n in enumerate((80,330)):
            for mode in (('product','forest') if (i+j)%2 else ('forest','product')):
                yield f'{board}-{mode}-{n}',ref,mode,n


def train(runs,base):
    for name,ref,mode,n in cases():
        d=runs/name
        if (d/'driver.json').is_file():continue
        src=base/ref/'game.json'
        start=perf_counter()
        subprocess.run([sys.executable,HERE/'benchmark30.py',d,'--query',src,'--opening-prior',mode,
                        '--threads','16','--steps',str(n),'--seconds','0'],check=True,timeout=40)
        wall=perf_counter()-start
        write(d/'driver.json',dict(whole_s=wall,threads=16,query_sha256=digest(src)))
        print(name,round(wall,6),flush=True)


def reference(d):
    r=Screen(d,step=400 if d.name==DEEP else None)
    log=[json.loads(line) for line in (d/'reference.out').read_text().splitlines()]
    setup,=[x['setup'] for x in log if 'setup' in x]
    if (reference_error(r.pot,r.ref['br'])>.01 or
            (setup['groups'],setup['kt'],setup['kr'],setup['lock'])!=(0,49,48,-1)):
        raise ValueError('Unfinished or incomplete reference')
    return r


def scores(runs,base):
    def canonical(args):
        return [s if not s.startswith('prior=') else 'prior='+Path(s[6:]).name for s in args]
    refs={ref:reference(base/ref) for ref in REFS.values()}
    binaries=set()
    for name,ref,mode,n in cases():
        d=runs/name
        r=refs[ref]
        row=timing(d)
        spec=read(d/'solve.command')
        binaries.add(spec['binary_sha256'])
        c=read(d/'candidate.json')
        if (len(binaries)!=1 or c['prior']!=mode or c['prior_sha256']!=FOREST_SHA or
                checked_game(d,benchmark=True)!=r.game or row['steps']!=n or
                spec['overrides'] or canonical(spec['args'])!=canonical(arguments(d,mode,16,0.,n))
                or read(d/'solve.json')!=continuation(r.game) or digest(d/'solve.json')!=c['inputs']['solve.json']
                or read(d/'driver.json')['query_sha256']!=digest(base/ref/'game.json')):
            raise ValueError('Mismatched policy, game or search settings')
        stat=r.compare(d)
        a,b=stat['fixed_pct']
        x,y=stat['flop_regret_pct']
        yield dict(**row,ref=ref,ref_steps=r.ref['iter'],gap=round(reference_error(r.pot,r.ref['br']),8),
                   fixed_oop=round(a,7),fixed_ip=round(b,7),fixed_mean=round((a+b)/2,7),
                   constrained_oop=round(x,7),constrained_ip=round(y,7),constrained_mean=round((x+y)/2,7))


def archive(path,runs,base):
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for name,*_ in cases():
            for file in FILES:z.write(runs/name/file,name+'/'+file)
        for name in REFS.values():
            d=base/name
            for k in ['game.json','grid.bin','candidate.json','policy.json','policy.bin',
                      'reference.out','reference.command']+([] if name==DEEP else ['reference.cost']):
                z.write(d/k,name+'/'+k)
            step=reference(d).ref['iter']
            for f in sorted(d.glob(f'ref.{step}.*')):z.write(f,name+'/'+f.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path)
    p.add_argument('--references',type=Path)
    p.add_argument('--train',action='store_true')
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    base=a.references or a.runs
    if a.train:train(a.runs,base)
    if a.csv:write_csv(a.csv,list(scores(a.runs,base)))
    if a.archive:archive(a.archive,a.runs,base)
