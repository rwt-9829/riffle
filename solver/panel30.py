"""Uniform boards, independent deals for three opening sizes and four positions."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__=='__main__':
    os.environ['R23_BUILD']=str(Path(__file__).resolve().parent/'build/fast30')

from branch29 import initial_pot
from bridge import FULLCFR
from draw29 import CARDS, CHARTS, POSITIONS, query
from panel24 import write_csv
from query29 import game_from
from query30 import search_args, size_of, working_set, TABLE_BUDGET, DEFAULT_TIME
from run import checked_game, read, write, digest
from street30 import compare_all

SEED=2026121430
HERE=Path(__file__).resolve().parent
MANIFEST=HERE/'random30.json'


def games():
    rng=random.Random(SEED)
    specs={}
    for pos in POSITIONS:
        for opening in (300,250,200):
            key=f'three-{pos}-{opening}'
            specs[key]=dict(line='3bp',ip=pos,open=opening,deal=''.join(rng.sample(CARDS,5)))
    return dict(seed=SEED,charts=digest(CHARTS),seconds=DEFAULT_TIME,threads=16,queries=specs)


def trial(d,q,replay,*,extra=(),threads=16):
    with TemporaryDirectory(dir=d.parent) as t:
        cfg=Path(t)/'input.json'
        out=Path(t)/d.name
        write(cfg,q)
        args=['--query',str(cfg),'--threads',str(replay or threads),*extra]
        if replay:
            args.extend(['--steps',str(read(d/'candidate.json')['iterations']),'--seconds','0'])
        start=perf_counter()
        subprocess.run([sys.executable,HERE/'benchmark30.py',out,*args],check=True,stdout=subprocess.DEVNULL)
        elapsed=perf_counter()-start
        write(out/'driver.json',dict(query_sha256=digest(cfg),whole_s=elapsed,threads=replay or threads))
        cfg.rename(out/'input.json')
        if replay:
            if read(out/'candidate.json')['inputs']!=read(d/'candidate.json')['inputs']:
                raise ValueError('Different strategy on replay')
        else:
            out.rename(d)


def audit(d,s,q):
    g=checked_game(d,benchmark=True)
    r=g['root']
    c=read(d/'candidate.json')
    h=read(d/'driver.json')
    cmd=read(d/'solve.command')
    t=c['cost']
    size=size_of(g)
    head,*_,end=[json.loads(x) for x in (d/'solve.out').read_text().splitlines()]
    if (g!=game_from(q) or h['query_sha256']!=digest(d/'input.json') or q!=read(d/'input.json')
            or not 0<t['wall_s']<=t['end_to_end_s']<=h['whole_s'] or h['threads']!=16
            or c['threads']!=16 or c['seconds']!=DEFAULT_TIME or cmd['overrides']
            or c['iterations']!=end['iter'] or read(d/'solve.cost')!={k:t[k] for k in ('wall_s','cpu_s','rss_bytes')}
            or read(d/'policy.json')['scope']!='current_street' or (d/'average.state').exists()):
        raise ValueError(f'Changed strategy, resource accounting or range at {d.name}')
    setup=head['setup']
    if working_set(g,tables=size)<TABLE_BUDGET:
        if (cmd['args']!=search_args(16,DEFAULT_TIME,10000) or c['method']!='street'
                or read(d/'solve.json')!=g or c['table_bytes']!=size or setup['groups'] or setup['kr']!=48):
            raise ValueError('Expected packed per-hand flop search')
    elif (c['method']!='matrix' or setup['groups']!=1 or setup['kr']!=2 or not c.get('factor') or
          cmd['args'][-4:]!=['exact_ai=1','batch=1','factor_ai=1','checkdown=1.0']):
        raise ValueError('Expected sampled matrix search')
    pot=initial_pot(g)
    rss=t['rss_bytes']+t['driver_rss_bytes']
    return dict(run=d.name,board=r['board'],ip=s['ip'],open_bb=s['open']/100,initial_pot=pot,
                spr=round(min(r['stack'])/pot,5),oop_hands=setup['hands'][0],ip_hands=setup['hands'][1],
                method=c['method'],steps=c['iterations'],whole_s=round(h['whole_s'],6),rss_bytes=rss,
                resources=h['whole_s']<10 and rss<4_000_000_000,policy_sha256=c['inputs']['policy.bin'],
                solver_binary=cmd['binary_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path,help='Policy archive only, use street30.py for full judge outputs')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--time',action='store_true')
    mode.add_argument('--replay',type=int,metavar='THREADS')
    mode.add_argument('--train',action='store_true')
    p.add_argument('--case',choices=list(games()['queries']))
    a=p.parse_args()
    if games()!=read(MANIFEST):
        raise ValueError('Draw or parameters changed')
    a.root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for key,s in games()['queries'].items():
        if a.case and a.case!=key:
            continue
        d=a.root/key
        q=query(s)
        if a.replay or (a.time and not d.exists()):
            trial(d,q,a.replay)
        row=audit(d,s,q)
        print(key,row['board'],row['steps'],row['whole_s'],row['rss_bytes'],row['method'],row['resources'],flush=True)
        if a.train:
            z,=compare_all([d],train=True)
            row.update(z)
        rows.append(row)
    if a.csv:
        write_csv(a.csv,rows)
    if a.archive:
        from panel29 import bundle
        bundle(a.archive,[a.root/x['run'] for x in rows])
