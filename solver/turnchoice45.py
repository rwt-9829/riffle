"""100bb pre-action flops. Freeze each policy and its unprojected diagnostic before judging."""
import argparse
from pathlib import Path
import os
import json
import sys
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile,ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
if __name__=='__main__':os.environ['R23_BUILD']=str(HERE/'build/select45')

from branch29 import initial_pot
from panel24 import write_csv
from panel43 import games,query,game_from
from prior31 import arguments,continuation,seeded,prior_sha
from query29 import load_query
from query30 import DEFAULT_TIME
from ranges import flop
from run import checked_game,digest,read,write
from trial31 import FILES


ARMS=('static','value','frequency','both')
KEYS=('2sKsJs','AsKd7c','srp-LJ-300','srp-CO-300')


def inputs(key):
    if key.startswith('srp-'):
        return game_from(query(games()['queries'][key]))
    return flop('100-srp',key)


def cases(keys=KEYS,arms=ARMS):
    for i,key in enumerate(keys):
        start=i%len(arms)
        for arm in arms[start:]+arms[:start]:
            yield key,arm


def trial(d,source,game,arm,replay=None):
    with TemporaryDirectory(dir=d.parent) as tmp:
        q=Path(tmp)/'input.json'
        write(q,game)
        out=Path(tmp)/d.name
        args=[sys.executable,HERE/source,out,'--query',q,'--arm',arm,'--threads',str(replay or 16)]
        if replay:
            args+=['--steps',str(read(d/'candidate.json')['iterations']),'--seconds','0']
            split=read(d/'candidate.json').get('split')
            if split:
                args+=['--split-at',str(split['step'])]
        t=perf_counter()
        subprocess.run(args,check=True)
        wall=perf_counter()-t
        if replay:
            if read(out/'candidate.json')['inputs']!=read(d/'candidate.json')['inputs']:
                raise ValueError('Different policy, baseline or inputs in fixed-work replay')
        else:
            write(out/'driver.json',dict(query_sha256=digest(q),threads=16,whole_s=wall))
            out.rename(d)


def normalized(args):
    return [s if not s.startswith('prior=') else 'prior='+Path(s[6:]).name for s in args]


def check(d,game,args,cfg,*,groups=1,mode='forest',rivers=2):
    g=checked_game(d,benchmark=True)
    c,h,spec=[read(d/f) for f in ('candidate.json','driver.json','solve.command')]
    lines=[json.loads(x) for x in (d/'solve.out').read_text().splitlines()]
    head,=[r['setup'] for r in lines if 'setup' in r]
    t=c['cost']
    if (g!=game or h['query_sha256']!=digest(d/'game.json') or
        read(d/'solve.json')!=cfg or c['inputs']['solve.json']!=digest(d/'solve.json') or
        c['inputs']['average']!=digest(d/'average') or c['prior_sha256']!=prior_sha(mode) or
        c['method']!='opening' or c['prior']!=mode or read(d/'policy.json')['scope']!='current_street' or
        spec['overrides'] or head['kt']!=49 or head['kr']!=rivers or head['groups']!=groups or head['lock']!=-1 or
        normalized(spec['args'])!=normalized(args) or spec['threads']!=16 or h['threads']!=16 or
        c['threads']!=16 or c['seconds']!=DEFAULT_TIME or not 20<=c['iterations']<=10000 or
        c['iterations']!=lines[-1]['iter'] or read(d/'solve.cost')!={k:t[k] for k in ('rss_bytes','cpu_s','wall_s')}
        or not 0<t['wall_s']<=t['end_to_end_s']<=h['whole_s'] or not 0<t['rss_bytes'] or not 0<t['driver_rss_bytes']):
        raise ValueError(f'Unexpected timing, policy or game at {d}')
    rss=t['rss_bytes']+t['driver_rss_bytes']
    pot=initial_pot(g)
    return dict(run=d.name,board=g['root']['board'],initial_pot=pot,spr=round(min(g['root']['stack'])/pot,5),
                steps=c['iterations'],whole_s=round(h['whole_s'],6),rss_bytes=rss,
                resources=h['whole_s']<10 and rss<4e9,policy_sha256=digest(d/'policy.bin'),
                binary_sha256=spec['binary_sha256']),lines


def audit(d,game,arm):
    plan=arm if arm!='static' else None
    args=arguments(d,'forest',16,DEFAULT_TIME,10000,turn_plan=plan)+['save_unprojected=average']
    r,lines=check(d,game,args,continuation(game,turn_plan=plan))
    picked=[l['picked_turn'] for l in lines if 'picked_turn' in l]
    counts=[None]*4
    if plan in ('value','frequency'):
        q,=picked
        if q['step']!=128 or q['criterion']!=ARMS.index(plan) or r['steps']<=128:
            raise ValueError('Missing selection or no training after selection')
        a,b=q['by_seat']
        if sum(a[2:]+b[2:]) or sum(a)!=sum(b) or not sum(a):
            raise ValueError('Invalid number of public choices')
        counts=a[:2]+b[:2]
    elif picked:raise ValueError('Unexpected choice')
    return dict(**r,arm=arm,oop_small=counts[0],oop_big=counts[1],ip_small=counts[2],ip_big=counts[3])


def batch(a,items,source,audit):
    a.root.mkdir(exist_ok=True,parents=True)
    data=[]
    for key,arm in items:
        d=a.root/(key+'-'+arm)
        game=inputs(key)
        if a.replay or (a.time and not d.exists()):
            trial(d,source,game,arm,a.replay)
        row=audit(d,game,arm)
        print(d.name,row['steps'],row['whole_s'],row['rss_bytes'],flush=True)
        data.append(row)
    if len({x['binary_sha256'] for x in data})!=1:raise ValueError('Inconsistent solver builds')
    if a.csv:write_csv(a.csv,data)
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for row in data:
                for k in FILES+['average']:z.write(a.root/row['run']/k,row['run']+'/'+k)


def parser(doc,arms):
    p=argparse.ArgumentParser(description=doc)
    p.add_argument('root',type=Path)
    p.add_argument('--query',type=Path)
    p.add_argument('--arm',choices=arms)
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--seconds',type=float,default=DEFAULT_TIME)
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--time',action='store_true')
    group.add_argument('--replay',type=int)
    return p


if __name__=='__main__':
    a=parser(__doc__,ARMS).parse_args()
    if a.query:
        if not seeded(a.root,load_query(a.query),'forest',a.threads,a.seconds,a.steps,
                      turn_plan=a.arm if a.arm!='static' else None,keep_unprojected=True):
            raise ValueError('Expected compatible opening')
    else:
        batch(a,cases(),'turnchoice45.py',audit)
