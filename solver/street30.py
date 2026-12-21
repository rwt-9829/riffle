"""Offline evaluation of a delivered flop. Lock each seat separately in the full input game."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

if __name__=='__main__':
    os.environ['R23_BUILD']=str(Path(__file__).resolve().parent/'build/fast30')

from branch29 import initial_pot
from bridge import FULLCFR, convert
from lock27 import solve_lock, summarize, verify_lock
from panel24 import write_csv
from panel25 import reference_checks
from query30 import size_of
from run import checked_game, digest, read, reference_error
from screen import reference, Screen


def baseline(first,game,stem,threads,train):
    # A checkpoint is reused only when the entire game, including both ranges, matches.
    start=None
    checks=[]
    sources=[]
    for i in range(6):
        warm=first.parent/(stem+str(i))
        if train and not warm.exists():
            if start is None:
                half=size_of(game,True)>8_000_000_000
            reference(warm,first,iters=1200 if i else (4000 if half else 1600),every=400,
                      threads=threads,half=half,direct=not i,save=True,packed=True,beta=.25,
                      resume=start,wide_average=24 if half else False)
        records=reference_checks(warm,game)
        cmd=read(warm/'reference.command')
        opts=dict(x.split('=',1) for x in cmd['args'][1:])
        half=int(opts['half'])
        if (any(opts.get(k)!=v for k,v in dict(exact_ai='1',direct='1',siso='1',groups='0',
                kr='48',kf='48',packed='1',batch='1',exits='ref',fixed_flop='grid.bin').items())
                or not cmd.get('regrets_sha256') or cmd.get('shared_reference')
                or (warm/'grid.bin').read_bytes()!=convert(warm,reverse=True,in_memory=True).tobytes()
                or (i and opts['load_regrets']!='../'+start.name+'/regrets')):
            raise ValueError('Expected a full per-hand reference for the same game')
        checks.extend(records)
        sources.append(warm)
        if reference_error(initial_pot(game),records[-1]['br'])<=.01:
            return warm,checks,half,sources
        start=warm
    raise ValueError('Unrestricted reference still above 0.01%')


def compare(d,game,warm,checks,half,threads,steps,train):
    if checked_game(d)!=game:
        raise ValueError('All strategies in one comparison must play the same full game')
    c=read(d/'candidate.json')
    t=c['cost']
    h=read(d/'driver.json') if (d/'driver.json').is_file() else None
    if (read(d/'solve.cost')!={k:t[k] for k in ('cpu_s','wall_s','rss_bytes')}
            or (h and not 0<t['wall_s']<=t['end_to_end_s']<=h['whole_s'])):
        raise ValueError('Inconsistent solver timings')
    pot=initial_pot(game)
    fixed=Screen(warm).compare(d)['fixed_pct']
    locks={}
    for p in (0,1):
        if train and not (d/f'lock{p}.cost').exists():
            solve_lock(d,p,threads,game,warm,steps,half,skip_zero=True)
        locks[p]=verify_lock(d,p,game,warm,steps,half,skip_zero=True)
    bounds=summarize(pot,checks[-1],checks,locks)
    rss=t['rss_bytes']+t['driver_rss_bytes']
    cost=[x['cost'] for x in locks.values()]
    passed=all(bounds[k+'_status']=='pass' for k in ('oop','ip','mean'))
    return dict(run=d.name,board=game['root']['board'],initial_pot=pot,updates=c['iterations'],
                whole_s=round(h['whole_s'],6) if h else None,rss_bytes=rss,
                solver_sha256=c['inputs']['policy.bin'],oop_fixed_pct=round(fixed[0],7),
                ip_fixed_pct=round(fixed[1],7),**bounds,paired_pass=passed,
                meets_target=(h['whole_s']<10 and rss<4_000_000_000 and passed) if h else None,
                lock_s=round(sum(x['wall_s'] for x in cost),3),lock_peak_bytes=max(x['rss_bytes'] for x in cost))


def compare_all(paths,*,stem=None,threads=16,steps=600,train=False,archive=None):
    first=paths[0]
    if not 1<=threads<=64 or steps<3 or any(d.parent.resolve()!=first.parent.resolve() for d in paths):
        raise ValueError('Use sibling directories with positive thread and update counts')
    game=checked_game(first)
    if game['root']['street']!='flop':
        raise ValueError('Expected a flop strategy')
    if stem is None:
        stem=first.name+'-ref'
    if Path(stem).name!=stem or not stem:
        raise ValueError('Expected a reference name prefix')
    warm,checks,half,sources=baseline(first,game,stem,threads,train)
    costs=[read(w/'reference.cost') for w in sources]
    result=[]
    for d in paths:
        row=compare(d,game,warm,checks,half,threads,steps,train)
        row.update(reference=warm.name,reference_s=round(sum(c['wall_s'] for c in costs),3),
                   reference_peak_bytes=max(c['rss_bytes'] for c in costs))
        print(json.dumps(row),flush=True)
        result.append(row)
    if archive:
        with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as z:
            for d in paths+sources:
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.name not in ('regrets','average.state') and (
                            f.suffix in ('.json','.bin','.command','.out','.cost') or
                            f.name.startswith(('counter','ref.')) or f.name=='average'):
                        z.write(f,d.name+'/'+f.name)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('strategies',nargs='+',type=Path)
    p.add_argument('--train',action='store_true')
    p.add_argument('--stem',help='Shared reference name prefix within the parent folder')
    p.add_argument('--threads',type=int,default=16)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    rows=compare_all(a.strategies,stem=a.stem,threads=a.threads,steps=a.steps,train=a.train,archive=a.archive)
    if a.csv:
        write_csv(a.csv,rows)
