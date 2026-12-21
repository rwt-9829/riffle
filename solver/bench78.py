"""Bracket timed Windows training with two unchanged reference workloads on the same local CPU."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from laptop72 import CAPTURE, CASES, estimates, verify, policy, audit_budget
from laptop400 import solve, training_game
from pilot76 import profiles, LABELS
from query29 import load_query
from run import read, write, digest, measure, checked_game

SEEDS=(1,61027,96013)
ORDER=('three','four','two')
PROBES=('srp-LJ-300','srp-CO-300','2sKsJs','AsKd7c')
STEPS=32
EXTRA=1.55  # upper envelope of recorded overhead after removing native setup


def inputs(key):
    if key in LABELS:
        return read(CAPTURE/'solves'/CASES[LABELS[key]]/'query.json')
    from probe73 import game
    return game(key)


def cases(reps,probes):
    for rep in range(reps):
        for name in ORDER[rep:]+ORDER[:rep]:
            yield name,rep,name
    if probes:
        for key in PROBES:
            yield key,0,'three'


def baseline(d, name, binary=None, launcher=None):
    src=CAPTURE/'solves'/CASES[LABELS[name]]
    args=read(src/'solve.command')['args']
    args=[f'iters={STEPS}' if x.startswith('iters=') else 'time_s=0' if x.startswith('time_s=') else x for x in args]
    if binary:
        d.mkdir(parents=True)
        shutil.copyfile(src/'solve.json',d/'solve.json')
        measure(d,'solve',binary,args,8,launcher=launcher)
    cmd=read(d/'solve.command')
    events=list(map(json.loads,(d/'solve.out').read_bytes().splitlines()))
    if (read(d/'solve.json')!=read(src/'solve.json') or cmd['args']!=args or cmd['overrides'] or
        cmd['threads']!=8 or events[-1]['iter']!=STEPS or events[0]['setup']['kt']!=49):
        raise ValueError('Altered calibration')
    return events[-1]['solve_s'],cmd['binary_sha256'],digest(d/'grid.bin')


def limits(rate):
    return round(7.5/rate,6),round(8.1/rate,6)


def trials(reps,probes):
    for key,rep,ref in cases(reps,probes):
        yield key,rep,ref,SEEDS[rep],inputs(key)


def collect(root,reps,probes,control,binary,launcher,*,panel=None,plan='pot',multiplier=1.):
    slow={k:v*multiplier for k,v in profiles()}
    for key,rep,ref,seed,query_game in (trials(reps,probes) if panel is None else panel):
        d=root/f'{key}-{rep}'
        if (d/'files.json').exists():continue
        d.mkdir(parents=True)
        write(d/'query.json',query_game)
        before=baseline(d/'before',ref,control,launcher)[0]
        scale=STEPS*slow[ref]/before
        pace,seconds=limits(scale)
        row=solve(d/'query.json',d/'strategy',binary=binary,launcher=launcher,
                  seed=seed,pace=pace,seconds=seconds,plan=plan)
        after=baseline(d/'after',ref,control,launcher)[0]
        write(d/'files.json',{f.relative_to(d).as_posix():digest(f) for f in d.rglob('*') if f.is_file()})
        print(key,rep,before,after,row['steps'],row['turn_visits'],row['setup_s'],row['search_s'],
              round((row['setup_s']+row['search_s'])*STEPS*slow[ref]/after+EXTRA,4),flush=True)


def report(root,reps,probes,*,panel=None,plan='pot',multiplier=1.):
    slow={k:v*multiplier for k,v in profiles()}
    engines=set()
    calibration={}
    for key,rep,ref,seed,query_game in (trials(reps,probes) if panel is None else panel):
        d=root/f'{key}-{rep}'
        for n,h in read(d/'files.json').items():
            if digest(d/n)!=h: raise ValueError(d/n)
        src=d/'strategy'
        query=d/'query.json'
        before,b1,g1=baseline(d/'before',ref)
        after,b2,g2=baseline(d/'after',ref)
        if b1!=b2 or g1!=g2 or calibration.setdefault(ref,g1)!=g1:
            raise ValueError('Different work in calibration')
        rate=STEPS*slow[ref]/before
        holdout=STEPS*slow[ref]/after
        pace,seconds=limits(rate)
        c=read(src/'candidate.json')
        driver=read(src/'driver.json')
        spec=read(src/'solve.command')
        engines.add((b1,spec['binary_sha256']))
        setup,=[r['setup'] for r in map(json.loads,(src/'solve.out').read_bytes().splitlines()) if 'setup' in r]
        end=json.loads((src/'solve.out').read_bytes().splitlines()[-1])
        work=c['turn_budget']
        audit_budget(work,end['iter'])
        game=checked_game(src)
        opts=dict(x.split('=',1) for x in spec['args'][1:])
        expected=dict(threads='8',iters='400',time_s=str(seconds),pace_s=str(pace),
                      siso='0',seed=str(seed),kt='3',kr='2',kf='1',checkdown='0',river75='3',
                      avg_river='0',eval_every='-1',batch='1',exact_ai='1',factor_ai='1',flop_nodes='3')
        if (len(engines)!=1 or spec['overrides'] or any(opts[k]!=v for k,v in expected.items())
                or end['iter']!=c['iterations'] or c['pace_s']!=pace or c['seconds']!=seconds
                or driver['query_sha256']!=digest(query) or load_query(query)!=game or read(query)!=query_game
                or c['settings']['plan']!=plan or training_game(game,plan)!=read(src/'solve.json') or setup['threads']!=8
                or policy(src/'grid.bin', read(src/'policy.json')).tobytes()!=(src/'policy.bin').read_bytes()):
            raise ValueError(d)
        cost=c['cost']
        elapsed=setup['setup_s']+end['solve_s']
        lower=elapsed*rate+EXTRA
        upper=elapsed*holdout+EXTRA
        yield dict(game=key,rep=rep,seed=seed,board=game['root']['board'],baseline_menu=ref,
                   steps=c['iterations'],sampled_turns=sum(work['visits']),min_visits=min(work['visits']),
                   max_visits=max(work['visits']),forest=c['forest_used'],setup_s=setup['setup_s'],
                   search_s=end['solve_s'],local_process_s=round(cost['wall_s'],6),
                   local_driver_s=round(driver['whole_s'],6),
                   local_peak_bytes=cost['rss_bytes']+cost['driver_rss_bytes'],
                   calibration_before_s=before,calibration_after_s=after,pace_s=pace,cutoff_s=seconds,
                   before_estimate_s=round(lower,5),after_estimate_s=round(upper,5),
                   both_under_10=max(lower,upper)<10,policy_sha256=c['inputs']['policy.bin'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--train',action='store_true')
    p.add_argument('--binary',type=Path)
    p.add_argument('--control',type=Path)
    p.add_argument('--launcher',type=Path)
    p.add_argument('--reps',type=int,default=3,choices=(1,2,3))
    p.add_argument('--probes',action='store_true')
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    verify()
    for row in estimates():
        src=CAPTURE/'solves'/row['source'] if row['profile']!='replay' else CAPTURE/'verification'
        setup=json.loads((src/'solve.out').read_bytes().splitlines()[0])['setup']['setup_s']
        if row['overhead_s']-setup>EXTRA:
            raise ValueError('Changed overhead')
    if a.train:
        collect(a.root,a.reps,a.probes,a.control.resolve(),a.binary.resolve(),a.launcher)
    result=list(report(a.root,a.reps,a.probes))
    if a.csv:
        with a.csv.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=result[0])
            w.writeheader()
            w.writerows(result)
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for k,r,_ in cases(a.reps,a.probes):
                d=a.root/f'{k}-{r}'
                for n in ['files.json',*read(d/'files.json')]:
                    z.write(d/n,d.name+'/'+n)
    print(sum(x['steps']==400 and x['both_under_10'] for x in result),'of',len(result),flush=True)

