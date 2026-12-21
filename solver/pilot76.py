"""Audit the first 400-update Windows trials and replay the adaptive turn draws."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from laptop72 import audit_budget, CAPTURE, CASES, digest, estimates, policy, read, verify

LABELS = dict(three='short',two='two',four='four')
PREFIX = dict(base='pinned-base',live='pinned-live',flat='haswell-flat-fullcfr',control='native-fullcfr')


def profiles():
    row = {r['profile']:r for r in estimates()}
    for name,source in LABELS.items():
        base=row['long' if name=='three' else source]
        # Approximate the 300-step slowdown on the two alternative trees.
        yield name,base['search_s']/base['recorded_steps']*(1 if name=='three' else 1.81)


def read_case(root,rep,name,engine,turns,kr,rate=None):
    src=CAPTURE/'solves'/CASES[LABELS[name]]
    steps = 32 if engine=='base' else 400
    d=root/f'isolated{rep}-{name}-{PREFIX[engine]}-{turns}-{kr}-2-{steps}-8'
    c=read(d/'cost.json')
    logs=list(map(json.loads,(d/'solve.out').read_bytes().splitlines()))
    head,end=logs[0]['setup'],logs[-1]
    if (read(d/'game.json')!=read(src/'game.json') or read(d/'solve.json')!=read(src/'solve.json')
            or digest(d/'grid.bin')!=c['grid'] or head['nodes']!=c['actions'] or c['search']!=end['solve_s']
            or c['setup']!=head['setup_s'] or c['rss']!=end['peak_rss_gb'] or c['process']<c['search']
            or (head['kt'],head['kr'],head['threads'],end['iter'])!=(turns,kr,8,steps)):
        raise ValueError(d)
    policy(d/'grid.bin',read(src/'policy.json'))
    args=read(src/'solve.command')['args']
    opts=dict(v.split('=',1) for v in args[1:])
    opts.update(time_s='0',iters=str(steps))
    if turns<49:
        opts.update(kt=str(turns),kr=str(kr),siso='0',checkdown='0')
    if rate is not None:
        opts.update(pace_s=str(round(7.15/rate,5)))
        audit_budget(logs[1]['turn_budget'],steps)
    if c['args']!=['solve.json']+[k+'='+v for k,v in opts.items()]:
        raise ValueError('Unexpected training arguments in '+str(d))
    return d,c,logs


def replay(src,out,binary,c,logs,launcher):
    dst=out/src.name
    dst.mkdir(parents=True)
    meta=logs[1]['turn_budget']
    args=[v for v in c['args'] if not v.startswith('pace_s=')]
    args.append('turn_blocks='+','.join(map(str,meta['sizes'])))
    (dst/'solve.json').write_bytes((src/'solve.json').read_bytes())
    invocation=dict(binary=digest(binary),args=args)
    env=dict(os.environ,OMP_NUM_THREADS='8',OMP_PROC_BIND='false')
    with (dst/'solve.out').open('wb') as stdout, (dst/'solve.err').open('wb') as stderr:
        subprocess.run([*([launcher] if launcher else []),binary,*args],cwd=dst,check=True,
                       env=env,stdout=stdout,stderr=stderr)
    (dst/'solve.command').write_text(json.dumps(invocation)+'\n')
    return check_replay(dst,c,logs)


def check_replay(dst,c,logs):
    actual=list(map(json.loads,(dst/'solve.out').read_bytes().splitlines()))
    meta=logs[1]['turn_budget']
    args=[v for v in c['args'] if not v.startswith('pace_s=')]
    args.append('turn_blocks='+','.join(map(str,meta['sizes'])))
    spec=read(dst/'solve.command')
    if (spec['args']!=args or digest(dst/'grid.bin')!=c['grid'] or actual[1]['turn_budget']!=meta
            or actual[-1]['iter']!=400):
        raise ValueError('Changed replay '+str(dst))
    return spec['binary']


def collect(root,checks,launcher,binaries):
    for rep in [0,1]:
        for name,slow in profiles():
            d,base,_=read_case(root,rep,name,'base',49,2)
            rate=slow*32/base['search']
            savings={}
            for turns in (3,5):
                live=read_case(root,rep,name,'live',turns,1)[1]
                flat=read_case(root,rep,name,'flat',turns,1)[1]
                if live['grid']!=flat['grid']: raise ValueError('Different flat policy')
                savings[turns]=round(100*(1-flat['search']/live['search']),3)
            src,c,logs=read_case(root,rep,name,'control',3,2,rate)
            meta=logs[1]['turn_budget']
            matches={}
            for which in ('control','compact'):
                dst=checks/which
                if which in binaries:
                    replay(src,dst,binaries[which],c,logs,launcher)
                if (dst/src.name).exists():
                    matches[which]=check_replay(dst/src.name,c,logs)
                    if read(dst/src.name/'solve.json')!=read(src/'solve.json'):
                        raise ValueError('Changed training tree')
            yield dict(rep=rep,menu=name,calibration_s=base['search'],scale=round(rate,6),
                       steps=c['steps'],sampled_turns=sum(meta['visits']),min_visits=min(meta['visits']),
                       max_visits=max(meta['visits']),setup_s=c['setup'],search_s=c['search'],
                       local_process_s=round(c['process'],6),peak_gb=c['rss'],
                       projected_app_s=round(c['search']*rate+1.75,6),flat_saved_kt3_pct=savings[3],
                       flat_saved_kt5_pct=savings[5],grid_sha256=c['grid'],control_replay=matches.get('control'),
                       compact_replay=matches.get('compact'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--checks',type=Path)
    p.add_argument('--build',type=Path,help='Replay with control and compact from build76.py')
    p.add_argument('--launcher',type=Path)
    a=p.parse_args()
    verify()
    bins={v:(a.build/v/'fullcfr.exe').resolve() for v in ('control','compact')} if a.build else {}
    checks=a.checks or a.root/'replays'
    result=list(collect(a.root,checks,a.launcher,bins))
    print('Seconds',*[r['projected_app_s'] for r in result])
    print('Median flat savings',median(r[f'flat_saved_kt{k}_pct'] for r in result for k in (3,5)))
    if a.csv:
        with a.csv.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=result[0])
            w.writeheader()
            w.writerows(result)
    if a.archive:
        if not all(r['control_replay'] and r['compact_replay'] for r in result):
            raise ValueError('Archive requires both replays')
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for f in sorted(a.root.glob('isolated[01]-*/*')):
                z.write(f,f.relative_to(a.root))
            for f in sorted(checks.glob('*/isolated[01]-*/*')):
                z.write(f,'replays/'+f.relative_to(checks).as_posix())

