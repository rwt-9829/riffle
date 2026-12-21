"""Compare initialization at equal work. The saved opponent can only provide a screen."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

if __name__=='__main__':
    os.environ['R23_BUILD']=str(Path(__file__).resolve().parent/'build/fast31')

from large30 import SETUPS
from panel24 import write_csv
from prior31 import arguments, continuation
from query30 import search_args
from run import FOREST_SHA, checked_game, digest, read, reference_error
from screen import Screen
from trial31 import FILES


def timing(d):
    g=checked_game(d)
    c,h,cmd=(read(d/f) for f in ('candidate.json','driver.json','solve.command'))
    t=c['cost']
    result=json.loads((d/'solve.out').read_text().splitlines()[-1])
    n=c['iterations']
    if (read(d/'solve.cost')!={k:t[k] for k in ('wall_s','cpu_s','rss_bytes')} or
            not 0<t['wall_s']<=t['end_to_end_s']<=h['whole_s'] or cmd['threads']!=16
            or c['threads']!=16 or h['threads']!=16 or c['seconds']!=0 or
            result.get('iter',result.get('iterations'))!=n or read(d/'policy.json')['scope']!='current_street'):
        raise ValueError('Different time or search settings')
    return dict(run=d.name,board=g['root']['board'],steps=n,whole_s=round(h['whole_s'],6),
                rss_bytes=t['rss_bytes']+t['driver_rss_bytes'],policy_sha256=digest(d/'policy.bin'),
                solver_sha256=cmd['binary_sha256'])


def fixed(runs,root,archive=None):
    for stack,(name,_) in SETUPS.items():
        path=root/name
        ref=Screen(path)
        gap=reference_error(ref.pot,ref.ref['br'])
        if gap>.01:
            raise ValueError('Loose reference')
        if archive:
            for f in ['game.json','grid.bin','policy.bin','policy.json','candidate.json',
                      'reference.out','reference.cost','reference.command']:
                archive.write(path/f,name+'/'+f)
            for f in sorted(path.glob('ref.'+str(ref.ref['iter'])+'.*')):
                archive.write(f,name+'/'+f.name)
        for mode in ('none','forest','tilt'):
            d=runs/f'{stack}-{mode}'
            row=timing(d)
            spec=read(d/'solve.command')
            c=read(d/'candidate.json')
            def clean(args):
                return [x if not x.startswith('prior=') else 'prior='+Path(x[6:]).name for x in args]
            if (row['steps']!=330 or c['prior']!=mode or spec['overrides'] or
                    c['prior_sha256']!=(None if mode=='none' else FOREST_SHA)
                    or c['inputs']['solve.json']!=digest(d/'solve.json')
                    or read(d/'driver.json')['query_sha256']!=digest(d/'game.json')
                    or read(d/'solve.json')!=continuation(ref.game)
                    or clean(spec['args'])!=clean(arguments(d,mode,16,0.,330))):
                raise ValueError('Unexpected prior, strategy or training menu')
            fixed=ref.compare(d)['fixed_pct']
            if archive:
                for f in FILES:
                    archive.write(d/f,d.name+'/'+f)
            yield dict(**row,ref_pct=round(gap,8),fixed_oop=round(fixed[0],7),
                       fixed_ip=round(fixed[1],7),fixed_mean=round(sum(fixed)/2,7))


def replays(runs,archive=None):
    for name,orig,n in [('new-kernel','three-BTN-250-reuse',199),('turn-replay','wide',95)]:
        d=runs/name
        row=timing(d)
        spec=read(d/'solve.command')
        if row['steps']!=n or (n==199 and (spec['args']!=search_args(16,0.,n,reuse=True)
                or spec['overrides'] or read(d/'solve.json')!=checked_game(d))):
            raise ValueError('Changes to replay')
        with ZipFile(Path(__file__).with_name('timed31.zip')) as z:
            for k in ['policy.json','policy.bin','game.json']:
                if (d/k).read_bytes()!=z.read(orig+'/'+k):
                    raise ValueError('Different strategy')
            if n==95:
                before=json.loads(z.read(orig+'/solve.json'))
                after=read(d/'solve.json')
                before.update(iterations=n,time_budget_s=0.)
                if (before!=after or spec['overrides']!={'NLHE_TURN_ONLY':'1'}):
                    raise ValueError('Turn game changed')
        if archive:
            for k in FILES:
                archive.write(d/k,name+'/'+k)
        yield dict(**row,original=orig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path)
    p.add_argument('--references',type=Path)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--replays',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    from contextlib import nullcontext
    with (ZipFile(a.archive,'w',ZIP_DEFLATED) if a.archive else nullcontext()) as z:
        data=list(fixed(a.runs,a.references or a.runs,z))
        checks=list(replays(a.runs,z))
    write_csv(a.csv,data)
    write_csv(a.replays,checks)
