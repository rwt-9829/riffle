"""High-SPR development tests. Screen against saved opponents or solve both full locks."""
import argparse
from pathlib import Path
import math
from zipfile import ZipFile,ZIP_DEFLATED

from bridge import convert
from branch29 import initial_pot
from panel24 import write_csv
from panel25 import reference_checks
from run import checked_game, read, reference_error
from screen import reports, Screen
from street30 import compare

SETUPS={50:('ref28-50-monotone',['28-50-monotone','28-focus-50-monotone','28-mono-frequency']),
        100:('ref26-srp-final',['27-srp-combined','27-srp-long','28-srp-tail'])}


def rows(root):
    for stack,(name,sources) in SETUPS.items():
        warm=root/name
        reference=Screen(warm)
        pot=initial_pot(reference.game)
        br=reference.ref['br']
        gap=reference_error(pot,br)
        if gap>.01:
            raise ValueError('Incomplete reference')
        responses=[[reference],[reference]]
        for p in range(2):
            for other in sources:
                src=root/other
                if not (src/f'lock{p}.cost').exists():
                    continue
                if checked_game(src)!=reference.game:
                    raise ValueError('Wrong counter-strategy')
                for row in reports(src/f'lock{p}.out'):
                    responses[p].append(Screen(src,step=row['iter'],tag=f'lock{p}',prefix=f'counter{p}'))
        for case in [sources[-1],f'30-warm-{stack}',f'30-generic-{stack}']:
            d=root/case
            if checked_game(d)!=reference.game:
                raise ValueError('Changed game')
            meta=read(d/'candidate.json')
            t=meta['cost']
            driver=read(d/'driver.json')
            if not t['wall_s']<=t['end_to_end_s']<=driver['whole_s']:
                raise ValueError('Bad timing record')
            g=convert(d,reverse=True,in_memory=True)
            fixed=reference.score(g)['fixed_pct']
            restricted=[min(o.values(g,7)[p] for o in responses[p]) for p in (0,1)]
            def lo(x):
                return max(0,math.floor(x*1e4)/1e4)
            loss=[lo(100*(pot-br[1-p]-restricted[p])/pot-.02) for p in (0,1)]
            mean=lo(50*(pot-sum(restricted))/pot-.01)
            yield dict(name=case,board=reference.game['root']['board'],initial_pot=pot,stack_bb=stack,
                       steps=meta['iterations'],whole_s=round(driver['whole_s'],6),
                       rss_bytes=t['driver_rss_bytes']+t['rss_bytes'],policy_sha256=meta['inputs']['policy.bin'],
                       ref_gap_pct=round(gap,8),fixed_oop=round(fixed[0],7),fixed_ip=round(fixed[1],7),
                       oop_floor=loss[0],ip_floor=loss[1],mean_floor=mean,
                       status='prior control' if case==sources[-1] else
                              'rejected' if max(loss+[mean])>=.2 else 'screen only')


def evaluate(root,stack,method,train,threads):
    """Reuse only the unrestricted solution of the identical public and private game."""
    baseline=root/SETUPS[stack][0]
    number=32 if method in ('independent','balanced') else 30
    d=root/f'{number}-{method}-{stack}'
    game=checked_game(baseline,benchmark=True)
    checks=reference_checks(baseline,game)
    flags=dict(x.split('=',1) for x in read(baseline/'reference.command')['args'][1:])
    if (any(flags.get(k)!=v for k,v in dict(exact_ai='1',direct='1',siso='1',groups='0',
           kr='48',kf='48',packed='1',batch='1',half='1',wide_average='24').items())
            or reference_error(initial_pot(game),checks[-1]['br'])>.01 or not 1<=threads<=64):
        raise ValueError('Expected a completed per-hand reference and a valid thread count')
    score=compare(d,game,baseline,checks,1,threads,1200,train)
    score.update(reference=baseline.name)
    return score


def archive(path,dirs,*,search_only=False):
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for d in dirs:
            for f in sorted(d.iterdir()):
                if (f.is_file() and (f.suffix in ('.json','.command','.out','.cost','.bin')
                        or f.name.startswith(('counter','ref.')) or f.name=='average')
                        and (not search_only or f.name.startswith(('candidate','driver','policy.',
                             'game.','solve.','grid.','features.','frequency.')))):
                    z.write(f,d.name+'/'+f.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--stack',type=int,choices=SETUPS)
    p.add_argument('--method',choices=['warm','generic','independent','balanced'])
    p.add_argument('--train',action='store_true')
    p.add_argument('--threads',type=int,default=16)
    a=p.parse_args()
    if bool(a.stack)!=bool(a.method) or (a.train and not a.stack):
        p.error('Pass --stack and --method together for full re-solves')
    if a.stack:
        data=[evaluate(a.root,a.stack,a.method,a.train,a.threads)]
        dirs=[a.root/data[0][k] for k in ('reference','run')]
    else:
        data=list(rows(a.root))
        dirs=[a.root/r['name'] for r in data if r['name'].startswith('30-')]
    if a.archive:
        archive(a.archive,dirs,search_only=not a.stack)
    write_csv(a.csv,data)
