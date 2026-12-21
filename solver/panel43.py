"""Random six-max 100bb single-raised flops. Freeze each timed policy before re-solving."""
import argparse
from pathlib import Path
import json
import os
import random
from zipfile import ZipFile,ZIP_DEFLATED
HERE=Path(__file__).resolve().parent
if __name__=='__main__':os.environ['R23_BUILD']=str(HERE/'build/fast31')
from draw29 import POSITIONS,CHARTS,CARDS,query
from branch29 import initial_pot
from panel24 import write_csv
from panel30 import trial
from prior31 import arguments,continuation
from query29 import game_from
from query30 import DEFAULT_TIME,size_of
from run import FOREST_SHA,checked_game,read,digest
from trial31 import FILES

MANIFEST=HERE/'random43.json'


def games():
    seed=2026121443
    rng=random.Random(seed)
    specs={}
    for pos in POSITIONS:
        for size in (300,250,200):
            specs[f'srp-{pos}-{size}']=dict(ip=pos,open=size,line='srp',deal=''.join(rng.sample(CARDS,3)))
    return dict(queries=specs,charts=digest(CHARTS),seed=seed,prior=FOREST_SHA,
                seconds=DEFAULT_TIME,threads=16,options=['--opening-prior','forest'])


def audit(d,spec):
    q=query(spec)
    g=checked_game(d,benchmark=True)
    h,c,cmd=[read(d/f) for f in ('driver.json','candidate.json','solve.command')]
    cost=c['cost']
    lines=[json.loads(x) for x in (d/'solve.out').read_text().splitlines()]
    head,=[x['setup'] for x in lines if 'setup' in x]
    def normalize(args):
        return [s if not s.startswith('prior=') else 'prior='+Path(s[6:]).name for s in args]
    if (q!=read(d/'input.json') or g!=game_from(q) or h['query_sha256']!=digest(d/'input.json') or
        read(d/'solve.json')!=continuation(g) or c['inputs']['solve.json']!=digest(d/'solve.json') or
        c['prior_sha256']!=FOREST_SHA or c['prior']!='forest' or c['method']!='opening' or cmd['overrides'] or
        head['kt']!=49 or head['groups']!=1 or head['kr']!=2 or
        c['iterations']!=lines[-1]['iter'] or not 20<=c['iterations']<=10000 or
        c['threads']!=16 or h['threads']!=16 or cmd['threads']!=16 or c['seconds']!=DEFAULT_TIME or
        normalize(cmd['args'])!=normalize(arguments(d,'forest',16,DEFAULT_TIME,10000)) or
        read(d/'solve.cost')!={k:cost[k] for k in ('wall_s','cpu_s','rss_bytes')} or
        not 0<cost['wall_s']<=cost['end_to_end_s']<=h['whole_s']):
        raise ValueError(f'Inconsistent query, search or timing at {d.name}')
    rss=cost['rss_bytes']+cost['driver_rss_bytes']
    pot=initial_pot(g)
    return dict(run=d.name,board=g['root']['board'],ip=spec['ip'],open_bb=spec['open']/100,
                initial_pot=pot,spr=round(min(g['root']['stack'])/pot,5),
                oop_hands=head['hands'][0],ip_hands=head['hands'][1],steps=c['iterations'],
                whole_s=round(h['whole_s'],6),rss_bytes=rss,resources=0<rss<4e9 and h['whole_s']<10,
                solver_sha256=cmd['binary_sha256'],policy_sha256=digest(d/'policy.bin'))


def run(root,*,timed=False,replay=None,archive=None):
    cfg=games()
    if cfg!=read(MANIFEST):raise ValueError('Draw or controls changed')
    root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,spec in cfg['queries'].items():
        d=root/name
        if replay or (timed and not d.exists()):
            trial(d,query(spec),replay,extra=cfg['options'])
        r=audit(d,spec)
        print(name,r['board'],r['steps'],r['whole_s'],r['rss_bytes'],flush=True)
        rows.append(r)
    if len({r['solver_sha256'] for r in rows})!=1:raise ValueError('Mixed builds')
    if archive:
        with ZipFile(archive,'w',ZIP_DEFLATED) as z:
            for name in cfg['queries']:
                for k in FILES+['input.json']:z.write(root/name/k,name+'/'+k)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--tables',type=Path,help='Estimate dense per-hand training storage for the full game')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--time',action='store_true')
    group.add_argument('--replay',type=int)
    a=p.parse_args()
    rows=run(a.root,timed=a.time,replay=a.replay,archive=a.archive)
    if a.csv:write_csv(a.csv,rows)
    if a.tables:
        sizes=[]
        for row in rows:
            d=a.root/row['run']
            size=size_of(checked_game(d,benchmark=True),True)
            sizes.append(dict(run=d.name,board=row['board'],full_table_bytes=size,half=size>8_000_000_000))
        write_csv(a.tables,sizes)
