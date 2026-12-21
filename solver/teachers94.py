"""Generate disjoint, full-menu teacher trajectories for CPU strategy distillation."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED

from accuracy89 import EXE, settings
from draw29 import CARDS, CHARTS, POSITIONS, query
from laptop82 import trials
from laptop72 import policy
from panel24 import write_csv
from query29 import game_from
from ranges import flop
from run import digest, measure, read, write

HERE=Path(__file__).resolve().parent
SEED=2026121594
STEPS=640
SNAPS=(80,160,320)
PANEL=HERE/'draw94.json'


def ranks(board):
    return ''.join(sorted(board[::2]))


def draw():
    rng=Random(SEED)
    avoid={ranks(g['root']['board']) for *_,g in trials()}
    avoid.update(ranks(row['deal']) for row in read(HERE/'random43.json')['queries'].values())
    avoid.update(map(ranks,['AsKd7c','2sKsJs','Ks7h2d']))
    with ZipFile(HERE/'scale53/scale53.zip') as z:
        rows=json.loads(z.read('draw53.json'))['games']
        avoid.update(x['ranks'] for x in rows if x['steps']==448)
        avoid.update(x['ranks'] for x in csv.DictReader(z.read('excluded49.csv').decode().splitlines()))
    previous=avoid|{x['ranks'] for x in rows}
    cases=[]
    for block in range(9):
        split='validation' if not block else 'train'
        for j,kind in enumerate(('base','custom','base','hu','base','depth','base','interior')*2):
            while True:
                board=''.join(rng.sample(CARDS,3))
                key=ranks(board)
                if key not in avoid and (block or key not in previous):
                    break
            avoid.add(key)
            case=dict(name=f'{split}-{max(0,block-1)*16+j:03}',split=split,
                      kind=kind,open=rng.choice([200,250,300]),ip=rng.choice(POSITIONS),
                      line='srp',ranks=key,deal=board,seed=rng.randrange(1,2**32))
            if kind=='custom':
                case.update(bets=sorted(rng.sample([20,25,33,40,50,66,75,100,125,150],
                                                    rng.choice((2,3,4)))),
                            size=rng.choice([60,80,90,100]))
            if kind=='depth':
                case.update(bb=rng.choice([40,60,80,120,150]))
            if kind=='interior':
                case.update(facing=rng.choice([30,70,130]),actor=rng.randrange(2))
            cases.append(case)
    return dict(seed=SEED,charts=digest(CHARTS),steps=STEPS,cases=cases)


def input_game(spec):
    if spec['kind']=='hu':
        return flop('100-srp',spec['deal'])
    q=query(spec)
    r=q['root']
    if spec['kind']=='depth':
        r['stack']=[100*spec['bb']-spec['open']]*2
    if spec['kind']=='custom':
        q['abstraction']=dict(flop=dict(bet_sizes=spec['bets'],raise_sizes=[spec['size']]))
    if spec['kind']=='interior':
        bet=max(100,(r['pot_start']*spec['facing']+50)//100)
        p=spec['actor']
        r['commit'][1-p]=bet
        r['stack'][1-p]-=bet
        r.update(to_act=p,num_raises=1,last_raise=bet)
    return game_from(q)


def config(spec,d,threads):
    g=input_game(spec)
    cfg,args=settings(g,'full',d,threads,STEPS,spec['seed'])
    assert cfg==g
    # Obtain the action map from the solver itself. The training and target
    # game are the same, including all choices below the queried street.
    args=[s for s in args if not s.startswith('snaps=')]
    args+=['flop_nodes=3','snaps='+','.join(map(str,SNAPS))]
    return g,args


def generate(spec,d,binary,threads):
    g,args=config(spec,d,threads)
    d.mkdir(parents=True)
    write(d/'solve.json',g)
    cost,logs=measure(d,'solve',binary,args,threads)
    if logs[-1]['iter']!=STEPS:raise ValueError('Incomplete teacher')
    write(d/'files.json',{p.name:digest(p) for p in d.iterdir() if p.name!='solve.err'})
    print(d.name,spec['deal'],spec['kind'],round(cost['cpu_s'],2),round(cost['rss_bytes']/1e9,3),flush=True)


def inspect(spec,d):
    h=read(d/'files.json')
    files=['solve.json','solve.command','solve.out','solve.cost','grid.bin',
           *(f'grid.bin.it{t}' for t in SNAPS)]
    if set(files)!=set(h) or any(digest(d/n)!=v for n,v in h.items()):raise ValueError(d)
    cmd=read(d/'solve.command')
    g,args=config(spec,d,cmd['threads'])
    cost=read(d/'solve.cost')
    logs=[json.loads(s) for s in (d/'solve.out').read_bytes().splitlines()]
    setup,=[r['setup'] for r in logs if 'setup' in r]
    if (cmd['args']!=args or cmd['overrides'] or read(d/'solve.json')!=g or
            (setup['lock'],setup['kt'],setup['kr'],setup['groups'])!=(-1,49,3,1) or
            [r['snap'] for r in logs if 'snap' in r]!=list(SNAPS) or logs[-1]['iter']!=STEPS):
        raise ValueError(d)
    nodes=[]
    offset=0
    for r in logs:
        if 'flop_node' in r:
            actions=[a[0] for a in r['children']]
            nodes.append(dict(actions=actions,offset=offset))
            offset+=1326*len(actions)
    for n in files[4:]:
        policy(d/n,dict(nodes=nodes))
    return dict(name=d.name,board=g['root']['board'],kind=spec['kind'],nodes=len(nodes),
                binary=cmd['binary_sha256'],policy=h['grid.bin'],**cost)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--train',action='store_true')
    p.add_argument('--binary',type=Path,default=EXE)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=128)
    p.add_argument('--split',choices=('train','validation'),default='train')
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    table=draw()
    if a.freeze and not PANEL.exists():write(PANEL,table)
    if table!=read(PANEL):raise ValueError('Changed draw')
    for spec in table['cases']:input_game(spec)
    cases=[s for s in table['cases'] if s['split']==a.split][a.start:a.stop]
    if not cases:raise ValueError('Missing cases')
    outputs=[]
    for spec in cases:
        d=a.root/spec['name']
        if a.train and not (d/'files.json').exists():
            generate(spec,d,a.binary.resolve(),a.threads)
        outputs.append(inspect(spec,d))
    if a.csv:write_csv(a.csv,outputs)
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for row in outputs:
                d=a.root/row['name']
                for name in ['files.json',*read(d/'files.json')]:
                    z.write(d/name,d.name+'/'+name)


if __name__=='__main__':main()
