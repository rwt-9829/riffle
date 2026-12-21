"""Collect short flop searches for paired experiments with the larger R94 searches."""
import argparse
import json
import os
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED

from laptop400 import training_game
from laptop72 import audit_budget, policy
from panel24 import write_csv
from probe73 import normalized
from ranges import HANDS, menu
from run import digest, FOREST, FOREST_SHA, measure, read, write
from teachers94 import draw, input_game, PANEL, HERE

EXE=HERE/'build/distill94/nlhe/fullcfr/build/fullcfr'
STEPS=400
SNAPS=(100,200,300)
PLANS=('small','pot')


def widths(spec):
    # Keep both plans paired. Include the wide variation in work observed
    # across laptop simulations without using a board as a timing proxy.
    rng=Random(spec['seed']^0xaa132)
    scale=rng.choice([1,1,1.5,2,2.5,3,3,4,5,6,8,12])
    out=[round((i+1)*scale)-round(i*scale) for i in range(STEPS//8)]
    rng.shuffle(out)
    return out


def settings(g,plan,d,threads,seed,blocks,*,forest=True):
    cfg=training_game(g,plan)
    args=['solve.json',f'threads={threads}','avg_river=0','eval_every=-1',
          'kr=2','kf=1',f'seed={seed}',f'iters={STEPS}','time_s=0','save_flop=grid.bin',
          'gamma=10','siso=0','exact_ai=1','batch=1','factor_ai=1','checkdown=0',
          'kt=3','flop_nodes=3','turn_blocks='+','.join(map(str,blocks))]
    root=g['root']
    if (forest and root['to_act']==0 and not any(root['commit']) and g['abstraction']['flop']==menu()['flop']):
        if digest(FOREST)!=FOREST_SHA:raise ValueError('Changed opening forest')
        args+=['auto_prior=1','variance_seed=1','seed_weight=8.0','transfer=1',
               'prior='+os.path.relpath(FOREST.resolve(),d.resolve()),'rich=0']
    args+=['river75=3','snaps='+','.join(map(str,SNAPS)),'dump94=features.bin']
    return cfg,args


def config(spec,plan,d,threads):
    return settings(input_game(spec),plan,d,threads,spec['seed']^0x592e2715,widths(spec))


def collect(spec,plan,d,binary,threads):
    cfg,args=config(spec,plan,d,threads)
    d.mkdir(parents=True)
    write(d/'solve.json',cfg)
    cost,rows=measure(d,'solve',binary,args,threads)
    if rows[-1]['iter']!=STEPS:raise ValueError('Incomplete search')
    write(d/'files.json',{p.name:digest(p) for p in d.iterdir() if p.name!='solve.err'})
    print(d.name,plan,spec['deal'],sum(widths(spec))*8,round(cost['cpu_s'],3),
          round(cost['rss_bytes']/1e9,3),flush=True)


def layout(rows):
    out=[]
    size=0
    pending={0:''}
    for r in rows:
        if 'flop_node' not in r:continue
        path=pending.pop(r['flop_node'])
        if r['hist']!=path:raise ValueError('Different node history')
        acts=[]
        for a,i in r['children']:
            acts.append(a)
            if i>=0:
                if i in pending:raise ValueError('Duplicate successor')
                pending[i]=(path+' '+a).strip()
        out.append(dict(actions=acts,player=r['player'],hist=path,offset=size))
        size+=len(HANDS)*len(acts)
    if pending:raise ValueError('Missing nodes')
    return out


def inspect(spec,plan,d):
    files=['solve.json','solve.command','solve.out','solve.cost','features.bin',
           'grid.bin',*(f'grid.bin.it{t}' for t in SNAPS)]
    h=read(d/'files.json')
    if set(files)!=set(h) or any(digest(d/n)!=v for n,v in h.items()):raise ValueError(d)
    cmd=read(d/'solve.command')
    cfg,args=config(spec,plan,d,cmd['threads'])
    rows=[json.loads(s) for s in (d/'solve.out').read_bytes().splitlines()]
    setup,=[r['setup'] for r in rows if 'setup' in r]
    eq,=[r for r in rows if 'equity94_s' in r]
    work,=[r['turn_budget'] for r in rows if 'turn_budget' in r]
    audit_budget(work,STEPS)
    if (normalized(cmd['args'])!=normalized(args) or cmd['overrides'] or read(d/'solve.json')!=cfg
            or (setup['lock'],setup['kt'],setup['kr'],setup['groups'])!=(-1,3,2,1)
            or [r['snap'] for r in rows if 'snap' in r]!=list(SNAPS)
            or work['sizes']!=widths(spec) or rows[-1]['iter']!=STEPS
            or eq['max_delta']>1.e-5 or (d/'features.bin').stat().st_size!=337792):
        raise ValueError(d)
    nodes=layout(rows)
    for n in files[5:]:policy(d/n,dict(nodes=nodes))
    return dict(name=d.name,plan=plan,board=cfg['root']['board'],kind=spec['kind'],
                samples=work['sampled_turns'],nodes=len(nodes),**eq,binary=cmd['binary_sha256'],
                features=h['features.bin'],policy=h['grid.bin'],**read(d/'solve.cost'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--train',action='store_true')
    p.add_argument('--binary',type=Path,default=EXE)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=128)
    p.add_argument('--split',choices=('train','validation'),default='train')
    p.add_argument('--plans',nargs='+',choices=PLANS,default=list(PLANS))
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    table=draw()
    if table!=read(PANEL):raise ValueError('Changed draw')
    cases=[s for s in table['cases'] if s['split']==a.split][a.start:a.stop]
    if not cases:raise ValueError('Missing cases')
    outputs=[]
    for spec in cases:
        hashes=set()
        for plan in a.plans:
            d=a.root/plan/spec['name']
            if a.train and not (d/'files.json').exists():collect(spec,plan,d,a.binary.resolve(),a.threads)
            row=inspect(spec,plan,d)
            outputs.append(row)
            hashes.add(row['features'])
        if len(hashes)!=1:raise ValueError('Inconsistent features across paired solves')
    if a.csv:write_csv(a.csv,outputs)
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for row in outputs:
                d=a.root/row['plan']/row['name']
                for n in ['files.json',*read(d/'files.json')]:
                    z.write(d/n,(d/n).relative_to(a.root).as_posix())


if __name__=='__main__':main()
