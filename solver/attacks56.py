"""A transferable lower bound on flop loss from already-solved full-game opponents."""
import argparse
import csv
import json
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED

from bridge import convert
from panel24 import write_csv
from run import checked_game,digest,read
from screen import Screen,reports
from screen47 import references
from opponents33 import first_action_response

HERE=Path(__file__).resolve().parent
# Only complete recorded response checks are used. The last monotone IP
# snapshot in this study is 800 even if a newer check exists on disk.
SOURCES={
    '2sKsJs':{'28-100-monotone':(1200,800)},
    'AsKd7c':{'26-srp-split':(1200,1200),'27-srp-combined':(1200,1200),
              '27-srp-long':(1600,2000),'28-srp-tail':(0,2000)}
}


def freeze(root,archive):
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for sources in SOURCES.values():
            for name,steps in sources.items():
                d=root/name
                for f in ('game.json','policy.bin','policy.json','candidate.json','grid.bin'):
                    z.write(d/f,name+'/'+f)
                for p,n in enumerate(steps):
                    if not n: continue
                    tag=f'lock{p}'
                    z.write(d/(tag+'.command'),name+'/'+tag+'.command')
                    checkpoint=[]
                    for line in (d/(tag+'.out')).read_text().splitlines():
                        checkpoint.append(line)
                        if json.loads(line).get('iter')==n:break
                    if json.loads(checkpoint[-1]).get('iter')!=n:raise ValueError('Missing response')
                    z.writestr(name+'/'+tag+'.out','\n'.join(checkpoint)+'\n')
                    for me in (0,1):
                        for mode in (0,7):
                            f=f'counter{p}.{n}.{me}.{mode}'
                            z.write(d/f,name+'/'+f)


def load_pool(base,ref):
    pool=[[ref],[ref]]
    for name,limits in SOURCES[ref.game['root']['board']].items():
        d=base/name
        if (checked_game(d,benchmark=True)!=ref.game or
                convert(d,reverse=True,in_memory=True).tobytes()!=(d/'grid.bin').read_bytes()):
            raise ValueError('Unexpected game or changed lock')
        for p,n in enumerate(limits):
            if not n:continue
            tag=f'lock{p}'
            cmd=read(d/(tag+'.command'))
            args=dict(a.split('=',1) for a in cmd['args'][1:])
            want=dict(kr='48',kf='48',groups='0',direct='1',lock=str(p),load_flop='grid.bin')
            setup,=[v['setup'] for v in map(json.loads,(d/(tag+'.out')).read_text().splitlines()) if 'setup' in v]
            if (cmd['overrides'] or any(args.get(k)!=v for k,v in want.items()) or
                    (setup['lock'],setup['kt'],setup['kr'],setup['groups'])!=(p,49,48,0)):
                raise ValueError('Incomplete game '+name)
            a=Screen(d,tag=tag,prefix=f'counter{p}')
            if a.ref['iter']!=n or abs(a.values(d/'grid.bin',7)[p]-a.ref['lbr'][p])>1.e-5*ref.pot:
                raise ValueError('Incorrect hand order or locked strategy')
            pool[p].append(a)
    return pool


def losses(ref,pool,grid):
    # With OOP locked, IP can pick a different opponent after each
    # observed opening action, never separately by hidden OOP hand.
    cap=[first_action_response(grid,pool[0]),min(a.values(grid,7)[1] for a in pool[1])]
    def down(x):return max(0.,floor(x*10000)/10000)
    p=ref.pot
    raw=[100*(p-ref.ref['br'][1-i]-cap[i])/p for i in (0,1)]
    seat=[down(x-.02) for x in raw]
    mean=down(50*(p-sum(cap))/p-.01)
    fixed=ref.score(grid)['fixed_pct']
    return dict(initial_pot=p,oop_cap=round(cap[0],8),ip_cap=round(cap[1],8),
                oop_floor=seat[0],ip_floor=seat[1],mean_floor=mean,
                ruled_out=max(mean,*seat)>=.2,fixed_mean=round(sum(fixed)/2,7))


def score(t,archive,panels):
    with ZipFile(archive) as z:z.extractall(t/'attacks')
    refs=references(t)
    pools={board:load_pool(t/'attacks',ref) for board,ref in refs.items()}
    for n in panels:
        d=t/str(n)
        with ZipFile(HERE/f'timed{n}.zip') as z:z.extractall(d)
        for r in csv.DictReader((HERE/f'timed{n}.csv').read_text().splitlines()):
            board=r['board']
            if board not in refs:continue
            ref=refs[board]
            k=d/r['run']
            if (checked_game(k,benchmark=True)!=ref.game or digest(k/'policy.bin')!=r['policy_sha256']
                    or r['resources']!='True'):
                raise ValueError('Mismatched game, solver output or time budget')
            grid=convert(k,reverse=True,in_memory=True)
            yield dict(panel=n,run=k.name,policy_sha256=r['policy_sha256'],**losses(ref,pools[board],grid))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panels',nargs='+',type=int)
    p.add_argument('--csv',required=True,type=Path)
    p.add_argument('--archive',default=HERE/'attacks56.zip',type=Path)
    p.add_argument('--freeze',type=Path)
    a=p.parse_args()
    if a.freeze:freeze(a.freeze,a.archive)
    with TemporaryDirectory() as tmp:rows=list(score(Path(tmp),a.archive,a.panels))
    write_csv(a.csv,rows)
    for r in rows:
        print(r['panel'],r['run'],r['fixed_mean'],r['mean_floor'],r['oop_floor'],r['ip_floor'])
