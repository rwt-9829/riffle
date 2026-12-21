"""Fresh boards, unseen input shapes and additional HU seeds under the same Windows clocks."""
import argparse
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED

from bench78 import SEEDS, collect, report, verify
from draw29 import query, POSITIONS
from panel24 import write_csv
from probe73 import game
from query29 import game_from
from ranges import CARDS, flop
from run import read

HERE = Path(__file__).resolve().parent
SEED = 2026121582


def trials():
    rng=Random(SEED)
    def board():return ''.join(rng.sample(CARDS,3))
    # Fixed rules before the first run. Keep every three-card sample in order.
    for rep in (1,2):
        for k in ('2sKsJs','AsKd7c'):
            yield k,rep,'three',SEEDS[rep],game(k)
    for i,pos in enumerate(POSITIONS):
        for j,size in enumerate((200,250,300)):
            spec=dict(open=size,ip=pos,deal=board(),line='srp')
            yield f'srp-{pos}-{size}',0,'three',SEEDS[(i+j)%3],game_from(query(spec))
        # Use the original heads-up charts, not the corresponding six-max ones.
        for j in range(2):
            yield f'hu-{2*i+j}',0,'three',SEEDS[(i+j)%3],flop('100-srp',board())
    for name,actor,paid,due in (('lead',1,0,715),('raised',0,165,616)):
        q=query(dict(open=250,ip='BTN',deal=board(),line='srp'))
        q['root'].update(to_act=actor,commit=[paid,paid+due][::1-2*actor],
                         last_raise=due,num_raises=1+bool(paid))
        q['root']['stack']=[9750-c for c in q['root']['commit']]
        yield name,0,'three',1,game_from(q)
    for j,pos in enumerate(('LJ','BTN')):
        # Custom sizes and thresholds. Match the number of sizes for calibration.
        q=query(dict(open=250,ip=pos,deal=board(),line='srp'),custom=True)
        q['abstraction']['flop']['raise_sizes']=[90 if j else 55]
        yield 'custom-'+pos,0,'three',SEEDS[j],game_from(q)


def manifest():
    from hashlib import sha256
    import json
    return dict(seed=SEED,games=[dict(id=f'{k}-{rep}',board=q['root']['board'],calibration=ref,seed=s,
        query_sha256=sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()) for k,rep,ref,s,q in trials()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--train',action='store_true')
    p.add_argument('--manifest',action='store_true')
    p.add_argument('--binary',type=Path,default=HERE/'windows80/fullcfr.exe')
    p.add_argument('--control',type=Path,default=HERE/'windows76/replay/base.exe')
    p.add_argument('--launcher',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    if a.manifest:
        import json
        print(json.dumps(manifest(),indent=2))
        raise SystemExit
    if manifest()!=read(HERE/'random82.json'):raise ValueError('Trial set changed')
    verify()
    panel=list(trials())
    if a.train:
        collect(a.root,0,False,a.control.resolve(),a.binary.resolve(),a.launcher,panel=panel)
    rows=list(report(a.root,0,False,panel=panel))
    if a.csv:write_csv(a.csv,rows)
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for k,rep,*_ in panel:
                d=a.root/f'{k}-{rep}'
                for path in ['files.json',*read(d/'files.json')]:
                    z.write(d/path,d.name+'/'+path)
    print(sum(x['steps']==400 and x['both_under_10'] for x in rows),'of',len(rows))
