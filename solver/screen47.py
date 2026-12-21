"""Fixed-opponent screens on two audited anchor games. These are not adapting-opponent scores."""
from array import array
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from bridge import convert
from panel24 import write_csv
from run import checked_game, digest, read, reference_error
from screen import Screen

HERE = Path(__file__).resolve().parent
ANCHORS = {'AsKd7c':'ref26-srp-final', '2sKsJs':'ref28-100-monotone-2'}


def references(t):
    with ZipFile(HERE/'audit46.zip') as z:
        for item in z.namelist():
            if any(item.startswith('data/'+name+'/') for name in ANCHORS.values()):
                z.extract(item,t)
    refs = {}
    for board,name in ANCHORS.items():
        src=t/'data'/name
        convert(src, reverse=True)
        ref=Screen(src)
        if (ref.game['root']['board']!=board or ref.pot!=500 or
                reference_error(ref.pot,ref.ref['br'])>.01):
            raise ValueError('Incorrect anchor or reference gap')
        refs[board]=ref
    return refs


def score_panel(t,panel,refs):
    manifest=HERE/f'timed{panel}.csv'
    with manifest.open() as f: rows=list(csv.DictReader(f))
    d=t/str(panel)
    with ZipFile(HERE/f'timed{panel}.zip') as z: z.extractall(d)
    for row in rows:
        if row['board'] not in refs:continue
        ref=refs[row['board']]
        p=d/row['run']
        cfg=read(p/'candidate.json')
        if (checked_game(p,benchmark=True)!=ref.game or digest(p/'policy.bin')!=row['policy_sha256'] or
            digest(p/'average')!=cfg['inputs']['average']):
            raise ValueError(row['run'])
        for kind,policy in [('policy',convert(p,reverse=True,in_memory=True)),
                            ('average',array('f',(p/'average').read_bytes()))]:
            x=ref.score(policy)
            fixed=x['fixed_pct']
            regret=x['flop_regret_pct']
            yield dict(panel=panel,run=row['run'],board=row['board'],arm=row['arm'],kind=kind,
                       steps=row['steps'],initial_pot=ref.pot,sha256=digest(p/('policy.bin' if kind=='policy' else kind)),
                       oop_fixed_pct=round(fixed[0],7),ip_fixed_pct=round(fixed[1],7),
                       mean_fixed_pct=round(sum(fixed)/2,7),oop_flop_regret_pct=round(regret[0],7),
                       ip_flop_regret_pct=round(regret[1],7))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panels',nargs='+',type=int)
    parser.add_argument('--csv',type=Path,required=True)
    a=parser.parse_args()
    with TemporaryDirectory() as tmp:
        t=Path(tmp)
        refs=references(t)
        out=[row for k in a.panels for row in score_panel(t,k,refs)]
        for r in out:
            if r['kind']=='policy':print(r['panel'],r['run'],r['mean_fixed_pct'])
        write_csv(a.csv,out)
