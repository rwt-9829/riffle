"""Score the actual timed Windows policies and matched draws without the river initialization."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from bench78 import PROBES, report
from laptop400 import DEFAULT, replay, solve
from panel24 import write_csv
from probe73 import score
from run import checked_game, digest, read, write
from laptop72 import policy


def screens(rows,out,reference=None):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        with ZipFile(Path(__file__).with_name('refs73.zip')) as z:
            z.extractall(root/'ref')
        refs={k:root/'ref'/k for k in PROBES if k.startswith('srp-')}
        if reference: refs['Ks7h2d']=reference
        metrics=list(score(rows,refs,root))
        if not metrics: raise ValueError('No complete references for input')
        write_csv(out,metrics)
        for r in metrics:
            print(r['game'],r['mode'],r['steps'],r['sampled_turns'],r['fixed_mean'],
                  r['reply_mean'],r['oop_floor'],r['ip_floor'],r['ruled_out'],flush=True)


def compare(src,dst,arm,train,binary,launcher):
    c=read(src/'candidate.json')
    if train and not (dst/'hashes.json').exists():
        if arm=='replay':
            replay(src,dst,binary=binary,launcher=launcher)
        else:
            solve(src/'game.json',dst,binary=binary,launcher=launcher,
                  **dict(c['settings'],steps=c['iterations'],pace=0,seconds=0,river_prior=False,
                         blocks=c['turn_budget']['sizes']))
        write(dst/'hashes.json',{p.name:digest(p) for p in dst.iterdir() if p.is_file()})
    for n,h in read(dst/'hashes.json').items():
        if digest(dst/n)!=h: raise ValueError(dst/n)
    current=read(dst/'candidate.json')
    if (current['settings']!=dict(c['settings'],steps=c['iterations'],river_prior=arm=='replay')
            or current['turn_budget']!=c['turn_budget'] or current['iterations']!=c['iterations']
            or checked_game(dst)!=checked_game(src) or read(dst/'solve.json')!=read(src/'solve.json')
            or current['forest_used']!=c['forest_used']
            or read(dst/'solve.command')['binary_sha256']!=read(src/'solve.command')['binary_sha256']
            or policy(dst/'grid.bin', read(dst/'policy.json')).tobytes()!=(dst/'policy.bin').read_bytes()
            or (arm=='replay' and current['inputs']['policy.bin']!=c['inputs']['policy.bin'])):
        raise ValueError('Invalid paired trial '+str(dst))


def policies(root,controls,train,binary,launcher,with_ks):
    for row in report(root,3,True):
        key=row['game']
        name=f"{key}-{row['rep']}"
        src=root/name/'strategy'
        test=key in PROBES or (with_ks and key=='three')
        common=dict(game='Ks7h2d' if key=='three' else key,board=row['board'],seed=row['seed'],
                    steps=row['steps'],sampled_turns=row['sampled_turns'])
        if test:
            yield dict(**common,mode='timed',grid_sha256=digest(src/'grid.bin')),src/'grid.bin'
        if controls:
            for arm in ('replay','cold'):
                dst=controls/(name+'-'+arm)
                compare(src,dst,arm,train,binary,launcher)
                if arm=='cold' and test:
                    yield dict(**common,mode=arm,grid_sha256=digest(dst/'grid.bin')),dst/'grid.bin'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--controls',type=Path)
    p.add_argument('--train',action='store_true')
    p.add_argument('--binary',type=Path,default=DEFAULT)
    p.add_argument('--launcher',type=Path)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--ks-reference',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    rows=list(policies(a.root,a.controls,a.train,a.binary,a.launcher,bool(a.ks_reference)))
    screens(rows,a.csv,a.ks_reference)
    if a.archive:
        if not a.controls: raise ValueError('No paired trials')
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for f in sorted(a.controls.glob('*/*')):
                if f.is_file():z.write(f,f.relative_to(a.controls))

