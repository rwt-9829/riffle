"""Cold random six-max tests with a second, zero-update full-tree evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

from branch29 import decisions, initial_pot
from draw29 import PANEL, panel, query
from panel24 import write_csv
from query29 import game_from, score
from run import active_menu, checked_game, digest, read, write
from screen import reports


def cases(group):
    manifest = read(PANEL)
    if manifest != panel():
        raise ValueError('Draw or input ranges changed')
    for name,s in manifest['games'].items():
        if group == 'flop' and s['line'] in ('3bp','4bp'):
            yield name,s,query(s)
        if group == 'custom' and s['line'] == '4bp' and name.endswith('-0'):
            yield 'custom-'+name,s,query(s,True)
        if group == 'srp' and s['line'] == 'srp':
            yield name,s,query(s)


def args(street, steps=None, threads=None):
    if threads is None:
        threads = 1 if street=='river' else 16
    return ['--threads',str(threads),'--seconds','0' if steps else '4.2'] + (
            ['--steps',str(steps)] if steps else [])


def cold(root, name, q, *, replay=0):
    target = root/name
    expected = read(target/'candidate.json') if replay else None
    with TemporaryDirectory(dir=root) as tmp:
        d = Path(tmp)/name
        config = Path(tmp)/'input.json'
        write(config,q)
        options = args(q['root']['street'],expected and expected['iterations'],replay or None)
        cmd = [sys.executable,Path(__file__).resolve().with_name('query29.py'),d,'--query',config,*options]
        start = perf_counter()
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
        wall = perf_counter()-start
        write(d/'driver.json',dict(whole_s=wall,args=options,query_sha256=digest(config)))
        shutil.copyfile(config,d/'input.json')
        result = score(d,int(options[1]))
        if replay:
            saved = read(target/'profile-result.json')
            if any(result[k] != saved[k] for k in ('inputs','ev','br','deviations_pct')):
                raise ValueError(f'Replay mismatch at {name}')
            print('Replay',name,flush=True)
        else:
            # Preserve all average-table hashes. Fixed-count replay rebuilds
            # the (potentially multi-gigabyte) full flop or turn strategy.
            if target.exists():
                raise FileExistsError(target)
            d.rename(target)


def audit(root,name,s,q,*,limit=None):
    d = root/name
    game = game_from(q)
    r = game['root']
    street = r['street']
    pot = initial_pot(game)
    c,driver,res = [read(d/f) for f in ['candidate.json','driver.json','profile-result.json']]
    cost = c['cost']
    threads = 1 if street=='river' else 16
    expected = args(street) + ([] if limit is None else ['--steps',str(limit)])
    if (driver['args'] != expected or read(d/'input.json') != q
            or digest(d/'input.json') != driver['query_sha256'] or read(d/'game.json') != game
            or digest(d/'game.json') != c['inputs']['game.json']
            or res['inputs'] != c['inputs'] or c['method']!='profile' or c['seconds']!=4.2
            or c['threads'] != threads or c['beta']!=.25 or not 0 < c['iterations'] <= (limit or 10000)
            or driver['whole_s'] < cost['end_to_end_s']
            or read(d/'solve.cost') != {k:cost[k] for k in ('cpu_s','wall_s','rss_bytes')}
            or read(d/'profile.cost') != res['cost']):
        raise ValueError(f'Changed input or solver settings in {name}')
    for f,h in c['inputs'].items():
        if (d/f).exists() and digest(d/f) != h:
            raise ValueError(f'Changed profile file {f} in {name}')
    solve_spec, evaluate = [read(d/f'{tag}.command') for tag in ['solve','profile']]
    if (solve_spec['binary_sha256'] != evaluate['binary_sha256'] or
            solve_spec['threads'] != threads or evaluate['threads'] != threads):
        raise ValueError('Changed solver or evaluation build')
    if street=='flop':
        if checked_game(d) != game or read(d/'solve.json') != game or not c['packed']:
            raise ValueError('Changed physical profile')
        options = ['solve.json','threads=16','groups=0','direct=1','avg_river=1','eval_every=-1',
                   'kr=48','kf=48','siso=0','exact_ai=1','batch=1','gamma=4',f'iters={limit or 10000}',
                   'time_s=4.2','save_state=average.state','save_flop=grid.bin','packed=1','beta=0.25']
        judge = ['game.json','threads=16','groups=0','kr=48','kf=48','siso=0','load_state=average.state',
                 'lock=2','load_flop=grid.bin','iters=0','ev=2','exits=exit']
        if (solve_spec['args'] != options or evaluate['args'] != judge or
                c['iterations'] != json.loads((d/'solve.out').read_text().splitlines()[-1])['iter']):
            raise ValueError('Unexpected flop search or judge')
        logs = [json.loads(line) for line in (d/'profile.out').read_text().splitlines()]
        setup, = [x['setup'] for x in logs if 'setup' in x]
        if (setup['lock'],setup['groups'],setup['kt'],setup['kr']) != (-1,0,49,48):
            raise ValueError('Judge omitted physical cards or kept a lock')
    else:
        cfg = dict(game,abstraction=active_menu(game),threads=threads)
        search = dict(cfg,export='policy',no_eval=False,time_budget_s=4.2,iterations=10000,
                      beta=.25,gamma=4,eval_every=64,target_pct=.095)
        if (read(d/'solve.json') != search or read(d/'profile.json') != dict(cfg,evaluate_profile='policy',iterations=0)
                or solve_spec['args'] != ['solve.json'] or evaluate['args'] != ['profile.json']
                or c['iterations'] != json.loads((d/'solve.out').read_text().splitlines()[-1])['iterations']):
            raise ValueError('Unexpected turn or river query')
    x, = reports(d/'profile.out')
    gains = [100*(b-v)/pot for b,v in zip(x['br'],x['ev'],strict=True)]
    mean = sum(gains)/2
    if (x['pot'] != pot or x['iter'] or x.get('renormalized') or x['ev']!=res['ev'] or x['br']!=res['br']
            or len(gains)!=2 or min(gains)<-.001 or not abs(sum(x['ev'])-pot)<pot*1e-5
            or gains != res['gains_pct'] or mean != res['exploitability_pct'] or not abs(x['expl_pct']-mean)<.001):
        raise ValueError('Invalid zero-update best responses')
    rss = cost['rss_bytes']+cost['driver_rss_bytes']
    good = rss < 2_000_000_000 and driver['whole_s'] < 5
    return dict(run=name,board=r['board'],line=s['line'],ip=s['ip'],open_bb=s['open']/100,
                old_ranks=s['old_ranks'],initial_pot=pot,spr=round(min(r['stack'])/pot,5),
                oop_hands=sum(w>0 for w in game['ranges'][0]),ip_hands=sum(w>0 for w in game['ranges'][1]),
                updates=c['iterations'],threads=threads,whole_s=round(driver['whole_s'],6),rss_bytes=rss,
                oop_gain_pct=round(gains[0],8),ip_gain_pct=round(gains[1],8),gap_pct=round(mean,8),
                passed=good and mean<.2,both=good and max(gains)<.2)


def bundle(dest,paths):
    with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for d in paths:
            for f in sorted(d.iterdir()):
                if (f.name not in ('average.state','grid.bin','quick.json') and f.is_file() and
                        not (d.name.startswith('turn-') and f.name in ('policy.json','policy.bin'))):
                    z.write(f,d.name+'/'+f.name)


def run(root,group,*,time=False,replay=0,branches=None,archive=None):
    root.mkdir(parents=True,exist_ok=True)
    rows,inside,paths = [],[],[]
    for name,s,q in cases(group):
        if (time and not (root/name).exists()) or replay:
            cold(root,name,q,replay=replay)
        row = audit(root,name,s,q)
        if branches:
            inside.extend(decisions(root/name))
        print(name,row['whole_s'],row['rss_bytes'],row['gap_pct'],row['passed'],flush=True)
        rows.append(row)
        paths.append(root/name)
    if branches:
        write_csv(branches,inside)
    if archive:
        bundle(archive,paths)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('group',choices=['flop','custom'])
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--time',action='store_true')
    mode.add_argument('--replay',type=int,default=0,metavar='THREADS')
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--branches',type=Path)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    rows=run(a.root,a.group,time=a.time,replay=a.replay,branches=a.branches,archive=a.archive)
    print(Counter(r['passed'] for r in rows))
    write_csv(a.csv,rows)
