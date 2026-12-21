"""Short 100bb opening solves with a common executable, matrix control and reduced continuations."""
import argparse
from array import array
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
if __name__ == '__main__':
    os.environ['R23_BUILD'] = str(HERE/'build/menu57')

from attacks56 import losses, load_pool
from bridge import FULLCFR, layout
from laptop72 import CAPTURE, SHORT
from panel24 import write_csv
from panel25 import reference_checks
from prior31 import arguments, continuation
from run import digest, measure, read, reference_error, write
from screen import Screen
from screen47 import references
from turnchoice45 import inputs, normalized

KEYS = ('srp-LJ-300', '2sKsJs', 'AsKd7c', 'srp-CO-300', 'Ks7h2d')
MODES = ('original', 'raw', 'forest', 'split', 'thin', 'one', 'static')
STEPS = (29, 45, 54, 75, 100, 140)


def game(key):
    if key == 'Ks7h2d':
        return read(CAPTURE/'solves'/SHORT/'game.json')
    return inputs(key)


def setup(d, g, mode, threads):
    limited = mode in ('thin', 'one')
    prior = 'forest' if mode not in ('original', 'raw') else None
    cmd = arguments(d, prior, threads, 0, STEPS[-1], rivers=1 if mode == 'one' else 2)
    if mode == 'raw':
        cmd = [a for a in cmd if not a.startswith('checkdown=')]
    if mode in ('original', 'raw', 'forest'):
        cfg = deepcopy(g)
        for st, cap in [('turn', 2), ('river', 1)]:
            cfg['abstraction'][st].update(bet_sizes=[100], allin=False, max_raises=cap)
        if g['root']['board'] == 'Ks7h2d' and cfg != read(CAPTURE/'solves'/SHORT/'solve.json'):
            raise ValueError('Windows training game changed')
    else:
        caps = (1 if limited else 2, 2 if mode == 'static' else 1)
        cfg = continuation(g, river_targets=(70,130), raise_caps=caps)
    return cfg, cmd + ['snaps=' + ','.join(map(str, STEPS[:-1]))]


def order(keys):
    for i,key in enumerate(keys):
        k = i % len(MODES)
        for mode in MODES[k:] + MODES[:k]:
            yield key,mode


def collect(root, keys, threads):
    for key,mode in order(keys):
        d = root / f'{key}-{mode}'
        if (d/'hashes.json').is_file():
            continue
        d.mkdir(parents=True)
        g = game(key)
        cfg, cmd = setup(d,g,mode,threads)
        write(d/'game.json',g)
        write(d/'solve.json',cfg)
        signature = lambda name: [(n['hist'], n['player'], [a for a,_ in n['children']]) for n in layout(d,name)]
        if signature('game.json') != signature('solve.json'):
            raise ValueError('Training changed a flop decision')
        cost, logs = measure(d,'solve',FULLCFR,cmd,threads)
        if logs[-1]['iter'] != STEPS[-1]:
            raise ValueError('Unexpected stopping count')
        write(d/'hashes.json',{f.name:digest(f) for f in d.iterdir() if f.name != 'solve.err'})
        print(d, cost, flush=True)


def trials(root, keys):
    binaries = set()
    for key,mode in order(keys):
        d = root / f'{key}-{mode}'
        for f,h in read(d/'hashes.json').items():
            if digest(d/f) != h:
                raise ValueError(f'Changed trial artifact {d/f}')
        c = read(d/'solve.command')
        binaries.add(c['binary_sha256'])
        cost = read(d/'solve.cost')
        g = game(key)
        cfg, cmd = setup(d,g,mode,c['threads'])
        lines = [json.loads(s) for s in (d/'solve.out').read_text().splitlines()]
        head, = [r['setup'] for r in lines if 'setup' in r]
        if (len(binaries) != 1 or normalized(cmd) != normalized(c['args']) or c['overrides']
                or read(d/'game.json') != g or read(d/'solve.json') != cfg
                or [x['snap'] for x in lines if 'snap' in x] != list(STEPS[:-1])
                or lines[-1]['iter'] != STEPS[-1] or head['threads'] != c['threads']):
            raise ValueError(f'Changed search {d}')
        for step in STEPS:
            path = d / ('grid.bin' + (f'.it{step}' if step != STEPS[-1] else ''))
            row = dict(game=key, board=g['root']['board'], mode=mode,
                       steps=step, threads=c['threads'], nodes=head['nodes'],
                       cpu_for_140_s=cost['cpu_s'], rss_bytes=cost['rss_bytes'], grid_sha256=digest(path))
            yield row, path


def available(key, roots, refs):
    if key in refs:
        return refs[key]
    if key not in roots:
        return None
    d = roots[key]
    g = game(key)
    checks = reference_checks(d,g)
    command = read(d/'reference.command')
    opts = dict(a.split('=',1) for a in command['args'][1:])
    if (reference_error(checks[-1]['pot'],checks[-1]['br']) > .01 or
            any(opts.get(k) != v for k,v in dict(groups='0',direct='1',exact_ai='1',batch='1',
                                                kr='48',kf='48',packed='1',siso='1').items())):
        raise ValueError('Expected precise unrestricted reference')
    return Screen(d)


def score(rows, roots, tmp):
    refs = references(tmp)
    with ZipFile(HERE/'attacks56.zip') as z:
        z.extractall(tmp/'opp')
    pools = {k:load_pool(tmp/'opp',v) for k,v in refs.items()}
    for k in roots:
        refs[k] = available(k,roots,refs)
    for row,path in rows:
        k = row['game']
        if k not in refs:
            continue
        ref = refs[k]
        if ref.game != game(k):
            raise ValueError('Different root or game')
        grid = array('f',path.read_bytes())
        detail = ref.score(grid)
        fl = detail['fixed_pct']
        rr = detail['flop_regret_pct']
        lower = losses(ref,pools.get(k,[[ref],[ref]]),grid)
        yield dict(**row, initial_pot=ref.pot, ref_pct=round(reference_error(ref.pot,ref.ref['br']),7),
                   fixed_oop=round(fl[0],7),fixed_ip=round(fl[1],7),fixed_mean=round(sum(fl)/2,7),
                   reply_oop=round(rr[0],7),reply_ip=round(rr[1],7),reply_mean=round(sum(rr)/2,7),
                   oop_floor=lower.get('oop_floor'),ip_floor=lower.get('ip_floor'),
                   mean_floor=lower.get('mean_floor'),ruled_out=lower.get('ruled_out'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--keys',nargs='+',choices=KEYS,default=KEYS)
    p.add_argument('--train',action='store_true')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--reference',action='append',default=[],help='game=path to a complete reference')
    p.add_argument('--csv',type=Path)
    p.add_argument('--scores',type=Path)
    p.add_argument('--archive',type=Path)
    a = p.parse_args()
    if a.train:
        collect(a.root,a.keys,a.threads)
    records = list(trials(a.root,a.keys))
    if a.csv:
        write_csv(a.csv,[r for r,_ in records])
    if a.scores:
        roots = {k:Path(v) for k,v in (item.split('=',1) for item in a.reference)}
        with TemporaryDirectory() as tmp:
            write_csv(a.scores,list(score(records,roots,Path(tmp))))
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for key,mode in order(a.keys):
                d = a.root/f'{key}-{mode}'
                for name in ['hashes.json', *read(d/'hashes.json')]:
                    z.write(d/name, d.name+'/'+name)

