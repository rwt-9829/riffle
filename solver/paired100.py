"""Matched draw94 student trajectories with optional continuation-state compression."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from laptop72 import audit_budget, policy
from panel24 import write_csv
from probe73 import normalized
from ranges import CARDS
from run import digest, measure, read, write
from students94 import config, layout, widths, PLANS, SNAPS, STEPS
from teachers94 import draw, PANEL

VARIANTS = {
    'base': [],
    'shared': ['cohort=3'],
    'sharedcv': ['cohort=3', 'turn_cv=1', 'cv_bins=4'],
    'fixed': ['cohort=4', 'turn_cv=1', 'cv_bins=4', 'river_core=3'],
    'fixedexact': ['cohort=4', 'turn_cv=1', 'cv_bins=4', 'river_core=3', 'checkdown=1'],
}


def settings(spec, plan, variant, d, threads):
    cfg, args = config(spec, plan, d, threads)
    extra = VARIANTS[variant]
    keys = {a.split('=')[0] for a in extra}
    return cfg, [a for a in args if a.split('=')[0] not in keys] + extra


def audit(spec, variant, rows):
    work, = [r['turn_budget'] for r in rows if 'turn_budget' in r]
    card = [r['cohort'] for r in rows if 'cohort' in r]
    river = [r['river_core'] for r in rows if 'river_core' in r]
    if work['sizes'] != widths(spec):
        raise ValueError('Different draw schedule')
    if not variant.startswith('fixed'):
        audit_budget(work, STEPS)
        expected = [] if variant == 'base' else [3]
        if [c['mode'] for c in card] != expected or river:
            raise ValueError('Unexpected training mode')
        return 49
    c, = card
    r, = river
    flop = [CARDS.index(spec['deal'][i:i+2]) for i in (0, 2, 4)]
    off = [i for i in range(52) if i not in flop]
    suits = [i % 4 for i in flop]
    group = lambda i: (i // 4, i % 4 if suits.count(i % 4) >= 2 else -1)
    selected = [i for i, v in zip(off, work['visits']) if v > 0]
    positive = [v for v in work['visits'] if v > 0]
    if (c['mode'] != 4 or sorted(c['support']) != selected or len(work['visits']) != 49
            or any(type(i) is not int or i < 0 for i in work['visits'])
            or work['block'] != 8 or c['turn_classes'] != len(selected)
            or set(map(group, off)) != set(map(group, selected))
            or len(set(map(group, selected))) != len(selected)
            or max(positive)-min(positive) > 1
            or sum(positive) != work['sampled_turns'] or sum(positive) != 8*sum(widths(spec))
            or r['passes'] != 3 or not (0 < r['selected'] <= r['units']) or r['error'] > 2e-5):
        raise ValueError('Unexpected fixed training support or runout weights')
    return len(selected)


def collect(spec, plan, variant, d, threads, binary):
    cfg, args = settings(spec, plan, variant, d, threads)
    d.mkdir(parents=True, exist_ok=False)
    write(d/'solve.json', cfg)
    cost, rows = measure(d, 'solve', binary, args, threads)
    if rows[-1]['iter'] != STEPS:
        raise ValueError('Incomplete trajectory')
    write(d/'files.json', {p.name: digest(p) for p in d.iterdir() if p.name != 'solve.err'})
    print(spec['name'], plan, variant, round(cost['cpu_s'], 3), cost['rss_bytes'], flush=True)


def inspect(spec, plan, variant, d):
    h = read(d/'files.json')
    files = ['solve.json', 'solve.command', 'solve.out', 'solve.cost', 'features.bin',
             'grid.bin', *(f'grid.bin.it{t}' for t in SNAPS)]
    if set(files) != set(h) or any(digest(d/n) != v for n, v in h.items()):
        raise ValueError('Changed trial')
    cmd = read(d/'solve.command')
    cfg, args = settings(spec, plan, variant, d, cmd['threads'])
    logs = [json.loads(x) for x in (d/'solve.out').read_bytes().splitlines()]
    setup, = [r['setup'] for r in logs if 'setup' in r]
    features, = [r for r in logs if 'equity94_s' in r]
    if (read(d/'solve.json') != cfg or normalized(cmd['args']) != normalized(args) or cmd['overrides']
            or (setup['lock'],setup['kt'],setup['kr'],setup['groups']) != (-1,3,2,1)
            or [r['snap'] for r in logs if 'snap' in r] != list(SNAPS)
            or logs[-1]['iter'] != STEPS or features['max_delta'] > 1e-5
            or (d/'features.bin').stat().st_size != 337792):
        raise ValueError('Unexpected solve or feature layout')
    support = audit(spec, variant, logs)
    nodes = layout(logs)
    for n in files[5:]:
        policy(d/n, dict(nodes=nodes))
    return dict(name=spec['name'], kind=spec['kind'], board=spec['deal'], plan=plan, variant=variant,
                samples=8*sum(widths(spec)), support=support, nodes=len(nodes), **features,
                binary=cmd['binary_sha256'], features=h['features.bin'], policy=h['grid.bin'],
                **read(d/'solve.cost'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--binary', type=Path)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--plans', nargs='+', choices=PLANS, default=['pot'])
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=['base', 'sharedcv', 'fixedexact'])
    p.add_argument('--train', action='store_true')
    p.add_argument('--split', choices=['train','validation'], default='train')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int)
    p.add_argument('--csv', type=Path)
    p.add_argument('--archive', type=Path)
    a = p.parse_args()
    if a.train and a.binary is None:
        p.error('Training requires --binary')
    table = draw()
    if table != read(PANEL):
        raise ValueError('Draw changed')
    cases = [s for s in table['cases'] if s['split'] == a.split][a.start:a.stop]
    if not cases:
        raise ValueError('Missing cases')
    report = []
    for i, spec in enumerate(cases):
        hashes = set()
        for plan in a.plans:
            arms = a.variants if i % 2 == 0 else a.variants[::-1]
            for arm in arms:
                d = a.root/arm/plan/spec['name']
                if a.train and not (d/'files.json').exists():
                    collect(spec, plan, arm, d, a.threads, a.binary.resolve())
                row = inspect(spec, plan, arm, d)
                report.append(row)
                hashes.add(row['features'])
        if len(hashes) != 1:
            raise ValueError('Different feature payloads in paired trials')
    if len({row['binary'] for row in report}) != 1:
        raise ValueError('Different binaries in paired trials')
    if a.csv:
        write_csv(a.csv, report)
    if a.archive:
        with ZipFile(a.archive, 'w', ZIP_DEFLATED) as z:
            for row in report:
                d = a.root/row['variant']/row['plan']/row['name']
                for name in ['files.json', *read(d/'files.json')]:
                    z.write(d/name, (d/name).relative_to(a.root).as_posix())


if __name__ == '__main__':
    main()
