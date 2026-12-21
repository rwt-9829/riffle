"""Calibrate fixed-work laptop trials from recorded Windows searches and stage untouched policies."""
import argparse
from array import array
import csv
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from bridge import NS, SLOTS

HERE = Path(__file__).resolve().parent
CAPTURE = HERE.parent / 'results/windows-cpu'
SHORT = '4dd42405a806dd27fd51'
LONG = 'dcbbf09151a1c358229f'
CASES = {'short': SHORT, 'long': LONG, 'replay': LONG,
         'two': '1dfcf390699c0418b238', 'four': '63e429677f2bd07b6401'}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def policy(grid, template):
    # Convert all 1326 hand slots. The remaining 130 slots carry no information.
    n = sum(len(node['actions']) for node in template['nodes'])
    data = array('f', grid.read_bytes())
    if data.itemsize != 4 or len(data) != n * NS:
        raise ValueError('Unexpected policy shape')
    out = array('f', (data[i + j] for i in range(0, len(data), NS) for j in SLOTS))
    offset = 0
    for node in template['nodes']:
        if node['offset'] != offset:
            raise ValueError('Unexpected action layout')
        end = offset + len(node['actions']) * len(SLOTS)
        for j in range(offset, offset + len(SLOTS)):
            row = out[j:end:len(SLOTS)]
            if not all(0 <= a <= 1.000001 for a in row) or abs(sum(row) - 1) > 1e-6:
                raise ValueError('Invalid policy row')
        offset = end
    return out


def audit_budget(meta, steps):
    k=meta['sizes']
    v=meta['visits']
    b=meta['block']
    if (b!=8 or len(k)!=(steps+7)//8 or not all(type(i) is int and 1<=i<=49 for i in k)
            or len(v)!=49 or not all(type(i) is int and i>=0 for i in v) or max(v)-min(v)>1
            or sum(v)!=meta['sampled_turns'] or sum(v)!=sum(k[i//b] for i in range(steps))):
        raise ValueError('Invalid chance coverage')


def verify():
    for line in (CAPTURE / 'SHA256SUMS').read_text().splitlines():
        expected, path = line.split('  ', 1)
        if digest(CAPTURE / path) != expected:
            raise ValueError(f'Changed capture file {path}')
    exe = digest(CAPTURE / 'bin/fullcfr.exe')
    for case in set(CASES.values()):
        d = CAPTURE / 'solves' / case
        cmd = read(d / 'solve.command')
        result = read(d / 'candidate.json')
        if (cmd['binary_sha256'] != exe or cmd['threads'] != 8 or cmd['overrides']
                or result['method'] != 'matrix' or result['checkdown'] != 1
                or any(digest(d / path) != h for path, h in result['inputs'].items())
                or policy(d / 'grid.bin', read(d / 'policy.json')).tobytes() != (d / 'policy.bin').read_bytes()):
            raise ValueError(f'Inconsistent solver artifacts in {case}')
    for name in ('game.json', 'solve.json'):
        if digest(CAPTURE / 'solves' / SHORT / name) != digest(CAPTURE / 'solves' / LONG / name):
            raise ValueError('Different starting games')
    replay = read(CAPTURE / 'verification/replay.json')
    if (replay['binary_sha256'] != exe or replay['iterations'] != 300 or
            replay['original_grid_sha256'] != replay['grid_sha256'] or
            replay['grid_sha256'] != digest(CAPTURE / 'solves' / LONG / 'grid.bin')):
        raise ValueError('Changed Windows replay')


def stats(d):
    records = [json.loads(r) for r in (d / 'solve.out').read_bytes().splitlines()]
    return records[0]['setup'], records[-1]


def budget(total, overhead, search, steps):
    """Largest integer k with overhead + k * search / steps strictly below total."""
    limit = (total - overhead) * steps / search
    return max(0, int(limit.to_integral_value(rounding=ROUND_CEILING)) - 1)


def estimates(seconds=10, reserve=0):
    total, extra = Decimal(str(seconds)), Decimal(str(reserve))
    if not (total.is_finite() and extra.is_finite() and total > extra >= 0):
        raise ValueError('Expected a positive time limit and a smaller nonnegative reserve')
    for profile, case in CASES.items():
        src = CAPTURE / 'solves' / case
        process = Decimal(str(read(src / 'solve.cost')['wall_s']))
        ui = Decimal(str(read(src / 'app.json')['wall_s'])) - process
        d = src
        if profile == 'replay':
            d = CAPTURE / 'verification'
            # No UI clock on the replay. Reuse only the matching 300-step app overhead.
            process = Decimal(str(read(d / 'replay.json')['wall_s']))
        setup, end = stats(d)
        bets = read(src / 'game.json')['abstraction']['flop']['bet_sizes']
        search = Decimal(str(end['solve_s']))
        steps = end['iter']
        overhead = process + ui - search
        if steps != read(src / 'candidate.json')['iterations'] or not 0 < ui < overhead:
            raise ValueError('Inconsistent clocks')
        count = budget(total - extra, overhead, search, steps)
        yield dict(profile=profile, source=case, bets=' '.join(map(str, bets)), nodes=setup['nodes'],
                   recorded_steps=steps, search_s=float(search), process_s=float(process),
                   app_extra_s=round(float(ui), 6), imputed_ui=profile == 'replay',
                   overhead_s=round(float(overhead), 6), ms_per_update=round(float(search*1000/steps), 6),
                   limit_s=float(total), reserve_s=float(extra), projected_steps=count,
                   projected_s=round(float(overhead + count*search/steps), 6),
                   next_s=round(float(overhead + (count+1)*search/steps), 6))


def stage(root):
    # No synthetic timing for the user strategies. The original grid is stored
    # in the capture. The lock decoder sets unused padding slots to zero.
    for name, case in [('Ks-fast', SHORT), ('Ks-300', LONG)]:
        src = CAPTURE / 'solves' / case
        d = root / name
        shutil.copytree(src, d)
        driver = dict(whole_s=read(d / 'app.json')['wall_s'], threads=8,
                      query_sha256=digest(d / 'query.json'), source='app.json')
        (d / 'driver.json').write_text(json.dumps(driver, sort_keys=True) + '\n')


def root_distance(src, local):
    template = read(src / 'policy.json')
    first = template['nodes'][0]
    if first['key'].split('|', 1)[1]:
        raise ValueError('Expected the root first')
    original = array('f', (src / 'policy.bin').read_bytes())
    weights = template['ranges'][first['player']]
    width = len(SLOTS)
    return sum(w * sum(abs(local[j] - original[j]) for j in
                       range(i, width * len(first['actions']), width))
               for i, w in enumerate(weights)) / (2 * sum(weights))


def simulate(root, binary, row, launcher=None, recorded=False):
    """Run at fixed work. Never use an emulated time as an observed laptop clock."""
    steps = row['recorded_steps'] if recorded else row['projected_steps']
    if steps < 1:
        raise ValueError('No updates fit in the requested budget')
    src = CAPTURE / 'solves' / row['source']
    d = root / row['profile']
    d.mkdir(parents=True)
    for name in ('game.json', 'solve.json'):
        shutil.copyfile(src / name, d / name)
    cmd = read(src / 'solve.command')
    changes = {'time_s': 0, 'iters': steps}
    args = []
    for arg in cmd['args']:
        key = arg.partition('=')[0]
        args.append(f'{key}={changes[key]}' if key in changes else arg)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('OMP_', 'NLHE_'))}
    env.update(OMP_NUM_THREADS='8', OMP_PROC_BIND='false')
    exe = [str(binary.resolve())]
    if launcher:
        exe.insert(0, str(launcher.resolve()))
    with (d / 'solve.out').open('wb') as out, (d / 'solve.err').open('wb') as err:
        t = time.perf_counter()
        subprocess.run([*exe, *args], cwd=d, env=env, check=True, stdout=out, stderr=err)
        local = time.perf_counter() - t
    setup, end = stats(d)
    baseline, _ = stats(src)
    if (end['iter'] != steps or any(setup[k] != baseline[k] for k in
            ('nodes', 'threads', 'hands', 'rows', 'groups', 'kt', 'kr', 'siso'))):
        raise ValueError('Different work in simulated search')
    data = policy(d / 'grid.bin', read(src / 'policy.json'))
    match = steps == row['recorded_steps']
    result = dict(profile=row['profile'], args=args, binary_sha256=digest(binary),
                  source=row['source'], steps=steps, launched=bool(launcher),
                  local_process_s=local, grid_sha256=digest(d / 'grid.bin'),
                  policy_sha256=sha256(data.tobytes()).hexdigest(),
                  matches_policy=data.tobytes() == (src / 'policy.bin').read_bytes() if match else None,
                  root_tv=root_distance(src, data) if match else None)
    (d / 'local.json').write_text(json.dumps(result, sort_keys=True) + '\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=float, default=10)
    p.add_argument('--reserve', type=float, default=0)
    p.add_argument('--csv', type=Path)
    p.add_argument('--stage', type=Path, help='Fresh location to judge the original Windows policies')
    p.add_argument('--local', type=Path, help='Fresh output location for fixed-work simulations')
    p.add_argument('--binary', type=Path, default=HERE/'build/fast30/nlhe/fullcfr/build/fullcfr')
    p.add_argument('--launcher', type=Path, help='Optional Wine executable')
    p.add_argument('--profiles', nargs='+', choices=list(CASES), default=list(CASES))
    p.add_argument('--recorded', action='store_true', help='Replay the recorded counts instead of projected budgets')
    a = p.parse_args()
    verify()
    rows = [r for r in estimates(a.seconds, a.reserve) if r['profile'] in a.profiles]
    if a.csv:
        with a.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    if a.stage:
        stage(a.stage)
    for row in rows:
        print(json.dumps(row), flush=True)
        if a.local:
            print(json.dumps(simulate(a.local, a.binary, row, a.launcher, a.recorded)), flush=True)

