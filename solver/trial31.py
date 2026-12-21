"""Recheck the four timed memory and convergence experiments, independent of the judge."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

if __name__=='__main__':
    os.environ['R23_BUILD']=str(Path(__file__).resolve().parent/'build/fast30')

from branch29 import initial_pot
from draw29 import query
from panel24 import write_csv
from panel30 import games
from query29 import game_from
from query30 import search_args
from run import active_menu,checked_game,digest,read
from turn31 import memory

KEYS=('three-BTN-250','three-CO-200','three-LJ-300')
FILES=['game.json','policy.json','policy.bin','solve.json','solve.out','solve.cost','solve.command',
       'candidate.json','driver.json']


def wide_turn(stack=9750):
    return game_from(dict(root=dict(street='turn',board='5hKh5cTs',pot_start=500,stack=[stack,stack],
        commit=[0,0],to_act=0),abstraction={s:dict(raise_sizes=[45,60,90,120]) for s in ('turn','river')}))


def audit(d,expected):
    game=checked_game(d)
    c,h,cmd=(read(d/f) for f in ('candidate.json','driver.json','solve.command'))
    t=c['cost']
    if game!=expected:
        raise ValueError('Different game or ranges')
    cfg=read(d/'solve.json')
    result=json.loads((d/'solve.out').read_text().splitlines()[-1])
    if (read(d/'solve.cost')!={k:t[k] for k in ('wall_s','cpu_s','rss_bytes')}
            or not 0<t['wall_s']<=t['end_to_end_s']<=h['whole_s']
            or c['threads']!=16 or h['threads']!=16 or c['seconds']!=9.2
            or read(d/'policy.json').get('scope')!='current_street'):
        raise ValueError('Inconsistent timing or export')
    if game['root']['street']=='turn':
        if (cmd['overrides']!={'NLHE_TURN_ONLY':'1'} or not cfg['export_street_only'] or
                cfg['abstraction']!=active_menu(game) or cfg['ranges']!=game['ranges'] or cfg['root']!=game['root']
                or c['inputs']['solve.json']!=digest(d/'solve.json') or cfg['iterations']!=10000
                or result['iterations']!=c['iterations'] or result['storage_bytes']!=memory(game)['turn']):
            raise ValueError('Changed training tree, update count or storage')
    elif (cfg!=game or cmd['args']!=search_args(16,9.2,10000,reuse=True)
          or cmd['overrides'] or not c['reuse_rivers'] or result['iter']!=c['iterations']):
        raise ValueError('Changed search settings')
    rss=t['driver_rss_bytes']+t['rss_bytes']
    return dict(run=d.name,board=game['root']['board'],initial_pot=initial_pot(game),
                updates=c['iterations'],whole_s=round(h['whole_s'],6),rss_bytes=rss,
                resources=rss<4_000_000_000 and h['whole_s']<10,policy_sha256=digest(d/'policy.bin'),
                solver_binary=cmd['binary_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    inputs={a.root/'wide':wide_turn()}
    for name in KEYS:
        inputs[a.root/(name+'-reuse')]=game_from(query(games()['queries'][name]))
    data=[audit(d,g) for d,g in inputs.items()]
    write_csv(a.csv,data)
    if a.archive:
        with ZipFile(a.archive,'w',ZIP_DEFLATED) as z:
            for d in inputs:
                for k in FILES:
                    z.write(d/k,d.name+'/'+k)
