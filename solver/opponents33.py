"""Lower bounds for the same flop policies against previously saved full-game opponents."""
import argparse
import json
from math import floor
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from bridge import convert
from panel24 import write_csv
from run import checked_game,read,reference_error
from screen import Screen
from value33 import GAMES,cases

# Selected after looking at the available historical attacks. Each comparison
# uses the identical opposing profiles across all arms of a game.
ATTACKS={'mono':['28-50-monotone'],'pair':['26-pair-heavy','26-pair-deadline'],
         'rainbow':['26-srp-split','27-srp-long']}


def first_action_response(grid,opponents):
    """IP can pick an entire continuation after observing the opening action.

    Integrate all OOP hands before taking a minimum. IP cannot see OOP's cards.
    """
    actions={}
    for a in opponents:
        if a.nodes[0][0]['player']!=0:
            raise ValueError('Expected OOP to open')
        rows={}
        value=a.values(grid,7,root_rows=rows)[0]
        weights,z,_=a.data[0,7]
        values={token:sum(w*x for w,x in zip(weights,row,strict=True))/z for token,row in rows[0].items()}
        if abs(sum(values.values())-value)>a.pot*1.e-7 or (actions and actions.keys()!=values.keys()):
            raise ValueError('Incompatible opening contributions')
        actions={k:min(x,actions.get(k,x)) for k,x in values.items()}
    if not actions:raise ValueError('Missing opponents')
    return sum(actions.values())


def scores(runs,base,files,*,candidates=cases,conditional=False):
    for key,refname in GAMES.items():
        ref=Screen(runs/refname)
        p0=ref.pot
        br=ref.ref['br']
        if reference_error(p0,br)>.01:raise ValueError('Reference incomplete')
        pool=[[],[]]
        for name in ATTACKS[key]:
            d=base/name
            if checked_game(d)!=ref.game or (d/'grid.bin').read_bytes()!=convert(d,reverse=True,in_memory=True).tobytes():
                raise ValueError('Mismatched attacking game')
            files.extend(d/f for f in ('candidate.json','game.json','policy.bin','policy.json','grid.bin'))
            for p in range(2):
                tag=f'lock{p}'
                f=d/(tag+'.out')
                info,=[json.loads(x)['setup'] for x in f.read_text().splitlines() if '"setup"' in x]
                a=Screen(d,tag=tag,prefix=f'counter{p}')
                if ((info['kt'],info['kr'],info['lock'],info['groups'])!=(49,48,p,0) or
                        abs(a.values(d/'grid.bin',7)[p]-a.ref['lbr'][p])>=p0*1.e-5):
                    raise ValueError('Invalid counter')
                files.extend(d/(tag+suffix) for suffix in ('.cost','.command','.out'))
                files.extend(sorted(d.glob(f"counter{p}.{a.ref['iter']}.*")))
                pool[p].append(a)
        for name,ref_id,_,_ in candidates():
            if ref_id!=refname:continue
            d=runs/name
            if checked_game(d)!=ref.game:raise ValueError('Game changed')
            g=convert(d,reverse=True,in_memory=True)
            values=ref.values(g,7)
            restricted=[min([values[p]]+[a.values(g,7)[p] for a in pool[p]]) for p in (0,1)]
            if conditional:
                restricted[0]=min(restricted[0],first_action_response(g,[ref]+pool[0]))
            def lo(x):
                return max(0.,floor(x*1e4)/1e4)
            seats=[lo(100*(p0-br[1-p]-restricted[p])/p0-.02) for p in (0,1)]
            mean=lo(50*(p0-sum(restricted))/p0-.01)
            yield dict(run=name,board=ref.game['root']['board'],oop_floor=seats[0],ip_floor=seats[1],
                       mean_floor=mean,ruled_out=max(seats+[mean])>=.2,policy=read(d/'candidate.json')['inputs']['policy.bin'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path)
    p.add_argument('--sources',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--product',action='store_true',help='Test the four warm starts per shared game in pool36.zip')
    p.add_argument('--conditional',action='store_true',help='Let IP select a reply after seeing the public opening')
    args=p.parse_args()
    files=[]
    selected=cases
    if args.product:
        from pool36 import cases as selected
    write_csv(args.csv,list(scores(args.runs,args.sources or args.runs,files,candidates=selected,conditional=args.conditional)))
    if args.archive:
        with ZipFile(args.archive,'w',ZIP_DEFLATED) as z:
            for f in files:z.write(f,f.parent.name+'/'+f.name)
