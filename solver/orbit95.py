"""Mix interchangeable suits in realization space on the current street."""
import argparse
from array import array
from pathlib import Path
import shutil
from time import perf_counter

from bridge import convert
from ranges import HANDS
from run import checked_game, digest, read, write
from suits93 import orbits, asymmetry


def average(game, nodes, source):
    """For each seat mix whole strategies first, then recover local probabilities.

    At a decision, the posterior weight of each relabeling is proportional
    to that seat's realization of its own preceding actions. Opponent reach
    must not enter this conversion. A zero-reach decision uses equal weights.
    """
    groups=orbits(game,exact=True)
    result=source[:]
    if not groups:return result
    n=len(HANDS)
    history={tuple(row['key'].split('|')[1].split()):row for row in nodes}
    if len(history)!=len(nodes) or () not in history:
        raise ValueError('Invalid current-street histories')
    # Each own-action probability is stored as a contiguous row of n hands.
    for path,row in history.items():
        previous=[]
        for depth,token in enumerate(path):
            parent=history[path[:depth]]
            if parent['player']==row['player']:
                previous.append(parent['offset']+n*parent['actions'].index(token))
        offsets=[row['offset']+n*i for i in range(len(row['actions']))]
        for group in groups:
            w=[1.]*len(group)
            for i in previous:
                for j,h in enumerate(group):
                    w[j]*=source[i+h]
            total=sum(w)
            if total==0.:
                w=[1.]*len(group)
                total=len(group)
            for i in offsets:
                x=source[i+group[0]]
                if all(source[i+h]==x for h in group[1:]):
                    continue
                value=sum(a*source[i+h] for a,h in zip(w,group))/total
                for h in group:
                    result[i+h]=value
    return result


def project(src,d):
    g=checked_game(src)
    meta=read(src/'policy.json')
    c=read(src/'candidate.json')
    data=array('f',(src/'policy.bin').read_bytes())
    start=perf_counter()
    result=average(g,meta['nodes'],data)
    secs=perf_counter()-start
    d.mkdir(parents=True)
    for name in ('game.json','policy.json','solve.json','solve.command','solve.cost','solve.out'):
        if (src/name).is_file():shutil.copyfile(src/name,d/name)
    (d/'policy.bin').write_bytes(result.tobytes())
    c['suit_average']=dict(parent=c['inputs']['policy.bin'],python_seconds=secs)
    c['inputs']['policy.bin']=digest(d/'policy.bin')
    write(d/'candidate.json',c)
    convert(d,reverse=True)
    if (checked_game(d)!=g or average(g,meta['nodes'],result)!=result or
            any(asymmetry(d,p,g)>asymmetry(src,p,g)+1e-7 for p in (0,1))):
        raise ValueError('Invalid projected strategy')
    print(d.name,c['inputs']['policy.bin'],round(secs,5),
          [round(asymmetry(d,p,g),6) for p in (0,1)],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    project(a.source,a.out)
