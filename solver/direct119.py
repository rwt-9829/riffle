"""Produce a physical flop policy using the supplied game, with no pre-trained prior."""
from pathlib import Path
import argparse
import os
if __name__=='__main__':
    os.environ.setdefault('R23_BUILD',str(Path(__file__).resolve().parent/'build/grouped114'))
    for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
from anchor106 import solve,request,VARIANTS
from bridge import FULLCFR
from run import read
VARIANTS['pay32']=[*VARIANTS['sharedcv'],'pool113=32','pay115=1']
DEFAULT=dict(steps=320,blocks=[6]*40,threads=1,seed=1,variant='pay32',plan='full',adaptive=0.,kl=0.)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--threads',type=int,default=1,help='Work in parallel over independent flop exits')
    a=p.parse_args()
    solve(read(a.input),a.output,None,binary=FULLCFR,**dict(DEFAULT,threads=a.threads))
