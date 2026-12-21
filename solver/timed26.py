"""Time new searches in separate processes, or check identical policies at a fixed update count."""
import argparse
from pathlib import Path

from timed25 import arguments as old_arguments, trial, replay

SPLIT = (' --turn-bets 70 130 --river-bets 30 130 --split-later --river-raise'
         ' --seed-weight 8')
TRIALS = {
    'pair-split': ('pair-both', SPLIT, None),
    'pair-project': ('pair-both', SPLIT, 225),
    'pair-block': ('pair-both', SPLIT.replace('30 130', '70 130'), 225),
    'pair-prior': ('pair-both', SPLIT.replace('--seed-weight 8', ''), 225),
    'pair-lift': ('pair-two', '', 190),
    'srp-split': ('srp-warm', SPLIT, 160),
    'srp-project': ('srp-warm', SPLIT + ' --checkdown 1', 125),
    'srp-lift': ('srp-warm', '', 195),
    'pair-heavy': ('pair-both', SPLIT.replace('weight 8', 'weight 18'), 225),
    'srp-heavy': ('srp-warm', SPLIT.replace('weight 8', 'weight 18'), 160),
    'pair-calibrated': ('pair-both', SPLIT.replace('weight 8', 'weight 18')+' --calibrated --steps 443', 225),
    'srp-calibrated': ('srp-warm', SPLIT+' --calibrated --steps 246', 160),
    'pair-equity': ('pair-both', SPLIT.replace('weight 8', 'weight 18')+' --calibrated equity --steps 443', 225),
    'srp-equity': ('srp-warm', SPLIT+' --calibrated equity --steps 246', 160),
    'pair-blend': ('pair-both', SPLIT.replace('weight 8', 'weight 18')+' --calibrated blend --steps 443', 225),
    'pair-deadline': ('pair-both', SPLIT.replace('weight 8', 'weight 18')+' --calibrated blend --steps 443', 225),
}


def arguments(name, threads):
    previous, extra, snap = TRIALS[name]
    args = old_arguments(previous, threads)
    pos = args.index('--forecast-at')
    if snap:
        args[pos + 1] = str(snap)
    else:
        del args[pos:pos+2]
    if '--calibrated' in extra and name != 'pair-deadline':
        # Use the same number of steps as the saved uncalibrated strategy.
        # The outer process clock and the five-second test still apply.
        args[args.index('--seconds')+1] = '0'
    return args + extra.split()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('trials', nargs='*')
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--replay', action='store_true')
    a = p.parse_args()
    for name in a.trials or TRIALS:
        (replay if a.replay else trial)(a.root, name, a.threads, prefix='26-', settings=arguments)
