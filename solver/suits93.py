"""Suit relabelings preserving the public board and both input ranges."""
from array import array
from itertools import permutations

from bridge import SLOTS
from ranges import CARDS, HANDS
from run import read

INDEX = {frozenset(hand): i for i, hand in enumerate(HANDS)}


def orbits(game, *, exact=False):
    """Return the nontrivial orbits of legal hands in policy.bin order.

    Native training compares float32 ranges, including zero-weight hands.
    Use exact=True for decisions about symmetrizing the user's policy.
    """
    names = game['root']['board']
    board = set(names[i:i+2] for i in range(0, len(names), 2))
    hands = [i for i, hand in enumerate(HANDS) if board.isdisjoint(hand)]
    ranges = game['ranges'] if exact else [array('f',r) for r in game['ranges']]
    maps = []
    for suits in permutations('cdhs'):
        if suits == tuple('cdhs'):
            continue
        rename = dict(zip('cdhs',suits))
        card = {c:c[0]+rename[c[1]] for c in CARDS}
        if {card[c] for c in board} != board:
            continue
        image = [INDEX[frozenset((card[a],card[b]))] for a,b in HANDS]
        if all(r[i] == r[image[i]] for r in ranges for i in hands):
            maps.append(image)
    if not maps:
        return []
    groups = []
    seen = set()
    for i in hands:
        if i in seen:
            continue
        group = {i, *(m[i] for m in maps)}
        seen.update(group)
        if len(group)>1:
            groups.append(tuple(sorted(group,key=SLOTS.__getitem__)))
    return groups


def asymmetry(d,seat,game):
    groups=orbits(game)
    if not groups:
        return 0.
    data=array('f',(d/'policy.bin').read_bytes())
    worst=0.
    for row in read(d/'policy.json')['nodes']:
        if row['player']!=seat:
            continue
        for action in range(len(row['actions'])):
            start=row['offset']+action*len(HANDS)
            for group in groups:
                x=data[start+group[0]]
                for i in group[1:]:
                    worst=max(worst,abs(data[start+i]-x))
    return worst
