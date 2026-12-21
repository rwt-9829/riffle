"""Made-hand and draw categories of every hand on a board, by what the hole cards add to it."""
from functools import lru_cache
from itertools import combinations

from .hands import CARD_INDEX, HAND_CARDS

MADE = ["Quads or better", "Full house", "Flush", "Straight", "Set", "Trips", "Two pair", "Overpair", "Top pair",
        "Middle pair", "Weak pair", "Ace high", "No made hand"]
DRAWS = ["Combo draw", "Flush draw", "Open-ended", "Gutshot", "Backdoor flush", "No draw"]
QUADS, FULL, FLUSH, STRAIGHT, SET, TRIPS, TWO_PAIR, OVERPAIR, TOP, MIDDLE, WEAK, ACE_HIGH, NOTHING = range(13)
COMBO, FLUSH_DRAW, OPEN_ENDED, GUTSHOT, BACKDOOR, NO_DRAW = range(6)


@lru_cache(maxsize=None)
def top_of(mask):
    for top in range(12, 2, -1):
        need = 0b11111 << (top - 4) if top > 3 else 0b1000000001111
        if mask & need == need:
            return top
    return -1


def straight_top(ranks):
    """Highest straight in a set of ranks (2 is 0, ace is 12), or -1. The ace also plays low."""
    mask = 0
    for r in ranks:
        mask |= 1 << r
    return top_of(mask)


def shape(cards):
    """(straight flush, quads, full house, flush, straight, trips, pairs) of five or more cards."""
    ranks = [c // 4 for c in cards]
    count = sorted((ranks.count(r) for r in set(ranks)), reverse=True)
    suited = [[c // 4 for c in cards if c % 4 == s] for s in range(4)]
    flush = next((s for s in suited if len(s) >= 5), None)
    return (flush is not None and straight_top(flush) >= 0, count[0] == 4,
            count[0] == 3 and len(count) > 1 and count[1] >= 2, flush is not None, straight_top(ranks) >= 0,
            count[0] == 3, sum(1 for x in count if x >= 2))


def made(hole, board):
    a, b = (c // 4 for c in hole)
    ranks = sorted({c // 4 for c in board}, reverse=True)
    mine, table = shape(hole + board), shape(board) if len(board) == 5 else None
    # On a five-card board, a hand that only plays the board has made nothing of its own.
    for i, name in enumerate((QUADS, QUADS, FULL, FLUSH, STRAIGHT)):
        if mine[i]:
            if table and table[i] and not improves(hole, board):
                return ACE_HIGH if 12 in (a, b) else NOTHING
            return name
    on_board = [c // 4 for c in board]
    if a == b:
        if a in on_board:
            return SET
        return OVERPAIR if a > ranks[0] else MIDDLE if len(ranks) > 1 and a > ranks[1] else WEAK
    hits = [r for r in (a, b) if r in on_board]
    if any(on_board.count(r) >= 2 for r in hits):
        return TRIPS
    if len(hits) == 2:
        return TWO_PAIR
    if hits:
        return TOP if hits[0] == ranks[0] else MIDDLE if len(ranks) > 1 and hits[0] == ranks[1] else WEAK
    return ACE_HIGH if 12 in (a, b) else NOTHING


def strength(cards):
    """Sortable value of the best five cards, enough to tell whether hole cards beat the board."""
    best = None
    for five in combinations(cards, 5):
        ranks = sorted((c // 4 for c in five), reverse=True)
        count = sorted(((ranks.count(r), r) for r in set(ranks)), reverse=True)
        flush = len({c % 4 for c in five}) == 1
        top = straight_top(ranks) if len(set(ranks)) == 5 else -1
        kind = (8 if flush and top >= 0 else 7 if count[0][0] == 4 else 6 if count[0][0] == 3 and count[1][0] == 2
                else 5 if flush else 4 if top >= 0 else 3 if count[0][0] == 3
                else 2 if count[0][0] == 2 and count[1][0] == 2 else 1 if count[0][0] == 2 else 0)
        value = (kind, [top] if top >= 0 else [r for _, r in count])
        best = value if best is None or value > best else best
    return best


def improves(hole, board):
    return strength(hole + board) > strength(board)


def draw(hole, board, category):
    if len(board) == 5:
        return NO_DRAW
    cards = hole + board
    flush = backdoor = False
    if category > FLUSH:
        for s in {c % 4 for c in hole}:
            n = sum(1 for c in cards if c % 4 == s)
            flush |= n == 4
            backdoor |= n == 3 and len(board) == 3
    outs = 0
    if category > STRAIGHT:
        ranks, table = [c // 4 for c in cards], [c // 4 for c in board]
        outs = sum(1 for r in range(13) if straight_top(ranks + [r]) > straight_top(table + [r]))
    if flush:
        return COMBO if outs else FLUSH_DRAW
    return OPEN_ENDED if outs >= 2 else GUTSHOT if outs == 1 else BACKDOOR if backdoor else NO_DRAW


def classify(board):
    """Two lists over the 1326 hands: made-hand index and draw index. Hands that use a board card get -1."""
    cards = [CARD_INDEX[board[i:i + 2]] for i in range(0, len(board), 2)]
    out = ([], [])
    for hole in HAND_CARDS:
        if hole[0] in cards or hole[1] in cards:
            out[0].append(-1)
            out[1].append(-1)
            continue
        m = made(list(hole), cards)
        out[0].append(m)
        out[1].append(draw(list(hole), cards, m))
    return out
