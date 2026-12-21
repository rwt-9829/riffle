"""Card, hand and 13x13 grid indexing. Matches the engine's 1326-hand order."""
from itertools import combinations

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CARDS = [r + s for r in RANKS for s in SUITS]
HANDS = list(combinations(CARDS, 2))
# Row-major 13x13 grid: pairs on the diagonal, suited above, offsuit below.
GRID = [(a + b if a == b else a + b + "s" if i < j else b + a + "o")
        for i, a in enumerate(RANKS[::-1]) for j, b in enumerate(RANKS[::-1])]


def hand_class(hand):
    (low, s), (high, t) = hand
    return high + low + ("" if low == high else "s" if s == t else "o")


CLASS_OF = [GRID.index(hand_class(h)) for h in HANDS]
LABELS = [high + low for low, high in HANDS]
CARD_INDEX = {c: i for i, c in enumerate(CARDS)}
HAND_CARDS = [(CARD_INDEX[a], CARD_INDEX[b]) for a, b in HANDS]


def parse_board(text):
    if not isinstance(text, str) or len(text) % 2:
        raise ValueError("Board must be a string of cards such as Th5h7h")
    cards = [text[i:i + 2] for i in range(0, len(text), 2)]
    if not 3 <= len(cards) <= 5 or len(set(cards)) != len(cards) or not set(cards) <= set(CARDS):
        raise ValueError("Board must be 3 to 5 distinct cards such as Th5h7h")
    return cards
