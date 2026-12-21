// The v1 populations' generator, checked per query (SPEC "Query contract", "Provenance"; contract-r9q, 2026-10-29;
// alignment review 22 R9's "off-generator ranges"). A root query at a v1 root (a street-start flop, turn or river root
// on the 100bb line at blinds 50 / 100, full deck, v1 menus, SPR <= 50: query_contract.h) reads as gated only when its
// board and both players' ranges pass the tests below for py/nlhe_population.py's draw; otherwise nlhe_node labels it
// (board_off_generator, ranges_off_generator: a solve-derived range or a stripped next-street query fails closed). The
// lognormal / random tests check the weights' marginal (KS / Hoeffding bands) and, since contract-r9small (2026-10-29;
// the contract-r9q review's RECOMMENDED 2), for a monotone association of the weights with hand strength beyond 1e-9
// bands (the rank tests below); a custom 6-digit range whose marginal fits still passes unless its weights follow
// strength monotonically beyond the band (a non-monotone dependence on strength, or a weak tilt, passes: below).
//
// Board (the street's card count, then its suit-isomorphism class, records.canon_cards):
//   flop   outside FS184-v1's 184 classes (the v1 flop draw's product rule, round 3);
//   turn   outside the 7,005 dealt-turn classes of the candidate nets' training corpora (the turn draw's declared tilt,
//          49.3% of the turn-board mass: SPEC "Populations v1");
//   river  every board (the v1 river draw has no class rule of either kind).
// The draw's other exclusions keep its lists apart (the TEH and T24 panels, X4's DEV boards, the three used DEV flops,
// the E0 lists at every subset: a few hundred classes, some of them sealed or locked TEST lists that are not copied into
// the product): not checked per query.
// Ranges (both players from one family, as every v1 node; each player's weights on the hands valid on the board, the
// only weights a solver reads; the generator's other weights are not compared):
//   turn and river roots:
//     uniform    every valid hand of the player the same positive weight ("uniform", or the key absent, included);
//     sparse     1 on the top round(0.30 n) valid hands by strength, 0 on the rest (nlhe_panel.strength_order: the best
//                five of hole cards + board (cards.h eval7), ties by the higher hole card's rank, the lower's, the hand
//                index; n the valid hands; round half to even, as Python's round);
//     polarized  1 on the bottom and the top round(0.15 n), 0 on the rest;
//     lognormal  every weight positive and a 6-significant-digit decimal (as the generator writes it), the logs within
//                the Kolmogorov-Smirnov band of N(0, 1) that a draw leaves with probability <= 1e-9 (DKW-Massart),
//                and the weights in the strength order within the 1e-9 Kendall band (below);
//     random     every weight in [0, 1] and a 6-significant-digit decimal, the kept share (weights > 0) within
//                [0.2, 0.9] widened by Hoeffding's 1e-9 band, the kept weights within the 1e-9 KS band of U(0, 1),
//                the kept hands' strength ranks within the 1e-9 rank-sum band and the kept weights in the strength
//                order within the 1e-9 Kendall band (below);
//     preflop    player 0 (BB) / player 1 (SB) the PFR-v1 ranges of one pot type whose flop SPR is at least the root's
//                (srp 19.5, 3bet 7.5, 4bet 2.70; exact integer comparison), weight for weight;
//   flop roots: the PFR-v1 ranges of the root's pot type (pot 500 / 9,750 behind srp, 1,250 / 9,375 3bet, 3,126 / 8,437
//     4bet), weight for weight; another flop root has no v1 range family.
// Rank independence (contract-r9small): the generator weighs each hand by an i.i.d. draw (nlhe_panel.family_range:
// exp(N(0, 1)); kept with probability q ~ U(0.2, 0.9), then U(0, 1)), so under it a player's weights in the strength
// order are exchangeable (6-digit rounding is a monotone map: it keeps that) and, given their number k, the kept
// hands are a uniform k-subset of the n valid hands. Two distribution-free tests, each leaving a draw with probability
// at most 1e-9 for every n:
//   Kendall    S = sum over strength positions i < j of sign(x_j - x_i) (ties 0) over the n values x; with ties broken
//              uniformly at random S' (|S - S'| <= the tied pairs t) is the statistic of a uniform permutation, a sum
//              of independent centred discrete uniforms (its inversion table), each strictly sub-Gaussian (variance
//              proxy = variance), so P(|S'| >= s) <= 2 exp(-s^2 / 2V), V = n (n - 1) (2n + 5) / 18; the band is
//              |S| <= sqrt(2 V ln(2 / 1e-9)) + t (about 6.5 standard deviations of tau, 0.13 at n = 1,081);
//   rank sum   R = the kept hands' strength positions (0..n-1) summed: a sample of k without replacement, whose
//              moment generating function is at most that with replacement (Hoeffding 1963, Theorem 4), each draw a
//              strictly sub-Gaussian discrete uniform of variance (n^2 - 1) / 12; by symmetry with the unkept hands,
//              |R - k (n - 1) / 2| <= sqrt(2 m (n^2 - 1) / 12 ln(2 / 1e-9)), m = min(k, n - k).
// They refuse a range ordered by strength (the contract-r9q review's strength-sorted lognormal / random draws), not a
// marginal change unrelated to strength (its every-10th-halved and every-4th-times-0.7 constructions pass). They detect
// a monotone trend only, and only beyond the band (|tau| about 0.13 at n = 1,081): a non-monotone dependence on
// strength passes (weights with the largest at both strength ends or in the middle; a random range's kept hands moved
// to both ends or to the middle), and so does a weak monotone tilt (lognormal weights x (0.7 + 0.3 rank / (n - 1)),
// random x 0.85 .. 1) (the contract-r9small review's REQUIRED 1; results/2026-10-29_contract_r9small check J4). Its code
// option, the same tests against a second fixed order (the distance from the middle strength position), is open.
// Data: v1_generator_data.h (written by py/v1_generator_data.py from the committed sources it names).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "tree.h"

namespace nlhe {

struct V1GeneratorCheck {
  std::string board;   // "" when the board is drawable for its street, else the rule that excludes it
  std::string family;  // the family both players' ranges fit ("uniform", ..., "preflop srp"), "" when none
  std::string why;     // when no family fits: each family's first failed test, per player
};

// For a v1 root (the caller's condition: query_contract.h; full deck): the board and both players' ranges (1326 each,
// SPEC hand order) against the generator.
V1GeneratorCheck v1_generator_check(const State& root, const std::array<std::vector<double>, 2>& ranges);

// The pieces, for the tests (nlhe_test contract):
// a board's class packed as v1_generator_data.h packs it (records.canon_cards);
uint32_t v1_board_class(const std::vector<int>& board);
// the valid hands of `board` (full deck) from the weakest to the strongest (nlhe_panel.strength_order);
std::vector<int> v1_strength_order(const std::vector<int>& board);
// x is a 6-significant-digit decimal (the double nearest to its own %.5e rounding);
bool v1_six_digits(double x);
// Kendall's S of x in its order (the sum over i < j of sign(x[j] - x[i])) and the tied pairs (x[i] == x[j]);
void v1_kendall(const std::vector<double>& x, int64_t* s, int64_t* tied);
// the rank-independence bands at 1e-9 (above): Kendall's S of n distinct values, the kept hands' rank-sum deviation (k
// of n).
double v1_kendall_band(long n);
double v1_rank_sum_band(long k, long n);

}  // namespace nlhe
