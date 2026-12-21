// Exact check-down equity: each hand's expected share of the pot if the
// remaining board is dealt with no further betting, against the opponent's
// range (card removal exact, chance uniform over unseen deck cards).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nlhe {

// board: 3, 4 or 5 cards (flop boards since 2026-10-08: every unordered turn + river pair, for chance-integrated
// flop-end HandNets; flop_dl.h). r0/r1: 1326-layout reaches. out0/out1: 1326-layout
// equities in [0, 1] for player 0 / 1 hands (0 where undefined: invalid
// hand or no compatible opponent mass).
void checkdown_equity(const std::vector<int>& board, uint64_t deck, const float* r0, const float* r1, float* out0,
                      float* out1);

// Showdown strength ranks on every river of a 4-card board (range-independent
// tables for GPU equity features, py/distill_fast.py). rivers receives the
// deck cards not on the board in ascending order (the return value is their
// number k); ranks (k x 1326) receives, per river, the 0-based dense rank of
// each hand's 7-card strength on board + river among the valid hands (larger =
// stronger, equal = tie) and -1 for hands that hold a board card, the river
// card or a card outside the deck.
int turn_river_ranks(const std::vector<int>& board, uint64_t deck, int* rivers, int16_t* ranks);

// engine-net change 2 (2026-11-17): checkdown_equity's out0 for uniform reaches (1 on the hands `ids`, 0 elsewhere)
// on a turn board, bit for bit, written at out1326[ids[i]] only: per river the hands' strengths in one sort and integer
// counts (below, ties, disjoint hands) by inclusion-exclusion over the two cards. checkdown_equity's sums of these
// reaches are exact small integers and halves in double, so the same numerator and denominator give the same quotient;
// the full matrix's uniform_equity is the same value too (engine-srp; nlhe_test enginenet checks both).
void uniform_turn_equity(const std::vector<int>& board, uint64_t deck, const std::vector<int>& ids, float* out1326);

// feat_ver=4: uniform_turn_equity plus exact 48-river showdown equity distribution stats per hand
// (std, P(eq > 0.85), P(eq > 0.70), P(eq < 0.20)), written at out[ids[i]] only. Any stat pointer may be null.
void uniform_turn_equity_stats(const std::vector<int>& board, uint64_t deck, const std::vector<int>& ids,
                               float* eq1326, float* std1326, float* pnut1326, float* pstrong1326, float* pair1326);

// feat_ver=5: compact per-river sorted hand rank table for a 4-card turn board (built once per board).
struct TurnRiverTable {
  struct River {
    std::vector<uint32_t> kcc;    // packed: k (bits 0..15) | c0 (bits 16..23) | c1 (bits 24..31), sorted ascending by eval7
    std::vector<int> group;       // tied-rank group starts + sentinel kcc.size()
  };
  int n = 0;
  std::vector<River> rivers;
  // Cached filtered rivers for a fixed want_k mask (e.g. live subgame hands): same branchless sweep, ~3x fewer hands.
  mutable std::vector<uint8_t> compact_mask;
  mutable std::vector<int> compact_w2k;
  mutable std::vector<River> compact_rivers;
};

// Exact S_4 suit-equivariant rank-subset bitmask (bits 0..12) for feat_ver=5 reach-weighted river moments.
// rmom_subset: 0 = all 13 ranks (48 rivers), 1 = ba_1_3 (1 board + 3 non-board ranks, ~15 rivers),
//              2 = ba_2_4 (2 board + 4 non-board ranks, ~22 rivers).
uint16_t select_rmom_rank_mask(const std::vector<int>& board, int rmom_subset);

// Build TurnRiverTable for a 4-card turn board over `ids` (compact indices 0..ids.size()-1).
// Always computes exact 48-river uniform_turn_equity_stats if any stat pointer is non-null;
// tab.rivers stores only rivers whose rank is in select_rmom_rank_mask(board, rmom_subset).
TurnRiverTable build_turn_river_table(const std::vector<int>& board, uint64_t deck, const std::vector<int>& ids,
                                      float* eq1326 = nullptr, float* std1326 = nullptr, float* pnut1326 = nullptr,
                                      float* pstrong1326 = nullptr, float* pair1326 = nullptr, int rmom_subset = 0);

// Compute exact blocker-weighted 48-river showdown equity distribution moments for Q queries on one 4-card turn board:
//   r_nv_2_Q: [nv][2][Q] normalized reaches (HNGroup::r layout)
//   out_mom:  [Q][nv][10] floats: q=0 (std, P>0.95, P>0.85, P>0.70, P<0.20), then q=1 (same 5)
//   out_glob: optional [Q][10] floats: reach-weighted E_{h~r_q}[moment(h)] for q=0, q=1
//   want_k:   optional [nv] mask (1 = compute moments for hand k; nullptr = all hands)
void compute_turn_reach_river_moments(const TurnRiverTable& tab, int Q, const float* r_nv_2_Q, float* out_mom,
                                      float* out_glob, const uint8_t* want_k = nullptr, int threads = 1);

// Same computation with the per-runout strength orders precomputed once per
// board (range-independent), for repeated queries on one board (flop, turn or
// river; a flop board holds one order per turn + river pair, ~1,176 at the full deck).
class EquityTable {
 public:
  EquityTable(const std::vector<int>& board, uint64_t deck);
  void compute(const float* r0, const float* r1, float* out0, float* out1) const;
  // River boards only: B belief pairs at once (vectorized over the pairs; each
  // pair's result is identical to compute(), which uses this path). Writes
  // the board-valid hands of out0[b] / out1[b] only.
  void compute_river_batch(int B, const float* const* r0, const float* const* r1, float* const* out0,
                           float* const* out1) const;
  bool is_river() const { return rivers_.size() == 1; }
  // The tables' bytes (the strength orders, their cards and groups).
  size_t bytes() const {
    size_t b = 0;
    for (const River& r : rivers_)
      b += r.hand.size() * sizeof(int) + r.c0.size() + r.c1.size() + r.group.size() * sizeof(int);
    return b;
  }

 private:
  struct River {
    std::vector<int> hand;       // valid hands, ascending strength
    std::vector<uint8_t> c0, c1;  // their cards
    std::vector<int> group;       // group starts + end
  };
  std::vector<River> rivers_;
};

}  // namespace nlhe
