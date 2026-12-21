// CPU inference for the turn-end value MLP exported by nlhe/py/valuenet.py,
// and a LeafBatchFn adapter for depth-limited solving.
#pragma once
#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <cstdint>
#include <string>
#include <vector>

#include "aligned.h"
#include "eqmatrix.h"
#include "equity.h"
#include "solver.h"

namespace nlhe {

using FVec = std::vector<float, AlignedAllocator<float>>;  // 64-byte aligned
using FVecD = std::vector<double, AlignedAllocator<double>>;

class ValueMLP {
 public:
  explicit ValueMLP(const std::string& path);
  int m() const { return m_; }
  const std::vector<int>& hands() const { return hands_; }  // 1326 indices of the net's hands
  const std::vector<int>& cards() const { return cards_; }
  int input_dim() const { return in_dim_; }
  int feat_ver() const { return feat_ver_; }
  int rmom_subset() const { return rmom_subset_; }
  int n_feats() const { return n_feats_; }
  static constexpr int kMenuFeats = 12;
  static constexpr int kRangeShapeFeats = 14;
  static constexpr int kReachMomFeats = 5;
  static constexpr int kRangeShapeFeatsV5 = kRangeShapeFeats + 2 * kReachMomFeats;
  static std::array<float, kMenuFeats> encode_river_menu(const StreetAbstraction& sa);
  void set_river_menu(const StreetAbstraction& sa) { menu_feats_ = encode_river_menu(sa); }
  const std::array<float, kMenuFeats>& river_menu_feats() const { return menu_feats_; }
  // Maximum OpenMP threads for forward / build_inputs / leaf adapters (default 1).
  // Parallel regions are skipped when called from inside another parallel region.
  // Many-board shallow HandNet jobs use at most one worker per core place.
  void set_threads(int t) { threads_ = t < 1 ? 1 : t; }
  int threads() const { return threads_; }
  // x: batch x input_dim, out: batch x 2m (pot units). HandNet: input ranges and
  // equities must be 0 on hands that conflict with the row's board; the outputs
  // of those hands are 0.
  void forward(const float* x, int batch, float* out) const;
  bool is_handnet() const { return handnet_; }
  // Builds one input row from 1326-layout reaches (raw) and the public state.
  // For equity nets, eq (size 2m) receives the check-down equities that the
  // output residual must be added to.
  void build_input(const std::vector<int>& board, int pot, const int stack[2], const float* reach0_1326,
                   const float* reach1_1326, float* row, std::vector<uint8_t>* valid,
                   std::vector<float>* eq = nullptr) const;
  bool equity() const { return equity_; }
  // Batched version: rows for B public states that share one board.
  void build_inputs(const std::vector<int>& board, const int* pots, const int (*stacks)[2],
                    const std::vector<const float*>& r0s, const std::vector<const float*>& r1s, float* rows,
                    std::vector<uint8_t>* valid, std::vector<std::vector<float>>* eqs) const;
  // Same without the side outputs (equities are in the rows): rows[b] receives
  // the input row of state b (single-threaded; safe to call concurrently).
  // outpos (dl-speed L1, 2026-10-21): the net positions whose outputs the caller reads (ascending; nullptr = every
  // hand). The check-down equity inputs are then computed for those hands only (the others stay 0); every computed
  // entry is the full computation's bit for bit (EquityMatrix::apply_rows). The rows are then valid for run_handnet
  // with the same outpos only, since the decoder reads a hand's own equity input and no other hand's.
  void build_rows(const std::vector<int>& board, int B, const int* pots, const int (*stacks)[2],
                  const float* const* r0s, const float* const* r1s, float* const* rows,
                  const std::vector<int>* outpos = nullptr) const;
  // engine-net change 3 (2026-11-17): build_rows from local reaches: r0s[b][h] / r1s[b][h] are the reaches of the
  // hands ids[h] (1326 indices, distinct; h < n), every other hand's reach is 0. The rows are build_rows's on those
  // reaches in 1326 layout, bit for bit (each reach goes straight to the board's compact index; the reductions read
  // the same values in the same order). Flop and turn boards only (a river board's table reads 1326-layout reaches).
  void build_rows_local(const std::vector<int>& board, int B, const int* pots, const int (*stacks)[2],
                        const float* const* r0s, const float* const* r1s, const int* ids, int n, float* const* rows,
                        const std::vector<int>* outpos = nullptr, bool* compact_only = nullptr) const;

  // Per-board HandNet data: static hand features through the encoder and the
  // hand-dependent blocks of the first decoder layer, over the hands valid on
  // the board (compact index k -> net position pos[k]).
  struct HandBoard {
    int nv = 0;
    std::vector<int> pos;                  // nv
    std::vector<uint8_t> c0, c1;           // cards of each valid hand
    std::vector<int> cstart, clist;        // per card: compact indices of the valid hands holding it (CSR)
    bool runs = false;                     // hands ordered by first card:
    std::vector<int> fstart;               //   hands [fstart[c], fstart[c+1]) have first card c
    std::vector<int> sstart, slist;        //   second-card order (CSR over slist = compact indices)
    std::vector<int> row;                 // compact hand -> shared feature/projection row
    FVec phi;                              // unique rows x E8 (zero padded)
    FVec AB;                               // unique rows x [A | B0 | B1] (3 x D8): A = W_phi phi(h) + b1,
                                           // B_q = W_{C_q} phi(h)
    TurnRiverTable rivers;                 // feat_ver >= 5: cached river sorted hand ranks (4-card turn boards)
    std::vector<float> canon_bh;           // feat_ver >= 3: cached S_4 suit-canonicalized board one-hot (ncards_)
  };
  // One board's queries for the batched HandNet engine: Q <= kMaxGroup input
  // rows (standard layout) and their outputs (2m floats each). The remaining
  // members are temporary summaries; their contents after run_handnet are
  // unspecified (the per-group path reuses worker-local buffers).
  static constexpr int kMaxGroup = 64;
  struct HNGroup {
    std::vector<int> board;
    std::vector<const float*> rows;
    std::vector<float*> outs;
    // dl-speed L1 (2026-10-21): the net positions whose outputs the caller reads (ascending; nullptr = every valid
    // hand). The decoder then runs on those hands only; the other outputs stay 0. Each hand's output is computed by
    // the same arithmetic either way (the decoder is per hand), so the read outputs are the full run's bit for bit.
    const std::vector<int>* outpos = nullptr;
    bool compact_only = false;  // true when every query's nonzero beliefs lie strictly inside outk (no uniform fallback)
    std::vector<int> outk;  // set by run_handnet: the compact indices of outpos's hands valid on the board
    std::shared_ptr<const HandBoard> hb;
    FVec r;   // [nv][2][Q]: normalized beliefs (probabilities)
    FVec cm;  // [Q][2][52]: belief mass on each card
    FVec pc;  // [Q][2][52][D8]: W_{C_q} (card sum - total / 2)
    FVec zw;  // [Q][7][D8]: context contribution to the first decoder layer, then the 6 scalar columns
    FVecD cm64;  // [Q][2][52]: the card masses of r in float64 (the exact definition's flag)
    FVecD tot;   // [Q][2]: the raw input totals in float64 (clamped below at 1e-9, as the normalization)
    std::vector<uint8_t> flag;           // [Q][2]: 1 when some valid hand's float64 disjoint mass is below the threshold
    std::vector<std::vector<int>> sup;   // [Q][2]: then the compact indices of the hands with positive input (else empty)
    FVec rmom;                           // feat_ver >= 5: [Q][nv][10] exact reach-weighted 48-river moments
    // Optional per-(board, node) reach-moment cache (NLHE_RMOM_REFRESH > 1, NetLeaf turn-end leaves only).
    struct RmomEntry {
      float glob[10] = {0};
      std::vector<float> hand;  // outk.size()*10 (when outpos!=null) or nv*10
      int age = 0;              // calls since last fresh compute
      long last_call = -1;      // prevents duplicate writes within one NetLeaf call
    };
    std::vector<const RmomEntry*> rmom_reuse;  // size Q (or empty if disabled)
    std::vector<RmomEntry*> rmom_store;        // size Q (or empty if disabled)
  };
  // The blocker-conditioned summary's exact definition (fix 1; docs/research_2026-10-09_flopnet_accuracy.md sections
  // 4 and 7; valuenet.py BLOCKER_DIRECT_TAU, the same rule): C_q(h) = sum_{h' disjoint from h} r_q(h') B_q(h') /
  // max(M_q(h), 1e-9) with M_q(h) = sum_{h' disjoint from h} r_q(h'), so C_q(h) = 0 where M_q(h) = 0. Where the
  // disjoint mass in float64 (1 - cm64[c0] - cm64[c1] + r_q(h)) is at least kBlockerDirectTau, the float32
  // inclusion-exclusion runs unchanged bit for bit; below it both sums are taken directly over the disjoint hands
  // in float64 (the decoder's mass input max(M_q(h), 1e-9)).
  static constexpr double kBlockerDirectTau = 1e-2;
  // Tests and diagnostics only: the threshold of this net (default kBlockerDirectTau). -1 never takes the direct sums
  // (the code before fix 1, its 0 / 0 included; a float64 mass is never below -1e-12); a value above 1 takes them for
  // every hand (an independent computation of every summary).
  void set_blocker_tau(double t) { blocker_tau_ = t; }
  double blocker_tau() const { return blocker_tau_; }
  // Evaluates every group: parallel over groups, then (few groups) over hand
  // chunks. prep(g), if given, runs first in group g's task (e.g. to build its
  // rows); post(g) after g's outputs are complete. per_group: each group is
  // one task from prep to post (its rows / outputs may be task-local scratch);
  // also chosen automatically when there are many groups.
  void run_handnet(std::vector<HNGroup>& groups, const std::function<void(int)>& prep = {},
                   const std::function<void(int)>& post = {}, bool per_group = false) const;
  std::shared_ptr<const HandBoard> hand_board(const std::vector<int>& board) const;
  // E1 (branch engine-e1e2, 2026-11-10; docs/research_2026-10-30_a2.md section 4.3; research, nlhe_node's
  // flop_expand.river_board_cache): how many boards each per-board cache keeps (hand_board's HandBoard tables, keyed
  // by the board's card mask; board_cache's valid positions and equity matrix / table). 0 (the default): the bounds
  // before this setter, 52 HandBoards and 64 board caches. N > 0: up to N each. Either way a full cache is cleared
  // before a new board goes in. A cached entry is the table a rebuild of its board would make: every build is a
  // deterministic function of the board (its arithmetic does not depend on the thread count: affine and EquityMatrix
  // partition output rows), so a solve's values do not depend on the bound, bit for bit (nlhe_test e1). The encoder
  // still runs on every net hand valid on the board, so the static features (equity and its rank over every valid
  // hand) and the uniform fallback (a zero-reach range is uniform over every valid hand) read complete tables. A flop
  // solve with river-start leaves visits C(K, 2) 5-card boards (1,176 at the full deck), each from both runout orders
  // (turn t, river r) and (r, t), which share one entry: with N >= C(K, 2) each is built once per solve instead of
  // twice at every leaf call.
  void set_board_cache(size_t boards) { cache_boards_ = boards; }
  size_t board_cache_bound() const { return cache_boards_; }
  // engine-net change 2 (2026-11-17): equity matrices of other hand lists on this net's boards (the solver's per-turn
  // all-in matrices, E2), read while a board's packed products are filled: the pack's entries are W[i][j] of the
  // board's net matrix, the same exact half-integer counts whichever hand list a matrix covers, so a matrix holding
  // every output hand (same board and deck) gives them without the net building its own. The matrices must outlive
  // every call of this net that fills a pack (the packs keep copies, not the matrices). Null entries are skipped.
  void share_matrices(const std::vector<const EquityMatrix*>& mats);
  // The caches now (hand_boards / board_caches entries and their bytes: vector sizes x element sizes, the HandBoards
  // and the board caches' positions and equity tables) and the builds so far (each hand_board / board_cache call that
  // built its board, kept or not).
  struct CacheStats {
    size_t hand_boards = 0, board_caches = 0, bytes = 0;
    long hand_board_builds = 0, board_cache_builds = 0;
  };
  CacheStats cache_stats() const;

 private:
  struct Layer {
    int in, out;
    FVec w, b, g, beta;  // w: out x in
    FVec wt;             // in x out (tail columns)
    FVec wp;             // packed: [out/8 blocks][in][8]
    FVec wp16;           // packed: [out/16 blocks][in][16] (hidden decoder layers)
  };
  int m_ = 0, ncards_ = 0, in_dim_ = 0, threads_ = 1, feat_ver_ = 1, rmom_subset_ = 0, n_feats_ = 3, ctx_extra_ = 0, n_scal_ = 6;
  std::array<float, kMenuFeats> menu_feats_{};
  double blocker_tau_ = kBlockerDirectTau;
  bool equity_ = false;
  uint64_t deck_ = 0;
  mutable std::mutex eq_mu_;
  // engine-net change 1: the lane-preserving packed products (EquityPack) of one board's matrix for one output-hand
  // list (build_rows' outk; rows and columns both outk), and outk's complement (the compact indices whose nonzero
  // input sends a vector to the full matrix's product instead). Change 2: the products of the uniform fallback's
  // vector (1 on every valid hand) for outk's rows, W 1 and W^T 1, computed once (the same vector at every call).
  struct NetPack {
    std::vector<int> outk, other;
    std::unique_ptr<EquityPack> pack;
    bool has_uni = false;      // under the board cache's mutex
    std::vector<float> uni[2];  // nv each: [0] = W 1, [1] = W^T 1 (outk's entries)
  };
  struct BoardCache {
    std::vector<int> board;
    std::vector<int> valid_pos;  // positions (0..m-1) of hands valid on the board
    std::vector<int> ids;        // their 1326 indices
    std::vector<int> cidx;       // 1326 index -> compact index (-1: not valid on the board)
    bool matrix = false;         // a flop / turn board of an equity net (the W path)
    int rpp = 0;                 // its rivers_per_pair (EquityMatrix's count)
    // Flop boards: built with the cache (hand_board's uniform equity reads it). Turn boards (change 2): built only
    // when a product needs the full matrix (build_rows without output hands, or a vector with input outside them
    // that is not the uniform fallback); the packs and the fallback products are filled without keeping it.
    std::unique_ptr<EquityMatrix> W;
    std::unique_ptr<EquityTable> T;   // river boards (strength order)
    mutable std::mutex mu;            // guards W (turn boards), packs and their fallback products
    std::vector<std::shared_ptr<NetPack>> packs;
  };
  std::shared_ptr<NetPack> net_pack(BoardCache& bc, const std::vector<int>& outk) const;
  const EquityMatrix& full_matrix(BoardCache& bc) const;  // bc.mu held
  void build_rows_impl(const std::vector<int>& board, int B, const int* pots, const int (*stacks)[2],
                       const float* const* r0s, const float* const* r1s, const int* ids, int n, float* const* rows,
                       const std::vector<int>* outpos, bool* compact_only = nullptr) const;
  const std::vector<float>* uniform_products(BoardCache& bc, NetPack& pk) const;
  std::unordered_map<uint64_t, std::vector<const EquityMatrix*>> shared_;  // share_matrices, by board mask
  mutable std::unordered_map<uint64_t, std::shared_ptr<BoardCache>> eq_cache_;
  std::shared_ptr<BoardCache> board_cache(const std::vector<int>& board) const;
  std::vector<int> hands_, cards_, card_pos_;
  std::vector<std::array<int, 2>> hand_cards_;
  std::vector<Layer> layers_;
  Layer head_;
  // HandNet (arch "handnet"): plain Linear layers of enc/ctx/dec.
  bool handnet_ = false;
  int emb_ = 0;
  std::vector<Layer> enc_, ctx_, dec_;
  // Inference form (widths padded to multiples of 8): encoder with E8 outputs,
  // context net reading [S0(E8), S1(E8), board, feats], the first decoder
  // layer split into phi / C_0 / C_1 / scalar / context blocks, the hidden
  // decoder layers and the 2-output head.
  int E8_ = 0, D8_ = 0;
  std::vector<Layer> henc_, hctx_, hdec_;
  Layer hAB_, hG_, hout_;
  FVec hWs_;  // 6 x D8
  mutable std::unordered_map<uint64_t, std::shared_ptr<const HandBoard>> hb_cache_;
  // E1 (set_board_cache): the bound (0 = 52 / 64) and the build counters (under eq_mu_).
  size_t cache_boards_ = 0;
  mutable long hb_builds_ = 0, eq_builds_ = 0;
  void prepare_handnet();
  void hn_summaries(HNGroup& g) const;
  // The decoder for the group's output hands t0..t1-1 (positions in g.outk, or compact indices when g.outk is empty
  // and g.outpos is null).
  void hn_chunk(const HNGroup& g, int t0, int t1) const;
  FVec run_linears(const std::vector<Layer>& Ls, FVec a, int rows, bool gelu_last, size_t first = 0,
                   int threads = 1) const;
  static void transpose_weights(Layer& L);
};

// Leaf values from a ValueMLP (both players from one forward pass per leaf).
class NetLeaf {
 public:
  NetLeaf(const ValueMLP& net, std::vector<int> solver_hand_ids);
  // DeepStack-style constant-sum correction: shift both players' values so
  // that their joint-belief-weighted sum equals the leaf pot.
  void set_zero_sum(bool on) { zero_sum_ = on; }
  // Most items per HandNet board group (1..ValueMLP::kMaxGroup; default kMaxGroup, which packs a board's items into
  // as few groups as possible, the behaviour before this setter existed). A smaller cap spreads one board's items
  // over more groups, whose per-group work (the input rows' loops and the summaries, serial inside one group) the
  // HandNet runtime then runs in parallel; the decoder runs over hand chunks either way: a candidate lever of the
  // chance-integrated flop-end leaf (flop_dl.h, key flop_int_group, 2026-10-08), not measured. Its likely cost: the
  // equity matrix product (W and W^T) is multi-threaded only with a single group; with several, each group's
  // product runs serially inside the parallel group loop (matvec_batch threads only outside a parallel region) and
  // re-reads both matrices (on a flop board 1,176^2 floats, ~5.5 MB each), and a group of fewer than 4 items takes
  // the scalar reduction instead of the tile kernel. A query's arithmetic does not depend on its group on the
  // laptop (nlhe_test flopint: bit for bit), where the tiles reproduce the scalar reduction; on targets where the
  // two differ in the last bits (eqmatrix.cpp, NLHE_SCALAR_ALLIN; SPEC "Depth-limited flop"), a group of fewer
  // than 4 items can change the last bits.
  void set_group_cap(int cap) {
    if (cap < 1 || cap > ValueMLP::kMaxGroup) throw std::runtime_error("NetLeaf: group cap must be 1..64");
    group_cap_ = cap;
  }
  int group_cap() const { return group_cap_; }
  // Replaces the net's forward pass (tests and toys only: flop_dl.h's flop_exact, 2026-10-08). After NetLeaf has
  // built every item's input row (rows: items.size() x row_dim, item order), out(items, rows, row_dim, y) fills y
  // (items.size() x 2m: what the net would output, i.e. pot units in the net's hand order, residuals against the
  // row's equity input for equity nets); NetLeaf's own equity add-back, pot scale, zero_sum and solver hand order
  // then apply unchanged. Unset (the default): the net's forward pass, as before.
  using OutputFn = std::function<void(const std::vector<LeafItem>& items, const float* rows, int row_dim, float* y)>;
  void set_output_fn(OutputFn out) { out_fn_ = std::move(out); }
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  long calls() const { return calls_; }

 private:
  const ValueMLP& net_;
  bool zero_sum_ = false;
  int group_cap_ = ValueMLP::kMaxGroup;
  OutputFn out_fn_;
  std::vector<int> ids_;   // solver local -> 1326
  std::vector<int> npos_;  // 1326 -> net position or -1
  std::vector<int> outpos_;  // the solver hands' net positions, ascending (dl-speed L1)
  struct ValidHand {
    int h;
    int p;
    uint8_t c0, c1;
  };
  struct TurnBoardEntry {
    std::vector<ValidHand> valid_h;
  };
  std::unordered_map<uint64_t, TurnBoardEntry> tb_cache_;
  struct RmomKey {
    uint64_t bm;
    int node;
    bool operator==(const RmomKey& o) const { return bm == o.bm && node == o.node; }
  };
  struct RmomKeyHash {
    size_t operator()(const RmomKey& k) const noexcept {
      return std::hash<uint64_t>{}(k.bm ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.node)) * 0x9e3779b97f4a7c15ULL));
    }
  };
  int rmom_refresh_ = 1;
  std::unordered_map<RmomKey, ValueMLP::HNGroup::RmomEntry, RmomKeyHash> rmom_cache_;
  long calls_ = 0;
  std::vector<float> r1326_, x_, y_;  // workspace
};

// Turn-end leaf values from a river-start net: every river card is evaluated
// (5-card beliefs with card removal) and averaged with the solver's chance
// weights, v_q(h) = sum_c m_c(h) v_q,c(h) / sum_c m_c(h), where m_c(h) is the
// opponent's reach compatible with h and c (uniform fallback when the opponent
// has no reach, as in OracleLeaf).
class RiverAvgLeaf {
 public:
  RiverAvgLeaf(const ValueMLP& river_net, std::vector<int> solver_hand_ids, uint64_t deck);
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  long calls() const { return calls_; }
  // Sampled chance: evaluate only k river cards per call (0 = all), rotating
  // through a fixed per-board permutation so every card is used equally often
  // across calls; values are averaged over the sampled cards with the same
  // card-removal weights (ratio estimator). k >= 3 so that a hand (which blocks
  // at most 2 cards) always has an unblocked sampled card. If no sampled card
  // has compatible opponent mass (den == 0), the hand's leaf value stays 0 for
  // that call.
  void set_sample(int k, uint64_t seed = 1) {
    if (k < 0 || k == 1 || k == 2) throw std::runtime_error("river_sample must be 0 (all cards) or >= 3");
    sample_k_ = k;
    sample_seed_ = seed;
  }

 private:
  const ValueMLP& net_;
  int sample_k_ = 0;
  uint64_t sample_seed_ = 1;
  std::vector<int> ids_;
  std::vector<int> npos_;  // 1326 -> net position or -1
  std::vector<int> pos_;   // solver local -> net position
  std::vector<int> outpos_;  // pos_ sorted ascending, without repeats (dl-speed L1)
  uint64_t deck_;
  long calls_ = 0;
  std::vector<float> r1326_, x_, y_, vals_;  // workspace
  std::vector<ValueMLP::HNGroup> groups_;
};

// HandNet blocker summaries computed by the direct float64 sums (the exact definition below kBlockerDirectTau; one
// per query, player and hand), over the process: a diagnostic counter (tests, census).
long long net_blocker_direct_count();

// Accumulated HandNet profiling seconds: [0] input rows, [1] per-board
// summaries/caches, [2] decoder, [5] per-board post-processing are summed
// task elapsed times (not additive wall time when parallel). [3] is adapter
// values/averaging/output wall time, [4] is total adapter wall time.
double* net_prof();

}  // namespace nlhe
