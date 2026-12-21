// Depth-limited flop search of nlhe_node (branch nlhe-flop-dl, 2026-10-08): a flop root solved to the end of the flop
// with flop-end (turn-start) values at its depth-limit leaves. This header holds the flop keys, the leaf sources, the
// chance averaging over the next street's cards and the refresh schedule. Linked into nlhe_node and nlhe_test only
// (flop_dl.o); nlhe_node reaches it only when a flop key is given, so its other paths are unchanged bit for bit.
//
// Leaf sources (key flop_leaf; SPEC "Product interface (nlhe_node)", "Depth-limited flop"):
//   turn_net     a per-card turn-start HandNet (net_turn: 4-card boards) evaluated on every turn card below each
//                flop-end leaf and averaged with the card-removal chance weights. The averaging is RiverAvgLeaf's
//                (net.h), street-generic: at a flop-end leaf it deals the 49 turn cards of the full deck.
//   flop_net     a chance-integrated flop-end HandNet (net_flop: 3-card boards): one query per flop-end leaf
//                (NetLeaf). Needs the HandNet runtime on flop boards (net.cpp hand_board, equity.cpp; this branch).
//                The integrated leaf (branch flop-int, 2026-10-08): F3's integrated nets (results/2026-10-07_nlhe_f3
//                finalB: rhn3's HandNet recipe trained by train_fast on turn_avg's card averages at 3-card records,
//                exported by valuenet.export_handnet) load here unchanged; flop_int_group sets NetLeaf's group cap.
//   flop_exact   the integrated leaf's own code path (NetLeaf on the flop board: its input rows with the flop
//                equity input, grouping, equity add-back, pot scale, zero_sum and hand order) with the net's forward
//                pass replaced by the exact card-averaged values (ExactIntegratedOutputs below: turn_oracle's values
//                written as the net's outputs). net_flop supplies the input builder only (its weights are never
//                read). Tests and toys: the "perfect integrated net" against which flop_net's plumbing and the
//                refresh rules are checked (nlhe_test flopint; results/2026-10-08_flop_int).
//   turn_oracle  exact per-card turn-start values (TurnStartOracle: a full-depth turn + river solve per turn card
//                from the leaf beliefs with card removal) through CardAvgLeaf's averaging. The exact counterpart of
//                turn_net (the same interface, exact values); small decks, tests and offline references.
//   oracle       OracleLeaf (dl.h): one chance-root turn + river solve per flop-end leaf.
//   checkdown    EquityLeaf (dl.h): check-down values, a plumbing / timing stub, never a value.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "dl.h"
#include "json.h"
#include "net.h"
#include "product.h"
#include "solver.h"

namespace nlhe {

// CFR leaf-function calls of a depth-limited solve of `iterations` iterations under Solver::prepare_leaves' refresh
// rule (no freeze): the first call at t = 1, then a call at every t with (t - 1) mod every == phase when every > 1 (at
// every traversal when every == 1); with leaf_share player 1's traversal reuses player 0's values (one call per
// refreshing iteration), else each traversal of a refreshing iteration calls.
long dl_leaf_calls(int iterations, int every, int phase, bool share);

// The refresh schedule of a flop DL solve (key flop_query_budget): the smallest leaf_every >= `every` such that the
// CFR leaf calls over `iterations` (dl_leaf_calls) times `queries_per_call` are <= budget. budget 0 = off (`every`).
// Throws when no leaf_every <= iterations meets the budget (the first call alone exceeds it). A deterministic
// function of the configuration and the tree (never of time), so a solve replays bit for bit; a deadline-cut solve
// replays at its printed iterations with its printed leaf_every and no budget (the budget at fewer iterations could
// choose a smaller leaf_every; nlhe_test flopdl checks both). Counts the product refresh rule only: FlopDL refuses a
// budget with the R1S keys (leaf_freeze_after, dl_simultaneous, leaf_pending_traverse) and R2S's M (search_reg mmd).
int flop_leaf_every(int iterations, int every, int phase, bool share, long queries_per_call, long budget);

// Chance averaging over the next street's cards at depth-limit leaves with any per-card value source. For each leaf
// item (board B, both reaches in the solver's hand order) and each deck card c not on B, the source answers both
// players' values on board B + c with the same reach arrays (hands holding c must be ignored by the source and get no
// weight here), and v_q(h) = sum_c m_c(h) v_{q,c}(h) / sum_c m_c(h), where m_c(h) is the opponent's leaf reach over
// hands disjoint from h and c (uniform over the hands valid on B when the opponent has no reach there); a hand with no
// card of positive weight keeps 0. This is RiverAvgLeaf's average (net.h) with the value source abstracted;
// nlhe_test flopdl checks both against a brute-force enumeration and against each other. Items may hold different
// boards. The per-card calls go to the source in one batch (items x cards, item-major, cards ascending).
class CardAvgLeaf {
 public:
  CardAvgLeaf(LeafBatchFn per_card, std::vector<int> solver_hand_ids, uint64_t deck, int threads);
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  long calls() const { return calls_; }
  long queries() const { return queries_; }  // per-card source queries so far (leaf items x next cards)

 private:
  LeafBatchFn src_;
  std::vector<int> ids_;
  uint64_t deck_;
  int threads_;
  long calls_ = 0, queries_ = 0;
};

// Exact turn-start values per card (a per-card source for CardAvgLeaf): each item is a turn-start public state (a
// 4-card board, the pot and stacks after the flop, player 0 to act); the turn and river are solved full depth in
// `abs` from both reaches (hands invalid on the 4-card board dropped; a player without reach gets a uniform belief,
// as OracleLeaf) for `iterations` DCFR iterations (SolverParams defaults, one thread per solve, items in parallel),
// and the values are Solver::root_values: the converged profile's values for hands the player holds, best-response
// values for hands with zero own reach (best_response_values: best-response values for every hand).
class TurnStartOracle {
 public:
  TurnStartOracle(Abstraction abs, uint64_t deck, int iterations, bool best_response_values,
                  std::vector<int> solver_hand_ids, int threads);
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  long calls() const { return calls_; }
  // node_hands (branch probe-onpolicy, 2026-10-22; flop_oracle_hands "node" with flop_leaf turn_oracle): each per-card
  // solve keeps the caller's hands only (SolverParams::hand_list = solver_hand_ids), as OracleLeaf's node_hands: hands
  // outside the list have no reach, so the listed hands' values are the all-hands solve's up to summation order
  // (nlhe_test onpolicy); a card where a player has no reach keeps the uniform fallback over every deck hand, so it is
  // solved over all hands as before. Off by default (keep_all_hands, as before).
  void set_node_hands(bool on) { node_hands_ = on; }

 private:
  Abstraction abs_;
  uint64_t deck_;
  int iterations_;
  bool br_values_;
  std::vector<int> ids_;
  int threads_;
  long calls_ = 0;
  bool node_hands_ = false;
};

// The exact counterpart of a chance-integrated flop-end net's forward pass (flop_leaf flop_exact; tests and toys,
// never a product leaf). For each flop-end item (3-card board) the exact card-averaged values v_q (any LeafBatchFn
// answering the items in the solver's hand order and chips: FlopDL passes turn_oracle's CardAvgLeaf over
// TurnStartOracle) are written as the net would output them: y_q(p) = v_q(h) / pot - e_q(h) at the net position p of
// hand h, with e_q the check-down equity of the item's effective beliefs (the raw reaches over the board's hands, a
// uniform belief for a player without reach: ValueMLP::build_rows' rule) computed here by checkdown_equity (every
// unordered turn + river pair), not read from the input row; 0 off the board. Installed with NetLeaf::set_output_fn,
// NetLeaf turns y back into values with its own input row's equity: v_q + pot (e_row - e_q), so the leaf returns the
// exact averages up to the two equity computations' float difference (nlhe_test flopint), and any error in the
// row's flop equity input, the pot scale or the hand order would show.
class ExactIntegratedOutputs {
 public:
  ExactIntegratedOutputs(const ValueMLP& net, LeafBatchFn exact_avg, std::vector<int> solver_hand_ids, uint64_t deck);
  void operator()(const std::vector<LeafItem>& items, const float* rows, int row_dim, float* y);
  long calls() const { return calls_; }

 private:
  const ValueMLP& net_;
  LeafBatchFn avg_;
  std::vector<int> ids_;
  std::vector<int> npos_;  // 1326 -> net position or -1
  uint64_t deck_;
  long calls_ = 0;
};

// flop_inject (flop_leaf oracle only; branch probe-leaftol, 2026-10-21; results/2026-10-21_probe_leaftol): the leaf-error
// tolerance probe's controlled leaf error. Off unless the key is given, and every other path is then unchanged bit for
// bit. Each CFR leaf call returns, per item, player and hand (computed in double, rounded once to float):
//   v = v_o + alpha (v_n - v_o) + pot (b + z)
// v_o the oracle's values (OracleLeaf with the flop_oracle_* keys); v_n a learned flop-end leaf's: `kind` "turn_net"
// (a per-card turn-start HandNet averaged over the turn cards, as flop_leaf turn_net, every card) or "flop_net" (an
// integrated flop-end HandNet, as flop_leaf flop_net, with int_group / zero_sum); pot the item's leaf pot; b a
// persistent N(0, bias_rms^2) per (leaf node, player, hand) and z a fresh N(0, noise_rms^2) per (call, leaf node,
// player, hand), both from a counter-based hash of (seed, ...) keyed by the 1326 hand index (platform independent).
// alpha 0 without b / z returns v_o's floats and alpha 1 without them v_n's: the plain oracle / net solve bit for bit
// (nlhe_test leaftol). oracle_every k > 1 (alpha 1 without b / z only): the oracle runs at calls 1, 1 + k, ... for the
// statistics only (a shadow audit; the returned values are the net's).
// Statistics at every call with the oracle, with e = (v - v_o) / pot (injected) and d = (v_n - v_o) / pot (the net's)
// and the weights w_q(h) = r_q(h) x (the opponent's reach over hands disjoint from h) at the item's raw reaches
// (f3_eval.weights: the frh DEV metric's rms_w weights): sums of w, w e^2, w d^2, w e, w d (rms_w = sqrt(w e^2 / w));
// and per (item, player) with sum w > 0 the normalized sums (rms_wn: each item-player counted once). Totals go to the
// "flop_dl" line's "inject" object; `log` (optional) gets one JSON line per call.
// The on-policy harvest keys (branch probe-onpolicy, 2026-10-22; results/2026-10-22_probe_onpolicy; shadow audits
// only, i.e. alpha 1 without b / z; off unless given, and then every line and record is the earlier one byte for byte):
//   oracle_at [c1, c2, ...]: the audited calls (1-based, strictly ascending) in place of oracle_every's 1, 1 + k, ...;
//   oracle_items M > 0: at an audited call the oracle answers only the M items of largest weight W_i (the item's sum of
//     the rms_w weights w over both players and its hands; ties by item order), so a flop_oracle_record holds those
//     items only and the statistics cover them only; the log line adds "sel" (items answered) and "cov" (their share
//     of the call's sum of W). The oracle's values for an item do not depend on the other items of its call (one
//     independent solve per leaf), so a subset's values are the full call's for those items (nlhe_test onpolicy);
//   log_items true (needs log): each audited call's log line adds "per": [[leaf node, player, sum w, sum w d^2], ...]
//     over the answered items with sum w > 0.
// The anchor keys (branch probe-anchor, 2026-11-10; results/2026-11-10_probe_anchor; a research instrument, never a
// product leaf; off unless anchor_at is given, and then every line and record is the earlier one byte for byte):
//   anchor_at [a1, a2, ...] (1-based leaf calls, strictly ascending; needs a net, alpha 1, no bias / noise and none of
//     oracle_every / oracle_at / oracle_items / log_items): the net v_n runs at every call; at an anchor call a the deep
//     source S answers the call's items and the call returns S's values (the oracle's floats as they are, the cv
//     estimate rounded once), and the correction C(node, player, hand) = S - v_n (double) replaces the previous one;
//     at every later non-anchor call the leaf returns float(v_n + C) for each item whose leaf node the last anchor
//     answered (v_n as it is for any other item, counted). Before the first anchor C = 0: the net's floats as they
//     are, so a schedule that is never reached is the plain net solve bit for bit, and an anchor at every call with
//     anchor_source "oracle" is the plain oracle solve bit for bit (nlhe_test anchor).
//   anchor_source "oracle" (default: S is the flop_leaf oracle's values; flop_oracle_record / flop_oracle_replay then
//     hold and answer the anchor calls only) or "cv" (S is CvAnchor's control-variate estimate below, on cv_cards
//     sampled turn cards with cv_net as the control variate; cv_seed; flop_oracle_record / _replay refused).
//   The log line of an anchor call adds the deep source's process CPU-s and wall-s, the rms_w statistics of C and of
//   the previous correction's residual (C_prev - C) at the anchor's beliefs, and with cv the sampled cards.
// The frozen source (branch probe-foa, 2026-11-11; results/2026-11-11_probe_foa; a research instrument, never a product
// leaf; off unless anchor_source is "frozen", and then every other mode and line is the earlier one byte for byte):
//   anchor_source "frozen": at an anchor call the flop_leaf oracle answers the call as with "oracle" (its floats are
//     returned as they are) and each item's leaf solve is KEPT (OracleLeaf::set_keep: the chance-root turn + river
//     tree and its solver, i.e. both players' complete average strategies through the river, after
//     freeze_unreached_br: a hand with zero own reach at the anchor keeps its best response to the other player's
//     average at the anchor's reaches). At every later non-anchor call each item whose leaf node the last anchor
//     answered gets kept_leaf_values: one policy_values pass per player of its kept solver at the call's reaches (the
//     exact values of the kept policy pair at those beliefs, linear in the opponent's reach before the leaf's
//     normalization); any other item the net's values (counted). Before the first anchor: the net's floats as they
//     are. So a schedule never reached is the plain net solve bit for bit and an anchor at every call is the plain
//     oracle solve bit for bit (nlhe_test foa). Needs the live oracle (flop_oracle_replay refused) and its policy
//     values (flop_oracle_br_values false). The net runs before the first anchor, at every anchor (C = S - v_n, the
//     additive twin's correction, for the diagnostics) and at the diagnostic calls only.
//   frozen_keep K >= 1 (default 1): the kept sets retained (the latest answers; earlier ones are retained for a later
//     double oracle, never read by the values here); memory grows with K.
//   frozen_diag_at [c1, ...] (strictly ascending non-anchor calls after the first anchor): at such a call, after the
//     values are fixed and without changing them, a second OracleLeaf (the same options, no record, no keep) answers
//     the call's items at its beliefs, and the log line adds the rms_w (pot units, f3_eval.weights at the call's raw
//     reaches) of the frozen leaf's, the net's and the additive twin's (v_n + C of the last anchor) values against it,
//     each player's best-response gain against the kept opponent at the call's reaches (kept_leaf_eval: chips x mass,
//     summed over the items, and as % of sum_i pot_i x joint mass_i), and the identities at those beliefs: the
//     constant-sum check sum_h r_0 q_0 + sum_h r_1 q_1 = pot x joint mass, and the bilinearity of q in the opponent's
//     reach (the reaches scaled by 0.37; a 0.3 / 0.7 mix of the call's and the anchor's reaches), as max relative
//     deviations. Every anchor's log line adds identity (i): the largest |kept_leaf_values at the anchor's own reaches
//     - the oracle's returned floats| (pot units) and how many are equal bit for bit, and the previous kept set's rms_w
//     error against the new oracle values at these beliefs.
struct FlopInjectKeys {
  bool on = false;
  std::string net;       // a HandNet (empty: no net; then alpha must be 0)
  std::string kind;      // "turn_net" or "flop_net" (with net)
  double alpha = 0;      // in [0, 1]
  double bias_rms = 0;   // >= 0, leaf-pot units
  double noise_rms = 0;  // >= 0, leaf-pot units
  uint64_t seed = 1;
  int oracle_every = 1;  // >= 1; > 1 only with alpha 1, bias_rms 0, noise_rms 0
  int int_group = 64;    // flop_net kind: NetLeaf's group cap (flop_int_group's rule; 0 = auto)
  bool zero_sum = false; // flop_net kind
  std::string log;       // per-call JSON lines (empty = off)
  std::vector<long> oracle_at;  // audited calls (empty: oracle_every); shadow audits only
  int oracle_items = 0;         // > 0: the oracle answers the M largest-weight items of an audited call
  bool log_items = false;       // per-item statistics in the log (needs log)
  std::vector<long> anchor_at;  // anchor mode (probe-anchor): the anchor calls; empty = off
  std::string anchor_source = "oracle";  // "oracle" or "cv"
  int cv_cards = 0;             // cv: k, the sampled turn cards per anchor call (1 .. the next street's cards)
  uint64_t cv_seed = 1;         // cv: the card draw's seed
  std::string cv_net;           // cv: the per-card turn-start HandNet (the control variate)
  int frozen_keep = 1;                  // frozen (probe-foa): the kept sets retained
  std::vector<long> frozen_diag_at;     // frozen: the diagnostic calls (empty = none)
};

// probe-anchor's sparse deep source (anchor_source "cv"): at a flop-end item on board B (the next cards N = the deck
// cards not on B), with a per-card control variate T_c (cv_net through NetLeaf on B + c, every card) and exact per-card
// values D_c (TurnStartOracle at the flop oracle's precision) on a sample K of k cards, for player q and a hand h
// (cards a, b) valid on B:
//   m_c(h) = the opponent's reach over hands disjoint from h and c (CardAvgLeaf's weights: the item's raw reaches,
//            uniform over the board's hands when the opponent has none there; 0 for c in {a, b}),
//   Den(h) = sum_{c in N} m_c(h),
//   S(h)   = [ sum_{c in N} m_c(h) T_c(h)  +  sum_s (N_s / k_s) sum_{c in K_s} m_c(h) (D_c(h) - T_c(h)) ] / Den(h),
// in double, rounded once to float; 0 when Den(h) = 0 (as CardAvgLeaf). The sample is stratified by the card's class on
// B (turn_card_class: 0 pairs a board rank, 1 else of a suit with >= 2 board cards, 2 else; a board property, never a
// pot type), N_s cards in class s, k_s = cv_allocation's share of k; each class's k_s cards are drawn without
// replacement (a seeded Fisher-Yates over the class's cards ascending, keyed by (seed, call, class)), the same cards
// for every item of a call on the same board. Every card of class s is in K with probability k_s / N_s, so E[S(h)] is
// CardAvgLeaf's exact average sum_c m_c D_c / Den for every hand, blocked cards included (nlhe_test anchor checks it by
// enumerating every sample on a toy); with k = |N| (every k_s = N_s) S is that average up to rounding.
int turn_card_class(const std::vector<int>& board, int card);
// k_s per class (sizes N_s): floor(k N_s / N), the remaining units by the largest remainder (ties: the lower class),
// then every non-empty class with k_s = 0 takes one unit from the class of largest k_s (ties: the lower class) that
// has k_s > 1. Throws when k < 1, k > N or k is below the number of non-empty classes.
std::vector<int> cv_allocation(const std::vector<int>& sizes, int k);
struct CvSample {
  std::vector<int> cards;      // the sampled next cards, ascending
  std::vector<double> weight;  // N_s / k_s of each sampled card's class
  int sizes[3] = {0, 0, 0}, alloc[3] = {0, 0, 0};
};
CvSample cv_draw(const std::vector<int>& board, uint64_t deck, int k, uint64_t seed, uint64_t call);
// S for one item from given per-card values: tq[j] = T_c for next card j of `next` (ascending), dq[j] = D_c of the
// sample's j-th card (both in the solver's hand order, one player's); out = S for that player (solver hand order).
void cv_combine(const LeafItem& item, int q, const std::vector<int>& ids, uint64_t deck, const std::vector<int>& next,
                const std::vector<const std::vector<float>*>& tq, const CvSample& smp,
                const std::vector<const std::vector<float>*>& dq, std::vector<float>* out);
class CvAnchor {
 public:
  CvAnchor(LeafBatchFn exact_per_card, LeafBatchFn net_per_card, std::vector<int> solver_hand_ids, uint64_t deck,
           int k, uint64_t seed);
  // S for every item of `call` (the inject call number keys the draw); last() is the call's sample per item.
  void operator()(long call, const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  const std::vector<CvSample>& last() const { return last_; }
  long exact_queries() const { return exact_q_; }
  long net_queries() const { return net_q_; }

 private:
  LeafBatchFn exact_, net_;
  std::vector<int> ids_;
  uint64_t deck_;
  int k_;
  uint64_t seed_;
  std::vector<CvSample> last_;
  long exact_q_ = 0, net_q_ = 0;
};

// A standard normal draw from a counter-based hash of (seed, a, b, c, d) (splitmix64 and Box-Muller): the same value on
// every platform and thread order (flop_inject's b and z).
double inject_normal(uint64_t seed, uint64_t a, uint64_t b, uint64_t c, uint64_t d);

// flop_inject's leaf function (FlopInjectKeys above): the oracle and, with a net, the net's leaf at every call (the
// oracle at every oracle_every-th call), their mix plus the noise, and the error statistics.
class InjectLeaf {
 public:
  InjectLeaf(const FlopInjectKeys& keys, LeafBatchFn oracle, LeafBatchFn net, std::vector<int> solver_hand_ids);
  ~InjectLeaf();
  InjectLeaf(const InjectLeaf&) = delete;
  InjectLeaf& operator=(const InjectLeaf&) = delete;
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  long calls() const { return calls_; }
  long oracle_calls() const { return oracle_calls_; }
  struct Sums {
    double sw = 0, e2 = 0, d2 = 0, e1 = 0, d1 = 0;  // sum w, w e^2, w d^2, w e, w d
    double nw = 0, e2n = 0, d2n = 0;                // item-players with sum w > 0; their sum w e^2 / sum w, ...
    void add(const Sums& o);
  };
  const Sums& totals() const { return tot_; }
  std::string json() const;  // the "inject" object of the flop_dl line
  // anchor_source "cv": the source (owned by the caller, valid while this object lives); required before the first
  // anchor call with that source.
  void set_cv(CvAnchor* cv) { cv_ = cv; }
  long anchors() const { return anchors_; }
  double deep_cpu_s() const { return deep_cpu_; }
  // anchor_source "frozen" (probe-foa): the live oracle whose leaf solves are kept (owned by the caller, set_keep(true)
  // already; valid while this object lives), the diagnostic oracle (frozen_diag_at; may be empty without diagnostic
  // calls) and the threads for the kept passes over a call's items; required before the first call.
  void set_frozen(OracleLeaf* live, LeafBatchFn diag, int threads) {
    live_ = live;
    diag_ = std::move(diag);
    fz_threads_ = std::max(1, threads);
  }
  long frozen_calls() const { return frozen_calls_; }
  size_t library_size() const { return lib_.size(); }
  double id_i_max() const { return id_i_max_; }  // identity (i), the largest deviation over the anchors (pot units)

 private:
  void anchor_call(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  void frozen_call(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  std::string frozen_diag(const std::vector<LeafItem>& items, const std::vector<std::vector<float>>* v);
  // frozen (probe-foa)
  OracleLeaf* live_ = nullptr;
  LeafBatchFn diag_;
  int fz_threads_ = 1;
  std::deque<std::vector<KeptLeaf>> lib_;     // the kept sets, oldest first; lib_.back() answers
  std::map<int, int> lib_node_;               // leaf node -> its item index in lib_.back()
  long frozen_calls_ = 0, diag_calls_ = 0, frozen_br_[2] = {0, 0};
  double id_i_max_ = 0, lin_max_ = 0, sumq_max_ = 0, diag_cpu_ = 0, gain_min_ = 0;
  long id_i_equal_ = 0, id_i_values_ = 0;
  FlopInjectKeys k_;
  LeafBatchFn oracle_, net_;
  std::vector<int> ids_;
  long calls_ = 0, oracle_calls_ = 0;
  Sums tot_;
  FILE* log_ = nullptr;
  // anchor mode (probe-anchor)
  CvAnchor* cv_ = nullptr;
  std::map<int, std::array<std::vector<double>, 2>> corr_;  // leaf node -> C per player and hand (pot units x pot)
  long anchors_ = 0, corrected_calls_ = 0, uncorrected_items_ = 0;
  double deep_cpu_ = 0, deep_wall_ = 0;
  double last_c_rms_w_ = -1, last_s_rms_w_ = -1;
};

// nlhe_node's flop keys (header of nlhe_node.cpp; SPEC "Depth-limited flop").
struct FlopDLKeys {
  std::string leaf;        // turn_net, flop_net, flop_exact, turn_oracle, oracle or checkdown
  std::string net;         // net_turn (turn_net) or net_flop (flop_net, flop_exact)
  int oracle_iterations = 200;
  bool oracle_br_values = false;
  // flop_oracle_hands (oracle; branch probe-v2-oracle; turn_oracle too since probe-onpolicy): "all" (default: every
  // deck hand in each leaf solve, as before) or "node" (the node's own hands: OracleOptions::node_hands /
  // TurnStartOracle::set_node_hands; the same values up to summation order).
  std::string oracle_hands = "all";
  // flop_oracle_record (oracle; turn_oracle too since probe-onpolicy, its card-averaged values): a LeafRecorder file
  // (dl.h; the node's hands, every item of every oracle call: board, pot, stacks, both reaches and both values);
  // empty = off.
  std::string oracle_record;
  // flop_oracle_replay (oracle only; probe-instab, 2026-10-22): a LeafRecorder file (e.g. an earlier solve's
  // flop_oracle_record) whose recorded values answer the oracle's calls, in order, after each call's items are checked
  // against it bit for bit (dl.h LeafReplay); empty = off. flop_oracle_replay_live (default false): when the file has
  // no complete call left, the remaining calls go to the live oracle (true) or the solve stops with an error (false).
  // With flop_oracle_record (another path) the new record holds the replayed calls and the live ones.
  std::string oracle_replay;
  bool oracle_replay_live = false;
  // flop_oracle_parallel (oracle only; branch probe-oracle3): "leaves" (default: a call's leaves in parallel, each
  // solve on one thread, as before) or "solve" (the leaves one at a time, each solve on every thread:
  // OracleOptions::sequential_leaves; the same values, nlhe_test oraclehands).
  std::string oracle_parallel = "leaves";
  long query_budget = 0;   // flop_query_budget (0 = off)
  bool warm = true;        // flop_warm: build the leaf net's per-board caches before the solve
  bool zero_sum = false;   // flop_net, flop_exact (NetLeaf::set_zero_sum)
  // flop_int_group (flop_net, flop_exact): the integrated leaf's items per HandNet group (NetLeaf::set_group_cap):
  // 64 (the default: a refresh's items packed into one group, the grouping F0's int5 rows timed), 1..63, or 0 =
  // "auto", ceil(leaf nodes / threads), so the per-group work of one refresh (the input rows' loops and the
  // summaries, serial inside a group) runs on every thread. But the equity matrix product is multi-threaded only
  // with a single group: with several, each group's product runs serially and re-reads both matrices
  // (NetLeaf::set_group_cap, net.h), so auto may be slower. Values are the same bit for bit on the laptop (nlhe_test
  // flopint), not on targets where the matrix tiles and the scalar reduction differ (net.h); whether it is faster is
  // not measured (the lead's quiet-window rows: tools/flopdl/mk_nodes.py --int-group).
  int int_group = 64;
  FlopInjectKeys inject;  // flop_inject (above; flop_leaf oracle, or turn_oracle since probe-onpolicy)
};

// True when the config holds any flop key (net_turn, net_flop, flop_leaf, flop_query_budget, flop_warm,
// flop_oracle_iterations, flop_oracle_br_values, flop_oracle_hands, flop_oracle_record, flop_oracle_replay,
// flop_oracle_replay_live, flop_oracle_parallel, flop_int_group, flop_inject).
bool has_flop_dl_keys(const Json& cfg);

// Reads and checks the flop keys of a dl-mode flop query: the leaf kind (flop_leaf, default turn_net with net_turn,
// flop_net with net_flop; exactly one source; flop_exact takes net_flop as its input builder), its net, the oracle
// settings (turn_oracle, oracle, flop_exact), the query budget, flop_int_group; refuses the turn keys
// (net, net_river), lrebel, and the R1S keys (leaf_freeze_after, dl_simultaneous, leaf_pending_traverse) or R2S's M
// (search_reg mmd) together with a query budget; and requires an abstraction entry for each street of the full game
// below the root (flop, turn and river: the flop tree reads the flop entry, the oracles and the assembly's turn
// re-solves the turn and river entries; SPEC Amendment 1 item 10's guard, for this new path).
FlopDLKeys flop_dl_keys(const Json& cfg);

// The leaf source of one depth-limited flop solve: builds it for `tree` (depth limit flop) and `solver` (its leaf
// function is installed here), applies the refresh schedule to `dls` (settings(): the DLSettings to configure the
// solver with) and, with warm, builds the leaf net's per-board caches (the 49 turn boards' equity matrices and hand
// features for turn_net, the flop board's for flop_net) before the solve, in parallel.
class FlopDL {
 public:
  FlopDL(const FlopDLKeys& keys, const Tree& tree, Solver* solver, const Abstraction& abs, uint64_t deck, int threads,
         const DLSettings& dls);
  ~FlopDL();
  const DLSettings& settings() const { return dls_; }
  long leaf_calls() const;    // leaf-function calls (CFR iterations and evaluations)
  long queries() const { return queries_; }  // value-source queries (items x cards for turn_net / turn_oracle)
  // flop_exact: the exact per-card turn solves behind its integrated queries (items x turn cards); 0 otherwise.
  long exact_solves() const { return exact_avg_ ? exact_avg_->queries() : 0; }
  int int_group() const { return int_group_; }  // flop_net / flop_exact: NetLeaf's effective group cap (0 otherwise)
  int leaf_nodes() const { return leaf_nodes_; }
  int next_cards() const { return next_cards_; }
  long queries_per_call() const { return per_call_; }
  double warm_s() const { return warm_s_; }
  double net_load_s() const { return net_load_s_; }
  // The output object "flop_dl" (keys, schedule, counts; warm_s and net_load_s are wall seconds inside setup_s).
  std::string json() const;
  // The leaf function installed on the solver (the source and its query count; valid while this object lives): A1's
  // flop_expand routes the flop-end items of a mixed-depth tree to it (flop_expand.h route_leaf_items).
  const LeafBatchFn& leaf_fn() const { return fn_; }

 private:
  FlopDLKeys k_;
  DLSettings dls_;
  int leaf_nodes_ = 0, next_cards_ = 0, every_in_ = 0;
  long per_call_ = 0;
  double warm_s_ = 0, net_load_s_ = 0;
  bool idle_ = false;  // flop_net without flop-end leaves (every line expanded): no net loaded, never queried
  std::unique_ptr<ValueMLP> net_;
  std::unique_ptr<RiverAvgLeaf> turn_net_;
  std::unique_ptr<NetLeaf> flop_net_;
  int int_group_ = 0;
  std::unique_ptr<TurnStartOracle> exact_src_;          // flop_exact
  std::unique_ptr<CardAvgLeaf> exact_avg_;              // flop_exact
  std::unique_ptr<ExactIntegratedOutputs> exact_out_;   // flop_exact
  std::unique_ptr<TurnStartOracle> turn_oracle_src_;
  std::unique_ptr<CardAvgLeaf> turn_oracle_;
  std::unique_ptr<OracleLeaf> oracle_;
  std::unique_ptr<LeafRecorder> oracle_rec_;  // flop_oracle_record (oracle, turn_oracle)
  std::unique_ptr<LeafRecorder> pc_rec_;      // NLHE_PC_RECORD (r5 slope): per-turn-card items of turn_oracle
  std::unique_ptr<LeafReplay> replay_;        // flop_oracle_replay
  std::unique_ptr<InjectLeaf> inject_;        // flop_inject (its net in net_ and turn_net_ / flop_net_)
  // flop_inject anchor_source cv (probe-anchor): the control-variate net, its per-card NetLeaf, the exact per-card
  // source and the estimator
  std::unique_ptr<ValueMLP> cv_net_;
  std::unique_ptr<NetLeaf> cv_leaf_;
  std::unique_ptr<TurnStartOracle> cv_exact_;
  std::unique_ptr<CvAnchor> cv_;
  std::unique_ptr<OracleLeaf> diag_oracle_;  // flop_inject anchor_source frozen with frozen_diag_at (probe-foa)
  std::unique_ptr<EquityLeaf> checkdown_;
  long checkdown_calls_ = 0;
  long queries_ = 0;
  LeafBatchFn fn_;  // the installed leaf function (leaf_fn)
};

}  // namespace nlhe
