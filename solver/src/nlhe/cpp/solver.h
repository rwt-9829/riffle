// Vectorized public-tree CFR solver and exact best response (see SPEC.md).
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "eqmatrix.h"
#include "tree.h"
#include "aligned.h"

namespace nlhe {

enum class Algo { kDCFR = 0, kPCFRPlus = 1, kPDCFRPlus = 2 };

// Card-removal masses of r over hands [b, e) (hc: each hand's two cards): tot += r(h), cs[c] += r(h) for both cards c
// of h, in ascending h (solver.cpp; the traversal's fold, all-in and leaf values).
void card_masses(const std::array<uint8_t, 2>* hc, const float* r, int b, int e, double& tot, double* cs);

struct SolverParams {
  int threads = 4;
  // Opt-in scaled binary16 regrets/sums and uint16 probabilities in river
  // descendants, with float32 compute. Requires DCFR and AVX2/F16C/FMA.
  // Root/turn tables stay float32; public arrays and file formats are unchanged.
  bool compact = false;
  bool recompute_river_policy = false;  // Keep both regrets and averages; derive only the temporary river policy.
  // Research: fixed per-player root supports. Flop DL, DCFR, matrix-backed
  // showdowns only; no keep_all_hands/hand_list. Dead exported rows are uniform.
  bool hand_support = false;
  // SIMD card-removal sweeps across river terminal reaches.
  bool batch_showdown = true;
  float open_mix = 0;  // Optional uniform exploration on first-in river actions.
  // Keep consecutive river decisions together in persistent storage.
  bool river_major = true;
  // Omit averages that a power-of-four reset inside this run() discards.
  // Every public run() boundary still has its complete, unchanged average.
  bool skip_discarded_average = false;
  // Skip average-strategy writes for t <= skip_avg_until (also configurable via NLHE_SKIP_AVG_UNTIL).
  int skip_avg_until = 0;
  // Alternating updates. kDCFR: Brown & Sandholm 2019 (alpha, beta, gamma).
  // kPCFRPlus: predictive CFR+ (Farina et al. 2021), average weight t^gamma.
  // kPDCFRPlus: predictive discounted CFR+ (Xu et al. 2024): regrets clipped
  // at zero and discounted by t^alpha/(t^alpha+1), average by ((t-1)/t)^gamma.
  Algo algo = Algo::kDCFR;
  double alpha = 1.5, beta = 0.0, gamma = 2.0;
  // Cards in play (bit c = card c). Reduced decks give toy games with the
  // same structure; chance is uniform over deck cards not yet seen.
  uint64_t deck = (1ull << 52) - 1;
  // Exact all-in runout values at turn roots via a pairwise equity matrix.
  bool allin_matrix = true;
  // E2 (branch engine-e1e2, 2026-11-10; docs/research_2026-10-30_a2.md section 4.2; research, off by default: false
  // builds nothing and every path is the one before it, bit for bit): below a flop root, the all-in showdowns at chance
  // depth 1 (a turn all-in, run out over the river cards) take their values from one pairwise equity matrix per turn
  // card (EquityMatrix on the flop + that card, over the solver's hands avoiding it) instead of the per-river sweep
  // (showdown_node): before each traversal the forward pass collects the opponent's reach at every such showdown node
  // and turn card, and each card's reaches go through its matrix in one batched product (allin_matrix's depth-0 path one
  // chance level down). The values equal the sweep's up to float rounding (the order of the sums changes: the matrix
  // product sums float counts x reaches in float, the sweep sums each river's float value in double); nlhe_test e2
  // holds the declared tolerance. Memory: K matrices of n_k^2 floats twice (W and its transpose), n_k the solver's
  // hands avoiding turn card k, plus 4 x K x (showdown nodes) x n_k floats of reaches and products (allin_turn_bytes()).
  // A tree that then reads no final board (no chance node or node below chance depth 1, allin_matrix on) does not
  // precompute the K x K turn + river boards (final_boards() == 0).
  bool allin_turn_matrix = false;
  // Reset the average-strategy accumulation when a player's update count
  // reaches a power of 4 (postflop-solver's schedule): the average forgets
  // early iterates.
  bool reset_average_pow4 = false;
  // Keep every deck hand that avoids the board, even with zero reach for
  // both players (leaf solves must return values for such hands).
  bool keep_all_hands = false;
  // Non-empty: keep exactly the listed hands (1326 ids) that avoid the board
  // and lie in the deck, even with zero reach for both players, in place of
  // the rule above (keep_all_hands is then not read). A hand with positive
  // reach for either player must be listed (the constructor throws). Unlisted
  // hands have zero reach, so they add nothing to the opponent's values: the
  // listed hands' values are those of a keep_all_hands solve up to summation
  // order. OracleLeaf's node-hands leaf solves (dl.h OracleOptions::node_hands).
  std::vector<int> hand_list;
};

// Wall-clock phase totals accumulated by run().
struct SolverStats {
  double boundary_s = 0;  // forward passes, all-in matrix products, leaf function
  double leaf_fn_s = 0;   // inside the leaf function (e.g. value net)
  double traverse_s = 0;  // CFR traversals
  int leaf_calls = 0;     // leaf-function calls (CFR and evaluation)
  double allin_turn_s = 0;  // E2 (allin_turn_matrix): the chance-depth-1 all-in products, inside boundary_s (0 when off)
};

// Per-traversal leaf diagnostics (Solver::set_leaf_trace). Values are the
// traverser's own per-hand leaf values, in units of the root pot, weighted by
// the leaf beliefs of the call (own reach x opponent compatible mass).
struct LeafTraceRow {
  int t = 0, q = 0;           // iteration, traverser
  bool fresh = false;         // leaf function called for this traversal
  double c = 0;               // extrapolation coefficient used
  double raw_change = 0;      // RMS of s_t - s_(t-1) (raw leaf values, same traverser)
  double used_change = 0;     // RMS of v_t - v_(t-1) (values the traversal used)
  double offset = 0;          // RMS of v_t - s_t
  double lag_w = 0;           // RMS of (sum w v)/W - s_t, w = t^kappa (strategy-average weights)
  double lag_u = 0;           // RMS of (sum v)/t - s_t (uniform weights, ~DCFR regret weights)
  double max_raw_change = 0, max_used_change = 0;  // max |.| over hands with positive weight
  // Largest raw counterfactual change |s_t - s_(t-1)| x opponent compatible
  // mass over all hands (own reach ignored, as in the regrets), its leaf node,
  // the traverser's total reach at that leaf and the hand's own reach there.
  double max_cf_change = 0, max_cf_own_total = 0, max_cf_own_hand = 0;
  int max_cf_leaf = -1;
};

// Pending-correction diagnostics of the mass-consistent leaves (Solver::set_leaf_pending_stats; R1S stage 0, the
// B3 counter). Per depth-limit leaf and traverser q, summed over the CFR traversals since the flag was set, in chips
// times the opponent's compatible mass: bilinear[q] = sum_h |(V_h - added) m_h| and delivered[q] = sum_h
// |((V_h - added) M_h - C_h) / w| at the visits (visits[q]); lumped[q] = the part of delivered[q] at visits whose
// previous traversal of q skipped the leaf (a late correction arrives with it; delivered - lumped is the part from
// value changes between consecutive visits, zero up to float rounding once the values are frozen); skipped[q] = the
// correction at the traversals that skip the leaf because the opponent's reach above it is zero (skips[q]).
struct LeafPendingRow {
  int node = -1;
  double bilinear[2] = {0, 0}, delivered[2] = {0, 0}, lumped[2] = {0, 0}, skipped[2] = {0, 0};
  long visits[2] = {0, 0}, skips[2] = {0, 0};
};

// Continuation error budget of a profile (Solver::continuation_budget). A best
// responder may keep the profile's play above every public state S where a
// later street's betting starts and best-respond inside S only, so
// exploitability_pct(root) >= sum_S P(S) (pot_S / pot_root) e_S, where P(S) is
// the joint probability of reaching S (chance and card removal included) and
// e_S is S's own exploitability_pct for the ranges that reach it. States with
// a player all-in have no betting left and are not continuations.
struct ContinuationBudget {
  int street = 0;           // street whose betting the continuations start
  double reach = 0;         // sum_S P(S)
  double pot_growth = 0;    // K = sum_S P(S) pot_S / pot_root
};

struct EvalResult {
  double ev[2] = {0, 0};  // SPEC utilities of the average profile
  double br[2] = {0, 0};  // best-response values against the average profile
  double pot = 0;
  double expl_chips() const { return (br[0] + br[1] - pot) / 2; }
  double expl_pct() const { return 100.0 * expl_chips() / pot; }
};

// Depth-limit leaves (kLeaf nodes at chance depth 0). Before each player's
// traversal the solver computes both players' reaches at every leaf (from the
// current or the average strategy), and asks the leaf function for per-hand
// values V_q(h) for both players, in chips: q's expected utility after the
// leaf (share of the leaf pot collected minus chips added after the leaf),
// conditional on holding h, averaged over the opponent's normalized
// compatible range. Arrays are in the solver's local hand order.
// A1 (branch a1-prep, 2026-10-29; flop_expand.h): below a flop root, leaves at chance depth 1 too (the turn-end
// leaves of a flop-end leaf expanded by TreeOptions::expand_leaves). Such a leaf is one item per turn card c (the
// solver's chance cards, ascending), in node order with the depth-0 leaves (a node's cards consecutive): its board is
// the flop plus c, its reaches the players' reaches below the deal of c (hands holding c have zero reach), and its
// values enter the traversal below c as a depth-0 leaf's do (the same rules: refresh, sharing, mass-consistent
// correction per item). A tree without such leaves has exactly the items, order and arithmetic of the builds before.
struct LeafItem {
  int node;
  std::vector<int> board;
  int pot;
  int stack[2];
  const float* reach[2];
};
using LeafBatchFn = std::function<void(const std::vector<LeafItem>& items, std::vector<float>* values0,
                                       std::vector<float>* values1)>;

// R2S arm M's parameters (Solver::set_search_mmd; product.h DLSettings search_reg "mmd" and the mmd_* keys).
struct MmdParams {
  double eta = 1;            // step, > 0
  double theta = 0.05;       // theta_0: the magnet strength as a fraction of the node's pot, >= 0 (0: no magnet)
  int theta_end = 0;         // 0: constant theta; K > 0: theta_t = theta_0 max(0, 1 - t / K)^2 (t = iteration, 1-based)
  double magnet_rate = 0.05;  // r in [0, 1]: log mu+ = (1 - r) log mu + r log pi+, normalized; 0: no geometric move
  int magnet_every = 0;      // K >= 0: mu <- pi+ after every update t with t mod K == 0; 0: off (not with r > 0)
};

class Solver {
 public:
  Solver(const Tree& tree, const std::array<std::vector<double>, 2>& ranges, SolverParams params);
  // Read-only river evaluation. Each entry is the first local action row
  // for a decision. Identical exchange tables can share average storage.
  Solver(const Tree& tree, const std::array<std::vector<double>, 2>& ranges, SolverParams params,
         const std::vector<size_t>& river_rows);
  void run(int iterations);
  // Interrupt only between complete alternating updates. The predicate runs
  // before each iteration; all exposed averages remain complete on return.
  void run_interruptible(int iterations, const std::function<bool()>& stop);
  // External drive (full-game solving from a preflop root, fullgame.h): this
  // solver is a flop subgame of a larger game. set_root_reach replaces the
  // root ranges by both players' reaches into the subgame (local hand order,
  // hand_ids()) for every later update, evaluation, node_ranges() and
  // continuation_budget(). external_update(p) is one alternating update of
  // player p exactly as in run() (call p = 0, then p = 1, once per outer
  // iteration) and writes p's root counterfactual values (local order).
  // root_cfv writes p's root counterfactual values against the average
  // profile (best = false) or as a best response to it (best = true).
  // Requires compact = false (compact scales are fixed by the construction
  // ranges).
  void set_root_reach(const float* r0, const float* r1);
  void external_update(int p, float* out);
  void root_cfv(int p, bool best, float* out);
  EvalResult evaluate();
  // Best responses only (half the cost of evaluate()); ev[] left at 0.
  EvalResult evaluate_br();
  // One player's best-response value (chips) against the other's average profile: evaluate_br().br[p] at half the
  // cost. With p's nodes locked (set_lock) it is the constrained best response BR_p^lambda ("br_constrained").
  double br_value(int p);
  // br_value(p) that also records, at every decision node of p before the first chance node that the best
  // response visits, the counterfactual value of each child with p best-responding below it (a locked child node
  // of p keeps lambda, as in br_value): (*children)[node] = [action][num_hands()] in local hand order (hand_ids()),
  // chips weighted by the opponent's compatible reach, exactly the values br_value maximizes over. Every other
  // entry is left empty (nodes of the other player, later streets, nodes the best response never reaches because
  // the opponent's reach there is zero). For the street-local reach split (sl.h).
  double br_value_children(int p, std::vector<std::vector<float>>* children);
  int iteration() const { return t_; }
  // Called by the interactive adapter between traversals.
  void set_threads(int n) { prm_.threads = n; }
  void node_policy_values(int node, const std::vector<int>& dealt, int p,
                          const std::vector<double>& opponent, std::vector<double>& values);
  const SolverStats& stats() const { return stats_; }
  size_t storage_bytes() const;
  int num_hands() const { return n_; }
  const std::vector<int>& hand_ids() const { return hand_id_; }
  // Final (5-card) boards precomputed for showdowns (0 for a flop root without chance nodes whose all-in showdowns use
  // the all-in matrix: the depth-limited flop; see the constructor).
  size_t final_boards() const { return boards_.size(); }
  // Average strategy at a decision node for the given dealt cards
  // (chance cards after the root, in order): [action][1326].
  std::vector<float> average_strategy(int node, const std::vector<int>& dealt) const;
  // Writes NAME.json / NAME.bin in the SPEC exchange format. current_street_only: only the decision nodes before
  // the first chance node (the root's street; the JSON adds "scope": "current_street"), e.g. a flop lambda for
  // nlhe_sl without the turn and river tables (SL-F0).
  void export_profile(const std::string& path_no_ext, bool current_street_only = false) const;
  // Extra top-level members written into every exported profile's JSON after "scope" (export_profile; e.g. nlhe_node's
  // `"query_scope": {...}` for a query outside the gated scope, query_contract.h). "" (the default) writes nothing.
  void set_export_extra(std::string members) { export_extra_ = std::move(members); }
  // values0/values1 point to arrays of items.size() vectors, each resized by
  // the callee to num_hands().
  void set_leaf_fn(LeafBatchFn fn) { leaf_fn_ = std::move(fn); }
  // Leaf beliefs from the average strategy (CFR-AVG style) instead of the
  // current iterate (CFR-D style).
  void set_leaf_average(bool avg) { leaf_avg_ = avg; }
  // Modified CFR-AVG (ReBeL App. I, generalized to weights w_t = t^kappa):
  // leaf values used at iteration t are (W_t v(avg_t) - W_{t-1} v(avg_{t-1}))
  // / w_t, so their weighted running mean equals the value at the current
  // average beliefs. Implies set_leaf_average(true). kappa < 0 disables.
  void set_leaf_modified(double kappa) { leaf_kappa_ = kappa; if (kappa >= 0) leaf_avg_ = true; }
  // Robustness controls for modified CFR-AVG: cap on the extrapolation
  // coefficient c_t = W_{t-1}/w_t (<= 0: uncapped), and EMA smoothing of the
  // raw leaf values before extrapolation (1 = none).
  void set_leaf_extrapolation(double cap, double ema) { leaf_cap_ = cap; leaf_ema_ = ema; }
  // Query the leaf function once per iteration (before player 0's traversal)
  // and reuse the raw values for player 1's traversal (halves leaf queries).
  void set_leaf_share(bool on) { leaf_share_ = on; }
  // Call the leaf function only every k-th iteration during CFR and reuse the
  // last values in between (evaluation always calls it). Refresh phase p
  // (0 <= p < k, else std::invalid_argument): iteration t (1-based) calls it
  // when (t - 1) mod k == p, and the first iteration always does (there are
  // no values before it); p = 0 is the original schedule 1, k + 1, 2k + 1, ...
  void set_leaf_every(int k, int phase = 0);
  // R1S search-rule variants (results/2026-10-01_teh_r1s; docs/research_2026-10-01_r1_search.md), off by default:
  // an unset solver runs every default path unchanged (tested bit-identical: tools/sl/identity.py, nlhe_test).
  // Leaf freeze (B2): during CFR the leaf function is called only at iterations t <= t_freeze (on the
  // set_leaf_every schedule); every later traversal reuses the values of the last call (0 = never; negative throws).
  // In the mass-consistent mode the correction then vanishes up to float rounding at every visit whose player's
  // previous traversal also visited the leaf (consecutive visits); a leaf that traversal skipped (zero opponent
  // reach above it) still receives its late (lumped) correction, as in the product. The schedule depends only on
  // the iteration count, so a run cut short or resumed in pieces is the same run, and a t_freeze at or after the
  // last iteration run never takes effect. Evaluation (evaluate, root_values, ...) still queries fresh values.
  void set_leaf_freeze_after(int t);
  // Coherent simultaneous updates (B4): in run(), both players' updates of an iteration read one snapshot of the
  // current policies: player 1's traversal (and its all-in values) uses player 0's policy from before player 0's
  // update of that iteration; leaf values come from leaf_share's per-iteration snapshot (required). Then player 0's
  // updated policy is restored, so each player's regrets, policies and averages advance as if both deltas were
  // computed first and applied together. A tree whose decision nodes all precede the first chance node (a
  // depth-limited street; set_simultaneous throws otherwise); run() throws for another algorithm than DCFR (its
  // policies are stored) or, with depth-limit leaves, without leaf_share. external_update() is unaffected.
  void set_simultaneous(bool on);
  // dl-speed P1 (2026-10-21): the CFR traversal of a tree without chance nodes (a depth-limited flop or turn search)
  // runs its children's subtrees as OpenMP tasks (prm_.threads > 1, outside a parallel region, hands x decision nodes
  // >= 8,192; not with the R1S / R2S variants, locks, or pending statistics, which keep the serial traversal). Every subtree's arithmetic and the
  // parent's combination of its children (the same buffers, summed in action order) are the serial traversal's, so a
  // solve is the same bit for bit. On by default; set_parallel_traverse(false) restores the serial traversal.
  void set_parallel_traverse(bool on) { par_traverse_ = on; }
  // Correction-aware zero-reach traversal (B3): a child subtree the opponent never enters (all-zero reach) is
  // traversed instead of only accumulated when it holds a depth-limit leaf, so the mass-consistent rule's pending
  // corrections ((V - added) M - C) / w are delivered at every traversal instead of late (the values below are
  // otherwise zero: regrets and averages advance as accumulate()'s plus the corrections). Meant for the consistent
  // mode (DLSettings' configure_dl_solver refuses it without leaf_consistent).
  void set_leaf_pending_traverse(bool on);
  // R2S arm E (docs/research_2026-10-07_regularized_search.md section 2.4; results/2026-10-08_flop_search), off by
  // default: annealed entropy-gradient DCFR. At a traverser decision node before the first chance node, while
  // tau_t = tau0 x pot_n x max(0, 1 - t / anneal_end)^2 > 0 (t = iteration(), 1-based; pot_n the node's pot in chips,
  // so tau0 is a fraction of the local pot), the instantaneous regret of hand h and action a is
  //   (cv_a - <pi, cv>) - m_h tau_t (log pi~_a - <pi, log pi~>),
  // with m_h the opponent's compatible reach mass at the node (the counterfactual units of cv), pi the iterate played
  // and pi~ = (1 - 1e-8) pi + 1e-8 / A (the declared uniform mixture, inside the logarithm only, so the support term
  // is finite). The value propagated upward is the unregularized <pi, cv>; the DCFR discounts, the average sum and
  // regret matching are the product's. From t >= anneal_end (tau_t = 0) the update is the default kernel, and with
  // tau0 = 0 nothing changes (both tested bit-identical). DCFR only (run() throws otherwise). tau0 must be finite and
  // >= 0, anneal_end >= 1 (std::invalid_argument). Counters: node updates and (hand, action) entries regularized.
  void set_search_reg(double tau0, int anneal_end);
  long search_reg_updates() const { return reg_updates_; }
  long search_reg_entries() const { return reg_entries_; }
  // R2S arm M (docs/research_2026-10-07_regularized_search.md section 2.3; results/2026-10-08_flop_search Amendment 3),
  // off by default: moving-magnet magnetic mirror descent with the last iterate returned. Each iteration is one
  // simultaneous update of both players against one snapshot of the current policies (set_simultaneous's swap; the
  // leaf values are leaf_share's one call per iteration, at the current beliefs). At a traverser decision node (every
  // decision node precedes the first chance node: depth-limited trees only) and for each hand h whose opponent's
  // compatible reach mass m_h exceeds 1e-30 of the opponent's root range mass, with q_a = cv_a / (pot_n m_h) (the
  // conditional action value in units of the node's pot) and theta = theta_t of the iteration:
  //   log pi+_a = (log pi_a + eta q_a + eta theta log mu_a) / (1 + eta theta) - logsumexp(same),
  // in double (the logits are kept in double; the float policy is exp of them), then the magnet moves (magnet_rate:
  // log mu+ = (1 - r) log mu + r log pi+, normalized; magnet_every K: mu <- pi+ at t mod K == 0). Other rows (q
  // undefined or below the floor) are left unchanged. The value propagated upward is <pi, cv> with the policy before
  // the update (as the product's update). Start: pi = mu = uniform. Output: the last iterate: every depth-0 average
  // sum is kept equal to the current policy (accumulate() is a no-op), so average_strategy, export, evaluate, the
  // digest and the assembly read pi after the last update. Requires a fresh solver (iteration 0), DCFR storage
  // (policies stored), no compact storage, a tree without decisions after a chance node; run() then needs leaf_share,
  // leaf_every 1, current-iterate leaf beliefs (no set_leaf_average / set_leaf_modified), no consistent leaves, no
  // freeze and no set_search_reg (std::runtime_error); external_update() refuses it; locked nodes keep lambda.
  // Invalid parameters throw std::invalid_argument. Counters: node updates and (hand, action) entries updated (one
  // exp each, plus one log per row).
  void set_search_mmd(const MmdParams& params);
  bool search_mmd() const { return mmd_on_; }
  long search_mmd_updates() const { return mmd_updates_; }
  long search_mmd_entries() const { return mmd_entries_; }
  // Pending-correction diagnostics (LeafPendingRow; consistent mode). Setting the flag clears the sums.
  void set_leaf_pending_stats(bool on);
  std::vector<LeafPendingRow> leaf_pending_stats() const;
  // evaluate() with the leaf values of the last CFR leaf call (no leaf-function call): the leaf game the CFR
  // iterations last played, e.g. the frozen game of set_leaf_freeze_after (R1S's freeze / requery probe beside the
  // fresh-query evaluate()). Throws when no stored values exist (needs set_leaf_every > 1 or a freeze, and a run).
  EvalResult evaluate_last_leaves();
  // Mass-consistent modified CFR-AVG (needs set_leaf_modified with kappa equal
  // to the average-strategy exponent gamma). Per player, leaf and hand the
  // cumulative weighted leaf counterfactual value fed to the traversals,
  // C_t = sum_s w_s cfv_s, is kept equal to (V_t - added) M_t, where
  // M_t = sum_s w_s m_s and m_s is the opponent's compatible reach mass at the
  // leaf in traversal s: the weighted-average leaf game, played against the
  // average opponent, has exactly the leaf values at the current average
  // beliefs. The per-traversal value is (V_t - added) m_t plus the additive
  // correction (V_t - added) M_(t-1) - C_(t-1), divided by w_t. The plain
  // modified rule instead multiplies its extrapolated value by the current
  // m_t, which DCFR's oscillating current iterates make inconsistent, and the
  // cap it needs makes the leaf game lag the current values.
  void set_leaf_consistent(bool on) { leaf_cons_ = on; }
  // Largest |C - (V_last - added) M| / (1 + |C|) over players, hands and the
  // leaves visited by the player's last traversal (0 up to rounding in the
  // consistent mode); -1 if nothing was checked.
  double leaf_cons_residual() const;
  // Record a LeafTraceRow for every CFR traversal.
  void set_leaf_trace(bool on) { leaf_trace_on_ = on; }
  const std::vector<LeafTraceRow>& leaf_trace() const { return leaf_trace_; }
  // Overwrite the average strategy at a decision node (dealt cards after the
  // root, in order) from a [action][1326] probability table.
  void set_average_strategy(int node, const std::vector<int>& dealt, const float* probs1326);
  // Node locks (street-local exploitability, SPEC "Street-local
  // exploitability"): the acting player's strategy at a decision node before
  // the first chance node (chance depth 0) is held at a given [action][1326]
  // table lambda. At a locked node the policy of every CFR traversal is lambda
  // (the traverser's value is the lambda-weighted sum of its children, the
  // opponent's reach is multiplied by lambda), no regret, prediction or
  // average-sum entry of the node is read or written, average_strategy()
  // returns the table the traversals read (rebuilt from the local copy on the
  // solver's hands, the supplied values elsewhere: lambda bit for bit), and a
  // best response (evaluate, evaluate_br, root_values, root_cfv) keeps the
  // locked nodes at lambda: with player A's nodes locked, br[A] is A's
  // constrained best response BR_A^lambda and br[1 - A] the ordinary best
  // response to A's profile. Without locks lock_at() is null and every
  // modified branch reduces to the previous code (default paths: tested
  // bit-identical on the configurations of tools/sl/identity.py and by the
  // existing nlhe_test regressions). Throws for a node that is not a depth-0
  // decision node, or for a table with a negative, non-finite or
  // non-normalized (|sum - 1| > 1e-5) row on a hand of this solver.
  // clear_locks() restores the unlocked solver: the node's own (untouched)
  // tables are used again.
  void set_lock(int node, const float* probs1326);
  void clear_locks();
  bool is_locked(int node) const { return !lock_slot_.empty() && lock_slot_[node] >= 0; }
  int num_locks() const { return static_cast<int>(lock_full_.size()); }
  // Test support: the node's float32 regret, average-sum and policy tables
  // (chance depth 0, concatenated), to show that locked nodes are never written.
  std::vector<float> depth0_tables(int node) const;
  const std::vector<int>& hand_cards_local(int h) const;
  // Reaches of both players at every depth-0 leaf (no leaf-function call); with chance-depth-1 leaves (A1) at theirs
  // too.
  void forward_reaches(bool average) { forward(0, Deal{}, range_[0].data(), range_[1].data(), average); }
  // Test support (engine-wp3): false makes forward passes run each depth-0 chance node's per-card loop where the walk
  // meets it, as before (default true: every node's cards in one parallel loop after the walk). Process-wide.
  static void set_forward_blocks(bool on);
  // Test support (engine-wp3): false makes solvers constructed afterwards sum the opponent's card-removal masses over
  // every hand of its support spans, as before (default true: over the hands with nonzero root reach). Process-wide.
  static void set_mass_supports(bool on);
  // Test support (engine-wp3): false makes solvers constructed afterwards (or a set_root_reach) take the full turn
  // all-in products (default true: packed to the opponent's root support where that saves a fifth). Process-wide.
  static void set_allin1_packs(bool on);
  // The packed turn all-in products (engine-wp3 change 5): how many (turn card, traverser) products are packed.
  int allin_turn_packs() const {
    int c = 0;
    for (const auto& a : allin1_pack_) c += (a[0] != nullptr) + (a[1] != nullptr);
    return c;
  }
  // Both players' reaches at a decision node under the average strategy
  // (dealt: chance cards after the root, in order), in 1326 layout.
  std::array<std::vector<double>, 2> node_ranges(int node, const std::vector<int>& dealt) const;
  // Continuation budget under the average profile, one entry per later street
  // in increasing order (none for a river root): chance nodes that deal a
  // street with betting, and depth-limit leaves (their next street), summed
  // over the chance cards dealt after the root.
  std::vector<ContinuationBudget> continuation_budget() const;
  // Player p's reach at a leaf node, in 1326 layout (after forward_reaches). Depth-0 leaves only (throws for a leaf
  // below a chance node, whose reach depends on the dealt card).
  std::vector<double> leaf_range(int node, int p) const;
  // A1 (flop_expand.h): true when the tree holds leaves below a chance node (chance depth 1 below a flop root).
  bool deep_leaves() const { return deep_leaves_; }
  // The number of leaf items (a depth-0 leaf is one item, a chance-depth-1 leaf one per chance card).
  int leaf_items() const { return static_cast<int>(leaf_nodes_.size()); }
  // E2 (SolverParams::allin_turn_matrix): the chance-depth-1 all-in showdown nodes served by the per-card matrices (0
  // when off or when the tree has none), and the bytes of the matrices (W and its transpose) and of the reach and
  // product arrays.
  int allin_turn_nodes() const { return static_cast<int>(allin1_nodes_.size()); }
  size_t allin_turn_bytes() const;
  // engine-net (2026-11-17): those per-card matrices (empty when off), read only; the turn-end net fills its packed
  // products from them (ValueMLP::share_matrices).
  std::vector<const EquityMatrix*> allin_turn_matrices() const {
    std::vector<const EquityMatrix*> v;
    for (const auto& w : eqm1_) v.push_back(w.get());
    return v;
  }
  // The current policy (the iterate the next update's traversal plays; lambda at a locked node) at a decision node
  // before the first chance node, [action][num_hands()] in local hand order (hand_ids()). Read only; used by the
  // L-rebel tape (lrebel.h) between iterations. Throws for another node.
  std::vector<float> current_policy(int node) const;
  // Per-hand values at the root for player p, in chips (SPEC utility given
  // the hand, averaged over compatible opponent hands): under the average
  // profile (best=false) or as a best response to it (best=true). Written
  // in 1326 layout; hands outside the solver's list get 0 and valid=0.
  void root_values(int p, bool best, double* out1326, uint8_t* valid1326);
  // probe-foa (branch probe-foa, 2026-11-11; results/2026-11-11_probe_foa; research, called by nothing on main's paths):
  // policy_values is root_values(p, false) without its substitution: the value of p's average strategy for EVERY hand of
  // the solver, the hands with zero own root reach included (root_values reports best-response values for those), at
  // the current root ranges (set_root_reach), against the other player's average strategy. Its unnormalized form
  // q(h) = value(h) x m(h), m(h) the opponent's root reach over hands disjoint from h, is linear in the opponent's root
  // reach for fixed average strategies (one traversal, Solver::br with best = false, the same code root_values runs).
  void policy_values(int p, double* out1326, uint8_t* valid1326);
  // probe-foa: for every hand of p with zero own root reach (range_[p][h] <= 0), overwrite p's average strategy at
  // every decision node of p that one best-response pass against the other player's average strategy visits (at the
  // current root ranges) by that pass's action (pure: the first action of maximal counterfactual value). Afterwards
  // policy_values(p) of such a hand equals its root_values(p, true) value at these ranges, and the hand keeps that
  // policy at any later ranges (a counterfactual best response fixed at these ranges). Where the opponent's reach is
  // zero the pass does not descend and the tables stay as they were (every action ties there at these ranges). Float
  // storage only (compact false), no locks; the other player's tables and p's other hands are not touched. Returns the
  // number of hands overwritten.
  int freeze_unreached_br(int p);
  // Average-strategy snapshots (engine-speed, 2026-10-16: the product's best-certified return, product.h
  // CertifyOptions::keep_best). A snapshot holds a copy of every table the average strategy is read from (the float
  // and compact average sums, the compact sums' scales, imported overrides) and the iteration it was taken at.
  // restore_average() puts those tables back bit for bit, so every average read (average_strategy, export, the
  // digest, evaluate, evaluate_br) is then the snapshot iteration's, while regrets and policies stay at iteration():
  // run() / run_interruptible() / external_update() then throw (the average would mix two trajectories). Locks
  // (set_lock) are not part of a snapshot. save_average reuses the snapshot's buffers when they fit.
  struct AverageSnapshot {
    int iteration = -1;  // -1: empty
    std::vector<float, AlignedAllocator<float>> ssum;
    std::vector<uint16_t, AlignedAllocator<uint16_t>> ssum16;
    std::vector<float> sum_scale;
    std::vector<std::pair<size_t, std::vector<float, AlignedAllocator<float>>>> overrides;  // (scale slot, table)
    size_t bytes() const {
      size_t b = ssum.size() * sizeof(float) + ssum16.size() * sizeof(uint16_t) + sum_scale.size() * sizeof(float);
      for (const auto& o : overrides) b += o.second.size() * sizeof(float);
      return b;
    }
  };
  void save_average(AverageSnapshot* s) const;
  void restore_average(const AverageSnapshot& s);
  // The iteration whose average the solver holds: iteration() unless restore_average() put an earlier one back.
  int average_iteration() const { return restored_iteration_ >= 0 ? restored_iteration_ : t_; }
  // Shadow averages (probe-cfrvar, 2026-10-28; none by default, and then nothing below runs): further average-strategy
  // sums of the same iterates under another weight schedule, for output only. The leaf beliefs, the mass-consistent
  // leaves, the tape and every other read during run() use the solver's own average, so a shadow never changes the
  // trajectory (a fixed-iteration solve with shadows is the solve without them, bit for bit; a solve cut by a time budget
  // runs fewer iterations, as the shadows cost time). At the start of every update of player
  // p (update_player: run(), the simultaneous update, external_update) each shadow i adds the policy that update's
  // traversal plays at p's decision nodes, weighted by p's reach under it, exactly as the own average does:
  //   S_i <- S_i * d_i + sigma * reach,  d_i = float((k / (k + 1))^gamma_i),  k = p's completed updates,
  // and d_i = 0 (the sum restarts) when reset_base_i is 4 and k is 4^j, j >= 1 (SolverParams::reset_average_pow4's
  // rule). So the shadow weighs update u (1-based) by u^gamma_i over the window since its last restart. Where the
  // trajectory does not depend on the own gamma (current-iterate leaf beliefs, no consistent leaves), shadow i equals
  // the own average sum of a solver run with SolverParams::gamma = gamma_i (and reset_average_pow4 for base 4) bit for
  // bit, and with gamma_i = SolverParams::gamma and no resets it equals the own sum (nlhe_test cfrvar).
  // add_shadow_average returns the shadow's index; it needs a fresh solver (iteration 0), float storage (compact
  // false), a tree without chance nodes (a depth-limited street), no locks and no search_mmd (std::runtime_error),
  // gamma finite and >= 0 and reset_base 0 or 4 (std::invalid_argument). swap_shadow(i) exchanges the own average sum with shadow i's in O(1): every average read
  // (average_strategy, export_profile, the digest, evaluate, evaluate_br) then reads shadow i, and a second
  // swap_shadow(i) restores both bit for bit. run(), run_interruptible() and external_update() throw while a shadow is
  // swapped in, and swap_shadow(j) throws for j != i then. restore_average() throws while a shadow is swapped in, and
  // swap_shadow() after restore_average() (the shadows hold the latest iteration's sums); set_lock() and set_search_mmd()
  // throw once a shadow exists (probe-cfrvar Amendment 1, the review's RECOMMENDED 1).
  int add_shadow_average(double gamma, int reset_base);
  int num_shadows() const { return static_cast<int>(shadow_.size()); }
  void swap_shadow(int i);
  int swapped_shadow() const { return shadow_swapped_; }

  // mvs_real (research track r2, nlhe/sg/bench/mvs_real; called by nlhe_mvs only): raw access for a multi-valued-state
  // leaf. mvs_values: player p's counterfactual values at a chance-depth-0 node against opponent reach ro (local
  // order) under the average tables (best: a best response below the node). At a chance node, `cards` (indices of
  // chance cards, may be null = all) restricts the deal to a subset, rescaled by K / |cards| (turn-card sampling).
  void mvs_values(int node, int p, const float* ro, bool best, float* out, const std::vector<int>* cards = nullptr);
  float* mvs_ssum() { return ssum_.data(); }
  size_t mvs_ssum_size() const { return ssum_.size(); }
  int mvs_num_cards() const { return K_; }
  // Offset of a decision node's average-sum block [A][n] for the deal (k0, k1: chance-card indices, -1 = not dealt),
  // and the hand order of the block: null = local order, else position -> local hand (river blocks; size = count).
  size_t mvs_offset(int node, int k0, int k1, const uint16_t** idx, int* count) const;
  const std::array<uint8_t, 2>& mvs_hand_cards(int h) const { return hc_[h]; }
  int mvs_card(int k) const { return cand_[k]; }

 private:
  void run_impl(int iterations, const std::function<bool()>& stop);
  void update_player(int p, float* out);  // one alternating update (run_impl's body)
  struct Deal {
    int depth = 0;
    int k[2] = {-1, -1};  // indices into cand_
  };
  struct BoardEval {
    std::vector<uint16_t> idx;   // valid local hands, ascending strength
    std::vector<uint8_t> c0, c1;  // their cards, in the same order
    std::vector<int> group;       // start of each equal-strength group, plus end
    std::vector<uint8_t> group_cards;  // distinct cards in each strength group
    std::vector<int> group_card_offset;
  };

  int slot_of(const Deal& d) const { return d.depth == 0 ? 0 : d.depth == 1 ? d.k[0] : d.k[0] * K_ + d.k[1]; }
  int board_id(const Deal& d) const { return slot_of(d); }
  bool sorted_hands(const Deal& d) const { return d.depth > 0 && root_board_.size() + d.depth == 5; }
  void deal_reach(const Deal& d, const float* src, float* dst) const;
  void undo_order(const Deal& d, const float* src, float* dst) const;
  bool deal_blocks(const Deal& d, int local_hand) const;
  int cand_index(int card) const;
  size_t offset(int node, const Deal& d) const { return base_[tree_.node(node).storage] + static_cast<size_t>(slot_of(d)) * slot_stride_[tree_.node(node).storage]; }
  bool compact(const Deal& d) const { return prm_.compact && sorted_hands(d); }
  float* regret_at(int node, const Deal& d);
  float* pred_at(int node, const Deal& d) { return pred_.data() + offset(node, d); }
  float* ssum_at(int node, const Deal& d) const;
  float* policy_at(int node, const Deal& d);
  void save_state(int node, const Deal& d, const float* r, const float* s, const float* policy);
  void save_sum(int node, const Deal& d, const float* s);
  void refresh_policy(int node, const Deal& d);
  void collect_rivers(int node, int p, const float* rp, const float* ro, bool average);
  void solve_rivers(int p, int evaluation = 0);

  struct RiverBatch;
  void river_batch(int node, const Deal& d, int p, const float* rp, const float* ro,
                   float* out, int evaluation);
  void terminal_batch(const Deal& d, int p, RiverBatch& batch, int begin, int count);
  std::vector<int> batch_index_;
  std::vector<std::vector<int>> batch_nodes_;
  std::vector<std::array<std::vector<std::vector<int>>, 2>> batch_lanes_;

  void cfr(int node, const Deal& d, int p, const float* rp, const float* ro, float* out, RiverBatch* batch = nullptr);
  void br(int node, const Deal& d, int p, const float* ro, float* out, bool best, RiverBatch* batch = nullptr);
  void accumulate(int node, const Deal& d, int p, const float* rp);
  // cfr() / accumulate() at a locked node (set_lock; lk = its lambda in local order), kept out of the hot
  // functions so that an unlocked solve runs their unchanged bodies behind one null test.
  void cfr_locked(int node, const Deal& d, int p, const float* rp, const float* ro, float* out, const float* lk);
  void accumulate_locked(int node, const Deal& d, int p, const float* rp, const float* lk);
  template <class F>
  void chance(int node, const Deal& d, int p, const float* rp, const float* ro, float* out, F&& child);
  void fold_value(const Deal& d, const float* ro, float* out, double u, int p = -1) const;
  // acc (unsorted only, no fold_out): add each valid hand's float value to acc[local hand] instead of writing out.
  void showdown_value(int board, const float* ro, float* out, double pot, double added, bool sorted = false, float* fold_out = nullptr, double fold_u = 0, double* acc = nullptr) const;
  bool terminal_pair(int node, const Deal& d, int p, const float* ro, float* cv) const;
  void showdown_node(int node, const Deal& d, int p, const float* ro, float* out) const;
  void leaf_value(int node, const Deal& d, int p, const float* ro, float* out, bool traversal = false);
  void trace_leaves(int q, bool fresh, double c, const std::vector<std::vector<float>>& raw);
  void prepare_leaves(bool average, int traverser = -1);
  // What a forward pass writes: reach[q], player q's reach is propagated (a node of a player whose reach is not
  // wanted reads no policy and multiplies nothing); leaves, both reaches at the leaf items (needs both reaches);
  // allin[q], player q's reach at the all-in showdowns (allin_reach_, allin1_x_). Every value a pass writes is the
  // full pass's, bit for bit (the same products in the same order).
  struct FwdMode {
    bool reach[2] = {true, true};
    bool leaves = true;
    bool allin[2] = {true, true};
  };
  void forward(int node, const Deal& d, const float* r0, const float* r1, bool average) {
    forward(node, d, r0, r1, average, FwdMode{});
  }
  void forward(int node, const Deal& d, const float* r0, const float* r1, bool average, const FwdMode& m);
  double compat_mass(const float* rp, const float* ro) const;

  const Tree& tree_;
  SolverParams prm_;
  // Ascending local order is retained: no change to matrix reduction lanes.
  std::vector<std::pair<int, int>> support_spans_[2];
  std::vector<int> support_rows_[2];
  std::vector<std::array<std::vector<int>, 2>> allin1_rows_;
  int n_ = 0;
  std::vector<int> hand_id_;                 // local -> 1326 index
  std::vector<std::array<uint8_t, 2>> hc_;   // local -> cards
  std::vector<float> range_[2];
  std::vector<std::vector<int>> with_card_;  // card -> local hands containing it
  std::vector<int> root_board_;
  std::vector<int> cand_;  // chance cards not on the root board
  std::string export_extra_;  // set_export_extra
  int K_ = 0;
  int deck_n_ = 52;
  // bench_r5/hybrid: NLHE_CARD_SAMPLE="Kt,Kr[,seed]" (flop root): chance-sampled CFR. Every iteration deals Kt turn
  // cards and, per dealt turn card, Kr river cards (each card cycles through a shuffled order, so all are visited
  // equally often); per-hand chance sums are rescaled by unblocked-all / unblocked-sampled. Only inside run().
  int samp_kt_ = 0, samp_kr_ = 0, samp_until_ = 0, samp_kt2_ = 0, samp_kr2_ = 0, skip_avg_until_ = 0;
  bool samp_active_ = false;
  uint64_t samp_turn_ = 0, samp_rng_ = 0x9E3779B97F4A7C15ull;
  std::vector<uint64_t> samp_river_;             // per turn card index k: mask over cand_ indices
  std::vector<int> samp_torder_, samp_tpos_;     // shuffled turn order, cursor (size 1)
  std::vector<std::vector<int>> samp_rorder_;    // per turn card: shuffled river order
  std::vector<int> samp_rpos_;
  void samp_draw(int kt, int kr);
  // NLHE_CARD_SAMPLE_CV=1|2: control variate at chance depth < CV: the last exact child value of every card (per chance
  // node, player, turn card) stands in for the cards not dealt this iteration: sum_all B + ratio * sum_sampled (v - B).
  // Single-threaded only (the table is a plain map).
  int samp_cv_ = 0;
  // bench_r6/fastexact + bench_r7/zenotree + bench_r10/riverleaf_speed: NLHE_FAST bit 0: turn all-in runouts over the
  // sampled river cards only, unsampled chance rows skipped; bit 1 (DCFR, float and compact int16 storage): skip
  // average storage below the flop on non-leaf-ancestor nodes (keep averages on leaf ancestors so leaf_consistent=true
  // stays exact; keep float policy_ under deep_leaves_ to avoid per-visit Arena allocation and regret_match overhead).
  bool fast_samp_sd_ = false, fast_noavg_ = false;
  std::vector<uint8_t> has_leaf_sub_;
  bool noavg_node(int node, const Deal& d) const { return fast_noavg_ && d.depth > 0 && !has_leaf_sub_[node]; }
  bool nopol_node(int node, const Deal& d) const { return (prm_.recompute_river_policy && compact(d)) || (noavg_node(node, d) && !deep_leaves_); }
  std::unordered_map<uint64_t, std::vector<float>> samp_base_;
  uint64_t samp_mask(const Deal& d) const { return d.depth == 0 ? samp_turn_ : samp_river_[d.k[0]]; }
  bool sub_on_ = false;                 // bench_r5/hybrid: NLHE_CARD_SUBSET (solver.cpp constructor)
  std::vector<double> sub_scale_[2];    // per local hand: chance-sum rescale at chance depth 0 / 1
  // bench_r8/zeno3x -> r9/turn_river_leaf: exact dynamic turn/river suit isomorphism (NLHE_SUIT_ISO=1)
  bool iso_on_ = false;
  std::vector<int> iso_turn_canon_;
  std::vector<uint8_t> iso_turn_is_canon_;
  std::vector<std::vector<std::vector<int>>> iso_turn_perms_;
  std::vector<std::vector<int>> iso_riv_canon_;
  std::vector<std::vector<uint8_t>> iso_riv_is_canon_;
  std::vector<std::vector<std::vector<std::vector<int>>>> iso_riv_perms_;
  void init_suit_iso();
  std::vector<BoardEval> boards_;
  std::vector<size_t> base_, stride_, slot_stride_;
  using FloatBuffer = std::vector<float, AlignedAllocator<float>>;
  FloatBuffer regret_, ssum_, pred_, policy_;
  using HalfBuffer = std::vector<uint16_t, AlignedAllocator<uint16_t>>;
  HalfBuffer regret16_, ssum16_, policy16_;
  std::vector<float> regret_scale_, sum_scale_;
  int scale_stride_ = 0;
  // Preserve imported float32 profiles exactly until the next CFR update.
  std::vector<std::unique_ptr<FloatBuffer>> sum_override_;
  float regret_bound_[2] = {}, sum_bound_[2] = {};
  size_t scale_slot(int node, const Deal& d) const { return static_cast<size_t>(tree_.node(node).storage) * scale_stride_ + slot_of(d); }

  // Turn frontier: evaluate all river subtrees/runouts in one parallel region.
  std::vector<int> river_nodes_, river_slot_;
  FloatBuffer river_rp_, river_ro_, river_rows_, river_values_;
  bool rivers_ready_ = false;
  int t_ = 0;
  bool update_average_ = true;
  int k_[2] = {0, 0};  // updates completed per player
  double dpos_ = 0, dneg_ = 0, dstrat_ = 0;
  float strategy_scale(int q) const;
  void current_strategy(int node, const Deal& d, int q, float* sigma);
  // The lambda of a locked node (local hand order), or null (no locks, chance depth > 0, or not locked).
  const float* lock_at(int node, const Deal& d) const {
    return lock_slot_.empty() || d.depth != 0 || lock_slot_[node] < 0 ? nullptr : lock_local_[lock_slot_[node]].data();
  }
  // Average strategy rows at a node: lambda at a locked node, else the normalized average sum.
  void average_rows(int node, const Deal& d, float* sigma) const;
  // Current policy rows at a node: lambda at a locked node, else current_strategy() (which never sees a lock:
  // cfr() and accumulate() divert locked nodes first, river batches are never locked).
  void current_rows(int node, const Deal& d, float* sigma);
  LeafBatchFn leaf_fn_;
  SolverStats stats_;
  bool leaf_avg_ = false;
  // Turn-board all-in runouts at chance depth 0: exact values from a
  // pairwise equity matrix, batched per traversal like leaves.
  std::unique_ptr<EquityMatrix> eqm_;
  std::vector<int> allin_nodes_, allin_slot_;
  std::vector<float> allin_reach_[2];
  std::vector<float> allin_wr_[2];  // [slot][n]: W r1 (for p0) and W^T r0 (for p1)
  void allin_value(int node, int p, const float* ro, float* out) const;
  double leaf_kappa_ = -1;
  double leaf_cap_ = 0, leaf_ema_ = 1;
  bool leaf_share_ = false;
  int leaf_every_ = 1, leaf_phase_ = 0;
  // Per-player leaf value tables [leaf][n], shared copy-on-write: an assignment between them shares the table (the
  // copies of identical contents the refresh rules make, ~6 MB a player-table at a wide A1 search), and a writer
  // first takes its own copy (own_leaf_table: a copy only while another holder shares it), so every table's contents
  // are those of the plain copies they replace.
  using LeafTable = std::vector<std::vector<float>>;
  using LeafRef = std::shared_ptr<LeafTable>;
  static bool has_leaf_table(const LeafRef& r) { return r && !r->empty(); }
  static LeafTable& own_leaf_table(LeafRef& r) {
    if (!r) r = std::make_shared<LeafTable>();
    else if (r.use_count() > 1) r = std::make_shared<LeafTable>(*r);
    return *r;
  }
  LeafRef leaf_last_[2];  // last leaf-function values (leaf_every)
  LeafRef leaf_raw_[2];
  std::vector<std::vector<float>> leaf_smooth_[2][2];  // EMA state [traverser][player][leaf]
  std::vector<std::vector<float>> leaf_prev_[2][2];  // [traverser][player][leaf]
  double leaf_W_[2] = {0, 0};                          // per traverser
  std::vector<int> leaf_nodes_;
  std::vector<int> leaf_slot_;              // node -> leaf index, or -1
  std::vector<float> leaf_reach_[2];        // [leaf][n]
  LeafRef leaf_val_[2];                     // the values the traversal reads
  // Mass-consistent leaves (set_leaf_consistent) and the leaf trace.
  bool leaf_cons_ = false;
  double leaf_cons_w_[2] = {0, 0};                                    // this traversal's w_t, per traverser
  std::vector<std::vector<double>> leaf_cons_C_[2], leaf_cons_M_[2];  // [player][leaf][n]
  LeafRef leaf_cons_last_[2];                                         // last raw values per traverser
  std::vector<int> leaf_cons_stamp_[2];                               // traversal count at the last visit
  bool leaf_trace_on_ = false;
  std::vector<LeafTraceRow> leaf_trace_;
  std::vector<std::vector<float>> trace_prev_raw_[2], trace_prev_used_[2];
  std::vector<std::vector<double>> trace_cum_w_[2], trace_cum_u_[2];
  double trace_W_[2] = {0, 0}, trace_n_[2] = {0, 0};
  // Node locks (set_lock): node -> slot (empty: no locks), tables per slot in
  // 1326 layout and in local hand order ([action][n]). Last in the class, so
  // the other members keep main's layout.
  std::vector<int> lock_slot_;
  std::vector<std::vector<float>> lock_full_, lock_local_;
  // br_value_children's output while it runs (null otherwise); after the lock members, as they are.
  std::vector<std::vector<float>>* br_children_ = nullptr;
  // R1S variants and diagnostics (set_leaf_freeze_after, set_simultaneous, set_leaf_pending_traverse,
  // set_leaf_pending_stats, evaluate_last_leaves); last in the class, so the other members keep main's layout.
  int leaf_freeze_ = 0;
  bool simultaneous_ = false, pending_traverse_ = false, pending_stats_on_ = false, eval_last_leaves_ = false;
  std::vector<uint8_t> leaf_below_;                // node -> subtree holds a depth-limit leaf (pending traverse)
  std::vector<std::pair<size_t, size_t>> sim_rows_;  // player 0's depth-0 policy rows (offset, length)
  std::vector<float> sim_saved_;                   // player 0's rows before its update (simultaneous)
  std::vector<LeafPendingRow> pending_;            // [leaf slot]
  void pending_skip(int node, int p);
  void update_simultaneous(float* out);
  // R2S arm E (set_search_reg); last in the class, so the other members keep main's layout.
  double reg_tau0_ = 0;
  int reg_end_ = 0;
  long reg_updates_ = 0, reg_entries_ = 0;
  // The chip temperature tau_t of node `node` at the current iteration (0 when off or annealed out).
  double reg_tau(int node) const;
  // The regularized update of a traverser node (cfr(); tau = reg_tau(node) > 0): regrets, average sum, policy, out.
  void reg_update(int node, const Deal& d, int p, const float* rp, const float* ro, float* R, float* sigma,
                  const float* cv, float* out, double tau);
  // R2S arm M (set_search_mmd); last in the class, so the other members keep main's layout.
  bool mmd_on_ = false;
  MmdParams mmd_;
  std::vector<double> mmd_logp_, mmd_logmu_;  // the logits and the magnet's, at regret_'s offsets (depth-0 nodes)
  double mmd_root_mass_[2] = {0, 0};          // each player's root range mass (the floor's scale)
  long mmd_updates_ = 0, mmd_entries_ = 0;
  // theta_t at the current iteration (as a fraction of the pot).
  double mmd_theta() const;
  // The checks run() makes before M's updates (leaf rules; see set_search_mmd).
  void mmd_check() const;
  // M's update of a traverser node (cfr()): policy, logits, magnet, the average sum (= the policy), out.
  void mmd_update(int node, int p, const float* ro, float* sigma, const float* cv, float* out);
  // Average snapshots (save_average / restore_average); last in the class, so the other members keep main's layout.
  int restored_iteration_ = -1;
  // dl-speed P1 (set_parallel_traverse); last in the class, so the other members keep main's layout.
  bool par_traverse_ = true;
  bool par_active_ = false;          // inside a task-parallel traversal (update_player)
  int par_chance_free_ = -1;         // -1 unknown, 0 not eligible (a chance node, or too small), 1 eligible
  std::vector<int> sub_decisions_;   // node -> decision nodes in its subtree (task granularity)
  bool parallel_traverse_ok() ;
  // Shadow averages (add_shadow_average); last in the class, so the other members keep main's layout.
  struct Shadow {
    double gamma = 2;
    int reset_base = 0;
    FloatBuffer sum;  // ssum_'s layout
  };
  std::vector<Shadow> shadow_;
  int shadow_swapped_ = -1;
  void shadow_accumulate(int p);  // update_player's first step when shadows exist
  void shadow_node(int node, int p, const float* rp, const float* ds);
  // A1 (chance-depth-1 leaves below a flop root; flop_expand.h); last in the class, so the other members keep main's
  // layout. leaf_card_[item]: the item's chance card (index into cand_), -1 for a depth-0 leaf; a chance-depth-1 leaf's
  // items are leaf_slot_[node] + k for k = 0 .. K_ - 1.
  std::vector<int> leaf_card_;
  bool deep_leaves_ = false;
  bool banded_mass_ = false;  // public turn/river ranges with a long positive tail
  // E2 (SolverParams::allin_turn_matrix); last in the class, so the other members keep main's layout. All empty when
  // off. allin1_slot_[node]: the slot of a chance-depth-1 showdown node, or -1; per turn card k (cand_ order):
  // eqm1_[k] over the local hands allin1_loc_[k] (ascending: the hands avoiding cand_[k]), and the arrays
  // allin1_x_[q] (player q's reach) / allin1_wr_[q] (W x_1 for q = 0, W^T x_0 for q = 1) with card k's block at
  // allin1_off_[k], laid out [slot][n_k] in the matrix's hand order.
  std::vector<int> allin1_nodes_, allin1_slot_;
  std::vector<std::unique_ptr<EquityMatrix>> eqm1_;
  std::vector<std::vector<int>> allin1_loc_;
  std::vector<size_t> allin1_off_;
  std::vector<float> allin1_x_[2], allin1_wr_[2];
  void allin1_products(int traverser);
  void allin1_value(int node, const Deal& d, int p, const float* ro, float* out) const;
  // probe-foa (freeze_unreached_br); last in the class, so the other members keep main's layout. Non-null only while
  // freeze_unreached_br runs: [local hand] = 1 for the hands whose average strategy the best-response pass overwrites.
  const uint8_t* br_freeze_ = nullptr;
  void br_freeze_write(int node, const Deal& d, int A, const float* cv);
  // engine-wp3 (last in the class): a top-level forward pass with per-card blocks (A1 / E2) walks the flop tree first,
  // collecting each depth-0 chance node with copies of the reaches that reach it (fwd_defer_, non-null during that
  // walk), then runs every (chance node, turn card) block in one parallel loop instead of one region per node.
  struct FwdDeferred {
    int node;
    std::vector<float> r[2];  // empty: that reach is not propagated (FwdMode::reach)
  };
  std::vector<FwdDeferred>* fwd_defer_ = nullptr;
  // engine-wp3 change 4: the spans of support_spans_[q] where range_[q] is nonzero (the opponent masses' loops).
  std::vector<std::pair<int, int>> mass_spans_[2];
  void mass_spans_build();
  // engine-wp3 change 5 (E2's products): per turn card k and traverser q, eqm1_[k]'s lane-preserving packed product
  // (EquityPack) for q's output rows allin1_rows_[k][q], with the opponent's root support (range_[1-q] != 0) as the
  // columns. Null where the packing would not save a fifth of the columns. allin1_zero_[k][q]: the card's other
  // columns, which each product checks are zero in every vector (else it takes the full product). Built at
  // construction and by set_root_reach.
  std::vector<std::array<std::unique_ptr<EquityPack>, 2>> allin1_pack_;
  std::vector<std::array<std::vector<int>, 2>> allin1_zero_;
  void allin1_pack_build();
  void forward_card(int node, int k, const float* r0, const float* r1, bool average, const FwdMode& m);
};

}  // namespace nlhe
