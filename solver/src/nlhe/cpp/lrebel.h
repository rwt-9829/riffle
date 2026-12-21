// L-rebel runtime: ReBeL's river path for the learned (depth-limited) product, agent form (owner 2026-09-30 late
// evening: "Random draw, 5 s"; design docs/research_2026-09-30_rebel_river_path.md A.2, A.6, B.3, C;
// docs/research_2026-09-30_teh_learned_plan.md S2 spec freeze). Nothing here runs unless a caller asks for it
// (nlhe_node's lrebel keys, nlhe_lrebel, nlhe_test): the product's default paths never build a tape.
//
// 1. DLTape: the tape of a depth-limited turn search. The solver is stepped one iteration at a time (for a
//    depth-limited solve, T calls of Solver::run(1) are Solver::run(T) bit for bit: tested by strategy_digest), and
//    per accumulation update u = 1..T (both players' u-th alternating updates, i.e. iteration u) the tape records
//    what the belief rules need at every turn-end leaf (every river-start line):
//    - w_u = u^gamma, the averaging weight: DCFR's average discounts by ((t-1)/t)^gamma, so iterate u keeps weight
//      (u/T)^gamma in the returned average (solver.cpp update_player); the window is every update 1..T (the
//      learned product has no power-of-4 average reset; a tape with resets is refused);
//    - x^u: both players' reach at every leaf under pi^u, the pre-sweep policies the accumulator adds at update u.
//      Taken at the start of iteration u: player 1's policy is unchanged by player 0's sweep, so both are the
//      policies each player's update u traverses with and accumulates (design B.1 "tape convention");
//    - xbar^u: both players' reach at every leaf under the running average after update u (pibar^u; xbar^T is the
//      returned average's leaf reach, the plain re-solve's beliefs);
//    - the refresh snapshots: the leaf reaches of every leaf-function call made during CFR (with leaf_every k, the
//      calls at iterations 1, k + 1, ...: under modified CFR-AVG the beliefs pibar^{t-1} of iteration t, and pi^1 at
//      t = 1), and r(u), the last call at or before iteration u: the beliefs behind the leaf values iterate u used;
//    - optionally pi^u itself at every decision node of one or both players (the agent's turn play; the tape
//      identity at decision nodes).
//    Tape identity (tested): sum_u w_u x_i^u(n) pi_i^u(n) / sum_u w_u x_i^u(n) = pibar_i(n) at every turn decision
//    node n, and sum_u w_u x^u(leaf) / sum_u w_u = xbar^T(leaf): the draw below reproduces the returned average in
//    law, which is the object the turn e_SL gate evaluates.
// 2. The seat's private draw: u in 1..T with probability q_u = w_u / sum_v w_v (inverse CDF of a uniform derived
//    from the seat's seed; a deadline-cut solve draws over the iterations it ran), kept for the rest of the hand from
//    the first turn query; the turn is played by pi^u and every river from the beliefs of u under the rule.
// 3. River beliefs by rule (kAverage: xbar^u, the CFR-AVG rule; kIterate: x^u; kRefresh: the snapshot r(u)), card
//    removed, and the agent state file that carries the draw from the turn query to later turn and river queries.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "solver.h"
#include "tree.h"

namespace nlhe {

enum class BeliefRule { kAverage, kIterate, kRefresh };
// "pibar" (kAverage), "pi" (kIterate), "refresh" (kRefresh); throws otherwise.
BeliefRule belief_rule_from_name(const std::string& s);
const char* belief_rule_name(BeliefRule r);

struct TapeOptions {
  bool iterate_beliefs = true;   // x^u (the law's posterior weights; kIterate)
  bool average_beliefs = true;   // xbar^u (kAverage)
  bool refresh_beliefs = true;   // refresh snapshots and r(u) (kRefresh)
  int policy_player = -2;        // -2: no policies; -1: both players' decision nodes; 0 / 1: that player's only
  // Reservoir mode (the agent's runtime): instead of every update, keep only the seat's draw. Before iteration u the
  // held draw is replaced by u with probability w_u / (w_1 + ... + w_u), decided by the uniform lrebel_unit(seed, u)
  // (a single-item weighted reservoir: after T iterations P(held = u) = w_u / sum_v w_v exactly, for every T, so a
  // deadline-cut solve still holds a draw from its own window); the recorded arrays are the held draw's only
  // (x at the start of its iteration, xbar at its end, its refresh snapshot, its policies). O(1) memory; about
  // (gamma + 1) ln T replacements.
  bool reservoir = false;
  uint64_t reservoir_seed = 0;
};

class DLTape {
 public:
  // dl_tree: a depth-limited tree whose decision nodes all lie before the first chance node (a turn root with
  // turn-end leaves); solver: its solver, not yet run (iteration 0); params: its SolverParams (DCFR without
  // power-of-4 average resets, else std::runtime_error). Install wrap() as the solver's leaf function before run().
  DLTape(const Tree& dl_tree, Solver& solver, const SolverParams& params, TapeOptions opt);
  // The leaf function the solver must use: calls `inner`, and during a tape iteration records the call's leaf reaches
  // as a refresh snapshot (at most one call per iteration: leaf_share; a second call throws when refresh beliefs are
  // recorded). Calls outside run() (evaluation) are passed through unrecorded.
  LeafBatchFn wrap(LeafBatchFn inner);
  // Runs up to `iterations` more iterations; `stop` (optional) is checked before each, as Solver::run_interruptible.
  // Returns the iterations run by this call.
  int run(int iterations, const std::function<bool()>& stop = {});
  // Reservoir mode: the held draw u (0 before any iteration). The accessors below then answer for u = drawn_u() only
  // (refresh(k, ...) with k = refresh_index(drawn_u()) = 0, the held snapshot).
  int drawn_u() const { return drawn_; }
  bool reservoir() const { return opt_.reservoir; }
  int replacements() const { return replacements_; }
  // Wall seconds run() spent outside Solver::run(1): the tape's own work (snapshots, policy copies, the draw).
  double overhead_s() const { return overhead_s_; }

  int T() const { return T_; }
  int num_hands() const { return n_; }
  const std::vector<int>& hand_ids() const { return ids_; }
  const std::vector<int>& leaves() const { return leaves_; }        // leaf node ids, node order
  int leaf_index(int node) const;                                   // -1 if not a leaf
  const std::vector<int>& policy_nodes() const { return pnodes_; }  // recorded decision nodes, node order
  double gamma() const { return gamma_; }
  double weight(int u) const;                                       // w_u = u^gamma, u in 1..T
  // Normalized draw probabilities q_u, u = 1..T (index 0 unused, 0).
  std::vector<double> q() const;
  // Local-order (hand_ids()) float arrays of n values; u in 1..T, li a leaf index, p a player.
  const float* x(int u, int li, int p) const;
  const float* xbar(int u, int li, int p) const;
  int num_refresh() const { return static_cast<int>(refresh_iter_.size()); }
  int refresh_iteration(int k) const { return refresh_iter_.at(k); }  // the iteration of snapshot k
  int refresh_index(int u) const;                                   // r(u): the snapshot iterate u used
  const float* refresh(int k, int li, int p) const;
  // pi^u at a recorded decision node: [action][n] in local order.
  const float* policy(int u, int node) const;
  // The belief of update u under `rule` at leaf li for player p (local order).
  const float* belief(BeliefRule rule, int u, int li, int p) const;
  const TapeOptions& options() const { return opt_; }
  size_t bytes() const;  // heap bytes of the recorded arrays (capacity)

 private:
  void snapshot_leaves(std::vector<float>* dst, size_t at);
  size_t slot(int u) const;  // block index of update u in x_ / xbar_ / policies_
  const Tree& tree_;
  Solver& solver_;
  TapeOptions opt_;
  double gamma_ = 2;
  int n_ = 0, T_ = 0;
  std::vector<int> ids_, leaves_, leaf_of_node_, pnodes_, pnode_slot_;
  std::vector<size_t> poff_;  // offset of each recorded node within one update's policy block
  size_t pblock_ = 0;         // floats per update in policies_
  std::vector<float> x_, xbar_, refresh_, policies_;
  std::vector<int> refresh_iter_, refresh_of_u_;  // refresh_of_u_[u] (index 0 unused)
  bool in_iteration_ = false;
  int calls_this_iteration_ = 0;
  // Reservoir mode.
  double wsum_ = 0;
  int drawn_ = 0, replacements_ = 0;
  double overhead_s_ = 0;
  std::vector<float> latest_refresh_;  // the last call's leaf reaches
  int latest_refresh_iter_ = 0;
};

// The reservoir's uniform in [0, 1) for update u: splitmix64 of seed ^ (u x 0x9E3779B97F4A7C15), top 53 bits.
double lrebel_unit(uint64_t seed, int u);
// The reservoir's decision at update u: replace the held draw iff lrebel_unit(seed, u) < w_u / W_u, W_u = w_1 + ... +
// w_u (true at u = 1).
inline bool lrebel_reservoir_keep(uint64_t seed, int u, double w_u, double W_u) { return lrebel_unit(seed, u) < w_u / W_u; }

// FNV-1a 64 of "seed|seat": the seat's private seed (each seat an independent stream; design C.3 "seeds").
uint64_t lrebel_seat_seed(const std::string& seed, int seat);
// The draw a reservoir tape seeded with `seed` holds after T updates of weight u^gamma (DLTape::run's single-item
// weighted reservoir, the same arithmetic): the agent's u, recomputed from T and gamma alone (nlhe_lrebel draw_check
// {seat, seed}: the evaluator's link to the agent's draw).
int lrebel_reservoir_draw(int T, double gamma, uint64_t seed);
// The private draw: u in 1..T with probability q_u (q as DLTape::q(), index 0 unused), by inverse CDF of the uniform
// (splitmix64(seed_hash) >> 11) * 2^-53. Deterministic in (q, seed_hash).
int lrebel_draw(const std::vector<double>& q, uint64_t seed_hash);

// A leaf belief (both players' reach at a turn-end leaf, 1326 layout) moved to the river subgame after `card`: hands
// holding a board card (root board plus card) or a card outside `deck` get 0; a player whose remaining mass is
// <= 1e-12 gets the uniform belief over the valid hands (fell_back, the convention of next_street_node, OracleLeaf and
// NetLeaf); when both players have mass but no pair of their hands is card-compatible, both get the uniform belief
// (incompatible; design C.4's rule: evaluate_br would otherwise divide by a zero pair mass).
struct RiverBelief {
  std::array<std::vector<double>, 2> ranges;
  bool fell_back[2] = {false, false};
  bool incompatible = false;
  double mass[2] = {0, 0};  // after card removal, before any fallback
};
RiverBelief river_belief(const std::array<std::vector<double>, 2>& leaf_belief, const std::vector<int>& river_board,
                         uint64_t deck);
// Compatible pair mass sum_{h0, h1 sharing no card} r0[h0] r1[h1] (1326 layout; hands already zeroed where invalid),
// and the number of such pairs with both weights positive (exact zero detection).
double lrebel_pair_mass(const std::vector<double>& r0, const std::vector<double>& r1, long* pairs = nullptr);

// The river subgame's root after turn-end leaf `leaf_node` of dl_tree and card `card` (next_street_node's state).
State lrebel_river_state(const Tree& dl_tree, int leaf_node, int card);

// The agent state file (nlhe_node lrebel keys): the seat's draw and what later queries of the hand need, tied to the
// turn solve by its dl_digest. Layout: one JSON header line, then float32 little-endian payload (1326 layout):
// for each leaf in node order, both players' beliefs under the rule at u; then for each of the seat's decision nodes
// in node order, pi^u as [action][1326]. The header holds the turn root (state, abstraction, deck), rule, seat, seed,
// u, T, q_u, dl_digest, the leaf and node histories with their payload offsets, and the payload's FNV-1a digest; and
// (contract-r9q, 2026-10-29) the turn query's whole label as "query_scope" (query_contract.h query_scope_label: the
// gated form {"claim": "gated", "reasons": [], "spr": S} included), so the later queries of the hand (nlhe_node
// lrebel_turn / lrebel_river) carry the turn query's provenance and parent, which the state cannot rebuild (it holds
// no root ranges). A state without it (written by a build before contract-r9q, which kept only a labelled parent as
// "parent_query_scope") is refused: fail closed; re-run its turn query.
struct LRebelState {
  State root;
  Abstraction abs;
  uint64_t deck = 0;
  BeliefRule rule = BeliefRule::kAverage;
  int seat = 0, u = 0, T = 0;
  double q_u = 0;
  std::string seed, dl_digest;
  std::vector<std::string> leaf_history;
  std::vector<std::array<std::vector<float>, 2>> belief;  // per leaf: both players, 1326 layout
  std::vector<std::string> node_history;
  std::vector<std::vector<float>> policy;  // per seat node: [action][1326]
  // The turn query's label (query_contract.h query_scope_label's text), required. Checked on read: it parses, and its
  // reasons other than the provenance ones (board_off_generator, ranges_off_generator, parent_labelled,
  // parent_unscoped) and its spr are those the state's root, abstraction and deck give a dl turn query (net leaves);
  // provenance reasons other than parent_labelled only at a v1 root. Not in the payload, so the payload digest
  // (nlhe_node's state_digest) does not depend on it.
  std::string query_scope;
};
// Builds the state for `seat` from a tape after its run. The draw: a reservoir tape's held draw (the agent: its
// reservoir_seed must be lrebel_seat_seed(seed, seat)); a full tape draws u with lrebel_draw(tape.q(),
// lrebel_seat_seed(seed, seat)), or takes `u` when u > 0 (the evaluator's copy of an agent's state at the agent's draw:
// nlhe_lrebel draw_check; a reservoir tape accepts only u = 0 or its held draw). The tape must hold the rule's beliefs
// and the seat's policies (policy_player -1 or seat).
LRebelState lrebel_make_state(const Tree& dl_tree, const DLTape& tape, const State& root, const Abstraction& abs,
                              uint64_t deck, BeliefRule rule, int seat, const std::string& seed,
                              const std::string& dl_digest, int u = 0);
// Writes / reads the file; returns the payload digest (hex). read throws on a malformed file or a digest mismatch.
std::string write_lrebel_state(const std::string& path, const LRebelState& st);
LRebelState read_lrebel_state(const std::string& path, std::string* payload_digest = nullptr);
// The payload digest write_lrebel_state returns (nlhe_node's "state_digest"), without writing.
std::string lrebel_state_payload_digest(const LRebelState& st);
// FNV-1a 64 (hex) of a float table's bits: nlhe_node's node_strategy_digest (river) and strategy_digest (lrebel_turn),
// nlhe_lrebel draw_check's root_strategy_digest and turn_policy_digests.
std::string lrebel_table_digest(const std::vector<float>& table);

}  // namespace nlhe
