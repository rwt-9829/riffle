// A1 (branch a1-prep, 2026-10-29): the flop's depth-limited search one street deeper where the reach is.
// docs/research_2026-10-28_pivot.md sections 2.1, 2.5 and 9 (bet 3 "A1": the flop searched through the turn with
// river-start leaves; its ceiling test at a 3-bet flop; NOT adopted, the owner's method decision is OPEN), the design
// note docs/design_2026-10-29_a1.md, SPEC "A1: reach-selected turn expansion at the flop (research key flop_expand)".
// Research only: off by default (nlhe_node's key flop_expand; absent, every path is the one before this file bit for
// bit), not a product setting, not registered. A-turn's turn_expand (turn_expand.h) carried to the flop.
//
// One rule at every node (never the pot type): a short pre-solve of the general method (the depth-limited flop search
// with the query's own flop-end leaf, FlopDL, and DLSettings) gives each flop-end leaf its reach weight, the compatible
// pair mass of the two players' average reaches at the leaf (turn_expand.h leaf_pair_mass). The leaves are ranked by
// weight (ties by node order) and a prefix of the ranking is expanded by A-turn's selection rule
// (select_turn_expansions: top_k, or the shortest prefix holding a reach_mass share, cut at max_units by the cost hook).
// The flop is then solved once more, from scratch, on the mixed-depth tree (TreeOptions::expand_leaves at a flop
// root): each expanded leaf carries its turn subtree (every turn card, the query's turn menu) whose own turn-end leaves
// are river-start leaves (rhn-G: RiverAvgLeaf over a river-start net, averaged over the river cards), solved by the
// same CFR iterations as the flop (one joint solve; the solver's chance-depth-1 leaves, solver.h), and every other
// leaf keeps the flop-end leaf. At the extremes: nothing expanded is the general method's flop solve (the same tree and
// solver, bit for bit); every leaf expanded is the flop-through-turn depth-limited search with river-start leaves (the
// tree depth_limit_street kTurn node for node, the same strategy bit for bit).
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "dl.h"
#include "json.h"
#include "solver.h"
#include "tree.h"
#include "turn_expand.h"

namespace nlhe {

// The key flop_expand (an object; every key checked, an unknown one refused):
//   rule: "top_k" or "reach_mass" (required; no default);
//   k (top_k, required): an integer >= 0 (all leaves when k >= the leaf count);
//   mass (reach_mass, required): a number in [0, 1] (1 = every leaf of positive weight, 0 none);
//   turn: "dl" (required; the only value: the expanded leaf's turn subtree with river-start leaves at its turn-end
//     leaves, solved in the same iterations);
//   net_river (required): the river-start net (a HandNet on 5-card boards, e.g. rhn-G) of the turn-end leaves,
//     averaged over the river cards with the card-removal weights (RiverAvgLeaf; every river card);
//   presolve_iterations (required): an integer >= 1 (it runs only when the rule can expand a leaf: k > 0 or mass > 0);
//   max_units (optional, default 0 = no cap): a number >= 0; the prefix stops at the first leaf whose cost (the cost
//     hook's value; default FlopLeafExpansionCost::units) would take the summed cost above max_units.
//   river_leaf (optional; probe-a1rule, 2026-10-30; research only, an instrument): "net" (the default: RiverAvgLeaf
//     over net_river, every path as before bit for bit, and the echo unchanged) or "oracle": the turn-end leaves are
//     OracleLeaf (dl.h), each turn-end item's river solved from its beliefs (a chance-root river tree over every river
//     card on the query's river menu, oracle_iterations DCFR iterations with SolverParams' defaults, the caller's hands
//     only (OracleOptions::node_hands), values of the solved profile, not best-response values, except that a hand the
//     player holds with zero reach gets its best-response value, Solver::root_values' rule); net_river is then refused.
//     An item where a player has no reach at all is solved against OracleLeaf's uniform fallback over every deck hand
//     (counted: oracle_fallback_solves), where RiverAvgLeaf weighs uniformly over the solver's hands: the reaching
//     player's values, the ones the solve uses there, are against the real reach either way. A river leaf about an
//     order of magnitude more precise than rhn-G at the same refresh schedule, to separate the search rule from the net.
//   oracle_iterations: an integer in [1, 1e6], required with river_leaf "oracle" and refused otherwise.
//   Engine items (branch engine-e1e2, 2026-11-10; docs/research_2026-10-30_a2.md sections 4.2-4.3; both optional, off by
//   default, and then the line, the exports and every value are the ones before they existed, byte for byte; echoed
//   in the line and the exports' provenance only when set):
//   turn_allin_matrix (default false): E2, the mixed solve's chance-depth-1 all-in showdowns from one equity matrix per
//     turn card (SolverParams::allin_turn_matrix): the same values up to float rounding, not bit for bit;
//   river_board_cache (default "call"): E1, "solve" keeps the river-start net's per-board tables for the whole solve
//     (ValueMLP::set_board_cache with C(K, 2) boards, K the deck's cards off the flop) instead of the bounds that
//     rebuild every board at every leaf call ("call"): the same values bit for bit; refused with river_leaf "oracle".
//   TE4's engine items (branch te4-engine, 2026-11-11; docs/research_2026-10-30_a2.md sections 4.1 and 7, TE0; both
//   optional, off by default, and then every path, line and export is the one before they existed, byte for byte; echoed
//   only when set):
//   turn_end (default "river_avg"): the turn-end leaf of the expanded lines. "river_avg" is RiverAvgLeaf over net_river
//     (48 river-start queries per item, one call per turn board: the path before this key). "net" is TE-int's form:
//     NetLeaf over net_turn_end (a turn-end HandNet on the 4-card board: one query per item; no zero-sum; the default
//     group cap 64), called ONCE over all of a leaf call's turn-end items (NetLeaf groups them by board, <= 64 per
//     group, and runs the groups in parallel; route_leaf_items' batch_turn_end), with the net's per-board tables kept
//     for the solve (ValueMLP::set_board_cache with K boards: the K turn boards; exact, every build being a function
//     of its board). Its values are te_tool eval's NetLeaf values for the same items (nlhe_test te4). With "net",
//     RiverAvgLeaf is not built; net_river is then optional and read only by nlhe_node's flop_expand_shadow (the
//     teacher of the shadow audit; refused there without it, and refused by nlhe_node when given without the audit);
//     river_leaf "oracle" and river_board_cache "solve" are refused with "net";
//   net_turn_end: the turn-end net's path, required with turn_end "net" and refused otherwise.
struct FlopExpandKeys {
  bool on = false;
  std::string rule;
  int k = 0;
  double mass = 0;
  std::string turn = "dl";
  std::string net_river;
  int presolve_iterations = 0;
  double max_units = 0;
  std::string river_leaf = "net";
  int oracle_iterations = 0;
  bool oracle() const { return river_leaf == "oracle"; }
  bool turn_allin_matrix = false;
  std::string river_board_cache = "call";
  std::string turn_end = "river_avg";  // TE4: "river_avg" (default), "net", or "equity"
  std::string net_turn_end;            // TE4: the turn-end net (turn_end "net" only)
  bool turn_end_zero_sum = false;      // zero-sum projection on turn_end "net"
  bool turn_end_net() const { return turn_end == "net"; }
  bool turn_end_equity() const { return turn_end == "equity"; }
  // probe-a25f (2026-11-11; research only, off unless the key is given): turn_menu {bet_sizes, raise_sizes, allin
  // (true), max_raises (1000), allin_threshold_pct (0)}: the expanded lines' turn betting is built in THIS menu
  // (TreeOptions::expand_menu) instead of the query's abstraction.turn. The query's abstraction, and so an export's
  // (the game nlhe_sl evaluates the exported flop strategy in), is unchanged: only the search's model of the turn is
  // coarser. Echoed in the line and in an export's flop_expand member only when given.
  bool turn_menu_on = false;
  StreetAbstraction turn_menu;
  bool can_expand() const { return rule == "top_k" ? k > 0 : mass > 0; }
  // The rule's numbers in A-turn's form, for select_turn_expansions (the one selection rule of both streets).
  TurnExpandKeys selection() const;
};
FlopExpandKeys flop_expand_keys(const Json& j);

// The structural cost of expanding one flop-end leaf (the cost hook's input): counts of the turn subtree the mixed tree
// builds there (its shape is the turn card's for every card) and the arithmetic per CFR iteration.
//   turn_cards K: deck cards off the flop board (the chance node's branches); hands n: the solver's;
//   turn_decisions / turn_actions (summed action counts) / turn_folds / turn_showdowns (all-in street ends: their
//     runout is dealt over the river cards) / turn_leaves (turn-end leaves: river-start leaf items, one per turn card);
//   river_cards: deck cards off a turn board (K - 1);
//   units = K n (turn_actions + turn_folds + turn_leaves + river_cards x turn_showdowns): the hand-rows one traversal
//     of the subtree visits per player and iteration (a regret / policy row per action, a value row per fold and leaf
//     item, a showdown row per runout);
//   net_rows = K turn_leaves river_cards n: the river-start net's hand-rows per leaf call (RiverAvgLeaf: one row per
//     river card and hand per item; a call every leaf_every iterations under the e3 rule);
//   bytes = K turn_actions n x 12 (float32 regret, average sum and policy, or prediction under dl_algo PCFR+ / PDCFR+:
//     chance-depth-1 tables below a flop root are never compact) + K turn_leaves n x 72 (the solver's per-item leaf
//     arrays: both players' reaches, values, last and shared values and last raw values, float; the mass-consistent
//     sums C and M, double). The net's per-board caches (one set per distinct 5-card board, shared by every expanded
//     leaf) and the leaf function's workspace are not counted (measured RSS beside: results/2026-10-29_a1_prep).
struct FlopLeafExpansionCost {
  int turn_cards = 0, hands = 0, turn_decisions = 0, turn_actions = 0, turn_folds = 0, turn_showdowns = 0,
      turn_leaves = 0, river_cards = 0;
  double units = 0, net_rows = 0, bytes = 0;
};
// Per depth-limit leaf of `dl_tree` (a flop root, depth_limit_street kFlop; its kLeaf nodes in node order).
// turn_menu (flop_expand.turn_menu; null = the tree's abstraction's turn menu): the menu the subtrees are counted in.
std::vector<FlopLeafExpansionCost> flop_leaf_costs(const Tree& dl_tree, uint64_t deck, int hands,
                                                   const StreetAbstraction* turn_menu = nullptr);
// The cost hook: leaf index (in the dl tree's leaf order) and its structural cost -> the cost max_units caps.
// Unset: FlopLeafExpansionCost::units.
using FlopExpandCostFn = std::function<double(int leaf, const FlopLeafExpansionCost& c)>;

// The pre-solve's driver: given the flop-limited tree and a solver over it, installs the general method's flop-end
// leaf (nlhe_node: FlopDL with the query's flop keys), configures the solver with the query's DLSettings and runs
// `iterations` iterations.
using FlopPresolveFn = std::function<void(const Tree& dl_tree, Solver* s, int iterations)>;

// The plan: the pre-solve's weights, the selection and the costs, and what nlhe_node prints.
struct FlopExpandPlan {
  FlopExpandKeys keys;
  std::vector<int> leaf_nodes;            // the dl tree's kLeaf nodes, node order
  std::vector<std::string> histories;     // their histories (Tree::history)
  std::vector<int> pots;                  // their pots
  std::vector<double> weight;             // reach weights (empty when the pre-solve did not run)
  std::vector<FlopLeafExpansionCost> costs;
  std::vector<double> hook_cost;          // the cost hook's values (units unless a hook is given)
  TurnExpandSelection sel;
  std::vector<std::string> expanded;      // the expanded leaves' histories, node order (TreeOptions::expand_leaves)
  bool presolve_ran = false;
  // Why the pre-solve did not run though lines are expanded ("every line expanded": top_k with k >= the flop-end lines
  // and no max_units, where the weights select nothing); empty otherwise. Echoed as presolve.reason when set.
  std::string presolve_skipped;
  int presolve_iterations = 0, presolve_leaf_calls = 0;
  uint64_t presolve_digest = 0;           // strategy_digest of the pre-solve
  double presolve_s = 0;                  // its wall seconds (tree, solver, leaf, iterations, weights)
  // The solve's counters, filled by nlhe_node after the mixed solve (the line only): the solver's leaf calls and the
  // turn-end leaf's calls and items (0 when nothing is expanded).
  long solve_leaf_calls = 0, turn_end_calls = 0, turn_end_items = 0;
  // river_leaf "oracle" only (printed in the line's "solve" member then): OracleLeaf's river solves and, of them, the
  // fallback solves (a player without reach at the item: a uniform belief over every deck hand, OracleLeaf's rule).
  long oracle_solves = 0, oracle_fallback_solves = 0;
  // The engine items' meters, filled by nlhe_node after the mixed solve and printed only with their key set: E2's
  // matrix-served showdown nodes, the matrices' and arrays' bytes and the products' wall seconds (a timing field); E1's
  // bound and the river-start net's cache counters (ValueMLP::cache_stats).
  int allin_turn_nodes = 0;
  double allin_turn_bytes = 0, allin_turn_s = 0;
  long river_cache_bound = 0, river_cache_boards = 0, river_cache_builds = 0, river_eq_builds = 0;
  double river_cache_bytes = 0;
  // TE4 (turn_end "net"; printed only then): the turn-end net's queries (one per item), its per-board caches' bound,
  // entries, builds and bytes (ValueMLP::cache_stats), and NetLeaf's calls.
  long te_net_queries = 0, te_net_calls = 0, te_cache_bound = 0, te_cache_boards = 0, te_cache_builds = 0,
       te_eq_builds = 0;
  double te_cache_bytes = 0;
  // The line's "flop_expand" object (with presolve.seconds, a timing field) and the exports' provenance member (rule,
  // keys and the expanded histories only: no timing, so an export is a deterministic function of the query).
  std::string json() const;
  std::string export_json() const;
};

// The keys' part of export_json's provenance member, as one JSON object (the same text without "leaves" and
// "expanded"): te_gap checks a profile's member against its query's keys with it (engine review 2026-11-11
// RECOMMENDED 6). Not used by nlhe_node.
std::string flop_expand_keys_json(const FlopExpandKeys& keys);

// Builds the plan for a flop root: the flop-limited tree (depth_limit_street kFlop), and when keys.can_expand() a
// pre-solve on it (a Solver with `prm`, `presolve` installing the leaf and running keys.presolve_iterations), its
// reach weights (leaf_pair_mass) and the selection (select_turn_expansions).
FlopExpandPlan plan_flop_expand(const FlopExpandKeys& keys, const State& root, const Abstraction& abs, uint64_t deck,
                                const std::array<std::vector<double>, 2>& ranges, const SolverParams& prm,
                                const FlopPresolveFn& presolve, const FlopExpandCostFn& cost = {});

// river_leaf "oracle": the OracleLeaf options of the turn-end leaves (the query's abstraction and deck,
// keys.oracle_iterations, values of the solved profile, the caller's hands only, `threads` items solved at a time, one
// thread each). Throws unless keys.oracle().
OracleOptions flop_expand_oracle_options(const FlopExpandKeys& keys, const Abstraction& abs, uint64_t deck, int threads);

// The mixed solve's leaf function: the items with a 3-card board (flop-end leaves) go to `flop_end`, those with a
// 4-card board (the turn-end leaves of expanded leaves, one per turn card) to `turn_end`, each in the solver's item
// order and with its values written back in place; a source with no item in a call is not called. *turn_end_calls /
// *turn_end_items (optional) count the solver leaf calls with turn-end items and those items. Another board size
// throws. turn_end is called once per turn board (the default: RiverAvgLeaf's workspace bounded by one board's items)
// or, with batch_turn_end (TE4: turn_end "net"), once over every turn-end item of the call, in item order.
LeafBatchFn route_leaf_items(LeafBatchFn flop_end, LeafBatchFn turn_end, long* turn_end_calls = nullptr,
                             long* turn_end_items = nullptr, bool batch_turn_end = false);

}  // namespace nlhe
