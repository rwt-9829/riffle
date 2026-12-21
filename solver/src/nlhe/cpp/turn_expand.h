// A-turn (branch aturn-prep, 2026-10-29): the turn's depth-limited search one street deeper where the reach is.
// docs/research_2026-10-28_pivot.md sections 2.1, 2.5 and 9 (bet A-turn, the lead's recommendation; the owner's method
// decision is OPEN), the design note docs/design_2026-10-29_aturn.md, SPEC "A-turn: reach-selected river expansion
// (research key turn_expand)". Research only: off by default (nlhe_node's key turn_expand; absent, every path is the
// one before this file bit for bit), not a product setting, not registered.
//
// One rule at every node (never the pot type): a short pre-solve of the general method (the depth-limited turn search
// with the learned river leaf, the query's own DLSettings) gives each turn-end leaf its reach weight, the compatible pair
// mass of the two players' average reaches at the leaf, w = sum over disjoint hand pairs (h0, h1) of r0(h0) r1(h1)
// (the joint probability of reaching it, up to the root's own pair mass; onpolicy's oracle_items weight W_i is 2 w).
// The leaves are ranked by w (ties by node order) and a prefix of that ranking is expanded: the top_k heaviest, or the
// shortest prefix holding a reach_mass share of the total weight, optionally cut where the expansions' summed cost
// would pass max_units (the cost hook below). The turn is then solved once more, from scratch, on the mixed-depth tree
// (TreeOptions::expand_leaves): each expanded leaf carries the exact river subtree (every river card, the query's river
// menu), solved by the same CFR iterations as the turn (the full-depth solver's own river traversal, no nested solve),
// and every other leaf keeps the learned value. At the extremes this is today's two routes: nothing expanded is the
// general method's solve (the same tree and solver, bit for bit), every leaf expanded is the full-depth exact turn
// solve with the depth-limited solve's DCFR settings (the same tree node for node, the same strategy bit for bit), or
// with its dl_algo variant (PCFR+ / PDCFR+, allowed since branch aturn-pcfr, 2026-10-30: the pre-solve and the solve
// both run on the SolverParams that set_dl_params filled, so both extremes hold under the variant too).
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "json.h"
#include "product.h"
#include "solver.h"
#include "tree.h"

namespace nlhe {

// The key turn_expand (an object; every key checked, an unknown one refused):
//   rule: "top_k" or "reach_mass" (required; no default);
//   k (top_k, required): an integer >= 0, the number of leaves expanded (all of them when k >= the leaf count);
//   mass (reach_mass, required): a number in [0, 1], the share of the total weight the expanded leaves must hold (the
//     shortest prefix of the ranking whose summed weight reaches mass x total; 1 expands exactly the leaves of
//     positive weight, 0 none);
//   river: "exact" (required; the only value: the expanded leaf's river subtree, solved in the same iterations);
//   presolve_iterations (required): an integer >= 1, the pre-solve's iterations (a fixed count, no time budget; it
//     runs only when the rule can expand something: k > 0 or mass > 0);
//   max_units (optional, default 0 = no cap): a number >= 0; the expansions are taken in rank order and the prefix
//     stops at the first leaf whose cost (the cost hook's value; default LeafExpansionCost::units) would take the
//     summed cost above max_units.
struct TurnExpandKeys {
  bool on = false;
  std::string rule;
  int k = 0;
  double mass = 0;
  std::string river = "exact";
  int presolve_iterations = 0;
  double max_units = 0;
  // True when the rule can expand a leaf (k > 0 or mass > 0): the pre-solve runs only then.
  bool can_expand() const { return rule == "top_k" ? k > 0 : mass > 0; }
};
TurnExpandKeys turn_expand_keys(const Json& j);

// The structural cost of expanding one turn-end leaf (the cost hook's input; for the One cost rule's predictor):
// counts of the river subtree the mixed-depth tree builds there, per river card (the shape is the card's for every
// card), and the arithmetic of one CFR iteration over it.
//   river_cards: the deck's cards off the turn board (the chance node's branches);
//   hands: the solver's hands (local hand count; each river board keeps those that avoid its card);
//   river_decisions / river_actions / river_terminals: the river tree's decision nodes, their summed action counts and
//     its fold and showdown nodes;
//   units = river_cards x hands x (river_actions + river_terminals): the hand-rows one traversal of the subtree visits
//     (a regret / policy row per action, a value row per terminal), per player and iteration;
//   bytes = river_cards x river_actions x hands x (12 float32, 6 compact): its regret, average-sum and policy tables
//     (DCFR; under dl_algo PCFR+ / PDCFR+ the regret, average-sum and prediction tables, float only: the same 12).
// The learned leaf's own cost at that leaf (one river-start net row per river card and hand per leaf call, a call every
// leaf_every iterations) is not counted here; a calibrated predictor prices both (design note, "The cost model").
struct LeafExpansionCost {
  int river_cards = 0, hands = 0, river_decisions = 0, river_actions = 0, river_terminals = 0;
  double units = 0, bytes = 0;
};
// Per depth-limit leaf of `dl_tree` (its kLeaf nodes in node order).
std::vector<LeafExpansionCost> turn_leaf_costs(const Tree& dl_tree, uint64_t deck, int hands, bool compact);
// The cost hook: leaf index (in the dl tree's leaf order) and its structural cost -> the cost max_units caps.
// Unset: LeafExpansionCost::units.
using TurnExpandCostFn = std::function<double(int leaf, const LeafExpansionCost& c)>;

// Reach weights: the compatible pair mass of both players' reaches at every depth-limit leaf of `dl_tree` (kLeaf nodes
// in node order) under `s`'s average strategy (Solver::forward_reaches(true)), in double.
std::vector<double> leaf_pair_mass(const Tree& dl_tree, Solver& s);
// The compatible pair mass of two beliefs in 1326 layout: sum over h0 of r0(h0) x (the r1 mass of hands disjoint from
// h0), in double (hands with zero weight add nothing; board cards are the callers' zeros).
double compatible_pair_mass(const std::vector<double>& r0, const std::vector<double>& r1);

// The selection rule (pure: the same weights and costs give the same leaves). Leaves ranked by weight, descending,
// ties by leaf index (a stable sort); the expanded set is a prefix of that ranking: top_k's first min(k, L), or
// reach_mass's shortest prefix whose summed weight (summed in rank order, so mass 1 stops exactly at the last leaf of
// positive weight) reaches mass x total (none when mass is 0 or the total is 0); then, with max_units > 0, cut before
// the first leaf whose cost takes the prefix's summed cost above max_units. `cost` may be empty when max_units is 0.
struct TurnExpandSelection {
  std::vector<int> rank;     // leaf indices in rank order (all L)
  std::vector<int> picked;   // the expanded leaf indices, ascending (node order)
  std::string stopped_by;    // "none" (the rule expands nothing), "k", "mass", "cap" or "all" (every leaf)
};
TurnExpandSelection select_turn_expansions(const TurnExpandKeys& k, const std::vector<double>& weight,
                                           const std::vector<double>& cost);

// The plan: the pre-solve's weights, the selection and the costs, and what nlhe_node prints.
struct TurnExpandPlan {
  TurnExpandKeys keys;
  std::vector<int> leaf_nodes;            // the dl tree's kLeaf nodes, node order
  std::vector<std::string> histories;     // their histories (Tree::history)
  std::vector<int> pots;                  // their pots
  std::vector<double> weight;             // reach weights (empty when the pre-solve did not run)
  std::vector<LeafExpansionCost> costs;   // per leaf
  std::vector<double> hook_cost;          // the cost hook's values (units unless a hook is given)
  TurnExpandSelection sel;
  std::vector<std::string> expanded;      // the expanded leaves' histories, node order (TreeOptions::expand_leaves)
  bool presolve_ran = false;
  int presolve_iterations = 0, presolve_leaf_calls = 0;
  uint64_t presolve_digest = 0;           // strategy_digest of the pre-solve
  double presolve_s = 0;                  // its wall seconds (tree, solver, iterations, weights)
  // The line's "turn_expand" object (with presolve.seconds, a timing field) and the exports' provenance member
  // (rule, keys and the expanded histories only: no timing, so an export is a deterministic function of the query).
  std::string json() const;
  std::string export_json() const;
};

// Builds the plan for a turn root: the depth-limited tree (depth_limit_street kTurn), and when keys.can_expand() a
// pre-solve on it (a Solver with `prm`, leaves from make_leaf(its hand ids), configure_dl_solver(dls),
// keys.presolve_iterations iterations), its reach weights and the selection. make_leaf must return the general method's
// leaf function for that hand list (nlhe_node: RiverAvgLeaf over net_river or NetLeaf over net, as its dl mode).
TurnExpandPlan plan_turn_expand(const TurnExpandKeys& keys, const State& root, const Abstraction& abs, uint64_t deck,
                                const std::array<std::vector<double>, 2>& ranges, const SolverParams& prm,
                                const DLSettings& dls,
                                const std::function<LeafBatchFn(const std::vector<int>& hand_ids)>& make_leaf,
                                const TurnExpandCostFn& cost = {});

// The mixed-depth solve's turn strategy in a depth-limited solver (the product's played profile: the contract re-solves
// every river reached, expanded leaves included, so nlhe_node's exploitability assembly, export_assembled and river_log
// run on the depth-limited tree): every depth-0 decision node of `dl` gets the average-strategy sums of the node of
// `mixed` with the same history (Solver::depth0_tables' sums, set by Solver::set_average_strategy, which stores its
// table as the node's sum), so ds's average strategy, strategy_digest and forward reaches are ms's bit for bit. Needs
// the same root, ranges and hand list (throws otherwise).
void project_turn_strategy(const Tree& mixed, const Solver& ms, const Tree& dl, Solver* ds);

}  // namespace nlhe
