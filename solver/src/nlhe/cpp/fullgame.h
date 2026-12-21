// Full-game solving and exact evaluation from a preflop root (SPEC.md
// "Preflop roots"), for reduced decks.
//
// The game is split at the flop: a small preflop tree (depth-limited at the
// preflop street, so each flop start is a leaf) and, for every preflop leaf
// and flop, an ordinary flop-rooted Solver (flop, turn and river exactly as for
// flop roots). FullGameSolver runs full-game DCFR: each iteration forwards the
// preflop reaches into every flop subgame, drives one alternating update of
// each subgame (Solver::external_update), sums the subgames' root
// counterfactual values over flops (weight 1 / C(deck - 4, 3) per flop, the
// same for every pair of hands) and updates the preflop regrets with them.
// Preflop all-ins are valued exactly with a pairwise equity matrix over every
// 5-card runout.
//
// Suit isomorphism (suit_iso): when the deck is a set of ranks times a set of
// suits and both ranges are invariant under every permutation of those
// suits, only one representative flop per suit class is solved. A flop F is
// played as its representative R with the cards relabelled by the suit
// permutation sigma_F (sigma_F(F) = R): the strategy at F for hand h is R's
// strategy for sigma_F(h). The preflop regrets and average-strategy sums are
// averaged over each suit class of hands after every update (and a stored
// preflop strategy on evaluation), so every reach is exactly suit-symmetric
// and the exact values of every flop follow from its representative's.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "solver.h"
#include "tree.h"

namespace nlhe {

// Every flop of a deck (cards ascending, lexicographic order) and their
// classes. Without suit_iso every flop is its own class.
struct FlopClasses {
  FlopClasses(uint64_t deck, bool suit_iso);
  std::vector<std::array<int, 3>> flops;
  std::vector<int> cls;                          // flop -> class
  std::vector<int> rep;                          // class -> representative flop (its first flop)
  std::vector<int> orbit;                        // class -> number of flops in it
  std::vector<std::array<uint8_t, kNumCards>> to_rep;  // flop -> card map sigma_F (identity without suit_iso)
  int num_classes() const { return static_cast<int>(rep.size()); }
};

// The suit permutations of a deck (identity first); throws unless the deck is
// its ranks times its suits. Each entry maps card -> card (52 entries).
std::vector<std::array<uint8_t, kNumCards>> deck_suit_permutations(uint64_t deck);

struct FullGameParams {
  int threads = 4;
  uint64_t deck = (1ull << 52) - 1;
  // DCFR weights of the whole game (preflop tree and every flop subgame).
  double alpha = 1.5, beta = 0.0, gamma = 2.0;
  bool reset_average_pow4 = false;
  bool suit_iso = true;
};

// Counterfactual values of both players at a flop subgame root, in 1326
// layout (the representative flop's own card labels): ev[q][h] = sum over
// compatible opponent hands o of reach_o(o) * u_q(h, o) under the subgame's
// profile, br[q][h] the same for q's best response to it. u is the SPEC
// utility relative to the subgame root.
struct SubgameValues {
  std::array<std::vector<double>, 2> ev, br;
};

class FullGameSolver {
 public:
  // root: a preflop state (empty board). The flop subgames use `abs` for flop,
  // turn and river. Memory: one flop Solver per (preflop leaf, flop class).
  FullGameSolver(const State& root, const Abstraction& abs, const std::array<std::vector<double>, 2>& ranges,
                 FullGameParams prm);
  // With build_subgames = false only the preflop part exists: the profile is
  // then evaluated from externally supplied subgame values (evaluate_with).
  FullGameSolver(const State& root, const Abstraction& abs, const std::array<std::vector<double>, 2>& ranges,
                 FullGameParams prm, bool build_subgames);

  void run(int iterations);
  int iteration() const { return t_; }
  // Exact EV and best responses of the average profile.
  EvalResult evaluate();
  // Per (leaf, class) values of the average profile's own flop subgames
  // (index leaf * num_classes() + class).
  std::vector<SubgameValues> subgame_values();
  // EV and best responses of the profile made of this solver's preflop average
  // strategy and, below each preflop leaf and flop, the subgame profiles whose
  // root values are `values` (index leaf * num_classes() + class, computed for
  // the reaches leaf_ranges() returns).
  EvalResult evaluate_with(const std::vector<SubgameValues>& values) const;
  // Continuation budget of the average profile (Solver::continuation_budget
  // definitions, all relative to the preflop root pot): flop (preflop
  // leaves), turn and river (summed over every flop subgame).
  std::vector<ContinuationBudget> continuation_budget();

  // Preflop part.
  const Tree& preflop_tree() const { return *pre_; }
  const Abstraction& abstraction() const { return abs_; }  // of the flop subgames (flop, turn, river)
  const FullGameParams& params() const { return prm_; }
  const std::vector<int>& leaves() const { return leaves_; }  // preflop leaf nodes (flop starts)
  const FlopClasses& flop_classes() const { return flops_; }
  int num_classes() const { return flops_.num_classes(); }
  // State at the start of the flop below preflop leaf `leaf` (index into
  // leaves()), on `board`.
  State flop_state(int leaf, const std::vector<int>& board) const;
  // Average preflop strategy at a decision node, [action][1326] (averaged
  // over suit classes of hands with suit_iso).
  std::vector<float> preflop_strategy(int node) const;
  // Replace the preflop average strategy at a node ([action][1326]); used to
  // evaluate a stored profile.
  void set_preflop_strategy(int node, const float* probs1326);
  // Both players' reaches at a preflop leaf under the average profile,
  // restricted to hands that avoid the class representative flop (1326
  // layout): the ranges a flop re-solve at that leaf starts from.
  std::array<std::vector<double>, 2> leaf_ranges(int leaf, int cls) const;
  // Joint probability of reaching (leaf, flop) under the average profile, for
  // one flop of class `cls` (chance and card removal included).
  double leaf_flop_probability(int leaf, int cls) const;
  // Player q's value of the game, sum_h r_q(h) cfv(h) / Z, from the preflop
  // average profile with the given counterfactual values at the preflop
  // leaves (leaf_cfv[leaf][h], local preflop hand order: hand_ids()); q plays
  // a best response in the preflop tree when `best`.
  double preflop_value(int q, bool best, const std::vector<std::vector<double>>& leaf_cfv) const;
  // Counterfactual values at every preflop leaf for player q from per-flop
  // values: sum over the flops F in `flops` (indices into flop_classes().flops,
  // repeats allowed) of scale * vals[leaf * C + cls(F)][sigma_F(h)], minus
  // added_q(leaf) * m(h) (m: the opponent's compatible mass at the leaf) when
  // `subtract_added`.
  std::vector<std::vector<double>> leaf_cfv(int q, const std::vector<const std::vector<double>*>& vals,
                                            const std::vector<int>& flops, double scale, bool subtract_added) const;
  // Preflop hands (1326 ids) of the deck, the solver's local order, and the
  // root ranges in that order.
  const std::vector<int>& hand_ids() const { return hand_id_; }
  const std::vector<double>& range(int q) const { return range_[q]; }
  // [leaf][h]: the opponent's compatible reach mass at each preflop leaf under
  // the average profile, m(h) = sum over hands o disjoint from h of r_o(o).
  std::vector<std::vector<double>> leaf_opp_mass(int q) const;
  // Flop sub-solver of (leaf, class) (build_subgames only).
  Solver& subgame(int leaf, int cls) { return *subs_[static_cast<size_t>(leaf) * num_classes() + cls].solver; }
  const Tree& subgame_tree(int leaf, int cls) const { return *subs_[static_cast<size_t>(leaf) * num_classes() + cls].tree; }
  // Strategy of the evaluated profile at a flop-subgame decision node for an
  // actual flop (any flop, mapped to its class), [action][1326] in the flop's
  // own card labels; `dealt` = turn / river cards after the flop.
  std::vector<float> flop_strategy(int leaf, const std::array<int, 3>& flop, int sub_node,
                                   const std::vector<int>& dealt) const;
  size_t storage_bytes() const;
  double weight_per_flop() const { return w_flop_; }
  double z() const { return z_; }
  double root_pot() const { return pre_->node(0).pot; }

 private:
  struct Sub {
    std::unique_ptr<Tree> tree;
    std::unique_ptr<Solver> solver;
    std::vector<int> local;  // 1326 -> the sub-solver's local index, or -1
  };
  void init(const std::array<std::vector<double>, 2>& ranges, bool build_subgames);
  void strategy(int node, bool average, std::vector<double>* sigma) const;  // [A][n]
  void forward(int node, const double* r0, const double* r1, bool average,
               std::vector<std::array<std::vector<double>, 2>>* leaf_reach) const;
  // Preflop pass for player p: CFR update (update = true, current strategies)
  // or evaluation with the average strategies (best response when best).
  void pass(int node, int p, const double* rp, const double* ro, double* out, bool update, bool best,
            const std::vector<std::vector<double>>& leaf_cfv);
  double compat(const double* ro, int h, double tot, const double* cs) const;
  void sub_reach(int leaf, int cls, const std::vector<std::array<std::vector<double>, 2>>& reach) const;
  void symmetrize(std::vector<double>* v, int rows) const;  // average over hand suit classes

  State root_;
  Abstraction abs_;
  FullGameParams prm_;
  std::unique_ptr<Tree> pre_;
  FlopClasses flops_;
  int n_ = 0, deck_n_ = 0;
  std::vector<int> hand_id_, local_of_;       // local -> 1326, 1326 -> local (-1)
  std::vector<std::array<int, 2>> hc_;
  std::array<std::vector<double>, 2> range_;
  std::vector<int> leaves_, leaf_slot_;       // leaf nodes; node -> leaf index (-1)
  std::vector<std::vector<double>> regret_, ssum_;  // per preflop decision storage index, [A][n]
  std::vector<double> equity_;                 // [n][n]: row hand's all-in equity vs column hand
  std::vector<std::vector<int>> orbits_;       // suit classes of preflop hands (suit_iso)
  std::vector<std::vector<int>> flop_hand_;    // flop -> [n]: rep-frame 1326 id of hand h, or -1
  std::vector<Sub> subs_;
  std::vector<std::array<std::vector<double>, 2>> avg_reach_;  // leaf reaches under the average profile
  double w_flop_ = 0, z_ = 0;
  int t_ = 0, k_[2] = {0, 0};
  double dpos_ = 0, dneg_ = 0, dstrat_ = 0;
};

// Pair mass sum r0(a) r1(b) over disjoint hands (1326 layout).
double pair_mass(const std::array<std::vector<double>, 2>& r);

// Flop re-solve of the assembly (nlhe_fullgame "resolve"): the subgame at (leaf, class) is solved afresh from the
// reaches g's preflop average profile implies there (g.leaf_ranges), as the exact product solves a flop (product
// parameters, certified_solve with the product's flop check schedule, stopped at the first certificate below
// target_pct or at max_iterations). Its root values, fed to g.evaluate_with, evaluate the assembled profile.
// Ranges (results/2026-09-24_p16_preflop/AMENDMENT_review9.md; resolve_ranges): a player whose entering reach mass
// is at most kFallbackMass falls back to a uniform belief over the deck hands that avoid the flop (the rule and the
// threshold of dl.cpp next_street_node); the other keeps its entering reach. kFallback: a player falls back;
// kTwoSided: neither does; kSkipped: neither player reaches the subgame at all (both masses exactly 0), not solved:
// every counterfactual value in it is a sum over the opponent's zero reach, so its exact values are 0. Values: those
// of the re-solved profile against the entering reach (as dl.cpp's streamed best response), whatever ranges the
// re-solve was given.
enum class ResolveKind { kSkipped, kTwoSided, kFallback };
constexpr double kFallbackMass = 1e-12;

struct ResolveRanges {
  ResolveKind kind = ResolveKind::kSkipped;
  std::array<std::vector<double>, 2> entering;  // g.leaf_ranges(leaf, cls), 1326 layout
  std::array<std::vector<double>, 2> given;     // the re-solve's: entering, or the fallback where fell_back
  bool fell_back[2] = {false, false};
};

// Throws (naming the subgame) when neither player falls back but no pair of their hands is compatible (no rule).
ResolveRanges resolve_ranges(const FullGameSolver& g, int leaf, int cls, std::array<std::vector<double>, 2> entering);

struct SubgameResolve {
  ResolveRanges ranges;
  SubgameValues values;       // root values against the entering reach (evaluate_with input); all 0 when skipped
  double certified_pct = 0;   // last certificate, for the ranges the re-solve was given (0 when skipped)
  int iterations = 0;
  double solve_s = 0;
  std::unique_ptr<Tree> tree;  // the re-solve (resolve_subgame with keep_solver only)
  std::unique_ptr<Solver> solver;
};

// Errors (resolve_ranges, or a non-finite value in the solve) name the subgame.
SubgameResolve resolve_subgame(const FullGameSolver& g, int leaf, int cls, double target_pct, int max_iterations,
                               bool keep_solver = false);

// Sampled-flop statistical bound (SPEC "Sampled chance bound") on the
// exploitability of an assembled preflop profile, from exact per-flop best
// response values. The sample is a list of flops (indices into
// flop_classes().flops), e.g. drawn uniformly with replacement.
struct SampledBoundConfig {
  double delta = 0.05;  // one-sided; split evenly between the two players
  // "hoeffding" (range bound), "bernstein" (empirical Bernstein, Maurer &
  // Pontil 2009, Thm 4), "normal" (CLT approximation: not a finite-sample
  // bound, a diagnostic only) or "none" (the point estimate, no width).
  std::string inequality = "hoeffding";
  // "clairvoyant" (SPEC (a): the best response maximizes inside each sampled
  // flop) or "union" (SPEC (b): simultaneous bounds for every (preflop leaf,
  // hand) pair by a union bound, then backward induction over the preflop
  // tree with max over those bounds).
  std::string estimator = "union";
};

class SampledBound {
 public:
  // Precomputes, for every flop, each player's per-(leaf, hand) best-response
  // values and clairvoyant sample values (values: FullGameSolver::evaluate_with
  // input for the same profile).
  SampledBound(const FullGameSolver& g, const std::vector<SubgameValues>& values);
  // Upper bound on exploitability_pct from the flops in `sample`.
  double bound_pct(const std::vector<int>& sample, const SampledBoundConfig& cfg) const;

 private:
  const FullGameSolver& g_;
  // [q][flop][leaf * n + h]: nf * w * v_F(h), q's best-response counterfactual
  // value in flop F's subgame scaled so that its mean over flops is the exact
  // flop sum.
  std::array<std::vector<std::vector<double>>, 2> y_;
  std::array<std::vector<double>, 2> x_;             // [q][flop]: clairvoyant sample value
  std::array<std::vector<std::vector<double>>, 2> m_;  // [q][leaf][h]: opponent mass at the leaf
};

}  // namespace nlhe
