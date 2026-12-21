// Street-local exploitability e_SL (SPEC "Street-local exploitability (the gate metric; owner 2026-09-29)"):
// certified bounds from A-locked restricted solves (Solver::set_lock), the constrained best response BR^lambda,
// and the exchange-format profile import they read lambda from.
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "json.h"
#include "solver.h"
#include "tree.h"

namespace nlhe {

// A SPEC exchange-format profile (NAME.json + NAME.bin) in memory.
struct ExchangeProfile {
  struct Entry {
    int player = -1;
    std::vector<std::string> actions;
    size_t offset = 0;  // in floats
  };
  State root;
  Abstraction abs;
  std::array<std::vector<double>, 2> ranges;  // as written (6 significant digits by Solver::export_profile)
  Json ranges_json;                           // the "ranges" value as read (for config.h parse_ranges)
  std::unordered_map<std::string, Entry> nodes;
  // The strategy as played: the file's tables, except rows renormalized at import (read_exchange_profile).
  std::vector<float> data;
  // The file's tables as written, kept only when a row was renormalized (else empty: `data` is the file's): the
  // street digest that ties a profile to its product run (dl_digest / strategy_digest) is taken over these.
  std::vector<float> raw;
  int rows_renormalized = 0;           // hand rows renormalized at import
  double max_renormalized_dev = 0;     // largest |row sum - 1| among them (before renormalization)
  // The JSON's "scope": "" when the key is absent (not declared: a full nlhe_node export holds every decision node,
  // but write_street_profile's output and dl-mode exports are also current-street only without it, and fail late,
  // at import_profile's first missing key), or "current_street" (Solver::export_profile current_street_only,
  // nlhe_node export_street_only: the root street's decision nodes only; usable as lambda, refused as a completion
  // or reference by import_profile and sl_evaluate). A present key with any other value (or not a string) is
  // refused on read.
  std::string scope;
  // The JSON's "query_scope" (nlhe_node writes it into the exports of a query outside the gated scope,
  // query_contract.h), checked and re-emitted by query_scope_object; "" when absent. next_street copies it into each
  // written query's source as "parent_query_scope", so the hand-off query takes this query's stratum; the report lines
  // repeat it (contract-r9q).
  std::string query_scope;
  // [action][1326] table at `key` (as played; raw_table: as written), or nullptr when the key is absent.
  const float* table(const std::string& key) const;
  const float* raw_table(const std::string& key) const;
  const Entry* entry(const std::string& key) const;
};
// Row-sum tolerances (SPEC "Numerical convention"; review 15 item 7). The evaluator accepts a strategy row only when
// its probabilities are finite and >= 0 and |sum - 1| <= kSlRowSumTol (1e-6: float32 normalization rounding,
// (A + 1) 2^-24 <= 6e-7 for A <= 9 actions: the engine's own rows). read_exchange_profile renormalizes, in double,
// every row with kSlRowSumTol < |sum - 1| <= kSlRowRenormTol (the played strategy is the normalized row; the result,
// rounded to float, is within kSlRowSumTol) and keeps every other row bit for bit; rows off by more are left as
// written and refused where they are used on a hand the solver holds.
constexpr double kSlRowSumTol = 1e-6;
constexpr double kSlRowRenormTol = 1e-5;
// The played companion's tie to lambda (alignment review 17 item 2; SPEC "Gate inputs"): a contract_played completion
// follows lambda on the current street iff, for each evaluated player A, every probability of its lock-A tables is
// within kSlPlayedLambdaTol of lambda_A's (max |c - lambda| printed as lambda_max_abs_diff). The learned product's
// played profile (nlhe_node's plain-river assembly, export_assembled) stores the turn strategy as average sums and
// exports the re-normalized average, so its turn tables equal the returned strategy only up to float rounding (max
// |diff| 1.2e-7 in SL-T1+ and SL-F1); 1e-6 is float32 normalization rounding, as kSlRowSumTol.
constexpr double kSlPlayedLambdaTol = 1e-6;
// Reads PATH (PATH.json / PATH.bin; a .json or .bin suffix is accepted). Throws on a malformed file (including a
// range weight that is negative or not finite). Renormalizes rows as stated above. Probabilities are validated
// where they are used (lock_from_profile, import_profile, profile_node).
ExchangeProfile read_exchange_profile(const std::string& path);

// SHA-256 (FIPS 180-4) of a byte string, as 64 lowercase hex digits; sha256_file: of a file's bytes (throws when
// the file cannot be read).
std::string sha256_hex(const std::string& bytes);
std::string sha256_file(const std::string& path);

// Key of node `node` (dealt: chance cards after the tree root) in a profile whose history reaches the tree root
// by `prefix` (empty: the tree root is the profile root): "<board>|<prefix and history, space separated>".
std::string profile_key(const Tree& t, int node, const std::vector<int>& dealt, const std::string& prefix);

// The lock set: `player`'s decision nodes before the first chance node (the current street) in the subtree of
// `subtree` (0: the whole street of the tree root), in node order. nlhe_sl evaluates an internal node by
// re-rooting the tree there (profile_node) and locking that tree's whole street; the subtree form selects the
// same keys in the parent's tree and locks the same lambda (tested).
std::vector<int> lock_nodes(const Tree& t, int player, int subtree = 0);

// FNV-1a over float bits, the digest of dl.h strategy_digest.
uint64_t fnv_floats(uint64_t h, const float* x, size_t n);
constexpr uint64_t kFnvBasis = 1469598103934665603ull;

// Locks `nodes` in `s` from `prof` (keys with `prefix`). Checks that every key exists with the node's player and
// actions and that every table is a strategy on the solver's hands (kSlRowSumTol; else throws). supplied_digest: FNV over the supplied tables in node order; lock_digest: FNV over
// s.average_strategy() of the same nodes after locking, which at a locked node is rebuilt from the table the
// traversals read (the solver's hands; hands outside the solver, never traversed, from the stored copy);
// identical: every locked average equals its supplied table bit for bit (all 1326 hands).
struct LockReport {
  int player = -1, nodes = 0;
  uint64_t supplied_digest = 0, lock_digest = 0;
  bool identical = false;
};
LockReport lock_from_profile(Solver& s, const Tree& t, const ExchangeProfile& prof, const std::vector<int>& nodes,
                             int player, const std::string& prefix);

// FNV over the profile's tables as written (raw_table) of every decision node before the first chance node of `t`
// (both players), in node order: equals dl.h strategy_digest of the solver that exported the profile (nlhe_node
// digest=true: dl_digest in dl mode, strategy_digest in exact mode) when t is rooted at the profile root. Throws on
// a missing key.
uint64_t profile_street_digest(const Tree& t, const ExchangeProfile& prof, const std::string& prefix);

// Imports every decision node and deal of `t` from `prof` into `s` (Solver::set_average_strategy; the solver
// renormalizes the tables, within float rounding). deck: the solver's deck. Throws on a missing key, and on a
// table that is not a strategy on a hand the solver holds there (a probability that is negative or not finite,
// or a row sum off 1 by more than kSlRowSumTol), so every imported completion is a legal strategy (a U candidate
// in C_A, a B profile for L). A "current_street" profile (scope) is refused: it has no later-street tables.
void import_profile(Solver& s, const Tree& t, const ExchangeProfile& prof, const std::string& prefix, uint64_t deck);

// An internal node of a profile: the public state reached by `history` (SPEC history text, e.g. "x b300" or
// "x x /Qs b200") from the profile root, and both players' ranges there: `ranges` (at the profile root)
// multiplied by the profile's probabilities of the actions on the path, hands holding a dealt card removed. The
// path's tables are validated (as import_profile) on the hands the acting player holds with positive weight; a hand
// of weight 0 stays 0 (its row is never read).
struct ProfileNode {
  State state;
  std::array<std::vector<double>, 2> ranges;
  std::string prefix;  // the history, as a key prefix
};
ProfileNode profile_node(const ExchangeProfile& prof, const std::array<std::vector<double>, 2>& ranges,
                         const std::string& history);

// The evaluated profile's reach on the current street (the reach split and the node sampler below). For every node
// of `t` reached from its root without passing a chance node (the street's decision nodes and the street-end
// children: folds, showdowns, chance nodes, depth-limit leaves), in node order:
// - each player's reach r_q(n)[h] = ranges[q][h] x the product of the profile's probabilities lambda_q(a | h) of q's
//   actions a on the path (1326 layout; 0 for a hand holding a root-board card or a card outside `deck`; tables read
//   with keys `prefix` + history and validated as profile_node does, on the hands the actor holds with positive reach;
//   only reached hands are multiplied, so a hand of reach 0 stays 0 whatever its row holds);
// - the joint reach rho(n) = W(n) / W(root), W(n) = the sum over pairs (h0, h1) of hands sharing no card with each
//   other of r_0(n)[h0] r_1(n)[h1]: the probability that play under the profile reaches n (throws when W(root) = 0;
//   W(n) is exactly 0 when no such pair has nonzero reach on both sides: the pairs are counted);
// - each player's marginal reach m_q(n) = sum_h r_q(n)[h] / sum_h r_q(root)[h].
struct StreetReach {
  std::vector<int> nodes;  // those nodes, in node order
  std::vector<int> index;  // node id -> position in `nodes`, -1 elsewhere
  std::vector<double> joint;
  std::array<std::vector<double>, 2> marginal;
  std::array<std::vector<std::vector<double>>, 2> reach;  // [q][position][1326]
};
StreetReach street_reach(const Tree& t, const ExchangeProfile& prof, const std::string& prefix,
                         const std::array<std::vector<double>, 2>& ranges, uint64_t deck);

// The next street's roots below a profile's current street (nlhe_sl's next_street mode; the F3 panel's turn-root
// sample, results/2026-10-08_f3_panel, 2026-10-15): for every street-end chance node of `t` (rooted at the profile
// root) reached from the root without passing a chance node, in node order, and every deck card off the root board,
// ascending: the node history "<history> /<card>" (an nlhe_sl `node` value), whether the next street starts with a
// decision node there (false below an all-in: no next-street decision), both players' ranges there (street_reach's
// reach at the chance node with the hands holding the card zeroed: profile_node's ranges at that node, bit for bit on
// the hands valid there and 0 on the others, nlhe_test flopdl), their masses, the compatible pair mass W (pair_mass_1326) and its pair count, and (decision cells)
// the next street's root state (Tree::state_at; profile_node's state). keep_ranges false drops the ranges (the
// stats). Throws at a river root (no next street).
struct NextStreetCell {
  int chance_node = -1, card = -1;
  std::string history, node;
  bool decision = false;
  std::array<std::vector<double>, 2> ranges;
  double mass[2] = {0, 0}, pair_mass = 0;
  long pairs = 0;
  State state;
};
// a and b agree bit for bit on the hands valid on `board_mask` within `deck`, and b is 0 on every other hand.
bool same_on_valid(const std::array<std::vector<double>, 2>& a, const std::array<std::vector<double>, 2>& b,
                   uint64_t board_mask, uint64_t deck);
std::vector<NextStreetCell> next_street_cells(const Tree& t, const ExchangeProfile& prof,
                                              const std::array<std::vector<double>, 2>& ranges, uint64_t deck,
                                              bool keep_ranges);

// W(n) above from two 1326-layout weight vectors (hands that must not count already 0): the sum over pairs (h0, h1) of
// hands sharing no card of r0[h0] r1[h1], exactly 0 when no such pair has nonzero weight on both sides. When
// `num_pairs` is given it receives the number of those pairs (the guard's count; exposed for nlhe_test).
double pair_mass_1326(const std::vector<double>& r0, const std::vector<double>& r1, long* num_pairs = nullptr);

// Reach split of one lock's best response (research round 5 (b); SPEC "Street-local exploitability", "Reach split"):
// does the best counter-strategy gain on lines the evaluated profile (almost) never plays? Lock A, x_A the restricted
// solve's profile at its last checkpoint (A's street = lambda_A), B = 1 - A, beta = B's best response to x_A. The
// gain G_A = BR_B(x_A) - V_B(x_A, lambda_B o beta), where lambda_B o beta plays the evaluated profile's B strategy
// lambda_B on the current street and beta after it, is the part of the best response's value that B earns by
// deviating from lambda_B on this street. It telescopes exactly into terms, one per B decision node n of the street
// and B hand b, that are non-negative up to row-sum rounding (a lambda_B row summing to 1 + delta, |delta| <=
// kSlRowSumTol, can make its term as low as -|delta| r_B(n)[b] |F(n, b)| / Z; SPEC "Reach split"):
//   term(n, b) = r_B(n)[b] (F(n, b) - sum_a lambda_B(a | n, b) F(n.a, b)) / Z,
// with F(n.a, b) the counterfactual value of child n.a with B best-responding below it (Solver::br_value_children),
// F(n, b) = max_a F(n.a, b), r_B(n) B's street reach under lambda_B from the solver's root range (StreetReach), and
// Z the compatible pair mass at the root (the normalizer of every best-response value). Each term is credited to the
// line the best response takes, the child n.a* (a* the first maximizing action); low_gain[i] sums the terms whose
// line has joint reach rho(n.a*) < thresholds[i] under the evaluated profile (lambda_0, lambda_1). `baseline` is
// V_B(x_A, lambda_B o beta) computed independently (B's street also locked at lambda_B, Solver::br_value), so
// gain - (br - baseline) checks the telescoping; it is float rounding only. What G_A leaves out: the value B gains by
// deviating on later streets only (after following lambda_B through this street), which is located at street-end
// lines and is not split.
struct SLReachSplit {
  bool computed = false;
  int iteration = 0;                     // the restricted-solve iterate (0 at a river node: x_A = lambda_A)
  double br = 0, baseline = 0, gain = 0;  // chips
  std::vector<double> low_gain;           // chips, per SLOptions::reach_split_thresholds
};

// Pre-registered reach-weighted sample of gated internal nodes (owner 2026-09-29, "Roots + sampled internal"; SPEC
// "Which nodes are gated"). Candidates: the decision nodes of the current street other than the root. Eligible: both
// players' marginal reach m_q(n) > epsilon and joint reach rho(n) > 0 under the evaluated profile (StreetReach at
// the query's ranges). Draw: k nodes without replacement with probability proportional to rho (Efraimidis and
// Spirakis 2006): u(n) = (the first 16 hex digits of sha256(seed + "|" + key(n)) read as an integer, + 0.5) / 2^64,
// key(n) = the node's profile key "<board>|<prefix and history>", sort key ln(u(n)) / rho(n); the k largest sort
// keys are taken, in decreasing order (every eligible node when there are fewer than k). The sample depends only on
// the profile's street tables, the ranges, the seed, k and epsilon (not on node order).
struct SampledNode {
  int node = -1;
  std::string history;  // from the tree root (nlhe_sl `node`, after `prefix`)
  double joint = 0, marginal[2] = {0, 0}, u = 0, key = 0;
  int pot = 0;
};
struct NodeSample {
  int candidates = 0, eligible = 0;
  std::vector<SampledNode> nodes;
};
NodeSample sample_internal_nodes(const Tree& t, const StreetReach& sr, const std::string& prefix,
                                 const std::string& seed, int k, double epsilon);

// LT1's depth-limited strategy dumps (branch lt1: teh_panel save_strategy, localize.h append_dl_strategy): records of
// int32 iterations, int32 node count K, then per depth-0 decision node of the depth-limited tree in node order int32
// node, int32 actions A, float32 [A][1326] the average strategy (Solver::average_strategy), float32 [A][1326] its
// cumulative sums. Returns the average-strategy tables (node -> [A][1326]) of the first complete record with
// `iterations` (bit for bit what the dumped solver returned); throws when there is none or a record before it is
// malformed.
std::map<int, std::vector<float>> read_dl_strategy_dump(const std::string& path, int iterations);

// Writes PATH.json / PATH.bin in the exchange format (Solver::export_profile's layout) holding the current street
// only: the tables of every decision node of `t` before the first chance node, from `tables` (node -> [A][1326]),
// with `ranges` (17 significant digits) and t's root and abstraction. nlhe_sl evaluates such a profile like a
// depth-limited product's export. Throws when a node is missing or of another size.
void write_street_profile(const std::string& path, const Tree& t, const std::array<std::vector<double>, 2>& ranges,
                          const std::map<int, std::vector<float>>& tables);

struct SLOptions {
  int reference_iterations = 0;  // Zero uses the restricted solve cap.
  double reference_target_pct = 0.0;  // Zero disables early stopping of the unrestricted reference.
  bool paired_policy_losses = false;  // Measure literal profile EV with one seat replaced, and after re-solving.
  SolverParams params;  // restricted and reference solves (the tool sets the exact product's)
  int iterations = 800;
  int first_check = 50, check_every = 50;
  std::vector<int> players = {0, 1};  // locked players to evaluate (U and L need both)
  bool reference = false;             // unrestricted solve sigma^u: per-player intervals, Loss vs. Fixed GTO
  // Reuse (round 5): sigma^u read from a profile of this tree's root (keys without prefix; e.g. an earlier
  // reference_export) instead of solving it; implies the reference. reference_export: write the sigma^u used.
  const ExchangeProfile* reference_profile = nullptr;
  std::string reference_export;
  // Anytime stop of a lock's solve: once 100 g_A / P <= stop_gap_pct (0: run every iteration).
  double stop_gap_pct = 0;
  // Reach split (SLReachSplit) of each lock's best response at its last checkpoint, at these joint-reach
  // thresholds (round 5 registers 1e-3); empty: not computed.
  std::vector<double> reach_split_thresholds = {1e-3};
  // Graceful stop (SL-F0's compute cap): when this file exists at a checkpoint, the running solve ends there
  // (SLLock::stop "file"; its checkpoints stay valid witnesses, and its reach split is still computed at that last
  // checkpoint) and no further lock, completion or reference work starts (SLResult::stopped_by_file); the first
  // lock always runs to its first checkpoint, and a running reference solve also ends at its next checkpoint (its
  // bounds are still taken; reference_export is then not written). A stat error on the path counts as present
  // (logged). Empty: none.
  std::string stop_file;
  std::function<void(const std::string&)> log;  // progress lines (may be empty)
};

// One best-response checkpoint of a restricted (or reference) solve, chips. Restricted solve of lock A:
// br_free = BR_B(x_A) (B's exact best response to A's profile), br_lambda = BR_A^lambda(y_B) (A's constrained
// best response to B's profile). Reference solve: br_free = BR_1(sigma^u_0), br_lambda = BR_0(sigma^u_1).
struct SLCheck {
  int iteration = 0;
  double br_free = 0, br_lambda = 0;
  double seconds = 0;  // best-response wall seconds
};

// The declared numerical margin (SPEC "Numerical convention"): a verdict whose bound lies within it of the
// threshold is undetermined.
constexpr double kSlMarginChips = 1e-4;

struct SLLock {
  double resolved_ev = 0;  // EV of the locked seat in the final restricted average strategies.
  int player = -1;
  LockReport lock;
  std::vector<SLCheck> checks;
  double m = std::numeric_limits<double>::infinity();          // min BR_B over candidates (chips)
  std::string m_source;                                        // "it<N>" or a completion name
  double br_lambda = std::numeric_limits<double>::infinity();  // min BR_A^lambda over B profiles (chips)
  std::string br_lambda_source;
  double gap = 0;  // g_A = br_lambda - (P - m), chips
  double solve_s = 0, br_s = 0;  // restricted solve and checkpoint best responses (wall seconds)
  double split_s = 0;            // the reach split (SLReachSplit; wall seconds, not in br_s)
  // Process CPU seconds (getrusage RUSAGE_SELF, user + sys, all threads) over the same spans as solve_s and br_s
  // (the reach split is in neither).
  double solve_cpu_s = 0, br_cpu_s = 0;
  // Why the restricted solve stopped: "cap" (SLOptions::iterations reached), "gap" (the anytime stop:
  // 100 g_A / P <= stop_gap_pct at a checkpoint), "file" (SLOptions::stop_file present at a checkpoint), "river" (no
  // restricted solve: every A decision is locked). Checked in that order at each checkpoint.
  std::string stop;
  size_t storage_bytes = 0;
  SLReachSplit split;
};

// A supplied full profile (the product's own or played completion): its exact BRs with lock A's nodes held at
// lambda_A (br_free[A] = BR_B(lambda_A o c_A), br_lambda[A] = BR_A^lambda(c_B)), and its own e_full.
struct SLCandidate {
  std::string name;
  // Its class (nlhe_sl config): "own" (the product's own completion), "contract_played" (the played profile under
  // the contract: the parent within a solved street; for the learned TEH product since alignment review 17, plain
  // certified 0.05% river re-solves at the average strategy's ranges, nlhe_node's export_assembled),
  // "diagnostic_assembly" (any other assembly: a U witness, never the played number) or "other"; empty when
  // sl_evaluate is called directly.
  std::string cls;
  bool lambda_identical[2] = {false, false};  // c's lock-A tables equal lambda_A bit for bit
  double lambda_max_abs_diff[2] = {0, 0};     // max |c - lambda_A| over the lock-A tables (kSlPlayedLambdaTol)
  double br_free[2] = {0, 0}, br_lambda[2] = {0, 0};
  double br_full[2] = {0, 0};  // plain BR_q against c
  double e_full_pct = 0;
};

struct SLReference {
  double fixed_ev[2] = {0, 0};  // Reference continuation, with only the named seat's flop strategy replaced.
  double final_gap_pct = 0;
  std::vector<SLCheck> checks;
  double vstar_lo[2] = {0, 0}, vstar_hi[2] = {0, 0};  // bounds on v*_A (chips)
  double ev[2] = {0, 0};                              // EV of the final sigma^u
  double br_lambda[2] = {0, 0};                       // BR_A^lambda(sigma^u_B) at the final sigma^u
  int iterations = 0;
  double solve_s = 0;
  std::string source;  // "solve" or "profile"
};

struct SLResult {
  bool paired_policy_losses = false;
  bool river = false;
  bool stopped_by_file = false;  // SLOptions::stop_file seen: later locks, completions and the reference skipped
  double pot = 0, pot_start = 0;
  uint64_t street_digest = 0;  // profile_street_digest of lambda
  SLLock lock[2];
  bool evaluated[2] = {false, false};
  std::vector<SLCandidate> candidates;
  bool has_reference = false;
  SLReference ref;
  // Bounds (% of P): U >= e_SL >= L; gap_pct = 100 (g_0 + g_1) / (2P) >= U - e_SL.
  double U = 0, L = 0, gap_pct = 0;
  // Per-player loss bounds (chips), from the reference solve (else the loose [0, 2 P U / 100]).
  double loss_lo[2] = {0, 0}, loss_hi[2] = {0, 0};
  double lfg[2] = {0, 0};  // Loss vs. Fixed GTO (chips; needs the reference; can be negative)
  std::vector<double> reach_split_thresholds;  // SLOptions' (the locks' SLReachSplit::low_gain entries)
  // Row-sum term of the margin (review 15 item 7, derived; SPEC "Numerical convention"): accepted rows may sum to
  // 1 + delta_i with |delta_i| <= row_dev (the largest over lambda's, the completions' and the reference profile's
  // accepted rows, on hands the key's board does not block), and a value computed with them differs from the
  // normalized rows' by at most ((1 + row_dev)^row_depth - 1) payoff_bound chips, where row_depth is the most
  // decisions of one player on a root-to-leaf path and payoff_bound the largest pot in the tree (every payoff is
  // bounded by it). row_margin_chips is that bound; sl_margin_chips = kSlMarginChips + row_margin_chips.
  double row_dev = 0;
  int row_depth = 0;
  double payoff_bound = 0;
  double row_margin_chips = 0;
};

// Process CPU seconds so far: getrusage(RUSAGE_SELF) user + sys, summed over every thread of the process (live
// and exited; the calling thread's up to now, another running thread's as of its last scheduler tick).
// SLLock::solve_cpu_s / br_cpu_s are its differences over the solve and best-response spans.
double process_cpu_s();

// Evaluates e_SL at the root of `t` (full depth) with ranges `ranges`, lambda from `lambda` (keys with
// `prefix`), and optional completion candidates (name, full profile) with the same prefix.
SLResult sl_evaluate(const Tree& t, const std::array<std::vector<double>, 2>& ranges, uint64_t deck,
                     const ExchangeProfile& lambda, const std::string& prefix,
                     const std::vector<std::pair<std::string, const ExchangeProfile*>>& completions,
                     const SLOptions& opt);

// Interval decision (SPEC "Interval decisions"; review 15 item 4): a quantity known only to lie in [L, U] is
// "above" a threshold t iff L - margin >= t, "below" iff U + margin < t, else "undetermined". Never decided from U
// (or L) alone. tools/sl/interval.py is the same rule for analysis scripts.
std::string sl_interval_decision(double L, double U, double margin, double threshold);

// The margin (chips): the declared engine margin kSlMarginChips plus the derived row-sum term r.row_margin_chips;
// in % of P_n: 100 sl_margin_chips / P (every U / L endpoint: a mean of two BR values over 2P).
double sl_margin_chips(const SLResult& r);
double sl_margin_pct(const SLResult& r);
// The derived row-sum term alone (chips) for tree t and a row deviation row_dev: ((1 + row_dev)^row_depth - 1) times
// the largest pot in t, the formula of SLResult::row_margin_chips (used by lrebel_eval.h law_river_margin_pct).
double sl_row_margin_chips(const Tree& t, double row_dev);
// The printed bounds, padded outward (review 15 item 7): U + margin rounded up and max(0, L - margin) rounded down,
// to 4 decimals (% of P_n). The label prints the padded U. sl_json pads the street-start numbers the same way and
// the per-player bounds by twice the margin in chips (each endpoint is the difference of two values).
double sl_U_padded(const SLResult& r);
double sl_L_padded(const SLResult& r);

// Verdict at a threshold (% of P_n): sl_interval_decision with the margin m = sl_margin_pct(r): "PASS"
// (below: U + m < threshold), "FAIL" (above: L - m >= threshold), else "UNDETERMINED"; "UNDETERMINED (one lock)"
// when only one player's lock was evaluated.
std::string sl_verdict(const SLResult& r, double threshold_pct);

// The reach split pooled over both locks at thresholds[i]: (low_gain_0 + low_gain_1) / (G_0 + G_1), or NaN when
// the split was not computed for both locks or G_0 + G_1 <= 1e-9 P (no deviation gain to split).
double sl_pooled_share(const SLResult& r, size_t i);

// Report options: verdict thresholds (the hard gate is the 0.5% per-node ceiling), aims (GTO Wizard-comparable
// accuracy, ~0.1%: an aim, compared but never a verdict), the precision budget of the gap (design 1.5: the parity
// tier needs 100 (g_0 + g_1) / (2P) <= 0.02-0.04 pp) and the menu's name for the label.
struct SLReportOptions {
  std::vector<double> thresholds = {0.5};
  std::vector<double> aims = {0.12};
  double gap_budget_pct = 0.04;
  std::string menu = "menu M";
};

// The report label (SPEC): "e_SL <= x% of P_n (street-local, GTO Wizard-style ...; within <menu>; ...)".
std::string sl_label(const SLResult& r, int street, const std::string& menu);

// One-line JSON report of r (every field of SLResult; verdicts; aim comparisons; the gap budget). Flop nodes (the
// GTO Wizard metric only: the lead's reading of owner Q4, pending the owner's correction): the per-player numbers
// are the loose bound, labelled, and any reference-solve extras (intervals, Loss vs. Fixed GTO) are printed only
// under "flop_diagnostic_reference", marked as not reported for flop nodes.
std::string sl_json(const SLResult& r, int street, const SLReportOptions& ro);

// The nlhe_sl tool (sl_main.cpp documents the config keys): reads the config, evaluates and returns the JSON
// report line, with provenance (evaluator build, the sha256 of `binary_path` and of every input file), the
// strategy source, the gate-input fingerprint, `evaluable` (a certified [L, U] for the evaluated (game, strategy)
// pair: both locks) and, separately, `gate_eligible` (review 15 item 5, rewritten by alignment review 17 item 2:
// evaluable, the query's exact ranges, a named menu, a non-diagnostic strategy source, lambda_profile only at a
// declared re-solve point, provenance matched against the registered product run's files (registration, frozen
// binary and build, product_tree, net, settings, the rebuild receipt, the node's one gate row, node config:
// sl_main.cpp), the parent's root street digest equal to the run's, and on turn and river nodes a contract_played
// companion that follows lambda within kSlPlayedLambdaTol), each with its reasons. Provenance mismatches refuse;
// outcomes never do: a deadline-cut or uncertified product run is evaluated as returned (the matched row's outcomes
// are printed as `registered_row`). At a declared re-solve point `river_by_construction` cross-checks the matched river
// row's own certificate against the node (root, deck, normalized ranges) and the measured U, which governs. Throws on
// a configuration or input error.
std::string sl_run_config(const Json& cfg, const std::string& binary_path);

// nlhe_sl's other modes (sl_main.cpp documents their keys). sl_sample_config: the pre-registered internal-node sample
// of a profile (config key "sample"; sample_internal_nodes), one JSON line. sl_convert_config: an LT1 depth-limited
// strategy dump to a street-only exchange profile (config key "convert_dl_strategy"), one JSON line with its street
// digest; OUT is written under temporary names and renamed after every check, so a refused conversion leaves it as it
// was; the old OUT.json is removed first and the new one renamed last, so an interrupted publish leaves OUT without a
// .json (unreadable), never a mixed pair.
std::string sl_sample_config(const Json& cfg, const std::string& binary_path);
std::string sl_convert_config(const Json& cfg);
// sl_next_street_config (config key "next_street"; next_street_cells): without "nodes", DIR/stats.jsonl (one line per
// cell); with "nodes", one nlhe_node config per listed next-street root (DIR/next_K.json: root, abstraction, the
// parent-implied ranges at 17 significant digits: profile_node's on the hands valid there, 0 elsewhere, checked
// equal to the cell's bit for bit). One JSON
// line (the counts, the root's masses and pair mass, the street digest, provenance).
std::string sl_next_street_config(const Json& cfg, const std::string& binary_path);

}  // namespace nlhe
