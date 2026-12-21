// Depth-limited solving helpers: exact oracle leaf values and assembly of a
// depth-limited street solution plus next-street re-solves into a full-depth
// profile for exact best response.
#pragma once
#include <array>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "eqmatrix.h"
#include "json.h"
#include "solver.h"

namespace nlhe {

struct OracleOptions {
  Abstraction abs;
  uint64_t deck = (1ull << 52) - 1;
  int iterations = 200;  // CFR iterations of each leaf solve
  // false: values of the converged profile for hands the player holds, and
  // best-response values for hands with zero own reach (the two players'
  // weighted values sum to the pot); true: best-response values for all.
  bool best_response_values = false;
  int threads = 4;        // leaves solved in parallel
  // false (default): each leaf is solved over every deck hand that avoids the board (keep_all_hands). true (branch
  // probe-v2-oracle, 2026-10-16; nlhe_node flop_oracle_hands "node"): over the caller's hand list only
  // (SolverParams::hand_list = hand_ids): hands outside it have no reach, so the listed hands' values are the
  // all-hands solve's up to summation order (nlhe_test flopdl: test_flopdl_oracle_hands). A leaf where a player has no
  // reach keeps the uniform fallback over every deck hand, so it is solved over all hands as before (counted:
  // OracleLeaf::fallback_solves).
  bool node_hands = false;
  // false (default): the leaves of a call are solved in parallel, `threads` at a time, each solve on one thread.
  // true (branch probe-oracle3, 2026-10-21; nlhe_node flop_oracle_parallel "solve"): the leaves one at a time, each
  // solve on `threads` threads (SolverParams::threads; its river jobs keep their reduction order). One leaf in memory
  // at a time, and a call's wall is the leaves' sum over `threads` instead of its slowest leaf on one thread.
  bool sequential_leaves = false;
  // Error injection for tolerance experiments (chips = sigma * scale):
  double noise_sigma = 0.0;  // iid Gaussian per hand and query, in units of `noise_scale`
  double bias_sigma = 0.0;   // fixed per (leaf, hand) offset, in units of `noise_scale`
  double noise_scale = 1.0;  // e.g. the root pot (ignored when noise_leaf_pot)
  bool noise_leaf_pot = false;  // scale noise by each leaf's pot instead
  uint64_t seed = 1;
};

// Appends leaf queries (public state, both reaches, both exact values) to a
// binary file. Record layout (little-endian): int32 board[5] (-1 padded),
// int32 pot, int32 stack[2], float32 r0[m], r1[m], v0[m], v1[m], where m
// and the hand order come from the header line: JSON {"hands": [...]}.
// Reaches are raw (unnormalized); values are chips per SPEC utilities
// relative to the leaf, averaged over the opponent's compatible range.
class LeafRecorder {
 public:
  LeafRecorder(const std::string& path, std::vector<int> deck_hands, double prob, uint64_t seed);
  ~LeafRecorder();
  void record(const LeafItem& it, const std::vector<int>& local_ids, const std::vector<float>& v0,
              const std::vector<float>& v1);
  long written() const { return written_; }
  // Pushes the buffered records to the file (nlhe_lrebel's oracle_record calls it after every leaf call, so a job
  // killed between calls leaves every finished call's records on disk; probe-turn-instab, 2026-10-23).
  void flush() { std::fflush(f_); }

 private:
  FILE* f_ = nullptr;
  std::vector<int> deck_hands_, pos_;  // pos_: 1326 -> position in deck_hands or -1
  double prob_;
  std::mt19937_64 rng_;
  long written_ = 0;
};

// Answers leaf calls from a LeafRecorder file (nlhe_node flop_oracle_replay; probe-instab, 2026-10-22): call by call,
// the call's items are matched against the file's next records (board, pot, stacks and both reaches, bit for bit, in
// the file's hand order, which must equal `hand_ids`) and receive the recorded values, so a solve that recorded its
// oracle calls is re-run bit for bit without them (e.g. with snapshots at other iterations). A mismatch throws: the
// replayed solve is then not the recorded one. A call whose items are not all in the file (the file ended, or was cut
// inside a call or a record) goes, with every later call, to `live` when it is set, and throws otherwise. `rec`, when
// set, receives the replayed items too (the live leaf records its own), so a replay continued live writes a complete
// record of the new solve. Its path must differ from the replayed file's.
class LeafReplay {
 public:
  LeafReplay(const std::string& path, const std::vector<int>& hand_ids, LeafBatchFn live, LeafRecorder* rec);
  ~LeafReplay();
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  long calls() const { return replayed_calls_ + live_calls_; }
  long replayed_calls() const { return replayed_calls_; }
  long replayed_records() const { return next_; }
  long live_calls() const { return live_calls_; }
  long file_records() const { return file_records_; }  // complete records in the file
  // {"path", "file_records", "replayed_calls", "replayed_records", "live_calls", "live"}
  std::string json() const;

 private:
  std::string path_;
  FILE* f_ = nullptr;
  std::vector<int> ids_;
  LeafBatchFn live_;
  LeafRecorder* rec_ = nullptr;
  long start_ = 0, file_records_ = 0, next_ = 0, replayed_calls_ = 0, live_calls_ = 0;
  bool exhausted_ = false;
  std::vector<float> buf_;
};

// One LeafRecorder record as read back: head = board[5] (-1 padded), pot,
// stack[2]; r = both reaches in the file's hand order (the values are skipped).
struct LeafRecord {
  int32_t head[8];
  std::vector<float> r[2];
};

// The compatible pairs of two beliefs (1326 layout): the number of pairs (h0, h1) of disjoint live hands (both cards
// in `deck`, none in `dead`) with r0(h0) > 0 and r1(h1) > 0, counted exactly (inclusion-exclusion over cards, in
// integers). 0 means no deal of both hands is possible: a probability-zero subgame (river_gen's zero-joint jobs).
long live_compatible_pairs(const std::vector<double>& r0, const std::vector<double>& r1, uint64_t dead, uint64_t deck);

// Reads a LeafRecorder file: checks the header, sets *hands to its hand list
// (or, if *hands is already set, requires the same list: "mixed decks"), skips
// *skip records (decremented by the records skipped here) and returns up to
// *left complete records (decremented by the records read). It seeks past the
// skipped records, so a chunk of a large file costs only the chunk's memory.
std::vector<LeafRecord> read_leaf_records(const std::string& path, std::vector<int>* hands, long* skip,
                                          long* left);

// Belief sampling for training data (teh_gen label_pow): the probability of
// recording a state seen at solver iteration (or checkpoint) t of T is
// label_prob x (t / T)^pow, clamped to [0, 1]; pow 0 is label_prob itself, and
// pow 2 samples the iterates in proportion to t^2 (weighted towards the
// beliefs the search converges to).
double belief_pick_prob(double label_prob, int t, int T, double pow);

// Final-average beliefs (teh_gen record_final): records, with zero values,
// both players' reaches under the solver's average strategy at every turn-end
// public state of `tree` (its depth-limit leaves, and every chance node that
// deals the next street with no card dealt before it), in node order.
// Board: root.board; pot and stacks: the node's. Returns the records written.
long record_final_beliefs(const Tree& tree, const Solver& solver, const State& root, LeafRecorder* rec);

// probe-foa (branch probe-foa, 2026-11-11; results/2026-11-11_probe_foa): one leaf solve of OracleLeaf kept after its
// call (OracleLeaf::set_keep): the chance-root tree of the next street(s) and its solver, i.e. both players' complete
// behavioural continuation policies (the average strategies at every decision node and deal, through the river),
// after freeze_unreached_br for both players (a hand with zero own reach at the leaf keeps the best response it had
// against the other player's average there). `reach` holds the leaf's raw reaches at the solve (the item's, in the
// caller's hand order), `fallback` whether a player had no reach (the uniform belief), frozen[q] the hands overwritten.
struct KeptLeaf {
  int node = -1;
  std::vector<int> board;
  int pot = 0;
  int stack[2] = {0, 0};
  std::unique_ptr<Tree> tree;      // declared before the solver: destroyed after it
  std::unique_ptr<Solver> solver;
  std::array<std::vector<float>, 2> reach;
  bool fallback = false;
  bool inner_threads = false;      // the solver runs its own threads (OracleOptions::sequential_leaves)
  int frozen[2] = {0, 0};
};

// The kept continuation's values at another leaf belief (probe-foa's frozen leaf): both players' policy_values of the
// kept solver with the item's reaches as its root reaches (caller hand order -> the solver's local hands; a hand the
// solver does not hold gets no reach; a player without reach on the item gets the uniform belief over the solver's
// hands, OracleLeaf's convention, which the caller multiplies by zero), written in the caller's hand order as floats
// (one rounding of the double value), exactly as OracleLeaf writes root_values. The item's node, board, pot and stacks
// must be the kept leaf's. Not thread safe on one KeptLeaf (it sets the solver's root reach).
void kept_leaf_values(KeptLeaf& k, const LeafItem& it, const std::vector<int>& hand_ids, std::vector<float>* v0,
                      std::vector<float>* v1);
// The same pass in unnormalized form, for the identities: q_p(h) = value_p(h) x m_p(h) (chips x the opponent's
// compatible reach mass, double), the mass m_p(h) and the joint compatible mass sum_h r_p(h) m_p(h), both players,
// caller hand order; and the best-response values against the kept opponent at the same reaches (root_values(p, true))
// in the same form, so gain_p = sum_h r_p(h) (qbr_p(h) - q_p(h)) >= 0 is p's best-response gain against the kept
// opponent continuation (chips x mass). With `best` false the qbr arrays are left empty.
struct KeptEval {
  std::array<std::vector<double>, 2> q, qbr, m;
  double joint = 0;
  double gain[2] = {0, 0};
};
KeptEval kept_leaf_eval(KeptLeaf& k, const LeafItem& it, const std::vector<int>& hand_ids, bool best);

// Builds a LeafBatchFn that solves every leaf's next street exactly (a
// chance-root tree over all next-street cards) from the leaf beliefs.
class OracleLeaf {
 public:
  OracleLeaf(OracleOptions opt, std::vector<int> hand_ids);
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);
  long calls() const { return calls_; }
  long solves() const { return solves_; }                   // leaf solves so far
  long fallback_solves() const { return fallback_solves_; }  // of them: a player without reach (all hands kept)
  void set_recorder(LeafRecorder* r) { recorder_ = r; }
  // probe-foa: keep every leaf solve of the next calls (KeptLeaf, after freeze_unreached_br of both players), one per
  // item in item order, until take_kept() moves them out (a call replaces what was not taken). The returned values are
  // computed exactly as without keep (root_values before the freeze) and bit for bit the same; off by default.
  // Refused with noise or bias injection.
  void set_keep(bool on) { keep_ = on; }
  std::vector<KeptLeaf> take_kept() { return std::move(kept_); }

 private:
  LeafRecorder* recorder_ = nullptr;
  OracleOptions opt_;
  std::vector<int> hand_ids_;
  std::mt19937_64 rng_;
  std::unordered_map<long, std::vector<float>> bias_;
  long calls_ = 0, solves_ = 0, fallback_solves_ = 0;
  bool keep_ = false;
  std::vector<KeptLeaf> kept_;
};

// Check-down leaf values, a stand-in leaf function (not a value net; e.g. to build a depth-limited profile whose
// evaluation cost is measured): V_q(h) = leaf pot x h's showdown share against q's opponent's leaf reach (compatible
// hands, every runout of the remaining board cards), as if both players checked to showdown; no chips are added after
// the leaf. Flop or turn boards (EquityMatrix); a hand with no compatible opponent mass gets pot / 2.
class EquityLeaf {
 public:
  EquityLeaf(const std::vector<int>& board, uint64_t deck, std::vector<int> solver_hand_ids, int threads);
  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);

 private:
  std::vector<int> board_;
  std::vector<std::array<int, 2>> hc_;  // solver local -> cards
  EquityMatrix eqm_;
};

class ValueMLP;

// Chance-averaged re-solve values at the depth-limit leaves of a turn root
// (AssembleOptions::leaf_values): leaf node -> per player, in 1326 layout,
// sum_c w_c(h) V_c(h) / sum_c w_c(h) over the river cards c. V_c is the root
// value of the re-solve under card c (Solver::root_values, chips): the
// re-solved profile's value for hands the player holds there and the
// best-response value for hands with zero own reach; for a player who never
// reaches (re-solved from the uniform fallback) best-response values for every
// hand. w_c(h) is RiverAvgLeaf's weight: the opponent's leaf reach compatible
// with h, c and the board (uniform over the solver's hands when the opponent
// never reaches the leaf). NaN where no card has compatible opponent mass.
using LeafValueMap = std::map<int, std::array<std::vector<double>, 2>>;

// Fixed-point anchoring (teh_panel anchor_arms): additive corrections to the
// net's leaf values, leaf node -> per player, in the depth-limited solver's
// hand order (chips).
using LeafCorrection = std::map<int, std::array<std::vector<float>, 2>>;

// The correction the next anchoring round solves with. `measured`: the leaf
// error at the last solution's final beliefs, chance-averaged re-solve value
// minus the net (NaN where there is no value); `used`: the correction that
// solution was computed with (empty: none, the unanchored base).
// Re-anchoring (cumulative false): lambda x measured, 0 where nothing was
// measured; with `only`, entries whose flag is 0 get 0. Cumulative (a damped
// fixed-point iteration, whose fixed point has leaf values net + used exact at
// the search's own final beliefs): used + lambda x (measured - used), `used`
// kept where nothing was measured; `only` must be null. The first cumulative
// correction (used empty) equals the re-anchoring one, and at lambda 1 both
// rules give `measured` where it was measured.
LeafCorrection anchor_correction(const LeafCorrection& measured, const LeafCorrection& used, double lambda,
                                 bool cumulative,
                                 const std::map<int, std::array<std::vector<uint8_t>, 2>>* only = nullptr);

// One re-solve of the assembly: which subgame, how hard it was to certify, and what it cost.
struct ResolveStat {
  int leaf = -1, card = -1;   // depth-limited leaf node and the dealt next-street card
  int iterations = 0;         // DCFR iterations until certified (or the cap; fixed-iteration re-solves: their count)
  double certified_pct = -1;  // exploitability at the last check, % of the subgame pot (-1: fixed-iteration re-solve)
  int decision_nodes = 0, hands = 0;
  bool fell_back[2] = {false, false};  // NextStreetNode::fell_back (a player who never reaches the leaf)
  // Wall and thread-CPU seconds of the whole job (tree, solver, solve, streamed-BR values, in-memory copy); the wall
  // seconds of the streamed-BR values (AssembleBR::kStreamed / kBoth) and of the copy into the in-memory profile
  // (kInMemory / kBoth) alone, 0 when not done. Each job runs on one thread.
  double seconds = 0, cpu_s = 0, br_values_s = 0, profile_copy_s = 0;
};

struct NextStreetNode;

// A next-street subgame's strategy supplied by the caller instead of a re-solve (AssembleOptions::river_supply; the
// L-rebel law, lrebel_eval.h): one [action][1326] table per decision node of the next-street tree (tree node order;
// other nodes empty), a strategy on every hand valid on its board, and the supplier's own solve diagnostics.
struct SuppliedStrategy {
  std::vector<std::vector<float>> tables;
  int uncertified = 0;  // the supplier's uncertified solves (added to AssembleResult::uncertified_resolves)
  double max_pct = 0;   // the largest certified exploitability among them (AssembleResult::max_resolve_pct)
};
using RiverSupplyFn =
    std::function<SuppliedStrategy(int leaf, int card, const NextStreetNode& ns, const Tree& next_street_tree)>;

// How assemble_and_evaluate computes the exact BR of the assembled profile.
// kInMemory: the full-depth profile is built in one Solver (every later-street slot for every hand) and evaluated.
// kStreamed: the profile is never built. Each re-solve returns both players' best-response root values for every
// hand valid on its board; they are averaged over the dealt card with RiverAvgLeaf's card-removal weights (as
// LeafValueMap), and the depth-limited street is best-responded with those leaf values. This is the same exact BR:
// a best response decomposes over public subgames given the opponent's reach entering them (the chance weight
// 1 / (cards left - 4) of every dealt card is recovered because sum_c m_c(h) = (cards left - 4) m(h)). Memory: one
// re-solve per thread. The result has br only (ev = 0).
// kBoth: both, from the same re-solves (AssembleResult::eval in memory, AssembleResult::streamed streamed).
enum class AssembleBR { kInMemory, kStreamed, kBoth };

struct AssembleOptions {
  // product_rivers: every next-street subgame is re-solved exactly as the
  // product solves that node when it is reached (nlhe_node exact mode:
  // product_target_pct certified stop, compact storage, node schedule).
  // Otherwise: fixed river_iterations of DCFR with gamma / reset_pow4 below.
  bool product_rivers = true;
  int river_iterations = 200;
  double gamma = 4.0;
  bool reset_pow4 = true;
  int threads = 4;
  bool verbose = false;
  // Diagnostic: when set, the river-start net is evaluated on every re-solved
  // river subgame's beliefs and compared with the exact re-solve's values
  // (turn roots only): the net's error on the beliefs the search visits.
  const ValueMLP* river_net = nullptr;
  // Diagnostic (fixed-point anchoring, turn roots only): when set, receives the
  // chance-averaged re-solve values at every leaf (LeafValueMap above).
  LeafValueMap* leaf_values = nullptr;
  // Diagnostic (trembling-hand refinement of the re-solves): each player's
  // re-solve reach is floored at river_range_floor x that player's mean reach
  // over the hands valid on the next-street board (0 = off). It changes only
  // the re-solved strategies; the assembled profile keeps the depth-limited
  // strategy's reaches.
  double river_range_floor = 0;
  // When set: one ResolveStat per re-solve, in job order (leaf-major, then card).
  std::vector<ResolveStat>* resolve_stats = nullptr;
  // When set: called with each re-solve's ResolveStat as soon as it finishes (serialized; completion order), e.g.
  // to log progress of a long assembly.
  std::function<void(const ResolveStat&)> on_resolve;
  // When set: the assembled full-depth profile is written there before it is evaluated
  // (Solver::export_profile, SPEC exchange format), for an independent best response (nlhe/ref). Needs the
  // in-memory profile (br kInMemory or kBoth).
  std::string export_path;
  // Written into that profile's JSON as extra top-level members (Solver::set_export_extra; nlhe_node's query_scope).
  std::string export_extra;
  AssembleBR br = AssembleBR::kInMemory;
  // L-rebel law evaluation (lrebel_eval.h; off when empty, the default): the strategy of the next-street subgame under
  // leaf `leaf` and card `card` is river_supply's, not a re-solve: it is set into a solver of that subgame holding
  // every hand valid on its board (keep_all_hands) at the NextStreetNode's ranges, and the assembly (in-memory
  // profile, streamed BR against the entering reach, leaf_values, export) proceeds exactly as for a re-solve. Called
  // from the parallel re-solve loop (one job per thread). Turn roots only; product_rivers, river_iterations, gamma
  // and reset_pow4 are then unused; river_range_floor must be 0 and river_net unset.
  RiverSupplyFn river_supply;
  // river_record (probe-wsfit, 2026-11-11; nlhe_node key river_record; turn roots only, not with river_supply): when
  // not empty, every re-solve's river-start belief and root values go to a LeafRecorder file at this path (the record
  // layout above; the hands are every hand of the deck, 1326 for a full deck), one record per re-solve in job order
  // (leaf-major in the assembly's leaf order, the depth-limited tree's leaf histories in string order, then card: the
  // order of AssembleOptions::resolve_stats): the 5-card board, the leaf's pot and stacks, the re-solve's ranges
  // (NextStreetNode::ranges: the leaf reach with card removal; a uniform belief over the hands valid on the board for
  // a player who fell back) and both players' root values in chips, as leaf_values takes them (Solver::root_values of
  // a solver holding every hand valid on the board, best_response_values = fell_back; 0 for a hand without a value).
  // A text file <path>.jobs.tsv names the records, one line each after a header: job, leaf node, river card,
  // fell_back0, fell_back1, leaf_mass0, leaf_mass1, hands, iterations, certified_pct. Beside them, <path>.leaves (the
  // same layout): one record per depth-limited leaf in the jobs' leaf order, the turn-end item as the solve's leaf
  // sees it (the 4-card board, the leaf's pot and stacks, both players' leaf reaches Solver::leaf_range) with the
  // chance-averaged re-solve values (chance_average, as leaf_values; 0 where a hand has none), named by
  // <path>.leaves.tsv (index, leaf). Written after every re-solve finished; output only: the assembly and its result
  // are unchanged.
  std::string river_record;
};

// FNV-1a over the float bits of the average strategy of every decision node before the first
// chance node, in node order: identifies a depth-limited street solution (same digest = same
// strategies bit for bit).
uint64_t strategy_digest(const Tree& t, const Solver& s);
inline std::string digest_hex(uint64_t d) {
  char b[17];
  std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(d));
  return b;
}

// Shadow averages of a depth-limited solve (probe-cfrvar, 2026-10-28; Solver::add_shadow_average; nlhe_node and
// nlhe_lrebel): the key shadow_averages [{"name": N, "gamma": g, "reset": 0 | 4}, ...], none when absent (and then
// nothing changes). Names are distinct, 1-32 characters of [A-Za-z0-9_]; gamma finite and >= 0 (default 2); reset 0
// (none, the default) or 4 (power-of-4 restarts). Output only: a shadow never changes the solve
// (Solver::add_shadow_average).
struct ShadowAverageSpec {
  std::string name;
  double gamma = 2;
  int reset = 0;
};
std::vector<ShadowAverageSpec> shadow_average_specs(const Json& cfg);
// Adds the specs' shadows to a fresh solver, shadow i = specs[i].
void add_shadow_averages(Solver* s, const std::vector<ShadowAverageSpec>& specs);
// Shadow i swapped in (Solver::swap_shadow): its strategy_digest, its export at `path` when not empty
// (Solver::export_profile with street_only), its leaf-game exploitability when `leaf_game_expl` (Solver::evaluate, % of
// the node pot: one leaf-function call at the shadow's beliefs), then swapped back. Returns {"iterations",
// "digest"[, "export"][, "leaf_game_expl_pct"]}.
std::string shadow_export_json(Solver& s, const Tree& t, int i, const std::string& path, bool street_only,
                               bool leaf_game_expl);
// {"name", "gamma", "reset"} of a spec, without the closing brace (callers append their own keys).
std::string shadow_spec_json_open(const ShadowAverageSpec& spec);

// The next-street subgame the product solves when play reaches depth-limited leaf `leaf` and
// chance deals `card`: its root state and both players' beliefs (the leaf reach with card
// removal). A player who never reaches the leaf gets a uniform belief over the hands valid on
// the new board (fell_back); range_floor is AssembleOptions::river_range_floor. leaf_mass is each
// player's reach mass at the leaf before card removal. Needs dl_solver.forward_reaches(true).
struct NextStreetNode {
  State state;
  std::array<std::vector<double>, 2> ranges;
  bool fell_back[2] = {false, false};
  double leaf_mass[2] = {0, 0};
  // The reach that actually enters the subgame: the leaf reach with card removal, before the uniform fallback and the
  // range floor. `ranges` differs from it where either applied (fell_back, range_floor > 0); a best response in the
  // assembled profile is against this reach, whatever the re-solve was given.
  std::array<std::vector<double>, 2> entering;
  double entering_mass[2] = {0, 0};
};
NextStreetNode next_street_node(const Tree& dl_tree, const Solver& dl_solver, const State& root, uint64_t deck,
                                int leaf, int card, double range_floor = 0);

struct AssembleResult {
  EvalResult eval;
  int resolves = 0;
  int zero_range_fallbacks = 0;
  uint64_t dl_digest = 0;        // strategy_digest of the depth-limited street solution assembled
  int uncertified_resolves = 0;  // product re-solves that hit the iteration cap above target
  double max_resolve_pct = 0;    // largest certified exploitability among product re-solves
  // River-net error vs the exact re-solves (AssembleOptions::river_net), in
  // leaf-pot units over reached hands, per river card (not the chance-averaged
  // turn-end value), at the final average leaf beliefs: weighted by own reach x
  // opponent reach mass at the leaf, and unweighted. DIAGNOSTIC ONLY (review 5):
  // on-policy, final beliefs only, excludes unreached hands; not a selection metric.
  double net_rmse_w = -1, net_rmse_u = -1;
  EvalResult streamed;  // AssembleBR::kBoth: the streamed exact BR (br only)
  // Wall seconds: the re-solve loop (incl. per-job streamed-BR values); the in-memory profile (Solver setup and
  // evaluation, export excluded); the streamed street-level BR (chance averaging and the depth-limited BR).
  double resolve_s = 0, inmemory_s = 0, streamed_s = 0;
  size_t inmemory_bytes = 0;  // Solver::storage_bytes of the in-memory profile (0 when streamed only)
};

// dl_tree/dl_solver: depth-limited street solution with depth-0 leaves.
// Re-solves the next street under every leaf and every chance card from the
// ranges implied by the depth-limited average strategy, then evaluates the
// assembled full-depth profile exactly (in memory or streamed: AssembleBR).
AssembleResult assemble_and_evaluate(const Tree& dl_tree, Solver& dl_solver, const State& root,
                                     const Abstraction& abs, const std::array<std::vector<double>, 2>& ranges,
                                     uint64_t deck, const AssembleOptions& opt);

}  // namespace nlhe
