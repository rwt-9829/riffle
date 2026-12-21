// fullcfr: full-depth CFR for a flop root on one CPU, with a card abstraction on the river, and an exact
// best-response evaluation of its output in the unabstracted game (nlhe/fullcfr/README.md).
//
// The game is the engine's (tree.h: the betting tree of the config's abstraction on every street). Flop and turn are
// solved per hand. On the river the hands of one board are grouped into CLASSES: hands with the same showdown
// strength and the same pair of blocker groups play one strategy, and the payoff between classes is computed in
// O(classes) with card removal factorised over the blocker groups. With `groups=0` every card is its own group, a
// class is one hand, and the river is the exact game (the same code path, O(hands) per node). With `groups=1` the
// groups are the ranks, plus one singleton group per card of a suit that has three or more cards on the board.
// The evaluator never uses the abstraction: it walks every runout per hand with exact card removal and lets the
// best responder choose per hand; only the evaluated player's strategy is read from the solver's tables.
//
// Hands live in a fixed grid: 91 rank pairs x 16 suit pairs (slot = pair * 16 + suit of the lower-rank card * 4 +
// suit of the higher-rank card; a pocket pair uses the 6 slots with the first suit below the second). On a board
// without three cards of one suit a class is a rank pair, so class sums, card removal and the lift of class values
// back to hands are block operations on the grid.
//
// Usage: fullcfr config.json [key=value ...]   (keys: see Opts below; config: root, abstraction, ranges as nlhe_solve)
#include <functional>
#include "simd.h"
#if defined(__aarch64__)
#ifndef _MM_FROUND_NO_EXC
#define _MM_FROUND_NO_EXC SIMDE_MM_FROUND_NO_EXC
#endif
static inline uint64_t __rdtsc() {
  uint64_t counter;
  asm volatile("mrs %0, cntvct_el0" : "=r"(counter));
  return counter;
}
#endif
static inline void flush_denormals() {
#if defined(__aarch64__)
  uint64_t fpcr;
  asm volatile("mrs %0, fpcr" : "=r"(fpcr));
  fpcr |= uint64_t(1) << 24;
  asm volatile("msr fpcr, %0" :: "r"(fpcr) : "memory");
#else
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
}
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "cards.h"
#include "eqmatrix.h"
#include "cli.h"
#include "config.h"
#include "json.h"
#include "tree.h"

using namespace nlhe;

namespace {

constexpr int NP = 91, NS = NP * 16;

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

float* alloc_f(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, std::max<size_t>(n, 16) * sizeof(float))) std::abort();
  std::memset(p, 0, std::max<size_t>(n, 16) * sizeof(float));
  return static_cast<float*>(p);
}

// Section timers (cycle counts per thread; printed with prof=1).
enum { kPre, kPrep, kTree, kLift, kTask, kNBatch, kNBlock, kNGen, kNSd, kNSkip, kSdAll, kGenAll, kRvFwd, kRvTerm, kRvBack, kProfN };
// Each worker writes these counters in every river pass.
alignas(128) uint64_t g_prof[64][(kProfN+15)&~15];
// The turn card that this thread is dealing (deal_turn): the usage tables are kept per dealt card and summed in the
// order of the cards, so that what the solve closes does not depend on the thread schedule.
thread_local int g_tcard = 0;
// Importance of river entries (prof=1): the opponent's reach mass times the chips at stake, relative to the root's;
// per thread, kind (0: river subtree, 1: showdown only), bucket = floor(-log10(importance)) capped at 15.
uint64_t g_impn[64][2][16];
double g_imps[64][2][16];
struct Tick {
  uint64_t* slot;
  uint64_t t0;
  explicit Tick(int k) : slot(&g_prof[omp_get_thread_num()][k]), t0(__rdtsc()) {}
  ~Tick() { *slot += __rdtsc() - t0; }
};

struct Arena {
  float* base = nullptr;
  size_t cap = 0, top = 0;
  void init(size_t n) {
    cap = n;
    void* p = nullptr;
    if (posix_memalign(&p, 64, n * sizeof(float))) std::abort();
    base = static_cast<float*>(p);
  }
  float* get(size_t n) {
    n = (n + 15) & ~size_t(15);
    if (top + n > cap) {
      std::fprintf(stderr, "arena overflow (%zu + %zu > %zu)\n", top, n, cap);
      std::abort();
    }
    float* p = base + top;
    top += n;
    return p;
  }
};
struct Mark {
  Arena& a;
  size_t s;
  explicit Mark(Arena& a_) : a(a_), s(a_.top) {}
  ~Mark() { a.top = s; }
};

struct Opts {
  int iters = 100;
  bool exact_ai = false, factor_ai = false, turn_center = false;
  std::string write_prior, prior, ip_features, save_unprojected;
  bool rich = true;
  // Keep own reach in the average even for lines the opponent never plays.
#ifdef REBEL_LEGACY_AVERAGES
  bool keep_average = false;
#else
  bool keep_average = true;
#endif
  double checkdown = 0;
  double river_rate = 0;
  int turn_baseline = 0;  // 1: use control variate. 2: measure its error against all turns.
  int kt = 49;               // turn cards per iteration
  double kr = 48, kf = 48;   // river units visited per dealt turn card and iteration (fractions allowed: 0.5 is one
                             // every other iteration): kr of the classes of same-rank rivers that cannot make a
                             // flush (13 or more: all), kf of the flush-making river cards (each is its own unit)
  double ttie = 0;           // >0: turn cards of one suit whose ranks are not on the flop, and whose every runout agrees
                             // to this share after the two turn ranks are swapped in every hand, are solved as one
                             // turn card: the member's ranges are relabelled into the owner's game, whose tables
                             // every member's visit trains
  int siso = 0;              // 1: exact suit symmetry. The suit permutations that keep the flop (as a set) and both
                             // ranges form a group; a turn card that is the image of a lower one is not dealt: its
                             // values are the lower card's with the hands permuted, and the flop's counterfactual
                             // values are averaged over each orbit of hands, so the flop strategy is exactly
                             // symmetric. Nothing changes on a flop without such a symmetry (three suits, no pair).
                             // 2: a check: the copies are dealt as well and the largest difference between a
                             // copy's own values and the permuted ones is printed (`siso_check`).
  int tmem = 0;              // ttie: >0: at most this many turn cards of a tied group are dealt per iteration (in
                             // turn, each with the weight of the ones left out); 0: all
  double galloc = 1;         // how visits are shared among tied units: a table with n member units gets a share
                             // proportional to n^galloc (1: every unit alike; 0: every table alike)
  int groups = 1;            // 0: exact river (a class is a hand); 1: rank groups + flush-suit singletons;
                             // 2: coarse buckets (nb per board, cut by strength; card removal by one mean rate)
  int nb = 30;               // groups=2: buckets per board
  // dsplit=2: the split only by a suit that had two cards on the TURN board (a flush draw that existed and missed);
  // a suit that got its second card on the river is not split. Boards are then built per (turn, river) order, and
  // same-rank rivers keep sharing one unit, so this costs about twice the plain model instead of five times.
  int dsplit = 0;            // groups=1: on a board without a flush suit, the cards of a suit with exactly two board
                             // cards (a flush draw that missed) get their own blocker groups, so classes are split
                             // by which hole cards are of such a suit (1: yes)
  int threads = 4;
  int eval_every = 0;        // 0: evaluate at the end only; <0: never
  bool batch = false;
  bool skip_locked_zero = false;
  bool transfer = false;
  int avg_river = 1;         // keep the river average strategy (needed by the evaluation of the whole profile)
  double alpha = 1.5, beta = 0.0, gamma = 2.0;
  double gamma_t = -1, gamma_r = -1;   // >= 0: the weight exponent of the turn / river averages (default: gamma)
  uint64_t seed = 1;
  double time_s = 0;         // >0: stop the solve after this many seconds (checked between iterations)
  int own_weight = 1;        // class regrets weighted by the own reach (1) or by the prior (0)
  int fast = 1;              // 0: every river through the per-slot path (a check of the block path)
  int lock = -1;             // 0 / 1: that player's flop strategy is fixed to the loaded one (the lock game);
                             // 3: both players' flop strategies are fixed, the turn and the river are solved for
                             // them (the assembled profile: flop as loaded, later streets solved again)
  int half = 0;              // 1: the river tables are stored in half precision (16 bits) with one scale per node, in
                             // half the memory (for large lock-game solves; about three digits per entry)
  int avgp = -1;             // 0 / 1: only that player's turn and river averages are kept (the judge's upper bound
                             // needs the locked player's only; the other player's tables are never touched, so
                             // they take no memory), and only the other player's best response is evaluated
  double rtmax = 1, ttmax = 1;  // a further condition on a tie (rtie / ttie): NO class may move by more than this
                             // share of the opponent's classes in the showdown order (1: no condition). The mean
                             // shift that rtie / ttie look at lets through ties in which one class goes from the top
                             // to the bottom (a straight that exists for one river rank and not for the other).
  double rtie = 0;           // >0: river units of one turn card whose showdown order agrees to this share (e.g. 0.99)
                             // after the two river ranks are swapped in every hand share one set of tables
  int trainsub = 0;          // diagnostic: 1: every river unit is evaluated every iteration (no sampling error in
                             // the values) but only the sampled ones (kr, kf) update their regrets
  std::vector<double> gammas;  // extra flop averages kept beside gamma's (gamma only weights the average, so one
                               // run gives them all); written as <save_flop>.g<gamma>[.it<N>]
  int prof = 0;              // 1: section timers and the importance histogram of river entries
  int xcheck = 0;            // 1 (with siso=1): every evaluation is replayed with the copied turn cards taken as
                             // tied turn cards of the cards they copy (the older lookup town / tsl / triv): the
                             // best response is then computed on the copy's physical board, runouts and hands,
                             // not through the copied card's board. Both values and the largest difference of a
                             // copy's row between the two ways are printed (`xcheck`).
  // The judge by turn card (bjudge.py). cut_out (with lock=3 and avgp=L): both flop strategies are fixed, so the
  // turn cards are separate games; they are solved `tgroup` at a time, `iters` iterations each from nothing, and
  // after a group the tables are released. For every flop leaf (a turn deal) and turn card, the other player's
  // best-response values against L's average later-street strategy are written to this file: a "cut".
  // cut_in (with lock=L): the master game of the listed cuts. At every leaf and turn card L mixes the strategies the
  // cuts were made from; the other player's value against a mixture is at most the mixture of its rows, so its exact
  // flop best response over those rows bounds its value in the lock game from above.
  //
  // cut_out with lock=L (0 or 1) and avgp=L, the other way to make a cut: the lock game itself is solved (the other
  // player's flop strategy is free, as in judge.py), and its rows are kept at the end. Without `tpart` on every turn
  // card (any sampling or tying: a cheap first cut). With tpart=i/n and frozen=FILE only the i-th of n groups of
  // dealt turn cards is live; on every other card the other player's values are FILE's rows (a cut: L's strategy
  // there is what that cut holds). So a group is solved against an opponent who adapts on the flop, as in the joint
  // solve, in the memory of the group alone. The rows written are again exact best responses on the group's cards.
  std::string cut_out;
  std::string load_flop_o;   // lock=3 with avgp=L: the other player's flop strategy is read from this file instead
  std::vector<std::string> cut_in;
  std::string tpart, frozen; // cut_out with lock=L: "i/n" and the rows of the cards outside the group
  std::string rows_out;      // cut_in: the master's mixture of the rows is written as a cut of every card
  // The test of the mixing step (bj_mixtest.sh). mlam (cut_in with two cuts): no master iterations; L's weight of
  // the first cut at leaf l and turn card t is mlam[(7 l + t) mod its length]. blend=STATE (with load_state,
  // blendp=L, groups=0, float tables): L's later-street average tables become the same weights' combination of the
  // loaded state's and STATE's, which for two solves of equal length is exactly the strategy "draw one of the two
  // at the leaf and turn card, keep it to the end"; blend_mask=CUT: where that cut has no rows the first state
  // stays. vec_out (with vec_p): the root row of player vec_p's best response, hand by hand.
  std::vector<double> mlam;
  std::string blend, blend_mask, vec_out;
  int blendp = -1, vec_p = -1;
  int tgroup = 0;            // cut_out with lock=3: dealt turn cards per group (0: one per thread)
  int miters = 2000;         // cut_in: iterations of the master game
  double sfloor = 0;         // load_flop_o: that strategy is mixed with this share of uniform play at every node (a
                             // line the other player never takes would otherwise leave L's reply there untrained)
  int inner = 0;             // 1: when fewer turn cards are dealt than there are threads (a small group of a cut run),
                             // the cards are taken one after the other and the river units of a card in parallel
                             // (not with tied units, whose tables are shared)
  int rmerge = 1;            // 1: rivers of one rank that cannot make a flush share one set of river tables per turn card
  int exactpay = 0;          // 1 (set by groups=4): the river per hand with exact card removal, but the strategy
                             // tables stay per class (hands of a class play the same): a test of the payoff model
  double prune = 0;          // >0: a river entry whose importance imp is below this is visited with probability
                             // imp / prune and its values scaled by prune / imp (unbiased); 0: every entry
  int turncls = 0;           // 1 (a test of a class-level turn, emulated at full cost): the turn strategy is per CLASS
                             // of hands: one rank pair, and for each card whether it is of a suit with two or more
                             // cards on the turn board (which suit). Every hand of a class takes the class's
                             // weighted mean regret change, so the class plays one strategy; values stay per hand.
  int suitavg = 0;           // 1 (a test of a cheaper river payoff model, emulated at full cost): the opponent's
                             // reach of a class is taken as spread evenly over the suits of each slot card that it
                             // reaches at all, so the card-removal terms no longer depend on which suits the
                             // traverser's own hand has. Class totals, the showdown order and the same-hand term
                             // stay exact.
  int tclass = 0;            // 1: a class of tied turn cards is traversed ONCE an iteration, in its owner's game, with
                             // the members' reaches (in the owner's slots) averaged; every member takes the class's
                             // values through its own relabelling. (Without it every tied card is dealt and visited
                             // and only the tables are shared.) Values are linear in the opponent's reach, so the
                             // class's values are right for the average member; a member differs from it only in
                             // the hands that hold the tied ranks.
  int mixk = 0;              // >0: the flop strategy is also written as the best MIXTURE of the solve's own last
  int mixown = 0;            // iterates (<save_flop>.mix): each player's flop strategy of every one of the last mixk
  double mixreg = 0;         // iterations and its values at the flop's exits against the other player's strategy of
                             // that iteration are kept; a player's candidates are its last mixown iterates (0: mixk),
                             // a scenario is one iteration's opponent (flop strategy and the later-street play of
                             // that moment), and the mixture is the candidates' maximin against the scenarios
                             // (mixreg: the share of the solve's own average mixed back in). The average weights
                             // iterations by a fixed schedule; this chooses the weights after the fact.
  float opponent_mix = 0;
  int wide_average = 0;  // 0: match regrets, 1: float averages, 24: float with eight low bits dropped
  bool variance_seed = false;
  bool consensus = false;
  double seed_weight = 1;
  int pick_turn = 0, pick_at = 0;
  int forecast_at = 0;       // Extrapolate the exported strategy from this earlier iteration.
  int flop_delay = 1;         // Refresh the played flop strategy once per block of traversals.
  double fpred = 0;          // >0: predictive regret matching at the flop's nodes: the strategy is matched to the
  double fpred_ema = 0;      // regrets plus fpred times a prediction of the next iteration's regret change (the last
                             // one, or with fpred_ema = r a running mean with weight r on the past). The flop
                             // strategy lags a slowly moving target; a prediction leans it forward.
  double lazy = 0;           // >0: a river entry (a turn node's river, or an all-in run-out, for one turn card and
  int lazy_max = 8;          // one traverser) whose importance is below this is computed only every k-th iteration,
  double lazy_sd = 0;        // >0 (with lazy): the threshold for all-in run-outs (showdown-only entries), which have
                             // no tables to train: only their values age. Default: the same as lazy.
  int sd_thin = 0;           // 1: an all-in run-out is evaluated on ONE of the turn card's sampled same-rank river
                             // classes per iteration (in turn, with the weight of all of them) and on its flush card
  int lazy_joint = 0;        // (lazy_joint=1: the importance also carries the traverser's own reach of the entry as a
                             // share of its range: an entry counts for little if either player hardly ever gets there)
                             // k = sqrt(lazy / importance) rounded, at most lazy_max; in between the values of its
                             // last visit stand in, scaled with the opponent's reach. Nothing is closed: its tables
                             // are trained on the visits. (Work in proportion to the square root of what a node
                             // weighs: the error of a stale value grows with the weight and with the wait.)
  // The solve's own later-street model can be narrowed while it runs. A closed action of a turn or river node gets
  // probability 0 and its subtree is not visited; the flop menu is never touched, and the flop strategy is judged in
  // the full game whatever was closed.
  int usage = 0;             // >0: the acting player's reach-weighted use of every turn and river action, summed over
                             // the last `usage` iterations (before adapt_it, or before the end), is reported
  std::string usage_out;     // with usage: the table node by node (JSON lines)
  int adapt_it = 0;          // >0: after this iteration the bets and raises (never fold, check or call) that the
                             // usage window (default: the last half of the iterations so far) shows as little used
                             // are closed for the rest of the solve. At a node, with the acting player's reach there
                             // as the whole: an aggressive action is closed if its share is under adapt_rel times the
  double adapt_rel = 0.5;    // most used aggressive action's (the choice among sizes), or if it is not among the
  int adapt_top = 0;         // adapt_top most used (0: no limit), or if its share is under adapt_th; and all of them
  double adapt_th = 0;       // are closed if together they have less than adapt_eps (the player hardly ever bets or
  double adapt_eps = 0.02;   // raises there), or if the node itself is hardly ever reached: both players' reach of
  double adapt_imp = 0;      // it (the product of their reach sums) is under adapt_imp of the most reached node's of
  int adapt_pot = 0;         // its street. adapt_pot=1: a node's reach is weighted with its pot (what a mistake there
                             // costs grows with the pot, so a rare line with a big pot counts for more)
  std::string mask_cfg;      // a config of the same game with a smaller later-street menu (a sub-tree): until iteration
  int unmask_it = 0;         // unmask_it only its actions are open on turn and river (0: for the whole solve)
  // A later-street menu by flop line (RESULTS.md section 0.1999): with mask_split=K, mask_cfg closes actions only
  // below the flop lines with MORE than K bets or raises on the flop (K=1: the raised pots), and mask_cfg2, if
  // given, below the lines with at most K (the checked and the single-bet pots); without mask_cfg2 those keep the
  // config's own menu. mask_split=-1 (default): mask_cfg below every line, as before.
  std::string mask_cfg2;
  int mask_split = -1;
  // A test at full cost (RESULTS.md section 0.19995): flopx=K > 1: the later streets' regrets are updated on every
  // K-th traversal only; the other traversals give the flop its values with the later streets as they stand, and
  // the flop updates on every traversal. It emulates K flop updates per update of the later streets with exact
  // values (the ceiling of any scheme that makes the extra flop updates cheap). flopx_turn=1: the turn layer
  // updates on every traversal as well (only the river waits).
  int flopx = 1;
  int flopx_turn = 0;
  std::string load_flop, save_flop;
  std::string load_state, save_state;   // every average table (flop, turn, river): a reference profile on disk
  // The regret tables of every street with their update counts (a solve's state without its averages).
  // load_regrets: the solve starts from them, scaled by regret_scale (the counts with them), with empty averages. A
  // lock solve of one flop strategy can so start from the end of another's in the same game: the tables are near
  // where they have to go, and the scaled-down past is soon outweighed. Whatever it started from, the average
  // it ends with is a strategy, so the judge's upper bound stays valid.
  // regret_scale_flop (default: regret_scale): the factor of the flop's own tables. In a lock game the free player's
  // flop strategy is what the locked player's later streets have to stand up to; started small, it moves through
  // many flop strategies again while the later streets start from where they were.
  int direct = 0;
  bool packed = false;
  int expand_split = -1;
  bool promote = false;
  std::string load_regrets, save_regrets, exits;
  double regret_scale = 1.0, regret_scale_flop = -1;
  std::vector<int> snaps;    // with save_flop: also write <save_flop>.it<N> after these iteration counts
};

// ---------------------------------------------------------------- the hand grid
struct Grid {
  int pr1[NP], pr2[NP];
  int pidx[13][13];
  uint8_t c1[NS], c2[NS];      // 255: the slot is not a hand
  int16_t slot_of[52][52];
  float mask8[256][8];
  Grid() {
    for (int r2 = 0; r2 < 13; ++r2)
      for (int r1 = 0; r1 <= r2; ++r1) {
        const int P = r2 * (r2 + 1) / 2 + r1;
        pr1[P] = r1;
        pr2[P] = r2;
        pidx[r1][r2] = pidx[r2][r1] = P;
      }
    std::memset(c1, 255, sizeof c1);
    std::memset(c2, 255, sizeof c2);
    for (auto& row : slot_of)
      for (auto& x : row) x = -1;
    for (int P = 0; P < NP; ++P)
      for (int s1 = 0; s1 < 4; ++s1)
        for (int s2 = 0; s2 < 4; ++s2) {
          if (pr1[P] == pr2[P] && s1 >= s2) continue;
          const int slot = P * 16 + s1 * 4 + s2, a = 4 * pr1[P] + s1, b = 4 * pr2[P] + s2;
          c1[slot] = static_cast<uint8_t>(a);
          c2[slot] = static_cast<uint8_t>(b);
          slot_of[a][b] = slot_of[b][a] = static_cast<int16_t>(slot);
        }
    for (int m = 0; m < 256; ++m)
      for (int k = 0; k < 8; ++k) {
        const uint32_t bits = (m >> k & 1) ? 0xFFFFFFFFu : 0u;
        std::memcpy(&mask8[m][k], &bits, 4);
      }
  }
};
const Grid& grid() {
  static const Grid g;
  return g;
}

inline float hsum128(__m128 v) {
#if defined(__aarch64__)
  return vaddvq_f32(v);
#else
  __m128 sh = _mm_movehdup_ps(v);
  __m128 s = _mm_add_ps(v, sh);
  sh = _mm_movehl_ps(sh, s);
  s = _mm_add_ss(s, sh);
  return _mm_cvtss_f32(s);
#endif
}
// Row sums, column sums and the total of one 4x4 block.
inline float block_sums(const float* b, float* rows, float* cols) {
  const __m128 r0 = _mm_loadu_ps(b), r1 = _mm_loadu_ps(b + 4), r2 = _mm_loadu_ps(b + 8), r3 = _mm_loadu_ps(b + 12);
  rows[0] = hsum128(r0);
  rows[1] = hsum128(r1);
  rows[2] = hsum128(r2);
  rows[3] = hsum128(r3);
  _mm_storeu_ps(cols, _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3)));
  return rows[0] + rows[1] + rows[2] + rows[3];
}
// The same for a block held in two vectors (rows 0-1, rows 2-3): rows and columns as vectors, and the total.
inline float block_sums2(__m256 a0, __m256 a1, __m128& rows, __m128& cols) {
#if defined(__aarch64__)
  const auto x0 = _mm256_castps256_ps128(a0), x1 = _mm256_extractf128_ps(a0, 1);
  const auto x2 = _mm256_castps256_ps128(a1), x3 = _mm256_extractf128_ps(a1, 1);
  rows = vpaddq_f32(vpaddq_f32(x0, x1), vpaddq_f32(x2, x3));
#else
  const __m256 h = _mm256_hadd_ps(a0, a1);
  const __m256 h2 = _mm256_hadd_ps(h, h);   // (row 0, row 2, row 0, row 2 | row 1, row 3, row 1, row 3)
  rows = _mm_unpacklo_ps(_mm256_castps256_ps128(h2), _mm256_extractf128_ps(h2, 1));
#endif
  cols = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1)),
                    _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1)));
  return hsum128(rows);
}
inline float block_total(const float* b) {
  const __m256 s = _mm256_add_ps(_mm256_loadu_ps(b), _mm256_loadu_ps(b + 8));
  return hsum128(_mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
}

// Per-card masses of a reach vector (cm[c]: the mass of the hands that hold c) and its total.
void card_masses(const float* ro, double* cm, double& tot) {
  const Grid& g = grid();
  for (int c = 0; c < 52; ++c) cm[c] = 0;
  tot = 0;
  for (int P = 0; P < NP; ++P) {
    // A sparse range can be almost entirely blocked, including within one rank pair.
    // Keep the sums and the inclusion-exclusion in double until the final payoff.
    const int a = 4 * g.pr1[P], b = 4 * g.pr2[P];
    for (int s = 0; s < 4; ++s) {
      const float* r = ro + P * 16 + s * 4;
      double row = 0;
      for (int k = 0; k < 4; ++k) {
        row += r[k];
        cm[b + k] += r[k];
      }
      tot += row;
      cm[a + s] += row;
    }
  }
}

// Tiny supports can leave less compatible mass than even a double subtraction resolves.
constexpr int kSparse = 8;
inline bool disjoint(int a, int b, int c, int d) {
  return a != c && a != d && b != c && b != d;
}

// On a concentrated, long-tailed range, even double blocker subtraction
// can erase a legal deal. Split only the opponent reach, never the game.
// Terminal payoffs are linear in reach. Within a band each binary32 value
// uses at most 24+15 significant places on a common grid, and summing at
// most 1326 terms needs at most 11 more. Thus the existing binary64
// sweeps subtract blockers and restore identical hands exactly in each band.
template<class Sweep>
__attribute__((noinline)) void split_reach(int n, const float* x, int m, float* y, Sweep sweep) {
  uint8_t band[NS];
  unsigned active = 0;
  for (int j = 0; j < n; ++j) {
    uint32_t bits;
    std::memcpy(&bits, x + j, sizeof bits);
    band[j] = (bits >> 27) & 15;
    if (x[j] != 0) active |= 1u << band[j];
  }
  if (!(active & (active-1))) return sweep(x, y);
  float part[NS], value[NS];
  double sum[NS]{};
  for (; active; active &= active-1) {
    const int b = __builtin_ctz(active);
    for (int j = 0; j < n; ++j) part[j] = band[j] == b ? x[j] : 0.f;
    sweep(part, value);
    for (int i = 0; i < m; ++i) sum[i] += value[i];
  }
  for (int i = 0; i < m; ++i) y[i] = static_cast<float>(sum[i]);
}

// out[h] = u * (the opponent's mass compatible with h): the value of a fold for every slot.
void fold_grid_sweep(const float* ro, double u, float* out, int nlive) {
  const Grid& g = grid();
  if (nlive <= kSparse) {
    int ids[NS], m = 0;
    for (int j = 0; j < NS; ++j) if (ro[j]) ids[m++] = j;
    for (int i = 0; i < NS; ++i) {
      double mass = 0;
      for (int k = 0; k < m; ++k) {
        int j = ids[k];
        if (disjoint(g.c1[i], g.c2[i], g.c1[j], g.c2[j])) mass += ro[j];
      }
      out[i] = u * mass;
    }
    return;
  }
  double cm[52], tot;
  card_masses(ro, cm, tot);
  for (int P = 0; P < NP; ++P) {
    const int a = 4 * g.pr1[P], b = 4 * g.pr2[P];
    double ra[4], cb[4];
    for (int s = 0; s < 4; ++s) {
      ra[s] = tot - cm[a + s];
      cb[s] = cm[b + s];
    }
    const float* r = ro + P * 16;
    float* o = out + P * 16;
    for (int s1 = 0; s1 < 4; ++s1)
      for (int s2 = 0; s2 < 4; ++s2) o[s1 * 4 + s2] = u * (ra[s1] - cb[s2] + r[s1 * 4 + s2]);
  }
}

struct Game {
  std::unique_ptr<Tree> tree;
  std::vector<Node> nd;
  double pot0 = 0;
  int flop[3] = {0, 0, 0};
  uint64_t flopmask = 0;
  float* range[2] = {nullptr, nullptr};   // [NS]; 0 for a slot that is not a hand, holds a flop card or is not held
  int nlive[2] = {0, 0};
  bool banded = false;
  int card[49];
  int cidx[52];
  std::vector<int> withc[52];             // slots (hands off the flop) that contain card c
  uint16_t ok16[NP];                      // per pair: its slots that are hands off the flop
  double Z = 0;
  std::vector<int> rowoff;                // decision node -> action-row offset in its (depth, player) table
  int rows[3][2] = {{0, 0}, {0, 0}, {0, 0}};
};

void build_game(const Json& cfg, Game& G) {
  const Grid& g = grid();
  const State root = state_from_json(cfg.at("root"));
  if (root.street != kFlop) throw std::runtime_error("fullcfr: flop roots only");
  if (root.to_act < 0 || root.to_act > 1 ||
      root.commit[root.to_act] > root.commit[1 - root.to_act] ||
      root.commit[root.to_act] + root.stack[root.to_act] < root.commit[1 - root.to_act])
    throw std::runtime_error("fullcfr: invalid outstanding bet");
  const Abstraction abs = abstraction_from_json(cfg.at("abstraction"));
  const uint64_t deck = deck_from_config(cfg);
  if (__builtin_popcountll(deck) != 52) throw std::runtime_error("fullcfr: full deck only");
  const uint64_t bm = card_mask(root.board);
  const auto ranges = parse_ranges(cfg, bm, deck, false);
  TreeOptions opt;
  opt.wide_turn = cfg.get_bool("wide_turn",false);
  opt.split_later = cfg.get_bool("split_later", false);
  G.tree.reset(new Tree(root, abs, opt));
  G.nd = G.tree->nodes();
  G.pot0 = G.nd[0].pot;
  G.flopmask = bm;
  for (int i = 0; i < 3; ++i) G.flop[i] = root.board[i];
  int k = 0;
  for (int c = 0; c < 52; ++c) {
    G.cidx[c] = -1;
    if (bm >> c & 1) continue;
    G.card[k] = c;
    G.cidx[c] = k++;
  }
  for (int P = 0; P < NP; ++P) G.ok16[P] = 0;
  for (int p = 0; p < 2; ++p) G.range[p] = alloc_f(NS);
  for (int s = 0; s < NS; ++s) {
    if (g.c1[s] == 255) continue;
    const int a = g.c1[s], b = g.c2[s];
    if ((bm >> a & 1) || (bm >> b & 1)) continue;
    G.ok16[s >> 4] |= static_cast<uint16_t>(1u << (s & 15));
    G.withc[a].push_back(s);
    G.withc[b].push_back(s);
    const int h = hands().index[a][b];
    for (int p = 0; p < 2; ++p) {
      G.range[p][s] = static_cast<float>(ranges[p][h]);
      G.nlive[p] += ranges[p][h] > 0;
    }
  }
  {
    for (int a = 0; a < NS; ++a) if (G.range[0][a] > 0) {
      double mass = 0;
      for (int b = 0; b < NS; ++b)
        if (G.range[1][b] > 0 && disjoint(g.c1[a], g.c2[a], g.c1[b], g.c2[b]))
          mass += G.range[1][b];
      G.Z += double(G.range[0][a]) * mass;
    }
  }
  if (!(G.Z > 0) || !std::isfinite(G.Z)) throw std::runtime_error("fullcfr: invalid compatible mass");
  for (int p = 0; p < 2; ++p) {
    float lo = 1.e38f, hi = 0;
    for (int i = 0; i < NS; ++i) {
      const float w = G.range[p][i];
      if (w > 0) { lo = std::min(lo,w); hi = std::max(hi,w); }
    }
    if (lo >= 1.e-5 * hi) continue;
    // Two private cards and both runout cards can block a deal. Preserve
    // the original path when even four copies of the heaviest card cannot
    // account for almost all the opponent mass.
    double cm[52], total;
    card_masses(G.range[p], cm, total);
    G.banded |= 4 * *std::max_element(cm, cm + 52) >= (1 - 1.e-5) * total;
  }
  G.rowoff.assign(G.nd.size(), -1);
  for (size_t i = 0; i < G.nd.size(); ++i) {
    const Node& nd = G.nd[i];
    if (nd.type != NodeType::kDecision) continue;
    G.rowoff[i] = G.rows[nd.chance_depth][nd.player];
    G.rows[nd.chance_depth][nd.player] += nd.num_children;
  }
}

// One player's classes on one five-card board, in ascending strength.
struct Side {
  int B = 0;
  struct Span { uint16_t end, lo, hi; };
  std::vector<Span> spans;   // contiguous hands with identical showdown boundaries
  std::vector<uint16_t> cls;             // slot -> class; 0xFFFF: not a live hand of this player's range
  std::vector<uint8_t> g1, g2;           // class -> its two blocker groups (g1 <= g2)
  std::vector<uint16_t> lo, hi;          // class -> number of the opponent's classes strictly weaker / not stronger
  std::vector<int16_t> same;             // class -> the opponent's class with the same key, or -1
  std::vector<uint16_t> evpos, evslot;   // the showdown sweep's read events, by position in the opponent's order
  // Showdown by prefix sums. gl_*: per blocker group, this side's classes that hold a card of it (ascending; a class
  // with both cards in the group twice). q?lo / q?hi / q?tot: for this side's class and its group 1 / 2, where the
  // opponent's prefix array of that group stands at "strictly weaker", "not stronger" and "all".
  std::vector<uint8_t> cpair;            // class -> its rank pair (every class lies in one pair's block)
  std::vector<uint16_t> rl_off, rl_cls;  // per rank: this side's classes with a slot of that rank, ascending
  std::vector<uint8_t> rl_slot;          // and which slot (a pocket pair is listed for both)
  std::vector<uint16_t> p1lo, p1hi, p1tot, p2lo, p2hi, p2tot;
  std::vector<int16_t> pcls;             // boards without a flush suit, groups>=1: rank pair -> class, or -1
  // groups>=1: the classes by rank pair, for the block operations of the river units. Entries pe_off[P] ..
  // pe_off[P + 1] - 1 give a class and its slots in pair P's block (bit k: slot 16 P + k). With pcls the entry is the
  // pair's class and covers the whole block; otherwise (a flush suit, or dsplit) the slots are the class's live ones.
  std::vector<uint16_t> pe_off, pe_cls, pe_mask;
  std::vector<uint16_t> hand;            // exact structure only: class -> slot
};
struct BoardCS {
  Side s[2];
  uint8_t grp[52];
  int ng = 0;
  int X = -1;                            // the suit with three or more board cards, or -1
  bool split = false;                    // dsplit: classes are split by suits with two board cards
  uint16_t live16[NP];                   // per pair: its slots that are hands off this board
};

void build_board(const Game& G, int ca, int cb, int mode, int nb, BoardCS& out, bool keep_hand, int dsplit = 0, bool packed = false) {
  const Grid& g = grid();
  int board[7] = {G.flop[0], G.flop[1], G.flop[2], ca, cb, 0, 0};
  uint64_t bm = 0;
  for (int i = 0; i < 5; ++i) bm |= 1ull << board[i];
  std::memset(out.grp, 0, sizeof out.grp);
  int soff[4] = {0, 0, 0, 0};
  out.split = false;
  out.X = -1;
  {
    int cnt[4] = {0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) ++cnt[card_suit(board[i])];
    for (int s = 0; s < 4; ++s)
      if (cnt[s] >= 3) out.X = s;
  }
  if (mode == 0) {
    for (int c = 0; c < 52; ++c) out.grp[c] = static_cast<uint8_t>(c);
    out.ng = 52;
  } else if (mode == 2 || mode == 3) {
    out.ng = 1;  // grp is all zero: one group
  } else {
    // suit offsets: the flush suit, or (dsplit) the suits with exactly two board cards
    int nflag = 0;
    if (out.X >= 0) {
      soff[out.X] = 13;
      nflag = 1;
    } else if (dsplit) {
      int cnt[4] = {0, 0, 0, 0};
      for (int i = 0; i < 5; ++i) ++cnt[card_suit(board[i])];
      for (int su = 0; su < 4; ++su)
        if (cnt[su] == 2 && (dsplit != 2 || card_suit(cb) != su)) soff[su] = 13 * ++nflag;
    }
    for (int c = 0; c < 52; ++c) out.grp[c] = static_cast<uint8_t>(card_rank(c) + soff[card_suit(c)]);
    out.ng = 13 * (nflag + 1);
    out.split = nflag > 0 && out.X < 0;
  }
  for (int P = 0; P < NP; ++P) out.live16[P] = 0;
  for (int s = 0; s < NS; ++s)
    if (g.c1[s] != 255 && !(bm >> g.c1[s] & 1) && !(bm >> g.c2[s] & 1))
      out.live16[s >> 4] |= static_cast<uint16_t>(1u << (s & 15));
  // key of every live slot: strength, then the two blocker groups
  std::vector<uint64_t> skey(NS, 0);
  for (int s = 0; s < NS; ++s) {
    if (!(out.live16[s >> 4] >> (s & 15) & 1) || !(G.range[0][s] > 0 || G.range[1][s] > 0)) continue;
    board[5] = g.c1[s];
    board[6] = g.c2[s];
    const uint64_t st = eval7(board, 7);
    int ga, gb;
    if (mode == 0) {
      ga = g.c1[s];
      gb = g.c2[s];
    } else {
      ga = card_rank(g.c1[s]) + soff[card_suit(g.c1[s])];
      gb = card_rank(g.c2[s]) + soff[card_suit(g.c2[s])];
    }
    if (ga > gb) std::swap(ga, gb);
    skey[s] = st << 16 | static_cast<uint64_t>(ga) << 8 | static_cast<uint64_t>(gb);
  }
  if (mode == 2) {
    // Coarse buckets: the groups=1 classes of both ranges together, in ascending strength, cut into nb parts of
    // equal prior mass (a class is never split); a bucket's key is its index and it has one blocker group.
    std::vector<std::pair<uint64_t, int>> all;
    double M = 0;
    for (int s = 0; s < NS; ++s)
      if (skey[s]) {
        all.push_back({skey[s], s});
        M += G.range[0][s] + G.range[1][s];
      }
    std::sort(all.begin(), all.end());
    double cum = 0;
    size_t i = 0;
    while (i < all.size()) {
      size_t j = i;
      double um = 0;
      while (j < all.size() && all[j].first == all[i].first) {
        um += G.range[0][all[j].second] + G.range[1][all[j].second];
        ++j;
      }
      const uint64_t bk = std::min<uint64_t>(nb - 1, static_cast<uint64_t>(cum * nb / M));
      for (size_t k = i; k < j; ++k) skey[all[k].second] = (bk + 1) << 16;
      cum += um;
      i = j;
    }
  }
  std::vector<uint64_t> keys[2];
  for (int p = 0; p < 2; ++p) {
    Side& S = out.s[p];
    std::vector<std::pair<uint64_t, int>> kh;
    for (int s = 0; s < NS; ++s)
      if (skey[s] && G.range[p][s] > 0) kh.push_back({skey[s], s});
    std::sort(kh.begin(), kh.end());
    S.cls.assign(NS, 0xFFFF);
    S.B = 0;
    if (mode >= 1 && out.X < 0 && !out.split) S.pcls.assign(NP, -1);
    for (size_t i = 0; i < kh.size(); ++i) {
      if (i == 0 || kh[i].first != kh[i - 1].first) {
        keys[p].push_back(kh[i].first);
        // groups=3 (an ablation): the groups=1 classes, with card removal by one mean rate instead of by rank
        S.g1.push_back(mode == 3 ? 0 : static_cast<uint8_t>(kh[i].first >> 8 & 0xFF));
        S.g2.push_back(mode == 3 ? 0 : static_cast<uint8_t>(kh[i].first & 0xFF));
        if (keep_hand) S.hand.push_back(static_cast<uint16_t>(kh[i].second));
        ++S.B;
      }
      S.cls[kh[i].second] = static_cast<uint16_t>(S.B - 1);
      if (mode >= 1 && out.X < 0 && !out.split) S.pcls[kh[i].second >> 4] = static_cast<int16_t>(S.B - 1);
    }
    if (S.B >= 0x7FFF) throw std::runtime_error("too many classes");
  }
  for (int p = 0; p < 2; ++p) {
    Side& S = out.s[p];
    const std::vector<uint64_t>& ok = keys[1 - p];
    const int Bo = static_cast<int>(ok.size());
    S.lo.resize(S.B);
    S.hi.resize(S.B);
    S.same.resize(S.B);
    std::vector<std::pair<uint32_t, uint16_t>> ev;
    for (int i = 0; i < S.B; ++i) {
      const uint64_t st = keys[p][i] >> 16;
      int l = 0, r = Bo;
      while (l < r) {
        const int m = (l + r) / 2;
        if ((ok[m] >> 16) < st) l = m + 1; else r = m;
      }
      const int a = l;
      r = Bo;
      while (l < r) {
        const int m = (l + r) / 2;
        if ((ok[m] >> 16) <= st) l = m + 1; else r = m;
      }
      const int b = l;
      S.lo[i] = static_cast<uint16_t>(a);
      S.hi[i] = static_cast<uint16_t>(b);
      const auto it = std::lower_bound(ok.begin(), ok.end(), keys[p][i]);
      S.same[i] = (it != ok.end() && *it == keys[p][i]) ? static_cast<int16_t>(it - ok.begin()) : -1;
      ev.push_back({static_cast<uint32_t>(a), static_cast<uint16_t>(2 * i)});
      ev.push_back({static_cast<uint32_t>(b), static_cast<uint16_t>(2 * i + 1)});
    }
    if (packed) {
      for (uint16_t i = 0; i < S.B; ++i) {
        if (!i || S.lo[i] != S.lo[i-1] || S.hi[i] != S.hi[i-1])
          S.spans.push_back({0, S.lo[i], S.hi[i]});
        S.spans.back().end = i + 1;
      }
    }
    std::stable_sort(ev.begin(), ev.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    S.evpos.resize(ev.size());
    S.evslot.resize(ev.size());
    for (size_t i = 0; i < ev.size(); ++i) {
      S.evpos[i] = static_cast<uint16_t>(ev[i].first);
      S.evslot[i] = ev[i].second;
    }
  }
  for (int p = 0; p < 2; ++p) {
    Side& S = out.s[p];
    S.cpair.assign(S.B, 0);
    for (int sl = 0; sl < NS; ++sl)
      if (S.cls[sl] != 0xFFFF) S.cpair[S.cls[sl]] = static_cast<uint8_t>(sl >> 4);
    std::vector<std::vector<std::pair<uint16_t, uint8_t>>> lists(13);
    for (int j = 0; j < S.B; ++j) {
      lists[g.pr1[S.cpair[j]]].push_back({static_cast<uint16_t>(j), 0});
      lists[g.pr2[S.cpair[j]]].push_back({static_cast<uint16_t>(j), 1});
    }
    S.rl_off.assign(14, 0);
    S.rl_cls.clear();
    S.rl_slot.clear();
    for (int rk = 0; rk < 13; ++rk) {
      S.rl_off[rk] = static_cast<uint16_t>(S.rl_cls.size());
      for (const auto& e : lists[rk]) {
        S.rl_cls.push_back(e.first);
        S.rl_slot.push_back(e.second);
      }
    }
    S.rl_off[13] = static_cast<uint16_t>(S.rl_cls.size());
    if (mode == 0) continue;
    S.pe_off.assign(NP + 1, 0);
    S.pe_cls.clear();
    S.pe_mask.clear();
    for (int P = 0; P < NP; ++P) {
      S.pe_off[P] = static_cast<uint16_t>(S.pe_cls.size());
      if (!S.pcls.empty()) {
        if (S.pcls[P] >= 0) {
          S.pe_cls.push_back(static_cast<uint16_t>(S.pcls[P]));
          S.pe_mask.push_back(0xFFFF);
        }
        continue;
      }
      const size_t e0 = S.pe_cls.size();
      for (int k = 0; k < 16; ++k) {
        const int j = S.cls[P * 16 + k];
        if (j == 0xFFFF) continue;
        size_t e = e0;
        while (e < S.pe_cls.size() && S.pe_cls[e] != j) ++e;
        if (e == S.pe_cls.size()) {
          S.pe_cls.push_back(static_cast<uint16_t>(j));
          S.pe_mask.push_back(0);
        }
        S.pe_mask[e] |= static_cast<uint16_t>(1u << k);
      }
    }
    S.pe_off[NP] = static_cast<uint16_t>(S.pe_cls.size());
  }
  for (int p = 0; p < 2; ++p) {
    Side& S = out.s[p];
    const Side& O = out.s[1 - p];
    // index in the opponent's prefix array of rank rk after its classes below `bound`
    auto where = [&](int rk, int bound) {
      int cnt = 0;
      for (int e = O.rl_off[rk]; e < O.rl_off[rk + 1] && O.rl_cls[e] < bound; ++e) ++cnt;
      return static_cast<uint16_t>(O.rl_off[rk] + rk + cnt);
    };
    S.p1lo.resize(S.B);
    S.p1hi.resize(S.B);
    S.p1tot.resize(S.B);
    S.p2lo.resize(S.B);
    S.p2hi.resize(S.B);
    S.p2tot.resize(S.B);
    for (int i = 0; i < S.B; ++i) {
      const int r1 = g.pr1[S.cpair[i]], r2 = g.pr2[S.cpair[i]];
      S.p1lo[i] = where(r1, S.lo[i]);
      S.p1hi[i] = where(r1, S.hi[i]);
      S.p1tot[i] = where(r1, O.B);
      S.p2lo[i] = where(r2, S.lo[i]);
      S.p2hi[i] = where(r2, S.hi[i]);
      S.p2tot[i] = where(r2, O.B);
    }
  }
}

// max(x, 0) as a value (std::max returns a reference, which keeps the loops below from being vectorised)
inline float pos(float x) { return x < 0.0f ? 0.0f : x; }

// For two to six actions (including the full river bet menu), keep all positive
// regrets for one hand in registers across normalization.
template <int A>
inline void match_small(const float* R, float* sg, int W, int stride) {
  const float uni = 1.0f / A;
#pragma omp simd
  for (int i = 0; i < W; ++i) {
    float x[A], sum = 0.0f;
    for (int a = 0; a < A; ++a) {
      const float r = R[a * W + i];
      x[a] = r >= 0.0f ? r : 0.0f;
      sum += x[a];
    }
    const float inv = sum > 1e-30f ? 1.0f / sum : 0.0f;
    for (int a = 0; a < A; ++a)
      sg[a * stride + i] = inv > 0.0f ? x[a] * inv : uni;
  }
  if (stride != W)
    for (int a = 0; a < A; ++a)
      for (int i = W; i < stride; ++i) sg[a * stride + i] = 0.0f;
}

// The regret-matching strategy of a table R[A][W]; sg rows have stride `stride` (>= W; the tail is zero-filled).
inline void regret_match(const float* R, float* sg, int A, int W, float* tmp, int stride = -1) {
  if (stride < 0) stride = W;
  if (A == 2) return match_small<2>(R, sg, W, stride);
  if (A == 3) return match_small<3>(R, sg, W, stride);
  if (A == 4) return match_small<4>(R, sg, W, stride);
  if (A == 5) return match_small<5>(R, sg, W, stride);
  if (A == 6) return match_small<6>(R, sg, W, stride);
  for (int i = 0; i < W; ++i) tmp[i] = 0.0f;
  for (int a = 0; a < A; ++a) {
    const float* r = R + static_cast<size_t>(a) * W;
#pragma omp simd
    for (int i = 0; i < W; ++i) tmp[i] += pos(r[i]);
  }
  const float uni = 1.0f / A;
#pragma omp simd
  for (int i = 0; i < W; ++i) tmp[i] = tmp[i] > 1e-30f ? 1.0f / tmp[i] : 0.0f;   // one division per column
  for (int a = 0; a < A; ++a) {
    const float* r = R + static_cast<size_t>(a) * W;
    float* s = sg + static_cast<size_t>(a) * stride;
#pragma omp simd
    for (int i = 0; i < W; ++i) s[i] = tmp[i] > 0.0f ? pos(r[i]) * tmp[i] : uni;
    for (int i = W; i < stride; ++i) s[i] = 0.0f;
  }
}

// The same with the actions of `mask` closed: they get probability 0 and take no part in the sums (operation for
// operation, regret matching on the open actions alone).
inline void regret_match(const float* R, float* sg, int A, int W, float* tmp, int stride, uint32_t mask) {
  if (mask == 0) {
    regret_match(R, sg, A, W, tmp, stride);
    return;
  }
  if (stride < 0) stride = W;
  for (int i = 0; i < W; ++i) tmp[i] = 0.0f;
  int open = 0;
  for (int a = 0; a < A; ++a) {
    if (mask >> a & 1) continue;
    ++open;
    const float* r = R + static_cast<size_t>(a) * W;
#pragma omp simd
    for (int i = 0; i < W; ++i) tmp[i] += pos(r[i]);
  }
  const float uni = 1.0f / open;
#pragma omp simd
  for (int i = 0; i < W; ++i) tmp[i] = tmp[i] > 1e-30f ? 1.0f / tmp[i] : 0.0f;
  for (int a = 0; a < A; ++a) {
    const float* r = R + static_cast<size_t>(a) * W;
    float* s = sg + static_cast<size_t>(a) * stride;
    if (mask >> a & 1) {
      for (int i = 0; i < stride; ++i) s[i] = 0.0f;
      continue;
    }
#pragma omp simd
    for (int i = 0; i < W; ++i) s[i] = tmp[i] > 0.0f ? pos(r[i]) * tmp[i] : uni;
    for (int i = W; i < stride; ++i) s[i] = 0.0f;
  }
}

// The average strategy of a table of sums (uniform where nothing was accumulated).
inline void average_rows(const float* S, float* sg, int A, int W, float* tmp) {
  for (int i = 0; i < W; ++i) tmp[i] = 0.0f;
  for (int a = 0; a < A; ++a) {
    const float* r = S + static_cast<size_t>(a) * W;
#pragma omp simd
    for (int i = 0; i < W; ++i) tmp[i] += r[i];
  }
  const float uni = 1.0f / A;
  for (int a = 0; a < A; ++a) {
    const float* r = S + static_cast<size_t>(a) * W;
    float* s = sg + static_cast<size_t>(a) * W;
#pragma omp simd
    for (int i = 0; i < W; ++i) s[i] = tmp[i] > 1e-30f ? r[i] / tmp[i] : uni;
  }
}

// The average is used only by the offline evaluator. Keep the top 24 bits
// of a float, with rounding to nearest-even. Offsets count entries.
inline void load24(const float* table, size_t offset, float* out, int n) {
  const auto* p = reinterpret_cast<const unsigned char*>(table)+3*offset;
  int i=0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
  for (; i+16<=n; i+=16) {
    const auto x = vld3q_u8(p+3*i);
    const uint8x16x4_t raw = {{vdupq_n_u8(0), x.val[0], x.val[1], x.val[2]}};
    vst4q_u8(reinterpret_cast<unsigned char*>(out+i), raw);
  }
#endif
  for (; i<n; ++i) {
    const unsigned char* b=p+3*i;
    const uint32_t x = uint32_t(b[0])<<8 | uint32_t(b[1])<<16 | uint32_t(b[2])<<24;
    std::memcpy(out+i,&x,4);
  }
}
// Input is a temporary, consumed here after the final average update.
inline void store24(float* table, size_t offset, float* in, int n) {
  auto* p = reinterpret_cast<unsigned char*>(table)+3*offset;
  int i=0;
#if defined(__aarch64__) && defined(__AARCH64EL__)
  for (; i+16<=n; i+=16) {
    for(int j=i;j<i+16;j+=4){
      const auto x = vreinterpretq_u32_f32(vld1q_f32(in+j));
      const auto lsb = vandq_u32(vshrq_n_u32(x,8),vdupq_n_u32(1));
      vst1q_f32(in+j,vreinterpretq_f32_u32(vaddq_u32(x,vaddq_u32(lsb,vdupq_n_u32(127)))));
    }
    const auto x = vld4q_u8(reinterpret_cast<const unsigned char*>(in+i));
    const uint8x16x3_t raw = {{x.val[1], x.val[2], x.val[3]}};
    vst3q_u8(p+3*i, raw);
  }
#endif
  for (; i<n; ++i) {
    uint32_t x;
    std::memcpy(&x,in+i,4);
    x += 127 + ((x>>8)&1);
    p[3*i]=x>>8; p[3*i+1]=x>>16; p[3*i+2]=x>>24;
  }
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
// Update sixteen packed averages in registers. Each 48-byte chunk expands
// to four vectors by inserting the omitted low bytes. The three table
// lookups on the way out remove them again after nearest-even rounding.
inline void update24(float* table, size_t offset, int n, const float* reach, const float* own, float ds) {
  auto* p = reinterpret_cast<unsigned char*>(table) + 3 * offset;
  const uint8x16_t unpack = {255,0,1,2, 255,3,4,5, 255,6,7,8, 255,9,10,11};
  const uint8x16_t first = {1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21};
  const uint8x16_t middle = {6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26};
  const uint8x16_t last = {11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31};
  int i=0;
  for (; i+16<=n; i+=16,p+=48) {
    const auto x=vld1q_u8(p), y=vld1q_u8(p+16), z=vld1q_u8(p+32);
    auto update = [&](uint8x16_t raw, int j) {
      const auto prior = vreinterpretq_f32_u8(vqtbl1q_u8(raw, unpack));
      const auto w = vld1q_f32(reach+i+j) * vld1q_f32(own+i+j);
      const auto u = vreinterpretq_u32_f32(vfmaq_n_f32(w, prior, ds));
      const auto lsb = vandq_u32(vshrq_n_u32(u,8),vdupq_n_u32(1));
      return vreinterpretq_u8_u32(u + vdupq_n_u32(127) + lsb);
    };
    const auto a = update(x,0);
    const auto b = update(vextq_u8(x,y,12),4);
    const auto c = update(vextq_u8(y,z,8),8);
    const auto d = update(vextq_u8(z,z,4),12);
    vst1q_u8(p, vqtbl2q_u8({{a,b}}, first));
    vst1q_u8(p+16, vqtbl2q_u8({{b,c}}, middle));
    vst1q_u8(p+32, vqtbl2q_u8({{c,d}}, last));
  }
  for (;i<n;++i,p+=3) {
    uint32_t raw = uint32_t(p[0])<<8 | uint32_t(p[1])<<16 | uint32_t(p[2])<<24;
    float prior;
    std::memcpy(&prior,&raw,4);
    const float updated = std::fma(prior, ds, reach[i]*own[i]);
    std::memcpy(&raw,&updated,4);
    raw += 127 + ((raw>>8)&1);
    p[0]=raw>>8; p[1]=raw>>16; p[2]=raw>>24;
  }
}
#endif

// Half-precision tables (half=1): n entries at entry offset `off` of a table, to and from floats.
inline void half_load(const float* T, size_t off, int n, float* out) {
  const char* h = reinterpret_cast<const char*>(T) + 2 * off;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
#if defined(__aarch64__)
    // Widen eight half entries with FCVTL/FCVTL2. The AVX compatibility
    // layer can otherwise emulate these conversions with integer shifts.
    float16x8_t x;
    std::memcpy(&x, h + 2 * i, sizeof(x));
    vst1q_f32(out + i, vcvt_f32_f16(vget_low_f16(x)));
    vst1q_f32(out + i + 4, vcvt_high_f32_f16(x));
#else
    _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + 2 * i))));
#endif
  }
  for (; i < n; ++i) {
    uint16_t x;
    std::memcpy(&x, h + 2 * i, 2);
    out[i] = _cvtsh_ss(x);
  }
}
inline void half_store(float* T, size_t off, const float* in, int n) {
  char* h = reinterpret_cast<char*>(T) + 2 * off;
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(h + 2 * i),
                     _mm256_cvtps_ph(_mm256_loadu_ps(in + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  for (; i < n; ++i) {
    const uint16_t x = _cvtss_sh(in[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    std::memcpy(h + 2 * i, &x, 2);
  }
}

#if defined(__aarch64__)
// Only child reaches are used at opponent decisions.
template <int A, class Entry>
inline void match_opp_packed(const Entry* r, const float* x, float* next, int n, int stride) {
  const auto uniform = vdupq_n_f32(1.f / A), zero = vdupq_n_f32(0.f);
  for (int i=0; i<n; i+=4) {
    // Recompute the last few columns when n is not divisible by four.
    const int k = std::min(i, n - 4);
    float32x4_t y[A], sum{};
    for (int a=0; a<A; ++a) {
      float32x4_t v;
      if constexpr (sizeof(Entry) == sizeof(float)) v = vld1q_f32(r + a*n+k);
      else {
        float16x4_t h;
        std::memcpy(&h, r + 2 * (a*n+k), 8);
        v = vcvt_f32_f16(h);
      }
      y[a] = vbslq_f32(vcgeq_f32(v,zero), v, zero);
      sum += y[a];
    }
    const auto live = vcgtq_f32(sum, vdupq_n_f32(1e-30f));
    const auto inv = vbslq_f32(live, vdivq_f32(vdupq_n_f32(1.f), sum), zero);
    const auto w = vld1q_f32(x+k);
    for (int a=0; a<A; ++a)
      vst1q_f32(next+a*stride+k, w * vbslq_f32(vcgtq_f32(inv,zero), y[a]*inv, uniform));
  }
  for (int a=0; a<A; ++a) std::fill(next+a*stride+n, next+(a+1)*stride, 0.0f);
}
#endif

// A block of half-precision entries is stored divided by its scale (a power of two, kept per node; 0 means 1).
// After an update in stored units the block is brought back to a largest entry of about 512.
inline void half_rescale(float* b, int n, float& scale) {
#if defined(__aarch64__)
  // Independent partial maxima avoid a serial reduction dependency.
  __m128 best[4]{};
  int k = 0;
  for (; k + 16 <= n; k += 16)
    for (int j = 0; j < 4; ++j)
      best[j] = vmaxnmq_f32(best[j], vabsq_f32(vld1q_f32(b + k + 4*j)));
  __m128 x = vmaxnmq_f32(vmaxnmq_f32(best[0], best[1]), vmaxnmq_f32(best[2], best[3]));
  for (; k + 4 <= n; k += 4) x = vmaxnmq_f32(x, vabsq_f32(vld1q_f32(b + k)));
  float m = vmaxnmvq_f32(x);
  for (; k < n; ++k) m = std::max(m, std::fabs(b[k]));
#else
  float m = 0.0f;
#pragma omp simd reduction(max : m)
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(b[i]));
#endif
  if (scale == 0.0f) scale = 1.0f;
  if (m > 0.0f && (m > 8192.0f || m < 32.0f)) {
    const float f = std::exp2(std::ceil(std::log2(m / 512.0f)));
    const float inv = 1.0f / f;
    for (int i = 0; i < n; ++i) b[i] *= inv;
    scale *= f;
  }
}

struct Disc {
  float dp, dn, ds;
};
// t: the table's completed updates.
// street: 0 flop, 1 turn, 2 river. The weight of the average may differ on turn and river (gamma_t, gamma_r): the
// averages are read only at the end, so this changes no regret and no strategy the solve plays.
inline Disc discounts(double t, const Opts& o, int street = 0) {
  auto pw = [&](double x) { return t == 0 ? (x == 0 ? 1.0 : 0.0) : std::pow(t, x); };
  const double pa = pw(o.alpha), pb = pw(o.beta);
  const double g = street == 1 && o.gamma_t >= 0 ? o.gamma_t : street == 2 && o.gamma_r >= 0 ? o.gamma_r : o.gamma;
  Disc d;
  d.dp = static_cast<float>(pa / (pa + 1));
  d.dn = static_cast<float>(pb / (pb + 1));
  d.ds = static_cast<float>(std::pow(t / (t + 1), g));
  return d;
}

float* map_zero(size_t n) {
  if (n == 0) return nullptr;
  void* p = mmap(nullptr, n * sizeof(float), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
#ifdef MADV_HUGEPAGE
  madvise(p, n * sizeof(float), MADV_HUGEPAGE);   // the big tables: fewer TLB misses (this laptop's mode is madvise)
#endif
  return static_cast<float*>(p);
}

#include "allin.h"

struct Solver {
  AllIn ai;
  // For a flop-only search the turn strategy of a hand outside the input
  // range is unreachable and its average is never exported. Keep each
  // seat's turn rows in the original order, skipping only those hands.
  struct TurnSlots {
    struct Row { uint16_t first, end, card; };
    struct Hand { uint16_t a,b,same; };
    int n=0;
    std::vector<Row> rows;
    std::vector<Hand> hands;
    void build(const std::vector<int>& own,const std::vector<int>& opp) {
      n=(int(own.size())+7)&~7;
      int index[NS]{};
      for (int i=0; i<int(opp.size()); ++i) index[opp[i]]=i+1;
      for (int i=0; i<int(own.size()); ++i) {
        int s=own[i];
        auto a=grid().c1[s], b=grid().c2[s];
        if (!i || own[i-1]/4!=s/4) rows.push_back({uint16_t(i),uint16_t(i),a});
        ++rows.back().end;
        hands.push_back({a,b,uint16_t(index[s])});
      }
    }
    void fold(const TurnSlots& opp,const float* ro,double price,float* out) const {
      // Same groups and summation order as card_masses, including the
      // per-row double sum before adding into the lower card and total.
      double cm[52]{}, total=0;
      for (auto row : opp.rows) {
        double sum=0;
        for (int j=row.first; j<row.end; ++j) {
          sum+=ro[j];
          cm[opp.hands[j].b]+=ro[j];
        }
        total+=sum;
        cm[row.card]+=sum;
      }
      int i=0;
      for (auto h : hands)
        out[i++]=price*(total-cm[h.a]-cm[h.b]+(h.same ? ro[h.same-1] : 0.f));
      std::fill(out+i,out+n,0.f);
    }
  } turn_slots[2];
  // A control variate for a sampled turn deal. Accumulate per-unit-opponent-
  // reach predictions for all 49 cards. The flop sees their exact sum plus
  // the sampled prediction error. No side information or pretrained weights.
  struct Baseline {
    std::vector<float> values;
    int visits[49]{}, seen = 0;
    void correct(const std::vector<int>& sample, const float* rows, const float* ro, float* sum, bool center) {
      float mass = 0;
      for (int h = 0; h < NS; ++h) mass += ro[h];
      if (mass <= 1e-20f) return;
      if (values.empty()) values.resize(50 * NS);
      float* total = values.data() + 49 * NS;
      // Complete one sweep before using predictions. Read every prediction
      // before training it on the current observation.
      const float weight = seen == 49 ? mass : 0;
      const float sampled = weight * (49.0f / sample.size());
      // Learn only the deviations across turn cards. An additive shift
      // common to every turn cancels from the correction.
      float mean[NS];
      for (int h = 0; h < NS; ++h) {
        mean[h] = center ? sum[h] / 49.0f : 0.0f;
        sum[h] += weight * total[h];
      }
      const float inv = 1.0f / mass;
      for (int t : sample) {
        float* pred = values.data() + t * NS;
        if (!visits[t]) ++seen;
        const float rate = 1.0f / std::sqrt(float(++visits[t]));
#pragma omp simd
        for (int h = 0; h < NS; ++h) {
          sum[h] -= sampled * pred[h];
          const float delta = rate * ((rows[h] - mean[h]) * inv - pred[h]);
          pred[h] += delta;
          total[h] += delta;
        }
        rows += NS;
      }
    }
  };
  struct RiverEstimate {
    std::vector<float> prediction;
    uint64_t seen = 0;
  };
  std::vector<RiverEstimate> estimates[2];
  std::vector<Baseline> baseline[2];
  std::vector<int> probe;
  double raw_error = 0, corrected_error = 0;
  Game& G;
  Opts o;
  const Grid& g = grid();
  std::vector<BoardCS> cs;   // [49*49], filled for a < b
  std::vector<BoardCS> ex;   // the exact structure of every board (the evaluator's), built on demand
  // tables
  std::vector<float*> RF, SF;
  std::vector<float*> MF;                 // Predicted regret change or delayed flop strategy, mutually exclusive
  // mixk: per player and slot (iteration modulo mixk) the flop strategy as played and the values at the flop's exits
  std::vector<int> exit_of;               // flop exit node (a fold, an all-in, a turn deal) -> index, else -1
  int nexit = 0;
  std::vector<float> mixS[2], mixV[2];    // [slot][the player's flop action row][NS], [slot][exit][NS]
  std::vector<int> mixIt;                 // [slot] -> iteration, 0: empty
  std::vector<std::vector<float*>> SFx;   // the extra flop averages, one set of tables per entry of o.gammas
  float* RT[2] = {nullptr, nullptr};
  float* ST[2] = {nullptr, nullptr};
  float* RR[2] = {nullptr, nullptr};
  float* SR[2] = {nullptr, nullptr};
  float* RRs[2] = {nullptr, nullptr};   // half=1: the scales of the river regret and average blocks, per table owner
  float* SRs[2] = {nullptr, nullptr};   // (runout) and river action row
  size_t rsize[2] = {0, 0};
  std::vector<size_t> roff[2];
  std::vector<int> rrep;         // runout -> the runout whose river tables it uses (itself unless merged)
  // Table update counts (the t of the discounts): per turn card's turn tables and per river table owner. A visit's
  // number is fixed when the iteration's sample is drawn (tT, tCv, tRv), so the parallel traversal reads no counter.
  std::vector<uint32_t> cntR;
  uint32_t cntT[49];
  uint32_t tT[49];
  std::vector<uint32_t> tCv[49], tRv[49];
  // ttie: town[t] is the turn card whose game t is solved in (itself if not tied); tsl[t]: t's slot -> the owner's
  // slot; triv[t][r]: t's river -> the owner's river; tgrp: this iteration's turn cards (positions in sT) by owner.
  int town[49];
  std::vector<int16_t> tsl[49];
  int triv[49][49];
  int ntturn = 0;
  // siso: scp[t] is the lower turn card whose values t copies (-1: t is dealt); sperm[t]: t's slot -> the slot of
  // the same hand in that card's game; sorb: the orbits of hand slots (those with more than one slot).
  int scp[49];
  std::vector<int16_t> sperm[49];
  std::vector<std::vector<int>> sorb;
  int nscopy = 0, sgroup = 1;
  double sdbg[4] = {0, 0, 0, 0};   // siso=2: largest |own row - permuted row|, largest |value|, and their sums
  double ebr[2] = {0, 0};          // siso=2, evaluation: largest |a copy's own best-response row - the row through
                                   // the copied card|, and the largest |value| of those rows
  int sq[49][4];                   // siso: the suit permutation that takes turn card t to the card it copies
  bool xreplay = false;            // xcheck: the evaluation is being replayed on the copies' physical boards
  double xdiff[2] = {0, 0};        // xcheck: largest |physical row - row through the copied card|, largest |value|
  // ---- the judge by turn card (cut_out / cut_in) ----
  std::vector<int> tsel;           // not empty: the turn cards dealt (one group of a cut run)
  std::vector<int> leaf_of;        // flop chance node (a turn deal) -> its index among those, else -1
  int nleaf = 0;
  bool capturing = false;          // br_deal keeps the rows of the cards in `incap` (cutbuf) and returns zeros
  char incap[49];
  std::vector<float> cutbuf;       // [leaf][turn card][NS]
  bool mastering = false;          // the flop game over the cuts: deal_turn and br_deal read the cuts' rows
  bool lam_avg = false;            // the mixture br_deal reads: L's average (true) or its current one
  std::vector<std::vector<float>> cuts;   // [cut][leaf][turn card][NS]
  std::vector<std::array<char, 49>> cmask;   // [cut][turn card]: the cut has rows of that card
  std::vector<float> frozenv;      // cut_out with tpart: [leaf][turn card][NS], the rows of the cards outside the group
  int pos_of[49];                  // tsel: turn card -> its position in the group, or -1
  std::vector<float> lamR, lamS;   // [leaf][turn card][cut]: the mixing player's regrets and average
  std::vector<std::vector<float>> sdrow;  // flop showdown node -> its row for the other player (a constant)
  std::vector<std::vector<int>> tgrp;
  std::vector<int> tml[49];      // per owner: the turn cards solved in its game (itself first)
  std::vector<float> crM[49];    // tmem: their credits
  float wTv[49];                 // this iteration's weight of a dealt turn card
  int kF[2] = {0, 0};
  bool frzT = false, frzR = false;   // flopx: this traversal leaves the turn's / the river's regrets as they are
  std::vector<Arena> arena;
  // the iteration's sample
  std::vector<int> sT;
  std::vector<int> sR[49];       // sampled single rivers (stratum f: every river without rmerge)
  std::vector<int> sC[49];       // sampled river classes (stratum n), indices into rcls[t]
  struct RCls {
    std::vector<int> krs;        // the class's rivers
    int rep = 0, rank = 0;
    uint64_t mask = 0;           // its cards
    unsigned suits = 0;          // their suits
    // Boards with a flush suit (the per-slot path): slot -> class for every hand that is live on some river of the
    // unit. A hand that holds the representative river card takes the class of its twin with another of the
    // unit's cards in that place (the same class on the rivers it is live on).
    std::vector<uint16_t> ucls[2];
    std::vector<uint16_t> upe_off[2], upe_cls[2], upe_mask[2];   // ucls by rank pair, as Side::pe_*
  };
  std::vector<RCls> rcls[49];    // per turn card: merged classes of same-rank rivers (boards without a flush suit)
  std::vector<int> single[49];   // per turn card: the rivers solved one by one
  // rtie: trep[turn * 49 + river] is the runout whose tables this one uses (itself if not tied; a river merged
  // into a same-rank unit points where the unit's representative points); tperm[p][...]: the class of this board ->
  // the row of those tables (empty: the same order).
  std::vector<int> trep;
  std::vector<std::vector<uint16_t>> tperm[2];
  std::vector<float> ones;       // 1.0 per class: the weights of the tied update
  int ntied = 0;
  uint64_t maskN[49], maskF[49]; // cards of the merged classes / of the single rivers
  uint16_t tok16[49][NP];        // per turn card and pair: slots that are hands off the flop and the turn card
  std::vector<uint16_t> tcls[49];   // turncls: per turn card, slot -> turn class (0xFFFF: no live hand)
  int ntc[49];
  // The river sample of a turn card: every unit has a visiting rate (visits per iteration) and a credit that grows
  // by the rate each iteration; the units with the most credit are visited (credit minus one), with weight
  // 1 / (44 x rate). A unit's total weight over any stretch of iterations is exact up to one visit.
  std::vector<float> piC[49], crC[49], wC[49];   // merged classes: rate, credit, this iteration's weights (as sC)
  std::vector<float> piR[49], crR[49], wR[49];   // single rivers (as sR)
  double phC[49], phR[49];                       // the fractional part of the number of visits owed
  float* scT = nullptr;
  std::vector<int> permT;
  size_t posT = 0;
  std::mt19937_64 rng;
  Disc dF{0, 0, 0};
  double solve_s = 0;
  int done = 0;
  double imp_norm[2] = {1, 1};   // per opponent: its root mass times the chips at stake at the root
  double range_mass[2] = {1, 1};

  explicit Solver(Game& gm, const Opts& op) : G(gm), o(op), rng(op.seed) {
    omp_set_num_threads(o.threads);
    // Denormal floats are flushed to zero in every thread: a reach of 1e-40 once gave 1/x = inf and NaN regrets
    // (uniform play in whole river classes) in a lock-game solve; with this a reach is zero or invertible.
    flush_denormals();
#pragma omp parallel
    {
      flush_denormals();
    }
    if (o.wide_average && ((o.wide_average != 1 && o.wide_average != 24) || !o.half || !o.avg_river || !o.direct || o.avgp != -1 ||
        !o.cut_in.empty() || !o.cut_out.empty()))
      throw std::runtime_error("wide_average needs per-hand traversal and half regrets");
    if (o.skip_locked_zero && (!o.batch || !o.direct || (o.lock != 0 && o.lock != 1) ||
        !o.prior.empty() || !o.cut_in.empty() || !o.cut_out.empty()))
      throw std::runtime_error("skip_locked_zero requires one stationary flop lock in a direct batch solve");
    if (o.seed_weight != 1 && (!o.variance_seed || o.prior.empty() ||
        !(o.seed_weight > 0 && o.seed_weight <= 100)))
      throw std::runtime_error("seed_weight requires a scaled opening prior");
    if (o.flop_delay < 1 || (o.flop_delay > 1 && (o.fpred > 0 || o.lock != -1)))
      throw std::runtime_error("flop_delay requires ordinary, unlocked flop regret matching");
    if (o.opponent_mix && (!(o.opponent_mix > 0 && o.opponent_mix <= 1) || o.lock != -1 ||
        o.avg_river || o.eval_every >= 0 || !o.load_flop.empty()))
      throw std::runtime_error("opponent_mix requires an unlocked training run");
    if (o.checkdown && (!(o.checkdown > 0 && o.checkdown <= 2) || o.groups != 1 || !o.exact_ai || o.rtie ||
        o.ttie || o.inner || o.prune || o.trainsub || o.lazy || o.eval_every >= 0 || o.avg_river))
      throw std::runtime_error("checkdown requires an ordinary sampled matrix solve");
    if (o.direct && (o.groups || o.flopx > 1 || o.inner || o.exactpay || o.rtie || o.ttie ||
        o.dsplit || o.trainsub || o.usage))
      throw std::runtime_error("direct needs per-hand, untied river updates");
    if (o.packed && !o.direct)
      throw std::runtime_error("packed payoffs require a per-hand solve");
    if (o.river_rate) {
      if (!(o.river_rate > 0 && o.river_rate <= 1) || o.inner || o.prune || o.lazy || o.trainsub
          || o.exactpay || o.rtie || o.ttie || o.eval_every >= 0 || o.avg_river || !o.exact_ai)
        throw std::runtime_error("river_rate requires a sampled matrix solve");
      for (auto& a : estimates) a.resize(G.nd.size() * 49);
    }
    if (o.turn_baseline) {
      if (o.tmem || o.kt >= 49 || !o.cut_out.empty() || !o.cut_in.empty())
        throw std::runtime_error("turn_baseline requires a sampled turn solve");
      for (auto& b : baseline) b.resize(G.nd.size());
    }
    if (o.exact_ai) {
      if (o.ttie > 0 || o.tclass || !o.cut_out.empty() || !o.cut_in.empty())
        throw std::runtime_error("exact_ai needs physical turn hand supports and no cut solver");
      // The grouped rank lift and factored all-in matrix both subtract
      // blocked masses in float. Keep the grouped strategy columns, but
      // use our existing physical-card traversal on concentrated ranges.
      // This also covers the public memory probe and fixed EV replay.
      if (G.banded && o.groups == 1 && o.batch && !o.avg_river && o.eval_every < 0) {
        o.exactpay = 1;
        o.factor_ai = 0;
      }
      ai.build(G, o.threads, o.factor_ai);
      if (o.groups==1 && o.batch && !o.avg_river && o.eval_every<0 && o.lock==-1 &&
          o.kt==49 && !o.tmem && !o.prune && !o.trainsub && !o.inner &&
          o.siso<=1 && !o.exactpay && !o.ttie && !o.rtie && !o.lazy &&
          !o.turncls && !o.turn_baseline && !o.usage && !o.adapt_it && o.flopx==1 &&
          !o.checkdown && !o.mixk && o.mask_cfg.empty() && o.mask_cfg2.empty() &&
          o.load_regrets.empty() && o.save_regrets.empty() && o.save_state.empty() &&
          o.load_state.empty() && G.nlive[0]>kSparse && G.nlive[1]>kSparse &&
          G.nlive[0]<=768 && G.nlive[1]<=768 &&
          ai.slots[0].size()==size_t(G.nlive[0]) && ai.slots[1].size()==size_t(G.nlive[1])) {
        for (int p=0;p<2;++p) turn_slots[p].build(ai.slots[p],ai.slots[1-p]);
      }
    }
    arena.resize(o.threads);
    for (auto& a : arena) a.init(size_t(8) << 20);
    cs.resize(49 * 49);
#pragma omp parallel for schedule(dynamic, 8)
    for (int ab = 0; ab < 49 * 49; ++ab) {
      const int a = ab / 49, b = ab % 49;
      if (a < b || (o.dsplit == 2 && a != b))
        build_board(G, G.card[a], G.card[b], o.groups, o.nb, cs[ab], o.direct, o.dsplit, o.packed);
    }
    // River tables: one set per runout, or (rmerge) one per turn card and class of river cards. Two rivers of one
    // rank on boards without a flush suit have the same classes in the same order (checked), so one table fits both.
    rrep.resize(49 * 49);
    for (int ab = 0; ab < 49 * 49; ++ab) rrep[ab] = ab;
    if (o.rmerge && o.groups >= 1) {
      auto same_side = [](const Side& x, const Side& y) {
        return x.B == y.B && x.g1 == y.g1 && x.g2 == y.g2 && x.lo == y.lo && x.hi == y.hi && x.pcls == y.pcls &&
               x.same == y.same;
      };
      for (int a = 0; a < 49; ++a) {
        int first[13];
        for (int& x : first) x = -1;
        for (int b = 0; b < 49; ++b) {
          if (a == b || (bcs(a, b).split && o.dsplit != 2) ||
              (bcs(a, b).X >= 0 && card_suit(G.card[b]) == bcs(a, b).X))
            continue;
          const int rk = card_rank(G.card[b]);
          if (first[rk] < 0) {
            first[rk] = b;
            continue;
          }
          const BoardCS &u = bcs(a, first[rk]), &w = bcs(a, b);
          if (same_side(u.s[0], w.s[0]) && same_side(u.s[1], w.s[1])) rrep[a * 49 + b] = a * 49 + first[rk];
        }
      }
    }
    // Tied units. Two river units of one turn card (two ranks that are not on the board; or two flush-making cards
    // of such ranks) are the same game up to which hands pair the river, once the two ranks are swapped in every
    // hand: the classes then correspond one to one. Where the showdown order of the corresponding classes also
    // agrees to o.rtie (mean shift of a class's position among the opponent's classes), the units share their
    // tables: every visit of one trains all.
    trep = rrep;
    for (int p = 0; p < 2; ++p) tperm[p].assign(49 * 49, {});
    ones.assign(512, 1.0f);
    if (o.rtie > 0 && o.groups == 1 && !o.exactpay) {
      bool onboard[13] = {false};
      for (int i = 0; i < 3; ++i) onboard[card_rank(G.flop[i])] = true;
      for (int a = 0; a < 49; ++a) {
        std::vector<int> owners;
        const int ra = card_rank(G.card[a]);
        for (int b = 0; b < 49; ++b) {
          if (a == b || rrep[a * 49 + b] != a * 49 + b) continue;
          const int cb = G.card[b], x = card_rank(cb);
          if (onboard[x] || x == ra) continue;
          const BoardCS& V = bcs(a, b);
          bool tied = false;
          for (int u : owners) {
            const int cu = G.card[u], y = card_rank(cu);
            const BoardCS& U = bcs(a, u);
            if (card_suit(cu) != card_suit(cb) || U.X != V.X || U.split != V.split) continue;
            std::vector<uint16_t> pm[2];
            bool ok = true;
            double dis = 0, dmx = 0;
            for (int p = 0; p < 2 && ok; ++p) {
              const Side &su = U.s[p], &sv = V.s[p];
              if (su.B != sv.B || U.s[1 - p].B != V.s[1 - p].B) {
                ok = false;
                break;
              }
              pm[p].assign(sv.B, 0xFFFF);
              std::vector<char> used(su.B, 0);
              auto sw = [&](int c) {
                const int r = card_rank(c);
                return r == x ? 4 * y + card_suit(c) : r == y ? 4 * x + card_suit(c) : c;
              };
              for (int sl = 0; sl < NS && ok; ++sl) {
                const int i = sv.cls[sl];
                if (i == 0xFFFF) continue;
                const int s2 = g.slot_of[sw(g.c1[sl])][sw(g.c2[sl])];
                const int j = s2 >= 0 ? su.cls[s2] : 0xFFFF;
                if (j == 0xFFFF) ok = false;
                else if (pm[p][i] == 0xFFFF) {
                  if (used[j]) ok = false;
                  pm[p][i] = static_cast<uint16_t>(j);
                  used[j] = 1;
                } else if (pm[p][i] != j) ok = false;
              }
              if (!ok) break;
              double d = 0;
              for (int i = 0; i < sv.B; ++i) {
                if (pm[p][i] == 0xFFFF) {
                  ok = false;
                  break;
                }
                const double di = std::abs(int(sv.lo[i]) - int(su.lo[pm[p][i]])) + std::abs(int(sv.hi[i]) - int(su.hi[pm[p][i]]));
                d += di;
                dmx = std::max(dmx, di / (2.0 * V.s[1 - p].B));
              }
              dis = std::max(dis, d / (2.0 * sv.B * V.s[1 - p].B));
            }
            if (!ok || dis > 1 - o.rtie || dmx > o.rtmax) continue;
            trep[a * 49 + b] = a * 49 + u;
            for (int p = 0; p < 2; ++p) tperm[p][a * 49 + b] = pm[p];
            tied = true;
            ++ntied;
            break;
          }
          if (!tied) owners.push_back(b);
        }
      }
      for (int ab = 0; ab < 49 * 49; ++ab)
        if (rrep[ab] != ab) {
          trep[ab] = trep[rrep[ab]];
          for (int p = 0; p < 2; ++p) tperm[p][ab] = tperm[p][rrep[ab]];
        }
    }
    cntR.assign(49 * 49, 0);
    for (int t = 0; t < 49; ++t) {
      cntT[t] = 0;
      town[t] = t;
      for (int r = 0; r < 49; ++r) triv[t][r] = r;
    }
    if (o.ttie > 0 && o.groups == 1 && !o.exactpay) {
      bool onflop[13] = {false};
      for (int i = 0; i < 3; ++i) onflop[card_rank(G.flop[i])] = true;
      std::vector<int> owners;
      for (int a = 0; a < 49; ++a) {
        const int ca = G.card[a], x = card_rank(ca);
        if (onflop[x]) continue;
        bool tied = false;
        for (int u : owners) {
          const int cu = G.card[u], y = card_rank(cu);
          if (card_suit(cu) != card_suit(ca)) continue;
          auto sw = [&](int c) {
            const int r = card_rank(c);
            return r == x ? 4 * y + card_suit(c) : r == y ? 4 * x + card_suit(c) : c;
          };
          std::vector<int16_t> m(NS, -1);
          bool ok = true;
          for (int sl = 0; sl < NS && ok; ++sl) {
            if (g.c1[sl] == 255) continue;
            const int s2 = g.slot_of[sw(g.c1[sl])][sw(g.c2[sl])];
            if (s2 < 0) ok = false;
            m[sl] = static_cast<int16_t>(s2);
          }
          double dis = 0, dmx = 0;
          int rv[49];
          int bad = ok ? 0 : 1;
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : dis, bad) reduction(max : dmx)
          for (int b = 0; b < 49; ++b) {
            if (b == a || bad) continue;
            const int b2 = G.cidx[sw(G.card[b])];
            if (b2 < 0 || b2 == u) {
              ++bad;
              continue;
            }
            rv[b] = b2;
            const BoardCS &V = bcs(a, b), &U = bcs(u, b2);
            bool good = U.X == V.X && U.split == V.split;
            for (int p = 0; p < 2 && good; ++p) {
              const Side &sv = V.s[p], &su = U.s[p];
              if (su.B != sv.B || U.s[1 - p].B != V.s[1 - p].B) {
                good = false;
                break;
              }
              std::vector<int> pm(sv.B, -1);
              std::vector<char> used(su.B, 0);
              for (int sl = 0; sl < NS && good; ++sl) {
                const int i = sv.cls[sl];
                if (i == 0xFFFF) continue;
                const int j = su.cls[m[sl]];
                if (j == 0xFFFF) good = false;
                else if (pm[i] < 0) {
                  if (used[j]) good = false;
                  pm[i] = j;
                  used[j] = 1;
                } else if (pm[i] != j) good = false;
              }
              double d = 0;
              for (int i = 0; i < sv.B && good; ++i) {
                if (pm[i] < 0) good = false;
                else {
                  const double di = std::abs(int(sv.lo[i]) - int(su.lo[pm[i]])) + std::abs(int(sv.hi[i]) - int(su.hi[pm[i]]));
                  d += di;
                  dmx = std::max(dmx, di / (2.0 * V.s[1 - p].B));
                }
              }
              dis += d / (2.0 * sv.B * V.s[1 - p].B) / 96.0;   // the mean over 48 rivers and two players
            }
            if (!good) ++bad;
          }
          if (bad || dis > 1 - o.ttie || dmx > o.ttmax) continue;
          town[a] = u;
          tsl[a] = m;
          for (int b = 0; b < 49; ++b)
            if (b != a) triv[a][b] = rv[b];
          tied = true;
          ++ntturn;
          break;
        }
        if (!tied) owners.push_back(a);
      }
    }
    for (int t = 0; t < 49; ++t) scp[t] = -1;
    if (o.siso) {
      if (o.kt < 49 || o.tmem > 0) throw std::runtime_error("siso needs every turn card dealt (kt=49, tmem=0)");
      // With a locked flop strategy (the lock game) the reduction is exact only if that strategy is the same for the
      // hands of an orbit (flop_asymmetry() says how far it is from that). The evaluation does not rely on it: on a
      // copied turn card the stored strategy is DEFINED as the copied card's with the hands permuted, and the best
      // response against that is taken exactly (br_deal), whatever the reaches are.
      std::vector<std::array<int, 4>> grp;
      int pm[4] = {0, 1, 2, 3};
      auto image = [](const int* q, int c) { return 4 * card_rank(c) + q[card_suit(c)]; };
      do {
        uint64_t fm = 0;
        for (int i = 0; i < 3; ++i) fm |= 1ull << image(pm, G.flop[i]);
        bool ok = fm == G.flopmask;
        for (int sl = 0; sl < NS && ok; ++sl) {
          if (g.c1[sl] == 255) continue;
          const int s2 = g.slot_of[image(pm, g.c1[sl])][image(pm, g.c2[sl])];
          for (int p = 0; p < 2; ++p) ok = ok && G.range[p][s2] == G.range[p][sl];
        }
        if (ok) grp.push_back({pm[0], pm[1], pm[2], pm[3]});
      } while (std::next_permutation(pm, pm + 4));
      sgroup = static_cast<int>(grp.size());
      if (sgroup > 1) {
        for (int t = 0; t < 49; ++t) {
          int best = t;
          const int* bq = nullptr;
          for (const auto& q : grp) {
            const int u = G.cidx[image(q.data(), G.card[t])];
            if (u < best) {
              best = u;
              bq = q.data();
            }
          }
          if (best == t) continue;
          scp[t] = best;
          for (int k = 0; k < 4; ++k) sq[t][k] = bq[k];
          sperm[t].assign(NS, -1);
          for (int sl = 0; sl < NS; ++sl)
            if (g.c1[sl] != 255) sperm[t][sl] = g.slot_of[image(bq, g.c1[sl])][image(bq, g.c2[sl])];
          ++nscopy;
        }
        std::vector<char> seen(NS, 0);
        for (int sl = 0; sl < NS; ++sl) {
          if (g.c1[sl] == 255 || seen[sl] || !(G.ok16[sl >> 4] >> (sl & 15) & 1)) continue;
          std::vector<int> orb;
          for (const auto& q : grp) {
            const int s2 = g.slot_of[image(q.data(), g.c1[sl])][image(q.data(), g.c2[sl])];
            if (!seen[s2]) {
              seen[s2] = 1;
              orb.push_back(s2);
            }
          }
          if (orb.size() > 1) {
            std::sort(orb.begin(), orb.end());
            sorb.push_back(orb);
          }
        }
      }
    }
    for (int t = 0; t < 49; ++t) tml[town[t]].push_back(t);
    {
      std::uniform_real_distribution<float> U01(0.0f, 1.0f);
      for (int t = 0; t < 49; ++t) {
        crM[t].resize(tml[t].size());
        for (float& x : crM[t]) x = U01(rng);
      }
    }
    leaf_of.assign(G.nd.size(), -1);
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (G.nd[i].type == NodeType::kChance && G.nd[i].chance_depth == 0) leaf_of[i] = nleaf++;
    sdrow.resize(G.nd.size());
    RF.assign(G.nd.size(), nullptr);
    SF.assign(G.nd.size(), nullptr);
    for (size_t i = 0; i < G.nd.size(); ++i) {
      const Node& nd = G.nd[i];
      if (nd.type != NodeType::kDecision || nd.chance_depth != 0) continue;
      RF[i] = alloc_f(static_cast<size_t>(nd.num_children) * NS);
      SF[i] = alloc_f(static_cast<size_t>(nd.num_children) * NS);
      if (o.fpred > 0 || o.flop_delay > 1) {
        if (MF.empty()) MF.assign(G.nd.size(), nullptr);
        MF[i] = alloc_f(static_cast<size_t>(nd.num_children) * NS);
        std::memset(MF[i], 0, static_cast<size_t>(nd.num_children) * NS * sizeof(float));
      }
    }
    if (o.mixk > 0) {
      exit_of.assign(G.nd.size(), -1);
      for (size_t i = 0; i < G.nd.size(); ++i)
        if (G.nd[i].chance_depth == 0 && G.nd[i].type != NodeType::kDecision) exit_of[i] = nexit++;
      for (int p = 0; p < 2; ++p) {
        mixS[p].assign(static_cast<size_t>(o.mixk) * G.rows[0][p] * NS, 0.0f);
        mixV[p].assign(static_cast<size_t>(o.mixk) * nexit * NS, 0.0f);
      }
      mixIt.assign(o.mixk, 0);
    }
    SFx.assign(o.gammas.size(), std::vector<float*>(G.nd.size(), nullptr));
    for (auto& v : SFx)
      for (size_t i = 0; i < G.nd.size(); ++i)
        if (RF[i]) v[i] = alloc_f(static_cast<size_t>(G.nd[i].num_children) * NS);
    for (int p = 0; p < 2; ++p) {
      RT[p] = map_zero(static_cast<size_t>(49) * G.rows[1][p] * NS);
      ST[p] = map_zero(static_cast<size_t>(49) * G.rows[1][p] * NS);
      roff[p].assign(49 * 49, 0);
      size_t off = 0;
      for (int a = 0; a < 49; ++a)
        for (int b = 0; b < 49; ++b) {
          if (a == b) continue;
          if (trep[a * 49 + b] != a * 49 + b) continue;
          roff[p][a * 49 + b] = off;
          off += static_cast<size_t>(G.rows[2][p]) * side(a, b, p).B;
        }
      for (int ab = 0; ab < 49 * 49; ++ab) roff[p][ab] = roff[p][trep[ab]];
      rsize[p] = off;
      RR[p] = map_zero(o.half ? (off + 1) / 2 : off);
      if (o.avg_river) SR[p] = map_zero(average_words(p));
      if (o.half) {
        RRs[p] = map_zero(static_cast<size_t>(49) * 49 * G.rows[2][p]);
        SRs[p] = map_zero(static_cast<size_t>(49) * 49 * G.rows[2][p]);
      }
    }
    for (int p = 0; p < 2; ++p) {
      double m = 0;
      for (int s2 = 0; s2 < NS; ++s2) m += G.range[p][s2];
      imp_norm[p] = m * (G.nd[0].pot + std::min(G.nd[0].stack[0], G.nd[0].stack[1]));
      range_mass[p] = m;
    }
    if (o.exactpay) build_exact();
    if (o.lazy > 0) {
      int nrb = 0;
      rbi.assign(G.nd.size(), -1);
      for (size_t i = 0; i < G.nd.size(); ++i) {
        const Node& nd = G.nd[i];
        if ((nd.type == NodeType::kChance && nd.chance_depth == 1) || (nd.type == NodeType::kShowdown && nd.chance_depth <= 1))
          rbi[i] = nrb++;
      }
      for (int p = 0; p < 2; ++p) {
        lzh[p].assign(static_cast<size_t>(nrb) * 49, LzHead());
        lzv[p] = map_zero(static_cast<size_t>(nrb) * 49 * NS);
      }
    }
    init45();
    amask.assign(G.nd.size(), 0);
    urow.assign(G.nd.size(), -1);
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (G.nd[i].type == NodeType::kDecision && G.nd[i].chance_depth >= 1) {
        if (G.nd[i].num_children > 32) throw std::runtime_error("more than 32 actions at a node");
        urow[i] = nU;
        nU += G.nd[i].num_children;
      }
    useacc.assign(static_cast<size_t>(49) * nU, 0.0);
    jacc.assign(static_cast<size_t>(49) * G.nd.size(), 0.0);
    if (!o.mask_cfg.empty()) mask_from_config(o.mask_cfg, o.mask_split + 1, 1 << 20);
    if (!o.mask_cfg2.empty()) {
      if (o.mask_split < 0) throw std::runtime_error("mask_cfg2 needs mask_split");
      mask_from_config(o.mask_cfg2, 0, o.mask_split);
    }
    recompile();
    scT = alloc_f(NS);
    shuffle_turn();
    if (o.turncls)
      for (int t = 0; t < 49; ++t) {
        int cnt[4] = {0, 0, 0, 0};
        for (int i = 0; i < 3; ++i) ++cnt[card_suit(G.flop[i])];
        ++cnt[card_suit(G.card[t])];
        std::vector<int> ids(NP * 25, -1);
        tcls[t].assign(NS, 0xFFFF);
        ntc[t] = 0;
        for (int sl = 0; sl < NS; ++sl) {
          const int P = sl >> 4, k = sl & 15;
          if (g.c1[sl] == 255 || !(G.ok16[P] >> k & 1) || g.c1[sl] == G.card[t] || g.c2[sl] == G.card[t]) continue;
          int l1 = cnt[k >> 2] >= 2 ? (k >> 2) + 1 : 0, l2 = cnt[k & 3] >= 2 ? (k & 3) + 1 : 0;
          if (g.pr1[P] == g.pr2[P] && l1 > l2) std::swap(l1, l2);
          int& id = ids[P * 25 + l1 * 5 + l2];
          if (id < 0) id = ntc[t]++;
          tcls[t][sl] = static_cast<uint16_t>(id);
        }
      }
    const bool merge = o.rmerge && o.groups >= 1 && !o.exactpay;
    for (int t = 0; t < 49; ++t) {
      maskN[t] = maskF[t] = 0;
      for (int P = 0; P < NP; ++P) {
        tok16[t][P] = 0;
        for (int k = 0; k < 16; ++k) {
          const int sl = P * 16 + k;
          if ((G.ok16[P] >> k & 1) && g.c1[sl] != G.card[t] && g.c2[sl] != G.card[t])
            tok16[t][P] |= static_cast<uint16_t>(1u << k);
        }
      }
      std::vector<int> cls_of(49, -1);
      for (int r = 0; r < 49; ++r) {
        if (r == t) continue;
        if (!merge || (bcs(t, r).split && o.dsplit != 2) ||
            (bcs(t, r).X >= 0 && card_suit(G.card[r]) == bcs(t, r).X)) {
          single[t].push_back(r);
          maskF[t] |= 1ull << G.card[r];
          continue;
        }
        const int rep = rrep[t * 49 + r] % 49;
        if (cls_of[rep] < 0) {
          cls_of[rep] = static_cast<int>(rcls[t].size());
          rcls[t].push_back(RCls());
          rcls[t].back().rep = rep;
          rcls[t].back().rank = card_rank(G.card[rep]);
        }
        RCls& c = rcls[t][cls_of[rep]];
        c.krs.push_back(r);
        c.mask |= 1ull << G.card[r];
        c.suits |= 1u << card_suit(G.card[r]);
        maskN[t] |= 1ull << G.card[r];
      }
      for (RCls& c : rcls[t]) {
        if ((bcs(t, c.rep).X < 0 && !bcs(t, c.rep).split) || c.krs.size() < 2) continue;
        const int crep = G.card[c.rep];
        for (int p = 0; p < 2; ++p) {
          const Side& sd = side(t, c.rep, p);
          c.ucls[p] = sd.cls;
          for (int sl = 0; sl < NS; ++sl) {
            if (g.c1[sl] == 255 || (g.c1[sl] != crep && g.c2[sl] != crep)) continue;
            // The original hand can be legal on another member even when
            // changing one of its suits drops it out of the preflop range.
            for (int kr : c.krs) {
              const int j = side(t, kr, p).cls[sl];
              if (j != 0xFFFF) {
                c.ucls[p][sl] = j;
                break;
              }
            }
          }
          c.upe_off[p].assign(NP + 1, 0);
          for (int P = 0; P < NP; ++P) {
            c.upe_off[p][P] = static_cast<uint16_t>(c.upe_cls[p].size());
            const size_t e0 = c.upe_cls[p].size();
            for (int k = 0; k < 16; ++k) {
              const int j = c.ucls[p][P * 16 + k];
              if (j == 0xFFFF) continue;
              size_t e = e0;
              while (e < c.upe_cls[p].size() && c.upe_cls[p][e] != j) ++e;
              if (e == c.upe_cls[p].size()) {
                c.upe_cls[p].push_back(static_cast<uint16_t>(j));
                c.upe_mask[p].push_back(0);
              }
              c.upe_mask[p][e] |= static_cast<uint16_t>(1u << k);
            }
          }
          c.upe_off[p][NP] = static_cast<uint16_t>(c.upe_cls[p].size());
        }
      }
      // visiting rates: a table with n member units of this turn card gets a share proportional to n^galloc
      std::uniform_real_distribution<float> U01(0.0f, 1.0f);
      auto rates = [&](size_t n, double k, const std::function<int(size_t)>& owner, std::vector<float>& pi,
                       std::vector<float>& cr, double& ph) {
        pi.assign(n, 1.0f);
        cr.assign(n, 0.0f);
        ph = U01(rng);
        if (n == 0 || k >= static_cast<double>(n)) return;
        std::vector<double> a(n);
        for (size_t u = 0; u < n; ++u) {
          int m = 0;
          for (size_t v = 0; v < n; ++v) m += owner(v) == owner(u);
          a[u] = std::pow(static_cast<double>(m), o.galloc - 1.0);
        }
        // scaled to k visits per iteration in all; no unit more than once per iteration
        std::vector<char> capped(n, 0);
        for (int round = 0; round < 8; ++round) {
          double free_k = k, sum = 0;
          for (size_t u = 0; u < n; ++u) {
            if (capped[u]) free_k -= 1.0;
            else sum += a[u];
          }
          bool again = false;
          for (size_t u = 0; u < n; ++u) {
            if (capped[u]) continue;
            const double x = sum > 0 ? free_k * a[u] / sum : 0.0;
            if (x > 1.0) {
              capped[u] = 1;
              again = true;
            } else {
              pi[u] = static_cast<float>(x);
            }
          }
          if (!again) break;
        }
        for (size_t u = 0; u < n; ++u) {
          if (capped[u]) pi[u] = 1.0f;
          cr[u] = U01(rng);
        }
      };
      rates(rcls[t].size(), o.kr, [&](size_t c) { return trep[t * 49 + rcls[t][c].rep]; }, piC[t], crC[t], phC[t]);
      rates(single[t].size(), merge ? o.kf : o.kr, [&](size_t i) { return trep[t * 49 + single[t][i]]; }, piR[t],
            crR[t], phR[t]);
    }
  }

  // The class structure of a runout: a is the turn card, b the river card (the order matters only with dsplit=2).
  const BoardCS& bcs(int a, int b) const { return a < b || o.dsplit == 2 ? cs[a * 49 + b] : cs[b * 49 + a]; }
  const Side& side(int a, int b, int p) const { return bcs(a, b).s[p]; }

  size_t average_words(int p) const {
    if (o.wide_average == 24) return (3 * rsize[p] + 3) / 4;
    return o.half && !o.wide_average ? (rsize[p] + 1) / 2 : rsize[p];
  }

  size_t storage_bytes() const {
    size_t b = 0;
    for (int p = 0; p < 2; ++p) {
      b += static_cast<size_t>(o.avg_river ? 2 : 1) * 49 * G.rows[1][p] * NS * sizeof(float);
      b += rr_bytes(p);
      if (o.avg_river) b += average_words(p) * sizeof(float);
    }
    return b;
  }

  // The order in which turn cards are dealt when kt < 49: rounds of one card per rank (ranks and the card of each
  // rank in random order), so that kt = 13 deals every rank once per iteration and every card once in four.
  void shuffle_turn() {
    std::vector<int> by[13], ranks(13);
    for (int i = 0; i < 49; ++i) by[card_rank(G.card[i])].push_back(i);
    for (auto& v : by) std::shuffle(v.begin(), v.end(), rng);
    permT.clear();
    for (int round = 0; round < 4; ++round) {
      for (int r = 0; r < 13; ++r) ranks[r] = r;
      std::shuffle(ranks.begin(), ranks.end(), rng);
      for (int r : ranks)
        if (static_cast<int>(by[r].size()) > round) permT.push_back(by[r][round]);
    }
    posT = 0;
  }

  // ---- the iteration's sample of runouts ----
  void draw() {
    sT.clear();
    if (!tsel.empty()) {   // a cut run's group: these turn cards only
      sT = tsel;
    } else if (o.kt >= 49) {
      for (int i = 0; i < 49; ++i) sT.push_back(i);
    } else {
      for (int i = 0; i < o.kt; ++i) {
        if (posT == permT.size()) shuffle_turn();
        sT.push_back(permT[posT++]);
      }
      std::sort(sT.begin(), sT.end());
      sT.erase(std::unique(sT.begin(), sT.end()), sT.end());
    }
    if (o.turn_baseline == 2) {
      // Identify the usual sample, then train on all turns. Neither noisy
      // estimate influences this trajectory.
      probe = sT;
      sT.clear();
      for (int t = 0; t < 49; ++t) sT.push_back(t);
    }
    for (int t = 0; t < 49; ++t) wTv[t] = tsel.empty() ? static_cast<float>(49.0 / sT.size()) : 1.0f;
    if (!tsel.empty()) {
      for (int t = 0; t < 49; ++t) pos_of[t] = -1;
      for (size_t i = 0; i < sT.size(); ++i) pos_of[sT[i]] = static_cast<int>(i);
    }
    if (o.tmem > 0 && o.kt >= 49) {
      // of a tied group, the tmem members with the most credit are dealt
      sT.clear();
      for (int w = 0; w < 49; ++w) {
        const int n = static_cast<int>(tml[w].size());
        if (n == 0) continue;
        if (n <= o.tmem) {
          for (int t : tml[w]) sT.push_back(t);
          continue;
        }
        std::vector<int> got;
        for (float& x : crM[w]) x += static_cast<float>(o.tmem) / n;
        for (int i = 0; i < o.tmem; ++i) {
          int best = -1;
          for (int u = 0; u < n; ++u)
            if (std::find(got.begin(), got.end(), u) == got.end() && (best < 0 || crM[w][u] > crM[w][best])) best = u;
          crM[w][best] -= 1.0f;
          got.push_back(best);
        }
        for (int u : got) {
          sT.push_back(tml[w][u]);
          wTv[tml[w][u]] = static_cast<float>(n) / o.tmem;
        }
      }
      std::sort(sT.begin(), sT.end());
    }
    for (int s = 0; s < NS; ++s) scT[s] = (G.ok16[s >> 4] >> (s & 15) & 1) ? static_cast<float>(1.0 / 45.0) : 0.0f;
    // k visits owed this iteration (fractions carry over); the units with the most credit are visited
    auto pick = [](const std::vector<float>& pi, std::vector<float>& cr, double k, double& ph, std::vector<int>& out,
                   std::vector<float>& w) {
      out.clear();
      w.clear();
      const int n = static_cast<int>(pi.size());
      if (n == 0) return;
      if (k >= n) {
        for (int u = 0; u < n; ++u) {
          out.push_back(u);
          w.push_back(static_cast<float>(1.0 / 44.0));
        }
        return;
      }
      const int cnt = static_cast<int>(std::floor(ph + k));
      ph = ph + k - cnt;
      for (int u = 0; u < n; ++u) cr[u] += pi[u];
      for (int i = 0; i < cnt; ++i) {
        int best = -1;
        for (int u = 0; u < n; ++u)
          if (std::find(out.begin(), out.end(), u) == out.end() && (best < 0 || cr[u] > cr[best])) best = u;
        if (best < 0) break;
        cr[best] -= 1.0f;
        out.push_back(best);
      }
      std::sort(out.begin(), out.end());
      for (int u : out) w.push_back(static_cast<float>(1.0 / (44.0 * pi[u])));
    };
    const bool merge = o.rmerge && o.groups >= 1 && !o.exactpay;
    // A tied turn card draws its river units from its owner's schedule; the owner's tables get one update per
    // member visited, in the order of sT.
    std::vector<int> gof(49, -1);
    tgrp.clear();
    for (size_t i = 0; i < sT.size(); ++i) {
      const int t = sT[i], w = town[t];
      if (scp[t] >= 0 && o.siso != 2) continue;   // siso: a copy is not dealt (no visit, no counter, no river sample)
      if (gof[w] < 0) {
        gof[w] = static_cast<int>(tgrp.size());
        tgrp.emplace_back();
      }
      const bool later = !tgrp[gof[w]].empty();
      tgrp[gof[w]].push_back(static_cast<int>(i));
      if (o.tclass && later && tsel.empty()) continue;   // one traversal for the class, with its first member's sample
      tT[t] = frzT ? cntT[w] : cntT[w]++;
      pick(piC[w], crC[w], o.kr, phC[w], sC[t], wC[t]);
      std::vector<int> idx;
      pick(piR[w], crR[w], merge ? o.kf : o.kr, phR[w], idx, wR[t]);
      sR[t].clear();
      for (int i2 : idx) sR[t].push_back(single[w][i2]);
      tCv[t].clear();
      tRv[t].clear();
      for (int c : sC[t]) {
        uint32_t& n = cntR[trep[w * 49 + rcls[w][c].rep]];
        tCv[t].push_back(frzR ? n : n++);
      }
      for (int kr : sR[t]) {
        uint32_t& n = cntR[trep[w * 49 + kr]];
        tRv[t].push_back(frzR ? n : n++);
      }
    }
    std::stable_sort(tgrp.begin(), tgrp.end(),
                     [](const std::vector<int>& a, const std::vector<int>& b) { return a.size() > b.size(); });
  }

  // ---- river, class level ----
  // One river subtree as a flat program (preorder): reaches go down, terminals are evaluated eight at a time, values
  // come back up.
  struct RiverProg {
    std::vector<int> id;         // tree node
    std::vector<int> kid;        // per program node: index of its first child's slot in kids (decision nodes)
    std::vector<int> kids;       // program indices of children, action order (-1: a closed action)
    std::vector<uint32_t> msk;   // per program node: its closed actions
    std::vector<int> unpaired[2], sibling[2];
    std::vector<int> sd, fd;     // program indices of the showdown / fold terminals
  };
  std::vector<int> prog_of;      // tree node (a river's first decision) -> program
  std::vector<RiverProg> progs;
  // Lazy visits (lazy): per traverser and (river entry, dealt turn card), the values of the last visit, the
  // opponent's reach mass then and the iteration.
  struct LzHead {
    int last = -1;
    float tot = 0;
  };
  std::vector<int> rbi;          // tree node that river_batch is called for -> its index, else -1
  std::vector<LzHead> lzh[2];
  float* lzv[2] = {nullptr, nullptr};
  // Closed actions (mask_cfg, adapt_it): bit a of amask[node] set = action a of that turn or river node is closed.
  std::vector<uint32_t> amask;
  bool any_mask = false;
  // Usage: per thread, for every action row of a turn or river node, the acting player's reach that took it.
  std::vector<int> urow;         // turn or river decision node -> its first row, else -1
  int nU = 0;
  std::vector<double> useacc;    // [dealt turn card][row]
  std::vector<double> jacc;      // [dealt turn card][node]: both players' reach of a turn or river node (product of
                                 // the sums)
  bool use_on = false;

  void compile(int root) {
    RiverProg pg;
    std::vector<int> stack = {root};
    std::vector<int> pos(G.nd.size(), -1);
    // preorder with explicit child order
    std::vector<int> order;
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      pos[u] = static_cast<int>(order.size());
      order.push_back(u);
      const Node& nd = G.nd[u];
      if (nd.type == NodeType::kDecision)
        for (int a = nd.num_children - 1; a >= 0; --a)
          if (!(amask[u] >> a & 1)) stack.push_back(nd.first_child + a);
    }
    pg.id = order;
    pg.kid.assign(order.size(), -1);
    pg.msk.assign(order.size(), 0);
    for (size_t i = 0; i < order.size(); ++i) {
      const Node& nd = G.nd[order[i]];
      if (nd.type == NodeType::kDecision) {
        pg.kid[i] = static_cast<int>(pg.kids.size());
        pg.msk[i] = amask[order[i]];
        for (int a = 0; a < nd.num_children; ++a) pg.kids.push_back(pos[nd.first_child + a]);   // -1 if closed
      } else if (nd.type == NodeType::kShowdown) {
        pg.sd.push_back(static_cast<int>(i));
      } else if (nd.type == NodeType::kFold) {
        pg.fd.push_back(static_cast<int>(i));
      } else {
        throw std::runtime_error("unexpected node below a river root");
      }
    }
    // The traverser's own fold and call at one decision have identical
    // opponent reach. The call already needs the mass for the fold.
    if (o.packed) for (int p = 0; p < 2; ++p) {
      pg.sibling[p].assign(order.size(), -1);
      for (int f : pg.fd) {
        const Node& fold = G.nd[order[f]];
        auto matching = [&](int s) { return G.nd[order[s]].parent == fold.parent; };
        auto call = std::find_if(pg.sd.begin(), pg.sd.end(), matching);
        if (fold.player == p && call != pg.sd.end()) pg.sibling[p][*call] = f;
        else pg.unpaired[p].push_back(f);
      }
    }
    prog_of[root] = static_cast<int>(progs.size());
    progs.push_back(std::move(pg));
  }

  // The river programs of the tree as it stands (after the closed actions changed).
  void recompile() {
    for (int p = 0; p < 2; ++p)   // lazy visits: values kept from another set of open actions are not this tree's
      for (LzHead& h : lzh[p]) h = LzHead();
    progs.clear();
    prog_of.assign(G.nd.size(), -1);
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (G.nd[i].type == NodeType::kChance && G.nd[i].chance_depth == 1) compile(G.nd[i].first_child);
  }

  // mask_cfg: the turn and river actions that the smaller menu's tree does not have are closed. Children are matched
  // by what they lead to (kind of node, pot, chips added), so a bet that the smaller menu caps at the stack is the
  // solve's all-in.
  // nb_lo, nb_hi: only below the flop lines whose number of bets and raises on the flop is in [nb_lo, nb_hi]
  // (mask_split); the default range is every line.
  void mask_from_config(const std::string& path, int nb_lo = 0, int nb_hi = 1 << 20) {
    if (o.lock >= 0 || !o.cut_out.empty() || !o.cut_in.empty())
      throw std::runtime_error("closed actions: a solve only (no lock, no cuts)");
    const Json cfg = load_json_file(path);
    Tree sub(state_from_json(cfg.at("root")), abstraction_from_json(cfg.at("abstraction")), TreeOptions{});
    const std::vector<Node>& sn = sub.nodes();
    struct It { int uf, us, nb; };   // (the solve's node, the smaller tree's node, flop bets and raises so far)
    std::vector<It> st = {{0, 0, 0}};
    auto same = [](const Node& a, const Node& b) {
      return a.type == b.type && a.pot == b.pot && a.added[0] == b.added[0] && a.added[1] == b.added[1];
    };
    while (!st.empty()) {
      const int uf = st.back().uf, us = st.back().us, nb = st.back().nb;
      st.pop_back();
      const Node& a = G.nd[uf];
      const Node& b = sn[us];
      if (!same(a, b)) throw std::runtime_error("mask_cfg: not the same game at " + G.tree->history(uf, {}));
      if (a.type == NodeType::kChance) {
        // the end of a flop line: its later streets are this menu's only if the line is in the range
        if (a.chance_depth == 0 && (nb < nb_lo || nb > nb_hi)) continue;
        st.push_back({a.first_child, b.first_child, nb});
        continue;
      }
      if (a.type != NodeType::kDecision) continue;
      uint32_t open = 0;
      for (int j = 0; j < b.num_children; ++j) {
        const Node& cb = sn[b.first_child + j];
        int hit = -1;
        for (int i = 0; i < a.num_children && hit < 0; ++i)
          if (same(G.nd[a.first_child + i], cb)) hit = i;
        if (hit < 0)
          throw std::runtime_error("mask_cfg: an action of the smaller menu is not in the solve's tree: " +
                                   G.tree->history(uf, {}) + " " + cb.token);
        open |= 1u << hit;
        st.push_back({a.first_child + hit, b.first_child + j,
                      nb + (a.chance_depth == 0 && !cb.token.empty() && cb.token[0] == 'b' ? 1 : 0)});
      }
      const uint32_t all = a.num_children >= 32 ? ~0u : (1u << a.num_children) - 1;
      if (open != all) {
        if (a.chance_depth == 0) throw std::runtime_error("mask_cfg: the flop menus differ");
        amask[uf] = all & ~open;
        any_mask = true;
      }
    }
  }

  void unmask() {
    std::fill(amask.begin(), amask.end(), 0u);
    any_mask = false;
    recompile();
  }

  // ---- usage of the later-street actions ----
  void usage_start() {
    std::fill(useacc.begin(), useacc.end(), 0.0);
    std::fill(jacc.begin(), jacc.end(), 0.0);
    use_on = true;
  }
  // Both players' reach of every turn and river node, as a share of the most reached node's of its street. A node's
  // reach is counted when its player is the traverser, which every node is once an iteration.
  std::vector<double> joint_sum(bool potw = false) const {
    const size_t n = G.nd.size();
    std::vector<double> j(n, 0.0);
    for (int tc = 0; tc < 49; ++tc) {
      const double m = orbit_size(tc);
      for (size_t u = 0; u < n; ++u) j[u] += m * jacc[static_cast<size_t>(tc) * n + u];
    }
    if (potw)
      for (size_t u = 0; u < n; ++u) j[u] *= G.nd[u].pot;
    double mx[3] = {0, 0, 0};
    for (size_t u = 0; u < n; ++u)
      if (urow[u] >= 0) mx[G.nd[u].chance_depth] = std::max(mx[G.nd[u].chance_depth], j[u]);
    for (size_t u = 0; u < n; ++u)
      if (urow[u] >= 0 && mx[G.nd[u].chance_depth] > 0) j[u] /= mx[G.nd[u].chance_depth];
    return j;
  }
  // siso: the number of turn cards a dealt card stands for (itself and the cards that copy it)
  double orbit_size(int tc) const {
    int m = 1;
    for (int t = 0; t < 49; ++t) m += scp[t] == tc;
    return m;
  }
  std::vector<double> usage_sum() const {
    std::vector<double> u(nU, 0.0);
    for (int tc = 0; tc < 49; ++tc) {
      const double m = orbit_size(tc);
      for (int r = 0; r < nU; ++r) u[r] += m * useacc[static_cast<size_t>(tc) * nU + r];
    }
    return u;
  }
  static bool passive(const Node& child) { return child.token == "f" || child.token == "x" || child.token == "c"; }
  // The tree that is left when, besides the actions closed already, every bet or raise of a turn or river node that
  // its player took with less than th of its reach there is closed: the number of nodes still reached (and of river
  // roots, of action rows on turn and river); mk (if given): the closed actions, node by node.
  struct Kept {
    int nodes = 0, roots = 0, rows[3] = {0, 0, 0};
  };
  struct Rule {
    double rel = 0, th = 0, eps = 0, imp = 0;
    int top = 0;
    bool potw = false;
    bool on() const { return rel > 0 || th > 0 || eps > 0 || top > 0 || imp > 0; }
  };
  Kept kept(const std::vector<double>& U, const Rule& r, std::vector<uint32_t>* mk) const {
    Kept k;
    const std::vector<double> J = r.imp > 0 ? joint_sum(r.potw) : std::vector<double>();
    std::vector<uint32_t> m(G.nd.size(), 0);
    std::vector<int> st = {0};
    while (!st.empty()) {
      const int u = st.back();
      st.pop_back();
      ++k.nodes;
      const Node& nd = G.nd[u];
      if (nd.type == NodeType::kChance) {
        if (nd.chance_depth == 1) ++k.roots;
        st.push_back(nd.first_child);
        continue;
      }
      if (nd.type != NodeType::kDecision) continue;
      uint32_t c = amask[u];
      if (nd.chance_depth >= 1 && r.on()) {
        double tot = 0, agg = 0, best = 0;
        std::vector<std::pair<double, int>> ag;   // the open aggressive actions, by use
        for (int a = 0; a < nd.num_children; ++a) {
          const double x = U[urow[u] + a];
          tot += x;
          if (passive(G.nd[nd.first_child + a]) || (c >> a & 1)) continue;
          agg += x;
          best = std::max(best, x);
          ag.push_back({-x, a});
        }
        std::sort(ag.begin(), ag.end());
        for (size_t i = 0; i < ag.size(); ++i) {
          const double x = -ag[i].first;
          const bool close = tot <= 0 || agg < r.eps * tot || x < r.th * tot || (i > 0 && x < r.rel * best) ||
                             (r.top > 0 && static_cast<int>(i) >= r.top) || (r.imp > 0 && J[u] < r.imp);
          if (close) c |= 1u << ag[i].second;
        }
      }
      m[u] = c;
      for (int a = 0; a < nd.num_children; ++a)
        if (!(c >> a & 1)) {
          st.push_back(nd.first_child + a);
          ++k.rows[nd.chance_depth];
        }
    }
    if (mk) *mk = m;
    return k;
  }
  // The report of the usage window: what the tree would keep at several thresholds; with a file name, the table.
  void usage_report(const std::string& path) const {
    const std::vector<double> U = usage_sum();
    const Kept all = kept(U, Rule(), nullptr);
    std::printf("{\"usage\": {\"iter\": %d, \"nodes\": %d, \"river_roots\": %d, \"rows\": [%d, %d, %d], \"kept\": [",
                done, all.nodes, all.roots, all.rows[0], all.rows[1], all.rows[2]);
    // (rel, top, eps): the choice among sizes, at most `top` aggressive actions, none where they have under eps
    // (rel, top, eps, imp): the choice among sizes, at most `top` aggressive actions, none where they have under
    // eps, none at a node reached with under imp of its street's most reached node
    // (rel, top, eps, imp, pot): the choice among sizes, at most `top` aggressive actions, none where they have
    // under eps, none at a node reached with under imp of its street's most reached node (pot: weighted with the pot)
    const double rs[][5] = {{0, 1, 0.02, 0, 0},    {0, 1, 0.02, 0.02, 0}, {0, 2, 0.02, 0.05, 0}, {0, 0, 0.02, 0.05, 0},
                            {0, 0, 0.02, 0.02, 1}, {0, 0, 0.02, 0.05, 1}, {0, 0, 0.02, 0.1, 1},  {0, 0, 0.02, 0.2, 1},
                            {0, 2, 0.02, 0.1, 1},  {0, 2, 0.02, 0.2, 1}};
    for (size_t i = 0; i < sizeof rs / sizeof rs[0]; ++i) {
      Rule r;
      r.rel = rs[i][0];
      r.top = static_cast<int>(rs[i][1]);
      r.eps = rs[i][2];
      r.imp = rs[i][3];
      r.potw = rs[i][4] != 0;
      const Kept k = kept(U, r, nullptr);
      std::printf("%s{\"rel\": %g, \"top\": %d, \"eps\": %g, \"imp\": %g, \"pot\": %d, \"nodes\": %d, \"river_roots\": %d, "
                  "\"rows\": [%d, %d, %d]}",
                  i ? ", " : "", r.rel, r.top, r.eps, r.imp, r.potw ? 1 : 0, k.nodes, k.roots, k.rows[0], k.rows[1],
                  k.rows[2]);
    }
    std::printf("]}}\n");
    std::fflush(stdout);
    if (path.empty()) return;
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    const std::vector<double> J = joint_sum(o.adapt_pot != 0);
    for (size_t u = 0; u < G.nd.size(); ++u) {
      const Node& nd = G.nd[u];
      if (urow[u] < 0) continue;
      double tot = 0;
      for (int a = 0; a < nd.num_children; ++a) tot += U[urow[u] + a];
      std::fprintf(f, "{\"node\": %zu, \"street\": %d, \"player\": %d, \"pot\": %d, \"stack\": %d, \"hist\": \"%s\", "
                      "\"reach\": %.6g, \"both\": %.6g, \"actions\": [",
                   u, nd.chance_depth, nd.player, nd.pot, std::min(nd.stack[0], nd.stack[1]),
                   G.tree->history(static_cast<int>(u), {}).c_str(), tot, J[u]);
      for (int a = 0; a < nd.num_children; ++a)
        std::fprintf(f, "%s[\"%s\", %.5f]", a ? ", " : "", G.nd[nd.first_child + a].token.c_str(),
                     tot > 0 ? U[urow[u] + a] / tot : 0.0);
      std::fprintf(f, "]}\n");
    }
    std::fclose(f);
  }
  // adapt_it: close what the usage window says is not used (see Opts).
  void adapt_prune() {
    if (o.lock >= 0 || !o.cut_out.empty() || !o.cut_in.empty())
      throw std::runtime_error("closed actions: a solve only (no lock, no cuts)");
    const std::vector<double> U = usage_sum();
    const Kept before = kept(U, Rule(), nullptr);
    Rule r;
    r.rel = o.adapt_rel;
    r.th = o.adapt_th;
    r.eps = o.adapt_eps;
    r.top = o.adapt_top;
    r.imp = o.adapt_imp;
    r.potw = o.adapt_pot != 0;
    std::vector<uint32_t> mk;
    const Kept k = kept(U, r, &mk);
    amask = mk;
    any_mask = true;
    use_on = false;
    recompile();
    std::printf("{\"adapt\": {\"iter\": %d, \"rel\": %g, \"top\": %d, \"th\": %g, \"eps\": %g, \"imp\": %g, \"solve_s\": %.3f, "
                "\"nodes\": [%d, %d], \"river_roots\": [%d, %d], \"turn_rows\": [%d, %d], \"river_rows\": [%d, %d]}}\n",
                done, r.rel, r.top, r.th, r.eps, r.imp, solve_s, before.nodes, k.nodes, before.roots, k.roots, before.rows[1],
                k.rows[1], before.rows[2], k.rows[2]);
    std::fflush(stdout);
  }

  struct RCtx {
    int p;
    const Side* me;
    const Side* op;
    int Bm, Bo;
    float* Rme;
    float* Rop;
    float* Sme;
    Disc d;
    // Card removal is exact for strategies that are per class: for the opponent's class j, ush[8 j + 4 slot + suit] is
    // the share of its reach held by hands whose slot card (0: lower rank, 1: higher rank) has that suit; W the same
    // shares of the traverser's regret weight in its class. Gs: the weighted mean of the opponent's reach on the
    // traverser's own hands (two players cannot hold the same hand).
    const float* W;
    const float* ush;
    const float* Gs;
    const float* x0inv;
    // exactpay: the traversal's units are hands; the tables have one column per class
    const uint16_t* mapm = nullptr;
    const uint16_t* mapo = nullptr;
    int Tm = 0, To = 0;
    const float* wn = nullptr;   // a hand's weight in its class's regret (sums to 1 per class)
    bool noupd = false;          // values only: no regret or average update
    double* use = nullptr;       // usage: this thread's table, and the unit's weight in a sum over the rivers
    double* juse = nullptr;      // ... and this thread's table of the nodes' reach by both players
    float uw = 0;
    float* Rsm = nullptr;        // half=1: the scales of the mover's regret and average blocks (by river action row)
    float* Ssm = nullptr;
    size_t eRm = 0, eRo = 0, eSm = 0;   // half=1: Rme, Rop and Sme are the whole tables; these are the entry offsets
  };

  // a[0..7][k] -> out[k] (one vector per class) for k < n rounded up to 8; the arrays must be readable that far.
  static inline void lanes_in(const float* const* a, int n, __m256* out) {
#if defined(__aarch64__)
    // AArch64 has native 4x4 transposes. Do each half separately.
    for (int k = 0; k < ((n + 7) & ~7); k += 4) {
      __m128 x[8];
      for (int j = 0; j < 8; ++j) x[j] = _mm_loadu_ps(a[j] + k);
      _MM_TRANSPOSE4_PS(x[0], x[1], x[2], x[3]);
      _MM_TRANSPOSE4_PS(x[4], x[5], x[6], x[7]);
      for (int j = 0; j < 4; ++j) out[k+j] = _mm256_set_m128(x[j+4], x[j]);
    }
#else
    for (int k = 0; k < n; k += 8) {
      const __m256 r0 = _mm256_loadu_ps(a[0] + k), r1 = _mm256_loadu_ps(a[1] + k), r2 = _mm256_loadu_ps(a[2] + k),
                   r3 = _mm256_loadu_ps(a[3] + k), r4 = _mm256_loadu_ps(a[4] + k), r5 = _mm256_loadu_ps(a[5] + k),
                   r6 = _mm256_loadu_ps(a[6] + k), r7 = _mm256_loadu_ps(a[7] + k);
      const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1), t2 = _mm256_unpacklo_ps(r2, r3),
                   t3 = _mm256_unpackhi_ps(r2, r3), t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5),
                   t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
      const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE),
                   u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE),
                   u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE),
                   u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
      out[k] = _mm256_permute2f128_ps(u0, u4, 0x20);
      out[k + 1] = _mm256_permute2f128_ps(u1, u5, 0x20);
      out[k + 2] = _mm256_permute2f128_ps(u2, u6, 0x20);
      out[k + 3] = _mm256_permute2f128_ps(u3, u7, 0x20);
      out[k + 4] = _mm256_permute2f128_ps(u0, u4, 0x31);
      out[k + 5] = _mm256_permute2f128_ps(u1, u5, 0x31);
      out[k + 6] = _mm256_permute2f128_ps(u2, u6, 0x31);
      out[k + 7] = _mm256_permute2f128_ps(u3, u7, 0x31);
    }
#endif
  }
  // The inverse: in[k] (one vector per class, readable to n rounded up to 8) -> a[0..7][k].
  static inline void lanes_out(const __m256* in, int n, float* const* a) {
#if defined(__aarch64__)
    for (int k = 0; k < ((n + 7) & ~7); k += 4) {
      __m128 x[8];
      for (int j = 0; j < 4; ++j) {
        x[j] = _mm256_castps256_ps128(in[k+j]);
        x[j+4] = _mm256_extractf128_ps(in[k+j], 1);
      }
      _MM_TRANSPOSE4_PS(x[0], x[1], x[2], x[3]);
      _MM_TRANSPOSE4_PS(x[4], x[5], x[6], x[7]);
      for (int j = 0; j < 8; ++j) _mm_storeu_ps(a[j] + k, x[j]);
    }
#else
    for (int k = 0; k < n; k += 8) {
      const __m256 r0 = in[k], r1 = in[k + 1], r2 = in[k + 2], r3 = in[k + 3], r4 = in[k + 4], r5 = in[k + 5],
                   r6 = in[k + 6], r7 = in[k + 7];
      const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1), t2 = _mm256_unpacklo_ps(r2, r3),
                   t3 = _mm256_unpackhi_ps(r2, r3), t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5),
                   t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
      const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE),
                   u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE),
                   u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE),
                   u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
      _mm256_storeu_ps(a[0] + k, _mm256_permute2f128_ps(u0, u4, 0x20));
      _mm256_storeu_ps(a[1] + k, _mm256_permute2f128_ps(u1, u5, 0x20));
      _mm256_storeu_ps(a[2] + k, _mm256_permute2f128_ps(u2, u6, 0x20));
      _mm256_storeu_ps(a[3] + k, _mm256_permute2f128_ps(u3, u7, 0x20));
      _mm256_storeu_ps(a[4] + k, _mm256_permute2f128_ps(u0, u4, 0x31));
      _mm256_storeu_ps(a[5] + k, _mm256_permute2f128_ps(u1, u5, 0x31));
      _mm256_storeu_ps(a[6] + k, _mm256_permute2f128_ps(u2, u6, 0x31));
      _mm256_storeu_ps(a[7] + k, _mm256_permute2f128_ps(u3, u7, 0x31));
    }
#endif
  }
  // The lane sums of the eight vectors in[0], in[st], ..., in[7 st] (each summed as hsum128 of its low half plus its
  // high half), as one vector.
  static inline __m256 lane_sums8(const __m256* in, int st) {
#if defined(__aarch64__)
    // Pairwise NEON additions follow the same reduction tree without transposing 8x8.
    auto fold = [&](int i) {
      const __m256 x = in[st * i];
      return vaddq_f32(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    };
    auto reduce = [&](int i) {
      return vpaddq_f32(vpaddq_f32(fold(i), fold(i+1)), vpaddq_f32(fold(i+2), fold(i+3)));
    };
    return _mm256_set_m128(reduce(4), reduce(0));
#else
    const __m256 r0 = in[0], r1 = in[st], r2 = in[2 * st], r3 = in[3 * st], r4 = in[4 * st], r5 = in[5 * st],
                 r6 = in[6 * st], r7 = in[7 * st];
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1), t2 = _mm256_unpacklo_ps(r2, r3),
                 t3 = _mm256_unpackhi_ps(r2, r3), t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5),
                 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE),
                 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE),
                 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE),
                 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    // lane l of every vector (as lanes_out): l0..l3 from the low halves, l4..l7 from the high halves
    const __m256 l0 = _mm256_permute2f128_ps(u0, u4, 0x20), l1 = _mm256_permute2f128_ps(u1, u5, 0x20),
                 l2 = _mm256_permute2f128_ps(u2, u6, 0x20), l3 = _mm256_permute2f128_ps(u3, u7, 0x20),
                 l4 = _mm256_permute2f128_ps(u0, u4, 0x31), l5 = _mm256_permute2f128_ps(u1, u5, 0x31),
                 l6 = _mm256_permute2f128_ps(u2, u6, 0x31), l7 = _mm256_permute2f128_ps(u3, u7, 0x31);
    return _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(l0, l4), _mm256_add_ps(l1, l5)),
                         _mm256_add_ps(_mm256_add_ps(l2, l6), _mm256_add_ps(l3, l7)));
#endif
  }
  static inline __m256* vec(Arena& ar, int n) { return reinterpret_cast<__m256*>(ar.get(static_cast<size_t>(8) * n)); }

  // A terminal's value for a hand of class i with slot-card suits (s1, s2) and opponent reach g on the same hand:
  //   E[i] - F1[s1][i] - F2[s2][i] + G[i] * g           (ten components per class: E, F1[4], F2[4], G).
  // Up to eight terminals on one board, one lane each, with lane coefficients (a, b, c):
  //   E = a * (mass of weaker classes + mass of not stronger classes) + b * (all mass), the F's alike per suit,
  //   G = c * (same-hand share).   A showdown is (pot / 2, -added, pot / 2 - added); a fold with payoff u is (0, u, u).
  // show = false: every lane is a fold (a = 0) and the prefix sums are skipped.
  // acc[10 * class + component] += (own reach lane) * component (first: = instead of +=); v given (the last call):
  // the lane sums of acc and this call's terms go to v (class i at v + 16 i) instead. U[lane][class]: the class's
  // weighted mean value.
  void term_batch(const RCtx& c, bool show, int nl, const float* const* xs, const float* const* pis, const float* la,
                  const float* lb, const float* lg, __m256* acc, bool first, float* v, float* const* U, Arena& ar) {
    Mark mk(ar);
    const Side& me = *c.me;
    const Side& op = *c.op;
    const int B = c.Bm, Bo = c.Bo, B8 = (B + 7) & ~7, Bo8 = (Bo + 7) & ~7;
    float* zero = ar.get(std::max(B8, Bo8));
    std::memset(zero, 0, sizeof(float) * std::max(B8, Bo8));
    float* dump = ar.get(B8);
    const float* in[8];
    for (int l = 0; l < 8; ++l) in[l] = l < nl ? xs[l] : zero;
    __m256* XT = vec(ar, Bo8);
    lanes_in(in, Bo, XT);
    for (int l = 0; l < 8; ++l) in[l] = l < nl ? pis[l] : zero;
    __m256* PIT = vec(ar, B8);
    lanes_in(in, B, PIT);
    __m256* UT = vec(ar, B8);
    alignas(32) float ca[8] = {0}, cb[8] = {0}, cg[8] = {0};
    for (int l = 0; l < std::min(nl, 8); ++l) {
      ca[l] = la[l];
      cb[l] = lb[l];
      cg[l] = lg[l];
    }
    const __m256 zv = _mm256_setzero_ps();
    const __m256 va = _mm256_load_ps(ca), vb = _mm256_load_ps(cb), vg = _mm256_load_ps(cg);
    const int nR = static_cast<int>(op.rl_cls.size());
    const uint16_t* rc = op.rl_cls.data();
    const uint8_t* rs = op.rl_slot.data();
    const uint8_t* cp = me.cpair.data();
    __m256 tot;
    __m256* PT = nullptr;
    __m256* PR = vec(ar, 4 * (nR + 13));   // show: prefix per rank list; fold: only the 13 totals are used
    __m256* T4 = vec(ar, 4 * 13);
    if (show) PT = vec(ar, Bo + 1);
#if defined(__aarch64__)
    // Keep the two halves of each terminal vector in native registers.
    // Folds need only the rank totals, often for just one or two lanes.
    auto save = [](__m256* dst, __m128 lo, __m128 hi) {
      float* p = reinterpret_cast<float*>(dst);
      vst1q_f32(p, lo);
      vst1q_f32(p + 4, hi);
    };
    auto prefixes = [&](bool tail) __attribute__((always_inline)) {
      __m128 run[2]{};
      if (show) PT[0] = zv;
      for (int k = 0; k < Bo; ++k) {
        run[0] += _mm256_castps256_ps128(XT[k]);
        if (!tail) run[1] += _mm256_extractf128_ps(XT[k], 1);
        if (show) save(PT + k + 1, run[0], run[1]);
      }
      tot = _mm256_set_m128(run[1], run[0]);
      int idx = 0;
      const auto* offsets = op.rl_off.data();
      const float* ush = c.ush;
      for (int rk = 0; rk < 13; ++rk) {
        __m128 prefix[4][2]{};
        if (show) for (int j = 0; j < 4; ++j) PR[4 * idx + j] = zv;
        ++idx;
        const int end = offsets[rk + 1];
        for (int e = offsets[rk]; e < end; ++e) {
          const __m256 x = XT[rc[e]];
          const __m128 lo = _mm256_castps256_ps128(x), hi = _mm256_extractf128_ps(x, 1);
          const __m128 u = vld1q_f32(ush + 8 * rc[e] + 4 * rs[e]);
          for (int j = 0; j < 4; ++j) {
            prefix[j][0] += lo * u[j];
            if (!tail) prefix[j][1] += hi * u[j];
            if (show) save(PR + 4 * idx + j, prefix[j][0], prefix[j][1]);
          }
          ++idx;
        }
        if (!show) for (int j = 0; j < 4; ++j) save(T4 + 4 * rk + j, prefix[j][0], prefix[j][1]);
      }
    };
    if (!show && nl <= 4) prefixes(true);
    else prefixes(false);
#else
    if (show) {
      __m256 run = zv;
      PT[0] = zv;
      for (int k = 0; k < Bo; ++k) {
        run = _mm256_add_ps(run, XT[k]);
        PT[k + 1] = run;
      }
      int idx = 0;
      for (int rk = 0; rk < 13; ++rk) {
        __m256 r0 = zv, r1 = zv, r2 = zv, r3 = zv;
        PR[4 * idx] = PR[4 * idx + 1] = PR[4 * idx + 2] = PR[4 * idx + 3] = zv;
        ++idx;
        for (int e = op.rl_off[rk]; e < op.rl_off[rk + 1]; ++e) {
          const __m256 xj = XT[rc[e]];
          const float* u = c.ush + 8 * rc[e] + 4 * rs[e];
          r0 = _mm256_add_ps(r0, _mm256_mul_ps(xj, _mm256_set1_ps(u[0])));
          r1 = _mm256_add_ps(r1, _mm256_mul_ps(xj, _mm256_set1_ps(u[1])));
          r2 = _mm256_add_ps(r2, _mm256_mul_ps(xj, _mm256_set1_ps(u[2])));
          r3 = _mm256_add_ps(r3, _mm256_mul_ps(xj, _mm256_set1_ps(u[3])));
          PR[4 * idx] = r0;
          PR[4 * idx + 1] = r1;
          PR[4 * idx + 2] = r2;
          PR[4 * idx + 3] = r3;
          ++idx;
        }
      }
      tot = PT[Bo];
    } else {
      tot = zv;
      for (int k = 0; k < Bo; ++k) tot = _mm256_add_ps(tot, XT[k]);
      for (int rk = 0; rk < 13; ++rk) {
        __m256 r0 = zv, r1 = zv, r2 = zv, r3 = zv;
        for (int e = op.rl_off[rk]; e < op.rl_off[rk + 1]; ++e) {
          const __m256 xj = XT[rc[e]];
          const float* u = c.ush + 8 * rc[e] + 4 * rs[e];
          r0 = _mm256_add_ps(r0, _mm256_mul_ps(xj, _mm256_set1_ps(u[0])));
          r1 = _mm256_add_ps(r1, _mm256_mul_ps(xj, _mm256_set1_ps(u[1])));
          r2 = _mm256_add_ps(r2, _mm256_mul_ps(xj, _mm256_set1_ps(u[2])));
          r3 = _mm256_add_ps(r3, _mm256_mul_ps(xj, _mm256_set1_ps(u[3])));
        }
        T4[4 * rk] = r0;
        T4[4 * rk + 1] = r1;
        T4[4 * rk + 2] = r2;
        T4[4 * rk + 3] = r3;
      }
    }
#endif
    const __m256 btot = _mm256_mul_ps(vb, tot);
#if defined(__aarch64__)
    // Use each blocker term immediately, once for the class utility and
    // once for the lift back to physical hands. Avoid spilling two arrays
    // of eight-lane temporaries in the inner loop.
    struct Eight { float32x4_t lo, hi; };
    auto load8 = [](const __m256* x) {
      const float* p = reinterpret_cast<const float*>(x);
      return Eight{vld1q_f32(p), vld1q_f32(p + 4)};
    };
    auto add8 = [](Eight x, Eight y) { return Eight{x.lo + y.lo, x.hi + y.hi}; };
    auto scale8 = [](Eight x, Eight y) { return Eight{x.lo * y.lo, x.hi * y.hi}; };
    const Eight pay = load8(&vb), win = load8(&va), same = load8(&vg), all = load8(&btot);
    auto delta = [&](Eight x, Eight y, Eight base) {
      const Eight m = add8(x, y);
      return Eight{vfmaq_f32(base.lo, win.lo, m.lo), vfmaq_f32(base.hi, win.hi, m.hi)};
    };
    // Nine terminals (five showdowns and four folds) are common. The
    // last fold needs rank totals only. Accumulate it into lane 0 of
    // this batch before reduction, avoiding a second eight-lane pass.
    auto sweep = [&](bool start, bool finish, bool ninth = false) __attribute__((always_inline)) {
      float e9 = 0;
      float32x4_t ranks[13];
      if (ninth) {
        for (int k=0; k<Bo; ++k) e9 += xs[8][k];
        e9 *= lb[8];
        for (int r=0; r<13; ++r) {
          float32x4_t sum{};
          for (int k=op.rl_off[r]; k<op.rl_off[r+1]; ++k)
            sum = vfmaq_n_f32(sum, vld1q_f32(c.ush+8*rc[k]+4*rs[k]), xs[8][rc[k]]);
          ranks[r] = sum * lb[8];
        }
      }
      for (int i = 0; i < B; ++i) {
        const int sI = me.same[i];
        const Eight e = show ? delta(load8(PT + me.lo[i]), load8(PT + me.hi[i]), all) : all;
        Eight gg{};
        if (sI >= 0) {
          const Eight x = load8(XT + sI);
          const float inv = c.x0inv[sI];
          gg = scale8(same, Eight{x.lo * inv, x.hi * inv});
        }
        const Eight w = load8(PIT + i);
        const float* wi = c.W + 8 * i;
        Eight u{vfmaq_n_f32(e.lo, gg.lo, c.Gs[i]), vfmaq_n_f32(e.hi, gg.hi, c.Gs[i])};
        const float g9 = ninth && sI >= 0 ? lg[8] * (xs[8][sI] * c.x0inv[sI]) : 0.f;
        float u9 = ninth ? __builtin_fmaf(g9, c.Gs[i], e9) : 0.f;
        auto emit = [&](int j, Eight value, float extra) __attribute__((always_inline)) {
          __m256* a = acc + 10 * i + j;
          Eight z = scale8(w, value);
          // As in the eight-lane reduction, round each product before adding.
#if __has_builtin(__builtin_assoc_barrier)
          z.lo = __builtin_assoc_barrier(z.lo);
          z.hi = __builtin_assoc_barrier(z.hi);
#else
          asm("" : "+w"(z.lo), "+w"(z.hi));
#endif
          if (ninth) {
            float term = pis[8][i] * extra;
            asm("" : "+w"(term));
            z.lo += float32x4_t{term, 0, 0, 0};
          }
          if (!start) z = add8(load8(a), z);
          if (!finish) save(a, z.lo, z.hi);
          return z.lo + z.hi;
        };
        const float32x4_t pe = emit(0, e, e9), pg = emit(9, gg, g9);
        if (finish) {
          v[16 * i] = vaddvq_f32(pe);
          v[16 * i + 9] = vaddvq_f32(pg);
        }
        auto suits = [&](int slot, int lo, int hi, int total) __attribute__((always_inline)) {
          const __m256* t = (show ? PR : T4) + 4 * total;
          float32x4_t z[4];
          for (int j = 0; j < 4; ++j) {
            Eight f = scale8(pay, load8(t + j));
            if (show) f = delta(load8(PR + 4 * lo + j), load8(PR + 4 * hi + j), f);
            u.lo = vfmsq_n_f32(u.lo, f.lo, wi[slot + j]);
            u.hi = vfmsq_n_f32(u.hi, f.hi, wi[slot + j]);
            const float f9 = ninth ? ranks[slot ? g.pr2[cp[i]] : g.pr1[cp[i]]][j] : 0.f;
            if (ninth) u9 = __builtin_fmaf(-f9, wi[slot+j], u9);
            z[j] = emit(1 + slot + j, f, f9);
          }
          if (finish)
            vst1q_f32(v + 16 * i + 1 + slot, vpaddq_f32(vpaddq_f32(z[0], z[1]), vpaddq_f32(z[2], z[3])));
        };
        if (show) {
          suits(0, me.p1lo[i], me.p1hi[i], me.p1tot[i]);
          suits(4, me.p2lo[i], me.p2hi[i], me.p2tot[i]);
        } else {
          suits(0, 0, 0, g.pr1[cp[i]]);
          suits(4, 0, 0, g.pr2[cp[i]]);
        }
        save(UT + i, u.lo, u.hi);
        if (ninth) U[8][i] = u9;
      }
    };
    if (nl == 9) {
      sweep(true, true, true);
      std::fill(U[8]+B, U[8]+B8, 0.f);
    } else if (first && v) sweep(true, true);
    else if (first) sweep(true, false);
    else if (v) sweep(false, true);
    else sweep(false, false);
#else
    for (int i = 0; i < B; ++i) {
      __m256 e, f[8];
      const int sI = me.same[i];
      if (show) {
        e = _mm256_add_ps(_mm256_mul_ps(va, _mm256_add_ps(PT[me.lo[i]], PT[me.hi[i]])), btot);
        const __m256 *a1 = PR + 4 * me.p1lo[i], *b1 = PR + 4 * me.p1hi[i], *t1 = PR + 4 * me.p1tot[i];
        const __m256 *a2 = PR + 4 * me.p2lo[i], *b2 = PR + 4 * me.p2hi[i], *t2 = PR + 4 * me.p2tot[i];
        for (int s = 0; s < 4; ++s) {
          f[s] = _mm256_add_ps(_mm256_mul_ps(va, _mm256_add_ps(a1[s], b1[s])), _mm256_mul_ps(vb, t1[s]));
          f[4 + s] = _mm256_add_ps(_mm256_mul_ps(va, _mm256_add_ps(a2[s], b2[s])), _mm256_mul_ps(vb, t2[s]));
        }
      } else {
        e = btot;
        const __m256 *t1 = T4 + 4 * g.pr1[cp[i]], *t2 = T4 + 4 * g.pr2[cp[i]];
        for (int s = 0; s < 4; ++s) {
          f[s] = _mm256_mul_ps(vb, t1[s]);
          f[4 + s] = _mm256_mul_ps(vb, t2[s]);
        }
      }
      const __m256 gg = sI >= 0 ? _mm256_mul_ps(vg, _mm256_mul_ps(XT[sI], _mm256_set1_ps(c.x0inv[sI]))) : zv;
      const __m256 w = PIT[i];
      const float* wi = c.W + 8 * i;
      __m256 u = _mm256_add_ps(e, _mm256_mul_ps(gg, _mm256_set1_ps(c.Gs[i])));
      __m256 t[10];
      __m256* a = acc + 10 * i;
      if (first) {
        t[0] = _mm256_mul_ps(w, e);
        for (int k = 0; k < 8; ++k) t[1 + k] = _mm256_mul_ps(w, f[k]);
        t[9] = _mm256_mul_ps(w, gg);
      } else {
        t[0] = _mm256_add_ps(a[0], _mm256_mul_ps(w, e));
        for (int k = 0; k < 8; ++k) t[1 + k] = _mm256_add_ps(a[1 + k], _mm256_mul_ps(w, f[k]));
        t[9] = _mm256_add_ps(a[9], _mm256_mul_ps(w, gg));
      }
      for (int k = 0; k < 8; ++k) u = _mm256_sub_ps(u, _mm256_mul_ps(f[k], _mm256_set1_ps(wi[k])));
      if (v) {
        float* vi = v + 16 * i;
        _mm256_storeu_ps(vi, lane_sums8(t, 1));
        for (int k = 8; k < 10; ++k)
          vi[k] = hsum128(_mm_add_ps(_mm256_castps256_ps128(t[k]), _mm256_extractf128_ps(t[k], 1)));
      } else {
        for (int k = 0; k < 10; ++k) a[k] = t[k];
      }
      UT[i] = u;
    }
#endif
    float* outp[8];
    for (int i = B; i < B8; ++i) UT[i] = zv;
    for (int l = 0; l < 8; ++l) outp[l] = l < nl ? U[l] : dump;
    lanes_out(UT, B, outp);
  }

  // One showdown on one board without the lane machinery (the showdown-only entries): v[16 * Bm], the value components
  // of class i at v + 16 i (as river_run's).
  void show_one(const RCtx& c, double pot, double added, const float* x, float* v, Arena& ar) {
    Mark mk(ar);
    const Side& me = *c.me;
    const Side& op = *c.op;
    const int B = c.Bm, Bo = c.Bo;
    const int nR = static_cast<int>(op.rl_cls.size());
    float* PT = ar.get(Bo + 1);
    __m128* PR = reinterpret_cast<__m128*>(ar.get(static_cast<size_t>(4) * (nR + 13)));   // the four suits per entry
    float run = 0;
    PT[0] = 0;
    for (int k = 0; k < Bo; ++k) {
      run += x[k];
      PT[k + 1] = run;
    }
    {
      int idx = 0;
      const uint16_t* rc = op.rl_cls.data();
      const uint8_t* rs = op.rl_slot.data();
      for (int rk = 0; rk < 13; ++rk) {
        __m128 r = _mm_setzero_ps();
        PR[idx++] = r;
        for (int e = op.rl_off[rk]; e < op.rl_off[rk + 1]; ++e) {
          r = _mm_add_ps(r, _mm_mul_ps(_mm_set1_ps(x[rc[e]]), _mm_loadu_ps(c.ush + 8 * rc[e] + 4 * rs[e])));
          PR[idx++] = r;
        }
      }
    }
    const float hp = static_cast<float>(0.5 * pot), ad = static_cast<float>(added), tot = PT[Bo];
    const __m128 vh = _mm_set1_ps(hp), vd = _mm_set1_ps(ad);
    for (int i = 0; i < B; ++i) {
      float* t = v + 16 * i;
      t[0] = hp * (PT[me.lo[i]] + PT[me.hi[i]]) - ad * tot;
      const __m128 a1 = _mm_add_ps(PR[me.p1lo[i]], PR[me.p1hi[i]]), a2 = _mm_add_ps(PR[me.p2lo[i]], PR[me.p2hi[i]]);
      _mm_storeu_ps(t + 1, _mm_sub_ps(_mm_mul_ps(vh, a1), _mm_mul_ps(vd, PR[me.p1tot[i]])));
      _mm_storeu_ps(t + 5, _mm_sub_ps(_mm_mul_ps(vh, a2), _mm_mul_ps(vd, PR[me.p2tot[i]])));
      const int sI = me.same[i];
      t[9] = sI >= 0 ? (hp - ad) * x[sI] * c.x0inv[sI] : 0.0f;
    }
  }

  // Four independent terminal reaches on a board share the showdown
  // order and the two blocked cards. The judge keeps its double sweeps.
  template <bool Show>
  static void four_payoffs(const Side& me, const Side& op, const float* const* x,
                           float* const* out, const float* pot, const float* base,
                           float* const* paired, const float* fold) {
    using Row = float __attribute__((vector_size(16)));
    const Row high = {pot[0], pot[1], pot[2], pot[3]};
    const Row low = {base[0], base[1], base[2], base[3]};
    const Row price = {fold[0], fold[1], fold[2], fold[3]};
    auto reach = [&](int j) -> Row { return Row{x[0][j], x[1][j], x[2][j], x[3][j]}; };
#if defined(__aarch64__)
    // Reuse the four reaches already gathered for each opponent hand.
    // The sentinel at zero supplies a zero correction for same[i] == -1.
    Row seen[NS + 1];
    seen[0] = Row{};
#endif
    Row blocked[52]{}, total{}, score[NS];
    auto mass = [&](int i) { return total - blocked[me.g1[i]] - blocked[me.g2[i]]; };
    int j = 0;
    auto advance = [&](int end) {
      for (; j < end; ++j) {
        const Row r = reach(j);
#if defined(__aarch64__)
        seen[j + 1] = r;
#endif
        total += r;
        blocked[op.g1[j]] += r;
        blocked[op.g2[j]] += r;
      }
    };
    if constexpr (Show) {
      int first = 0;
      for (auto span : me.spans) {
        // Add strictly weaker hands twice and tied hands once.
        advance(span.lo);
        for (int i = first; i < span.end; ++i) score[i] = mass(i);
        advance(span.hi);
        for (int i = first; i < span.end; ++i) score[i] += mass(i);
        first = span.end;
      }
    }
    advance(op.B);
    auto value = [&](int i, Row& payoff, Row& folded) {
      // The identical hand was subtracted once for each blocked card.
#if defined(__aarch64__)
      const Row same = seen[1 + me.same[i]];
#else
      const Row same = me.same[i] < 0 ? Row{} : reach(me.same[i]);
#endif
      const Row live = mass(i) + same;
      payoff = low * live;
      if constexpr (Show) {
        payoff += high * (score[i] + same);
        folded = live * price;
      }
    };
    int i = 0;
#if defined(__aarch64__)
    // Turn four hands of terminal values into contiguous stores. Check
    // for a paired fold once per four hands, outside the arithmetic.
    for (; i + 4 <= me.B; i += 4) {
      Row y[4], z[4];
      for (int j = 0; j < 4; ++j) value(i + j, y[j], z[j]);
      _MM_TRANSPOSE4_PS(y[0], y[1], y[2], y[3]);
      for (int t = 0; t < 4; ++t) _mm_storeu_ps(out[t] + i, y[t]);
      if constexpr (Show) {
        _MM_TRANSPOSE4_PS(z[0], z[1], z[2], z[3]);
        for (int t = 0; t < 4; ++t) if (paired[t]) _mm_storeu_ps(paired[t] + i, z[t]);
      }
    }
#endif
    for (; i < me.B; ++i) {
      Row payoff, folded;
      value(i, payoff, folded);
      for (int t = 0; t < 4; ++t) out[t][i] = payoff[t];
      if constexpr (Show)
        for (int t = 0; t < 4; ++t) if (paired[t]) paired[t][i] = folded[t];
    }
  }

  // Shared by direct CFR and a postprocess of the average profile.
  void packed_terminals(const RiverProg& pg, int p, const Side& me, const Side& op,
                        const float* const* X, float** UV, int B8, Arena& ar) {
    const int B = me.B;
    const auto& singles = pg.unpaired[p];
    size_t sd = 0, fd = 0;
    while (sd < pg.sd.size() || fd < singles.size()) {
      const float* x[4];
      float* dest[4], *paired[4]{};
      float fold[4]{};
      float pot[4]{}, base[4]{};
      const bool show = sd < pg.sd.size();
      for (int t = 0; t < 4; ++t) {
        const bool deal = sd < pg.sd.size();
        dest[t] = ar.get(B8);
        if (!deal && fd == singles.size()) {
          x[t] = x[0];  // unused final lanes have zero payoff
          continue;
        }
        const int i = deal ? pg.sd[sd++] : singles[fd++];
        const Node& nd = G.nd[pg.id[i]];
        pot[t] = deal ? 0.5f * nd.pot : 0;
        base[t] = -float(nd.added[p]) + (!deal && nd.player != p ? nd.pot : 0);
        x[t] = X[i];
        const int f = pg.sibling[p][i];
        if (f >= 0) {
          UV[f] = paired[t] = ar.get(B8);
          fold[t] = -float(G.nd[pg.id[f]].added[p]);
          std::fill(UV[f] + B, UV[f] + B8, 0.0f);
        }
        UV[i] = dest[t];
        std::fill(UV[i] + B, UV[i] + B8, 0.0f);
      }
      if (show) four_payoffs<true>(me, op, x, dest, pot, base, paired, fold);
      else four_payoffs<false>(me, op, x, dest, pot, base, paired, fold);
    }
  }

  // The child reach already contains the mover's strategy times the parent
  // reach. Keep each hand's action values live while updating regrets and
  // the full-precision average. Preserve action order and rounding.
  template<int A>
  static void update_direct(const int* children, float* const* uv, const float* sg, const float* const* pi,
                            const float* own, float* r, float* avg, float* val,
                            float dp, float dn, float ds, int n, int width) {
    const float* child[A];
    const float* reach[A];
    for (int a=0; a<A; ++a) {
      child[a] = uv[children[a]];
      reach[a] = pi[children[a]];
    }
#pragma omp simd
    for (int j=0; j<n; ++j) {
      float v = 0;
      for (int a=0; a<A; ++a) v += sg[a*width+j] * child[a][j];
      val[j] = v;
      for (int a=0; a<A; ++a) {
        const int k = a*n+j;
        const float old=r[k];
        r[k] = old * (old > 0 ? dp : dn) + (child[a][j]-v);
        if (avg) avg[k] = avg[k]*ds + reach[a][j]*own[j];
      }
    }
    std::fill(val+n, val+width, 0.f);
  }

  // With no average to collect, a traverser's strategy is only needed in
  // the backward pass. No child value depends on that player's own reach.
  template<int A>
  static void match_backup(const int* kids, float* const* uv, float* r,
                           float* val, float dp, float dn, int n, int width) {
    const float* child[A];
    for (int a = 0; a < A; ++a) child[a] = uv[kids[a]];
    const float uniform = 1.f / A;
#pragma omp simd
    for (int j = 0; j < n; ++j) {
      float pos[A], sum = 0, v = 0;
      for (int a = 0; a < A; ++a) {
        const float old = r[a*n+j];
        pos[a] = old >= 0 ? old : 0.f;
        sum += pos[a];
      }
      const float inv = sum > 1e-30f ? 1.f / sum : 0.f;
      for (int a = 0; a < A; ++a) {
        const float prob = inv > 0 ? pos[a]*inv : uniform;
        v += prob * child[a][j];
      }
      val[j] = v;
      for (int a = 0; a < A; ++a) {
        const float old = r[a*n+j];
        r[a*n+j] = old * (old > 0 ? dp : dn) + (child[a][j] - v);
      }
    }
    std::fill(val+n, val+width, 0.f);
  }

  // One river subtree for the traverser: x0 the opponent's reach per class, piabs the traverser's own reach per class
  // (the average's weight). v[16 * Bm]: the root's value components of class i at v + 16 i (E, F1 by suit, F2 by suit,
  // G; see term_batch).
  void river_run(const RiverProg& pg, const RCtx& c, const float* x0, const float* piabs, float* v, Arena& ar) {
    const int n = static_cast<int>(pg.id.size()), B = c.Bm, Bo = c.Bo, B8 = (B + 7) & ~7, Bo8 = (Bo + 7) & ~7;
    if (n > 1024) throw std::runtime_error("river subtree too large");
    const float* X[1024];
    const float* PI[1024];
    float* SG[1024];
    float* SGC[1024];
    float* UV[1024];
    float* RB[1024];   // half=1: the mover's regret blocks as floats (in stored units), kept for the update
    const bool half = o.half != 0;
    const bool short_avg = half && !o.wide_average;
    const bool defer = !frzR && o.packed && !half && !c.mapm && !c.Sme && !c.use;
    // a node's block of a table as floats: the table itself, or (half=1) a converted copy
    auto block = [&](const float* T, size_t eoff, int node, int A, int W) -> float* {
      const size_t off = static_cast<size_t>(G.rowoff[node]) * W;
      if (!half) return const_cast<float*>(T) + off;
      float* b = ar.get(static_cast<size_t>(A) * W);
      half_load(T, eoff + off, A * W, b);
      return b;
    };
    float* one = ar.get(B8);
    for (int i = 0; i < B8; ++i) one[i] = 1.0f;
    X[0] = x0;
    PI[0] = one;
    uint64_t* pfr = g_prof[omp_get_thread_num()];
    const uint64_t tA = __rdtsc();
    for (int i = 0; i < n; ++i) {
      const Node& nd = G.nd[pg.id[i]];
      if (nd.type != NodeType::kDecision) continue;
      const int A = nd.num_children;
      const int* kids = pg.kids.data() + pg.kid[i];
      if (nd.player == c.p) {
        if (defer && !pg.msk[i] && A >= 2 && A <= 6) {
          for (int a = 0; a < A; ++a) {
            X[kids[a]] = X[i];
            PI[kids[a]] = one;
          }
          continue;
        }
        float* sg = ar.get(static_cast<size_t>(A) * B8);
        float* tmp = ar.get(B8);
        if (c.mapm) {
          float* sc = ar.get(static_cast<size_t>(A) * c.Tm);
          float* t2 = ar.get(c.Tm);
          RB[i] = block(c.Rme, c.eRm, pg.id[i], A, c.Tm);
          regret_match(RB[i], sc, A, c.Tm, t2, -1, pg.msk[i]);
          SGC[i] = sc;
          for (int a = 0; a < A; ++a) {
            float* s = sg + static_cast<size_t>(a) * B8;
            const float* cc = sc + static_cast<size_t>(a) * c.Tm;
            for (int k = 0; k < B; ++k) s[k] = cc[c.mapm[k]];
            for (int k = B; k < B8; ++k) s[k] = 0.0f;
          }
        } else {
          RB[i] = block(c.Rme, c.eRm, pg.id[i], A, B);
          regret_match(RB[i], sg, A, B, tmp, B8, pg.msk[i]);
        }
        SG[i] = sg;
        if (c.use) {   // usage: the mover's reach (its reach at the river's root times its river play) by action
          double* u = c.use + urow[pg.id[i]];
          const float* pp = PI[i];
          {
            const float* xx = X[i];
            float own = 0.0f, opp = 0.0f;
#pragma omp simd reduction(+ : own)
            for (int k = 0; k < B; ++k) own += pp[k] * piabs[k];
#pragma omp simd reduction(+ : opp)
            for (int k = 0; k < Bo; ++k) opp += xx[k];
            c.juse[pg.id[i]] += static_cast<double>(own) * opp * c.uw;
          }
          for (int a = 0; a < A; ++a) {
            const float* s = sg + static_cast<size_t>(a) * B8;
            float m = 0.0f;
#pragma omp simd reduction(+ : m)
            for (int k = 0; k < B; ++k) m += pp[k] * piabs[k] * s[k];
            u[a] += static_cast<double>(m) * c.uw;
          }
        }
        for (int a = 0; a < A; ++a) {
          if (kids[a] < 0) continue;
          const float* s = sg + static_cast<size_t>(a) * B8;
          const float* pp = PI[i];
          if (pp == one || (!c.Sme && o.packed)) {
            X[kids[a]] = X[i];
            PI[kids[a]] = s;
            continue;
          }
          float* pc = ar.get(B8);
#pragma omp simd
          for (int k = 0; k < B8; ++k) pc[k] = pp[k] * s[k];
          X[kids[a]] = X[i];
          PI[kids[a]] = pc;
        }
      } else {
#if defined(__aarch64__)
        if (Bo >= 4 && !c.mapo && !pg.msk[i] && A >= 2 && A <= 6) {
          const size_t off = c.eRo + size_t(G.rowoff[pg.id[i]]) * Bo;
          float* next = ar.get(size_t(A) * Bo8);
          auto match = [&](const auto* src) {
            switch (A) {
              case 2: match_opp_packed<2>(src, X[i], next, Bo, Bo8); break;
              case 3: match_opp_packed<3>(src, X[i], next, Bo, Bo8); break;
              case 4: match_opp_packed<4>(src, X[i], next, Bo, Bo8); break;
              case 5: match_opp_packed<5>(src, X[i], next, Bo, Bo8); break;
              case 6: match_opp_packed<6>(src, X[i], next, Bo, Bo8); break;
            }
          };
          if (half) match(reinterpret_cast<const char*>(c.Rop) + 2 * off);
          else match(c.Rop + off);
          for (int a = 0; a < A; ++a) {
            X[kids[a]] = next + a * Bo8;
            PI[kids[a]] = PI[i];
          }
          continue;
        }
#endif
        float* sg = ar.get(static_cast<size_t>(A) * Bo8);
        float* tmp = ar.get(Bo8);
        if (c.mapo) {
          float* sc = ar.get(static_cast<size_t>(A) * c.To);
          float* t2 = ar.get(c.To);
          regret_match(block(c.Rop, c.eRo, pg.id[i], A, c.To), sc, A, c.To, t2, -1, pg.msk[i]);
          for (int a = 0; a < A; ++a) {
            float* s = sg + static_cast<size_t>(a) * Bo8;
            const float* cc = sc + static_cast<size_t>(a) * c.To;
            for (int k = 0; k < Bo; ++k) s[k] = cc[c.mapo[k]];
            for (int k = Bo; k < Bo8; ++k) s[k] = 0.0f;
          }
        } else {
          regret_match(block(c.Rop, c.eRo, pg.id[i], A, Bo), sg, A, Bo, tmp, Bo8, pg.msk[i]);
        }
        SG[i] = sg;
        for (int a = 0; a < A; ++a) {
          if (kids[a] < 0) continue;
          float* xc = ar.get(Bo8);
          const float* s = sg + static_cast<size_t>(a) * Bo8;
          const float* xx = X[i];
#pragma omp simd
          for (int k = 0; k < Bo8; ++k) xc[k] = xx[k] * s[k];
          X[kids[a]] = xc;
          PI[kids[a]] = PI[i];
        }
      }
    }
    const bool physical = o.direct || (G.banded && o.exactpay);
    float* baseline = nullptr;
    __m256* acc = physical ? nullptr : vec(ar, 10 * B);
    const uint64_t tB = __rdtsc();
    pfr[kRvFwd] += tB - tA;
    // Terminals, eight to a call: showdowns first; folds take the free lanes of the last showdown call, the rest go
    // through the cheaper fold-only path.
    // The packed payoff kernel uses floats. For skewed ranges retain
    // packed storage and CFR updates, paying only the direct terminals.
    if (o.packed && !G.banded) {
      packed_terminals(pg, c.p, *c.me, *c.op, X, UV, B8, ar);
    } else if (physical) {
      // The same physical card-removal calculation as in the independent
      // evaluation. Average and regret updates below still use CFR.
      BCtx a{};
      a.me = c.me;
      a.op = c.op;
      a.m1 = c.me->g1.data();
      a.m2 = c.me->g2.data();
      a.o1 = c.op->g1.data();
      a.o2 = c.op->g2.data();
      if (o.checkdown) {
        // Subtract the sampled check-down after the regret backup, just
        // as in the grouped traversal. turn_cfr adds its exact mean.
        const Node& nd = G.nd[pg.id[0]];
        baseline = ar.get(B8);
        br_show(a, nd.pot, nd.added[c.p], x0, baseline);
      }
      for (int i : pg.sd) {
        const Node& nd = G.nd[pg.id[i]];
        UV[i] = ar.get(B8);
        br_show(a, nd.pot, nd.added[c.p], X[i], UV[i]);
        std::fill(UV[i] + B, UV[i] + B8, 0.0f);
      }
      for (int i : pg.fd) {
        const Node& nd = G.nd[pg.id[i]];
        UV[i] = ar.get(B8);
        br_fold(a, nd.player == c.p ? -double(nd.added[c.p]) : double(nd.pot - nd.added[c.p]), X[i], UV[i]);
        std::fill(UV[i] + B, UV[i] + B8, 0.0f);
      }
    } else {
      const float* xs[9];
      const float* pis[9];
      float la[9], lb[9], lg[9];
      float* U[9];
      auto lane = [&](int l, int i) {
        const Node& nd = G.nd[pg.id[i]];
        xs[l] = X[i];
        pis[l] = PI[i];
        if (nd.type == NodeType::kShowdown) {
          la[l] = 0.5f * static_cast<float>(nd.pot);
          lb[l] = -static_cast<float>(nd.added[c.p]);
          lg[l] = la[l] + lb[l];
        } else {
          la[l] = 0.0f;
          lb[l] = lg[l] = nd.player == c.p ? -static_cast<float>(nd.added[c.p]) : static_cast<float>(nd.pot - nd.added[c.p]);
        }
        U[l] = UV[i] = ar.get(B8);
      };
      // the calls: the first one sets acc, the last one sums it into v
      const size_t nsd = pg.sd.size() + (o.checkdown != 0), nfd = pg.fd.size(), ns = (nsd + 7) / 8;
      const size_t nf = nfd > ns * 8 - nsd ? (nfd - (ns * 8 - nsd) + 7) / 8 : 0;
      size_t si = 0, fi = 0, call = 0;
      while (si < nsd) {
        int nl = 0;
        while (nl < 8 && si < pg.sd.size()) lane(nl++, pg.sd[si++]);
        // Subtract a sampled check-down only from the values returned to the
        // turn. Its lane is independent of strategy and has no regret table.
        if (nl < 8 && si < nsd) {
          const Node& nd = G.nd[pg.id[0]];
          xs[nl] = x0;
          pis[nl] = one;
          la[nl] = -0.5 * nd.pot * o.checkdown;
          lb[nl] = nd.added[c.p] * o.checkdown;
          lg[nl] = la[nl] + lb[nl];
          U[nl++] = ar.get(B8);
          ++si;
        }
        while (nl < 8 && fi < nfd) lane(nl++, pg.fd[fi++]);
#if defined(__aarch64__)
        if (call == 0 && ns == 1 && fi+1 == nfd) {
          lane(nl++, pg.fd[fi++]);
          term_batch(c, true, nl, xs, pis, la, lb, lg, acc, true, v, U, ar);
          break;
        }
#endif
        term_batch(c, true, nl, xs, pis, la, lb, lg, acc, call == 0, call + 1 == ns + nf ? v : nullptr, U, ar);
        ++call;
      }
      while (fi < nfd) {
        int nl = 0;
        while (nl < 8 && fi < nfd) lane(nl++, pg.fd[fi++]);
        term_batch(c, false, nl, xs, pis, la, lb, lg, acc, call == 0, call + 1 == ns + nf ? v : nullptr, U, ar);
        ++call;
      }
    }
    const float dp = c.d.dp, dn = c.d.dn, ds = c.d.ds;
    const uint64_t tC = __rdtsc();
    pfr[kRvTerm] += tC - tB;
    if (frzR && o.direct) {
      // Packed training normally fuses this backup with a regret update.
      // Use the same matched strategy and leave both players' tables intact.
      for (int i=n-1; i>=0; --i) {
        const Node& nd=G.nd[pg.id[i]];
        if (nd.type!=NodeType::kDecision) continue;
        float* u=UV[i]=ar.get(B8);
        std::fill_n(u,B8,0.f);
        const int* kids=pg.kids.data()+pg.kid[i];
        for (int a=0; a<nd.num_children; ++a) if (kids[a]>=0) {
          const float* child=UV[kids[a]];
          if (nd.player==c.p) {
            const float* s=SG[i]+size_t(a)*B8;
            for (int k=0; k<B; ++k) u[k]+=s[k]*child[k];
          } else {
            for (int k=0; k<B; ++k) u[k]+=child[k];
          }
        }
      }
      std::copy_n(UV[0],B,v);
      return;
    }
    if (c.noupd) return;
    struct BackTick {
      uint64_t* s;
      uint64_t t0;
      ~BackTick() { *s += __rdtsc() - t0; }
    } backtick{&pfr[kRvBack], tC};
    for (int i = n - 1; i >= 0; --i) {
      const Node& nd = G.nd[pg.id[i]];
      if (nd.type != NodeType::kDecision) continue;
      const int A = nd.num_children;
      const int* kids = pg.kids.data() + pg.kid[i];
      if (o.packed && !half && !c.mapm && !pg.msk[i] && A >= 2 && A <= 6) {
        if (nd.player == c.p) {
          float* u = UV[i] = ar.get(B8);
          if (defer) {
            float* r = c.Rme + size_t(G.rowoff[pg.id[i]]) * B;
            switch (A) {
              case 2: match_backup<2>(kids, UV, r, u, dp, dn, B, B8); break;
              case 3: match_backup<3>(kids, UV, r, u, dp, dn, B, B8); break;
              case 4: match_backup<4>(kids, UV, r, u, dp, dn, B, B8); break;
              case 5: match_backup<5>(kids, UV, r, u, dp, dn, B, B8); break;
              case 6: match_backup<6>(kids, UV, r, u, dp, dn, B, B8); break;
            }
            continue;
          }
          float* s = c.Sme ? c.Sme + size_t(G.rowoff[pg.id[i]]) * B : nullptr;
          switch(A) {
            case 2: update_direct<2>(kids,UV,SG[i],PI,piabs,RB[i],s,u,dp,dn,ds,B,B8); break;
            case 3: update_direct<3>(kids,UV,SG[i],PI,piabs,RB[i],s,u,dp,dn,ds,B,B8); break;
            case 4: update_direct<4>(kids,UV,SG[i],PI,piabs,RB[i],s,u,dp,dn,ds,B,B8); break;
            case 5: update_direct<5>(kids,UV,SG[i],PI,piabs,RB[i],s,u,dp,dn,ds,B,B8); break;
            case 6: update_direct<6>(kids,UV,SG[i],PI,piabs,RB[i],s,u,dp,dn,ds,B,B8); break;
          }
        } else {
          // Child values are dead after this sum. Reuse one buffer.
          float* u = UV[i] = UV[kids[0]];
          const float* next = UV[kids[1]];
#pragma omp simd
          for (int k=0; k<B8; ++k) u[k] = (0.f + u[k]) + next[k];
          for (int a=2; a<A; ++a) {
            const float* child = UV[kids[a]];
#pragma omp simd
            for (int k=0; k<B8; ++k) u[k] += child[k];
          }
        }
        continue;
      }
      float* u = UV[i] = ar.get(B8);
      for (int k = 0; k < B8; ++k) u[k] = 0.0f;
      if (nd.player == c.p) {
        const float* sg = SG[i];
        for (int a = 0; a < A; ++a) {
          if (kids[a] < 0) continue;
          const float* s = sg + static_cast<size_t>(a) * B8;
          const float* w = UV[kids[a]];
#pragma omp simd
          for (int k = 0; k < B8; ++k) u[k] += s[k] * w[k];
        }
        if (c.mapm) {
          if (frzR && physical) continue;  // fixed-strategy EV display
          // per class: the weighted mean of its hands' regrets; the average with the class's own reach
          const int row = G.rowoff[pg.id[i]];
          float* R = RB[i];   // the table's block, or (half=1) its float copy in stored units
          const float rinv = half && c.Rsm[row] != 0.0f ? 1.0f / c.Rsm[row] : 1.0f;
          float* d = ar.get(c.Tm);
          for (int a = 0; a < A; ++a) {
            if (kids[a] < 0) continue;
            for (int t = 0; t < c.Tm; ++t) d[t] = 0.0f;
            const float* w = UV[kids[a]];
            for (int k = 0; k < B; ++k) d[c.mapm[k]] += c.wn[k] * (w[k] - u[k]);
            float* r = R + static_cast<size_t>(a) * c.Tm;
            for (int t = 0; t < c.Tm; ++t) {
              const float old = r[t];
              r[t] = old * (old > 0 ? dp : dn) + d[t] * rinv;
            }
          }
          if (half) {
            half_rescale(R, A * c.Tm, c.Rsm[row]);
            half_store(c.Rme, c.eRm + static_cast<size_t>(row) * c.Tm, R, A * c.Tm);
          }
          if (c.Sme) {
            float* S = block(c.Sme, c.eSm, pg.id[i], A, c.Tm);
            const float sinv = short_avg && c.Ssm[row] != 0.0f ? 1.0f / c.Ssm[row] : 1.0f;
            const float* pp = PI[i];
            for (int t = 0; t < c.Tm; ++t) d[t] = 0.0f;
            for (int k = 0; k < B; ++k) d[c.mapm[k]] += pp[k] * piabs[k];
            for (int a = 0; a < A; ++a) {
              float* sI = S + static_cast<size_t>(a) * c.Tm;
              const float* gg = SGC[i] + static_cast<size_t>(a) * c.Tm;
              for (int t = 0; t < c.Tm; ++t) sI[t] = sI[t] * ds + gg[t] * d[t] * sinv;
            }
            if (half) {
              half_rescale(S, A * c.Tm, c.Ssm[row]);
              half_store(c.Sme, c.eSm + static_cast<size_t>(row) * c.Tm, S, A * c.Tm);
            }
          }
          continue;
        }
        const int row = G.rowoff[pg.id[i]];
        float* R = RB[i];   // the table's block, or (half=1) its float copy in stored units
        const float rinv = half && c.Rsm[row] != 0.0f ? 1.0f / c.Rsm[row] : 1.0f;
        for (int a = 0; a < A; ++a) {
          if (kids[a] < 0) continue;
          float* r = R + static_cast<size_t>(a) * B;
          const float* w = UV[kids[a]];
#pragma omp simd
          for (int k = 0; k < B; ++k) {
            const float old = r[k];
            r[k] = old * (old > 0 ? dp : dn) + (w[k] - u[k]) * rinv;
          }
        }
        if (half) {
          half_rescale(R, A * B, c.Rsm[row]);
          half_store(c.Rme, c.eRm + static_cast<size_t>(row) * B, R, A * B);
        }
        if (c.Sme) {
          float* S;
          const size_t off = c.eSm + static_cast<size_t>(row) * B;
#if defined(__aarch64__) && defined(__AARCH64EL__)
          if (o.packed && o.wide_average == 24 && !pg.msk[i]) {
            // PI at the child already includes the product sg * PI at this node.
            for (int a = 0; a < A; ++a) update24(c.Sme, off + size_t(a) * B, B, PI[kids[a]], piabs, ds);
            continue;
          }
#endif
          if (o.wide_average == 24) {
            S = ar.get(static_cast<size_t>(A) * B);
            load24(c.Sme,off,S,A*B);
          } else S = o.wide_average ? c.Sme+off : block(c.Sme,c.eSm,pg.id[i],A,B);
          const float sinv = short_avg && c.Ssm[row] != 0.0f ? 1.0f / c.Ssm[row] : 1.0f;
          const float* pp = PI[i];
          for (int a = 0; a < A; ++a) {
            float* s = S + static_cast<size_t>(a) * B;
            const float* gg = sg + static_cast<size_t>(a) * B8;
#pragma omp simd
            for (int k = 0; k < B; ++k) s[k] = s[k] * ds + gg[k] * pp[k] * piabs[k] * sinv;
          }
          if (o.wide_average == 24) store24(c.Sme,off,S,A*B);
          else if (short_avg) {
            half_rescale(S, A * B, c.Ssm[row]);
            half_store(c.Sme, c.eSm + static_cast<size_t>(row) * B, S, A * B);
          }
        }
      } else {
        for (int a = 0; a < A; ++a) {
          if (kids[a] < 0) continue;
          const float* w = UV[kids[a]];
#pragma omp simd
          for (int k = 0; k < B8; ++k) u[k] += w[k];
        }
      }
    }
    // The backward pass already computed each private hand's value.
    if (physical) {
      std::copy_n(UV[0], B, v);
      if (baseline)
        for (int k = 0; k < B; ++k) v[k] -= float(o.checkdown) * baseline[k];
    }
  }

  bool record_average(int p) const {
    return o.keep_average && o.avg_river && (o.avgp < 0 || o.avgp == p);
  }

  // What one turn-level node needs from its reach vectors for every river below it: per rank pair, the total and
  // the sums by the suit of each slot card (rows: the lower-rank card's suit; columns: the other's).
  struct Pre {
    float SoT[NP], SwT[NP], SgT[NP], SpT[NP];
    float SoR[NP][4], SoC[NP][4], SwR[NP][4], SwC[NP][4];
    double tot;
  };

  // The river below `node` for the sampled rivers of turn card kt: a river chance node of the turn (the river's
  // betting follows) or a showdown node of the turn or the flop (the runout decides). out: the traverser's values
  // per slot, summed over the sampled river units with their weights.
  // kt: the turn card of the game the entry is evaluated in; ks: the dealt turn card (kt, or one tied to it), whose
  // river sample and visit numbers apply.
  void river_batch(int node, int kt, int ks, int p, const float* rp, const float* ro, float* out, Arena& ar) {
    const Node& nd0 = G.nd[node];
    const bool sd = nd0.type == NodeType::kShowdown;
    const int root = sd ? node : nd0.first_child;
    for (int s = 0; s < NS; ++s) out[s] = 0.0f;
    Mark mk(ar);
    Pre pre;
    pre.tot = 0;
    for (int P = 0; P < NP; ++P) {
      pre.SoT[P] = block_sums(ro + P * 16, pre.SoR[P], pre.SoC[P]);
      pre.tot += pre.SoT[P];
    }
    // An opponent with zero reach gives zero counterfactual values,
    // but the traverser's own realization plan can still have mass here.
    if (pre.tot == 0 && (sd || !record_average(p))) return;
    float* lzc = nullptr;
    if (o.lazy > 0 && rbi[node] >= 0) {
      double imp = pre.tot * (nd0.pot + std::min(nd0.stack[0], nd0.stack[1])) / imp_norm[1 - p];
      if (o.lazy_joint) {
        float own = 0.0f;
#pragma omp simd reduction(+ : own)
        for (int s = 0; s < NS; ++s) own += rp[s];
        imp *= own / range_mass[p];
      }
      const size_t key = static_cast<size_t>(rbi[node]) * 49 + ks;
      LzHead& h = lzh[p][key];
      const double lzt = sd && o.lazy_sd > 0 ? o.lazy_sd : o.lazy;
      if (imp < lzt && h.tot > 0) {
        const double kk = imp > 0 ? std::sqrt(lzt / imp) : o.lazy_max;   // capped before it becomes an integer
        int k = kk >= o.lazy_max ? o.lazy_max : static_cast<int>(std::lround(kk));
        if (k > 1) {
          // the wait is k - 1, k or k + 1, by a hash of the entry and its last visit: a fixed wait can lock onto
          // the cycle of the river sample and show an entry the same few river units every time
          uint64_t z = (static_cast<uint64_t>(key) << 20) ^ (static_cast<uint64_t>(h.last) * 0x9E3779B97F4A7C15ull) ^ p;
          z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
          z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
          k += static_cast<int>((z >> 33) % 3) - 1;
        }
        if (done - h.last < k) {   // not yet: the last visit's values, scaled with the opponent's reach
          const float* c = lzv[p] + key * NS;
          const float f = static_cast<float>(pre.tot / h.tot);
#pragma omp simd
          for (int s = 0; s < NS; ++s) out[s] = c[s] * f;
          ++g_prof[omp_get_thread_num()][kNSkip];
          return;
        }
      }
      // the values are kept only where a wait can follow soon (an entry well above the threshold needs no copy);
      // the entry's header is written with them, when the visit is complete (lz_store)
      if (imp < 4 * lzt) lzc = lzv[p] + key * NS;
      else h.tot = 0;
    }
    auto lz_store = [&]() {
      if (!lzc) return;
      LzHead& h = lzh[p][static_cast<size_t>(rbi[node]) * 49 + ks];
      std::memcpy(lzc, out, NS * sizeof(float));
      h.last = done;
      h.tot = static_cast<float>(pre.tot);
    };
    float keep = 1.0f;
    if (o.prune > 0) {
      const double imp = pre.tot * (nd0.pot + std::min(nd0.stack[0], nd0.stack[1])) / imp_norm[1 - p];
      if (imp < o.prune) {
        // one decision per (iteration, traverser, node, turn card), the same in every thread schedule
        uint64_t z = o.seed * 0x9E3779B97F4A7C15ull + (static_cast<uint64_t>(done) << 32) +
                     (static_cast<uint64_t>(node) << 8) + (static_cast<uint64_t>(ks) << 1) + p;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        const double u = (z >> 11) * (1.0 / 9007199254740992.0);
        const double pk = imp / o.prune;
        if (u >= pk) {
          ++g_prof[omp_get_thread_num()][kNSkip];
          return;
        }
        keep = static_cast<float>(1.0 / pk);
      }
    }
    ++g_prof[omp_get_thread_num()][kNBatch];
    float* w = nullptr;
    float* wg = nullptr;
    Tick* tk = new Tick(kPre);
    // Per-hand training reads physical reaches directly.
    if (!sd && !o.direct) {
      w = ar.get(NS);
      wg = ar.get(NS);
      const float* pr = G.range[p];
      if (o.own_weight) {
#pragma omp simd
        for (int s = 0; s < NS; ++s) w[s] = rp[s] + 1e-4f * pr[s];
      } else {
        for (int s = 0; s < NS; ++s) w[s] = pr[s];
      }
      // hands that hold the turn card take no part (their reach is zero, the prior's share must be too)
      for (int P = 0; P < NP; ++P) {
        const unsigned lv = tok16[kt][P];
        _mm256_storeu_ps(w + P * 16, _mm256_and_ps(_mm256_loadu_ps(w + P * 16), _mm256_loadu_ps(g.mask8[lv & 0xFF])));
        _mm256_storeu_ps(w + P * 16 + 8,
                         _mm256_and_ps(_mm256_loadu_ps(w + P * 16 + 8), _mm256_loadu_ps(g.mask8[lv >> 8])));
      }
#pragma omp simd
      for (int s = 0; s < NS; ++s) wg[s] = w[s] * ro[s];
      for (int P = 0; P < NP; ++P) {
        pre.SwT[P] = block_sums(w + P * 16, pre.SwR[P], pre.SwC[P]);
        pre.SgT[P] = block_total(wg + P * 16);
        pre.SpT[P] = block_total(rp + P * 16);
      }
    }
    delete tk;
    if (o.trainsub) {
      const float c44 = static_cast<float>(1.0 / 44.0);
      for (size_t c = 0; c < rcls[kt].size(); ++c) {
        const auto it = std::find(sC[ks].begin(), sC[ks].end(), static_cast<int>(c));
        river_unit(root, sd, kt, &rcls[kt][c], rcls[kt][c].rep, p, rp, ro, w, wg, pre, out, ar, c44,
                   it == sC[ks].end() ? 0 : tCv[ks][it - sC[ks].begin()], it == sC[ks].end());
      }
      for (int kr : single[kt]) {
        const auto it = std::find(sR[ks].begin(), sR[ks].end(), kr);
        river_unit(root, sd, kt, nullptr, kr, p, rp, ro, w, wg, pre, out, ar, c44,
                   it == sR[ks].end() ? 0 : tRv[ks][it - sR[ks].begin()], it == sR[ks].end());
      }
      lz_store();
      return;
    }
    if (o.inner && !omp_in_parallel() && !o.exactpay && o.rtie <= 0 && o.ttie <= 0) {
      // The river units of this turn card in parallel (the caller deals the cards one after the other): every unit
      // has its own tables, and each thread adds into its own row.
      const int nC = static_cast<int>(sC[ks].size()), nU = nC + static_cast<int>(sR[ks].size());
#pragma omp parallel
      {
        Arena& a2 = arena[omp_get_thread_num()];
        Mark m2(a2);
        float* o2 = a2.get(NS);
        for (int s = 0; s < NS; ++s) o2[s] = 0.0f;
#pragma omp for schedule(dynamic, 1) nowait
        for (int u = 0; u < nU; ++u) {
          if (u < nC) {
            const int c = sC[ks][u];
            river_unit(root, sd, kt, &rcls[kt][c], rcls[kt][c].rep, p, rp, ro, w, wg, pre, o2, a2, wC[ks][u] * keep,
                       tCv[ks][u]);
          } else {
            const int i = u - nC;
            river_unit(root, sd, kt, nullptr, sR[ks][i], p, rp, ro, w, wg, pre, o2, a2, wR[ks][i] * keep, tRv[ks][i]);
          }
        }
#pragma omp critical(river_out)
        for (int s = 0; s < NS; ++s) out[s] += o2[s];
      }
      lz_store();
      return;
    }
    // River chance baseline. One sampled unit can represent several river
    // cards. Its output already contains all card-removal terms, the number
    // of cards it represents and 1/(44 * inclusion probability).
    if (o.river_rate && !sd && pre.tot > 1e-16 &&
        (o.kr < rcls[kt].size() || (o.rmerge && o.groups >= 1 ? o.kf : o.kr) < single[kt].size())) {
      auto& e = estimates[p][node * 49 + ks];
      const int nc = rcls[kt].size(), nf = single[kt].size();
      if (e.prediction.empty()) e.prediction.resize((nc + nf + 1) * NS);
      const float m = pre.tot;
      // Predict each unit's contribution at unit opponent mass. Before a
      // complete sweep, train the predictors and return the usual estimator.
      const float mw = __builtin_popcountll(e.seen) == nc + nf ? m : 0;
      float* total = e.prediction.data() + (nc + nf) * NS;
      float* obs = ar.get(NS);
      for (int h = 0; h < NS; ++h) out[h] = mw * total[h];
      auto add = [&](int j, const RCls* rc, int kr, float scale, uint32_t visit) {
        std::fill_n(obs, NS, 0.0f);
        river_unit(root, false, kt, rc, kr, p, rp, ro, w, wg, pre, obs, ar, scale, visit, frzR);
        float* pred = e.prediction.data() + j * NS;
        const uint64_t bit = uint64_t(1) << j;
        const float rate = e.seen & bit ? o.river_rate : 1.0;
        e.seen |= bit;
        const float restore = 44 * scale * mw, normalize = 1.f / (44 * scale * m);
        // Correct by the sampled residual against the OLD prediction.
        // No unit occurs twice in the sample, so updates can follow in place.
#pragma omp simd
        for (int h = 0; h < NS; ++h) {
          out[h] += obs[h] - restore * pred[h];
          const float delta = rate * (obs[h] * normalize - pred[h]);
          pred[h] += delta;
          total[h] += delta;
        }
      };
      for (size_t i = 0; i < sC[ks].size(); ++i) {
        const int c = sC[ks][i];
        add(c, &rcls[kt][c], rcls[kt][c].rep, wC[ks][i], tCv[ks][i]);
      }
      for (size_t i = 0; i < sR[ks].size(); ++i) {
        const int r = sR[ks][i];
        const int j = std::lower_bound(single[kt].begin(), single[kt].end(), r) - single[kt].begin();
        add(nc + j, nullptr, r, wR[ks][i], tRv[ks][i]);
      }
      return;
    }
    const size_t nsc = sC[ks].size();
    const bool thin = sd && o.sd_thin && nsc > 1;
    size_t pickc = 0;
    if (thin) {   // which of the sampled classes: a hash of the iteration, the node, the dealt card and the traverser
      uint64_t z = (static_cast<uint64_t>(done) << 32) ^ (static_cast<uint64_t>(node) << 9) ^ (static_cast<uint64_t>(ks) << 1) ^ p;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      pickc = static_cast<size_t>((z >> 33) % nsc);
    }
    for (size_t i = 0; i < nsc; ++i) {
      if (thin && i != pickc) continue;
      const int c = sC[ks][i];
      river_unit(root, sd, kt, &rcls[kt][c], rcls[kt][c].rep, p, rp, ro, w, wg, pre, out, ar,
                 wC[ks][i] * keep * (thin ? static_cast<float>(nsc) : 1.0f), tCv[ks][i], frzR);
    }
    for (size_t i = 0; i < sR[ks].size(); ++i) {
      const int kr = sR[ks][i];
      if (o.exactpay && !sd) river_exactpay(root, kt, kr, p, rp, ro, w, out, ar, wR[ks][i] * keep, tRv[ks][i]);
      else river_unit(root, sd, kt, nullptr, kr, p, rp, ro, w, wg, pre, out, ar, wR[ks][i] * keep, tRv[ks][i], frzR);
    }
    lz_store();
  }

  // For k < n (a multiple of 8): r = 1 / x[k] where x[k] > 0, else 0; rows[8 k .. 8 k + 7] and y[k] (if y is given)
  // are multiplied by r, which is written to inv[k] (if inv is given). Returns the sum of x.
  static float normalize_rows(const float* x, int n, float* inv, float* rows, float* y) {
    const __m256 one = _mm256_set1_ps(1.0f), zv = _mm256_setzero_ps();
    __m256 sum = zv;
    alignas(32) float r[8];
    for (int k = 0; k < n; k += 8) {
      const __m256 xv = _mm256_loadu_ps(x + k);
      sum = _mm256_add_ps(sum, xv);
      const __m256 rv = _mm256_and_ps(_mm256_div_ps(one, xv), _mm256_cmp_ps(xv, zv, _CMP_GT_OQ));
      if (inv) _mm256_storeu_ps(inv + k, rv);
      if (y) _mm256_storeu_ps(y + k, _mm256_mul_ps(_mm256_loadu_ps(y + k), rv));
      _mm256_store_ps(r, rv);
      for (int l = 0; l < 8; ++l) {
        float* u = rows + 8 * (k + l);
        _mm256_storeu_ps(u, _mm256_mul_ps(_mm256_loadu_ps(u), _mm256_set1_ps(r[l])));
      }
    }
    return hsum128(_mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1)));
  }

  // One river unit below `node`: a single river card kr (rc null), or one merged class rc of same-rank rivers on
  // boards without a flush suit, solved once. In a merged class a hand that holds one of the class's cards is live on
  // the other rivers only, so it enters every sum with the share of the class's rivers it is live on, and the unit
  // adds (number of rivers) x (that share) x (value) per slot to out.
  void river_unit(int node, bool sd, int kt, const RCls* rc, int kr, int p, const float* rp, const float* ro,
                  const float* w, const float* wg, const Pre& pre, float* out, Arena& ar, float scale, uint32_t tvis,
                  bool noupd = false) {
    const BoardCS& b = bcs(kt, kr);
    const Side& me = b.s[p];
    const Side& op = b.s[1 - p];
    const int q = 1 - p, Bm = me.B, Bo = op.B;
    const int ra = card_rank(G.card[kr]);
    const int m = rc ? static_cast<int>(rc->krs.size()) : 1;
    const float minv = 1.0f / m;
    const uint64_t rmask = rc ? rc->mask : 1ull << G.card[kr];
    Mark mk(ar);
    uint64_t* pf = g_prof[omp_get_thread_num()];
    uint64_t tc = __rdtsc();
    const uint64_t t0u = tc;
    const int B8 = (Bm + 7) & ~7, Bo8 = (Bo + 7) & ~7;
    float* x0 = ar.get(Bo8);
    RCtx c{};
    c.p = p;
    c.me = &me;
    c.op = &op;
    c.Bm = Bm;
    c.Bo = Bo;
    const int rho = kt * 49 + kr;
    // float tables: pointers to the unit's entries; half=1: the whole tables and entry offsets (no pointer is formed
    // from a float offset into a half-sized table)
    const bool keep = SR[p] && (o.avgp < 0 || o.avgp == p);
    c.Rme = o.half ? RR[p] : RR[p] + roff[p][rho];
    c.Rop = o.half ? RR[q] : RR[q] + roff[q][rho];
    c.Sme = !keep ? nullptr : o.half ? SR[p] : SR[p] + roff[p][rho];
    if (o.half) {
      c.eRm = c.eSm = roff[p][rho];
      c.eRo = roff[q][rho];
      c.Rsm = RRs[p] + static_cast<size_t>(trep[rho]) * G.rows[2][p];
      c.Ssm = SRs[p] + static_cast<size_t>(trep[rho]) * G.rows[2][p];
    }
    c.d = discounts(tvis, o, 2);
    // A singleton class has one known pair of cards. With one value
    // per hand we can skip all suit weights and the final blocker lift.
    if (o.direct && !sd) {
      float any = 0;
      for (int j = 0; j < Bo; ++j) {
        x0[j] = ro[op.hand[j]];
        any += x0[j];
      }
      if (any == 0 && !record_average(p)) return;
      std::fill(x0 + Bo, x0 + Bo8, 0.0f);
      float* pi = nullptr;
      if (keep || c.use) {
        pi = ar.get(B8);
        for (int j = 0; j < Bm; ++j) pi[j] = rp[me.hand[j]];
        std::fill(pi + Bm, pi + B8, 0.0f);
      }
      float* v = ar.get(B8);
      river_run(progs[prog_of[node]], c, x0, pi, v, ar);
      for (int i = 0; i < Bm; ++i) out[me.hand[i]] += scale * v[i];
      return;
    }
    float* x0inv = ar.get(Bo8);
    float* ush = ar.get(static_cast<size_t>(8) * Bo8);
    float* W = ar.get(static_cast<size_t>(8) * B8);
    float* st = ar.get(static_cast<size_t>(3) * B8);  // regret-weight total, Gs, own reach per class
    float *msum = st, *Gs = st + B8, *pi = st + 2 * B8;
    // Block path: the classes by rank pair (pe_*). With the pairs' classes (pcls), a pair without the unit's rank takes
    // the sums of `pre`; any other block is weighted by its slots' live shares (1 away from the unit's rank) and each
    // entry sums the slots it covers. A class lies in one pair's block, as one entry, so the block path writes every
    // class once and only the padding is cleared; the per-slot path adds up.
    // A merged unit on a board with a flush suit has its own class masks (they include the hands that hold the
    // representative river card).
    const bool block = o.fast && !me.pe_off.empty();
    const bool umask = rc && !rc->ucls[0].empty();
    const std::vector<uint16_t>& mpo = umask ? rc->upe_off[p] : me.pe_off;
    const std::vector<uint16_t>& mpc = umask ? rc->upe_cls[p] : me.pe_cls;
    const std::vector<uint16_t>& mpm = umask ? rc->upe_mask[p] : me.pe_mask;
    const std::vector<uint16_t>& opo = umask ? rc->upe_off[q] : op.pe_off;
    const std::vector<uint16_t>& opc = umask ? rc->upe_cls[q] : op.pe_cls;
    const std::vector<uint16_t>& opm = umask ? rc->upe_mask[q] : op.pe_mask;
    const int z0 = block ? Bo : 0, z1 = block ? Bm : 0;
    for (int j = z0; j < Bo8; ++j) x0[j] = 0.0f;
    for (int j = 8 * z0; j < 8 * Bo8; ++j) ush[j] = 0.0f;
    for (int i = 8 * z1; i < 8 * B8; ++i) W[i] = 0.0f;
    for (int i = z1; i < B8; ++i) msum[i] = Gs[i] = pi[i] = 0.0f;
    // sh[k]: the share of the unit's rivers on which slot k of pair P's block is live (1 away from the unit's cards)
    alignas(32) float sh[16];
    // the share of the unit's rivers on which a slot is live (the per-slot path)
    auto share = [&](int sl) {
      const int P = sl >> 4, k = sl & 15;
      return 1.0f - minv * static_cast<float>((rmask >> (4 * g.pr1[P] + (k >> 2)) & 1) + (rmask >> (4 * g.pr2[P] + (k & 3)) & 1));
    };
    auto shares = [&](int P) {
      const unsigned n1 = rmask >> (4 * g.pr1[P]) & 15, n2 = rmask >> (4 * g.pr2[P]) & 15;
      for (int k = 0; k < 16; ++k) sh[k] = 1.0f - minv * static_cast<float>((n1 >> (k >> 2) & 1) + (n2 >> (k & 3) & 1));
    };
    const uint16_t* tok = tok16[kt];
    const bool pairs = !me.pcls.empty();
    // the 4x4 block at P of a, weighted by (s0, s1) when the pair holds the unit's rank
    auto wblock = [&](const float* a, int P, bool hit, __m256 s0, __m256 s1, __m256& a0, __m256& a1) {
      a0 = _mm256_loadu_ps(a + P * 16);
      a1 = _mm256_loadu_ps(a + P * 16 + 8);
      if (hit) {
        a0 = _mm256_mul_ps(a0, s0);
        a1 = _mm256_mul_ps(a1, s1);
      }
    };
    auto masked_total = [&](__m256 a0, __m256 a1, const float* m0, const float* m1) {
      const __m256 s = _mm256_add_ps(_mm256_and_ps(a0, _mm256_loadu_ps(m0)), _mm256_and_ps(a1, _mm256_loadu_ps(m1)));
      return hsum128(_mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
    };
    if (block) {
      for (int P = 0; P < NP; ++P) {
        const bool hit = g.pr1[P] == ra || g.pr2[P] == ra;
        if (pairs && !hit) {
          const int j = op.pcls[P];
          if (j >= 0) {
            x0[j] = pre.SoT[P];
            _mm_storeu_ps(ush + 8 * j, _mm_loadu_ps(pre.SoR[P]));
            _mm_storeu_ps(ush + 8 * j + 4, _mm_loadu_ps(pre.SoC[P]));
          }
          if (sd) continue;
          const int i = me.pcls[P];
          if (i < 0) continue;
          msum[i] = pre.SwT[P];
          _mm_storeu_ps(W + 8 * i, _mm_loadu_ps(pre.SwR[P]));
          _mm_storeu_ps(W + 8 * i + 4, _mm_loadu_ps(pre.SwC[P]));
          Gs[i] = pre.SgT[P];
          pi[i] = pre.SpT[P];
          continue;
        }
        const unsigned lv = tok[P];
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        if (hit) {
          shares(P);
          s0 = _mm256_load_ps(sh);
          s1 = _mm256_load_ps(sh + 8);
        }
        __m256 a0, a1;
        __m128 rows, cols;
        wblock(ro, P, hit, s0, s1, a0, a1);
        for (int e = opo[P]; e < opo[P + 1]; ++e) {
          const int j = opc[e];
          const unsigned mk = opm[e] & lv;
          x0[j] = block_sums2(_mm256_and_ps(a0, _mm256_loadu_ps(g.mask8[mk & 0xFF])),
                              _mm256_and_ps(a1, _mm256_loadu_ps(g.mask8[mk >> 8])), rows, cols);
          _mm_storeu_ps(ush + 8 * j, rows);
          _mm_storeu_ps(ush + 8 * j + 4, cols);
        }
        if (sd) continue;
        __m256 b0, b1, c0, c1;
        wblock(w, P, hit, s0, s1, a0, a1);
        wblock(wg, P, hit, s0, s1, b0, b1);
        // Absolute class reach is only consumed by averages and usage.
        if (keep || use_on) wblock(rp, P, hit, s0, s1, c0, c1);
        for (int e = mpo[P]; e < mpo[P + 1]; ++e) {
          const int i = mpc[e];
          const unsigned mk = mpm[e] & lv;
          const float *m0 = g.mask8[mk & 0xFF], *m1 = g.mask8[mk >> 8];
          msum[i] = block_sums2(_mm256_and_ps(a0, _mm256_loadu_ps(m0)), _mm256_and_ps(a1, _mm256_loadu_ps(m1)), rows,
                                cols);
          _mm_storeu_ps(W + 8 * i, rows);
          _mm_storeu_ps(W + 8 * i + 4, cols);
          Gs[i] = masked_total(b0, b1, m0, m1);
          if (keep || use_on) pi[i] = masked_total(c0, c1, m0, m1);
        }
      }
    } else {
      // a merged unit on a board with a flush suit: every hand with the share of the unit's rivers it is live on
      const bool mu = rc && !rc->ucls[0].empty();
      const uint16_t* cl = mu ? rc->ucls[q].data() : op.cls.data();
      for (int s = 0; s < NS; ++s) {
        const int j = cl[s];
        if (j == 0xFFFF || ro[s] == 0) continue;
        const float f = mu ? share(s) * ro[s] : ro[s];
        x0[j] += f;
        ush[8 * j + (s >> 2 & 3)] += f;
        ush[8 * j + 4 + (s & 3)] += f;
      }
      if (!sd) {
        const uint16_t* cm = mu ? rc->ucls[p].data() : me.cls.data();
        for (int s = 0; s < NS; ++s) {
          const int i = cm[s];
          if (i == 0xFFFF) continue;
          const float f = mu ? share(s) : 1.0f;
          msum[i] += f * w[s];
          W[8 * i + (s >> 2 & 3)] += f * w[s];
          W[8 * i + 4 + (s & 3)] += f * w[s];
          Gs[i] += f * wg[s];
          pi[i] += f * rp[s];
        }
      }
    }
    const float any = normalize_rows(x0, Bo8, x0inv, ush, nullptr);
    if (any == 0 && (sd || !record_average(p))) return;
    if (o.suitavg == 1)
      for (int j = 0; j < Bo; ++j)
        for (int sl = 0; sl < 2; ++sl) {
          float* u4 = ush + 8 * j + 4 * sl;
          int cnt = 0;
          for (int k = 0; k < 4; ++k) cnt += u4[k] > 0.0f;
          const float f = cnt ? 1.0f / cnt : 0.0f;
          for (int k = 0; k < 4; ++k) u4[k] = u4[k] > 0.0f ? f : 0.0f;
        }
    if (o.suitavg == 2) {
      // every class that holds a card of a blocker group spreads its reach over the group's cards in the shares
      // the opponent's whole range has on them (the first version's factorised card removal)
      double cm[52] = {0}, gm[64] = {0};
      for (int rk = 0; rk < 13; ++rk)
        for (int e = op.rl_off[rk]; e < op.rl_off[rk + 1]; ++e) {
          const float* u4 = ush + 8 * op.rl_cls[e] + 4 * op.rl_slot[e];
          for (int k = 0; k < 4; ++k) cm[4 * rk + k] += static_cast<double>(x0[op.rl_cls[e]]) * u4[k];
        }
      for (int cd = 0; cd < 52; ++cd) gm[b.grp[cd]] += cm[cd];
      for (int rk = 0; rk < 13; ++rk)
        for (int e = op.rl_off[rk]; e < op.rl_off[rk + 1]; ++e) {
          float* u4 = ush + 8 * op.rl_cls[e] + 4 * op.rl_slot[e];
          int gsel = -1;
          for (int k = 0; k < 4; ++k)
            if (u4[k] > 0.0f) gsel = b.grp[4 * rk + k];
          for (int k = 0; k < 4; ++k)
            u4[k] = gsel >= 0 && b.grp[4 * rk + k] == gsel && gm[gsel] > 0 ? static_cast<float>(cm[4 * rk + k] / gm[gsel]) : 0.0f;
        }
    }
    if (!sd) normalize_rows(msum, B8, nullptr, W, Gs);
    c.W = W;
    c.ush = ush;
    c.Gs = Gs;
    c.x0inv = x0inv;
    c.noupd = noupd;
    if (use_on && !sd && !noupd && !o.inner) {
      c.use = useacc.data() + static_cast<size_t>(g_tcard) * nU;
      c.juse = jacc.data() + static_cast<size_t>(g_tcard) * G.nd.size();
      c.uw = scale * m;
    }
    if (!tperm[p][rho].empty()) {
      c.mapm = tperm[p][rho].data();
      c.mapo = tperm[q][rho].data();
      c.Tm = Bm;
      c.To = Bo;
      c.wn = ones.data();
    }
    float* v = ar.get(static_cast<size_t>(16) * Bm);
    const Node& nd = G.nd[node];
    const bool flush = b.X >= 0 || b.split;   // the profile counts these units apart (rivers_generic, flush_units_s)
    ++pf[sd ? kNSd : (flush ? kNGen : kNBlock)];
    if (o.prof) {
      const double stake = nd.pot + std::min(nd.stack[0], nd.stack[1]);
      const double imp = any * stake / imp_norm[q];
      int bk = imp > 0 ? static_cast<int>(std::floor(-std::log10(imp))) : 15;
      bk = std::max(0, std::min(15, bk));
      const int th = omp_get_thread_num();
      ++g_impn[th][sd][bk];
      g_imps[th][sd][bk] += imp;
    }
    uint64_t t1 = __rdtsc();
    pf[kPrep] += t1 - tc;
    if (sd) show_one(c, nd.pot, nd.added[p], x0, v, ar);
    else river_run(progs[prog_of[node]], c, x0, pi, v, ar);
    tc = __rdtsc();
    pf[kTree] += tc - t1;
    // lift: a hand's value is E - F1[suit of card 1] - F2[suit of card 2] + G * (the opponent's reach on that hand)
    if (block) {
      const __m256 mv = _mm256_set1_ps(m * scale);
      for (int P = 0; P < NP; ++P) {
        if (mpo[P] == mpo[P + 1]) continue;
        const unsigned lv = tok[P];
        // the slots' factors: m x scale, times the live share in a pair that holds the unit's rank
        __m256 f0 = mv, f1 = mv;
        if (g.pr1[P] == ra || g.pr2[P] == ra) {
          shares(P);
          f0 = _mm256_mul_ps(mv, _mm256_load_ps(sh));
          f1 = _mm256_mul_ps(mv, _mm256_load_ps(sh + 8));
        }
        const float* r = ro + P * 16;
#if defined(__aarch64__)
        // Each of the four suits spans one native row in the rank-pair block.
        const __m128 f[4] = {_mm256_castps256_ps128(f0), _mm256_extractf128_ps(f0, 1),
                             _mm256_castps256_ps128(f1), _mm256_extractf128_ps(f1, 1)};
        __m128 sum[4]{};
        for (int e = mpo[P]; e < mpo[P + 1]; ++e) {
          const float* t = v + 16 * mpc[e];
          const unsigned mk = mpm[e] & lv;
          const __m128 ef = _mm_set1_ps(t[0]) - _mm_loadu_ps(t + 1), col = _mm_loadu_ps(t + 5);
          for (int j = 0; j < 4; ++j) {
            const __m128 z = (ef[j] - col) + t[9] * _mm_loadu_ps(r + 4 * j);
            const float* mask = g.mask8[(mk >> (8 * (j / 2))) & 255] + 4 * (j % 2);
            sum[j] += _mm_and_ps(z * f[j], _mm_loadu_ps(mask));
          }
        }
        for (int j = 0; j < 4; ++j) {
          float* dst = out + P * 16 + 4 * j;
          _mm_storeu_ps(dst, _mm_loadu_ps(dst) + sum[j]);
        }
#else
        const __m256 r0 = _mm256_loadu_ps(r), r1 = _mm256_loadu_ps(r + 8);
        __m256 o0 = _mm256_setzero_ps(), o1 = o0;
        for (int e = mpo[P]; e < mpo[P + 1]; ++e) {
          const int i = mpc[e];
          const unsigned mk = mpm[e] & lv;
          const float* t = v + 16 * i;
          // E - F1 by suit, spread to rows (rows 0 and 1 in row0, rows 2 and 3 in row1); F2 by suit across the columns
          const __m128 ef = _mm_sub_ps(_mm_set1_ps(t[0]), _mm_loadu_ps(t + 1));
          const __m256 ef2 = _mm256_set_m128(ef, ef), col = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(t + 5));
          const __m256 row0 = _mm256_permutevar_ps(ef2, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
          const __m256 row1 = _mm256_permutevar_ps(ef2, _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3));
          const __m256 gv = _mm256_set1_ps(t[9]);
          __m256 v0 = _mm256_add_ps(_mm256_sub_ps(row0, col), _mm256_mul_ps(gv, r0));
          __m256 v1 = _mm256_add_ps(_mm256_sub_ps(row1, col), _mm256_mul_ps(gv, r1));
          o0 = _mm256_add_ps(o0, _mm256_and_ps(_mm256_mul_ps(v0, f0), _mm256_loadu_ps(g.mask8[mk & 0xFF])));
          o1 = _mm256_add_ps(o1, _mm256_and_ps(_mm256_mul_ps(v1, f1), _mm256_loadu_ps(g.mask8[mk >> 8])));
        }
        float* ob = out + P * 16;
        _mm256_storeu_ps(ob, _mm256_add_ps(_mm256_loadu_ps(ob), o0));
        _mm256_storeu_ps(ob + 8, _mm256_add_ps(_mm256_loadu_ps(ob + 8), o1));
#endif
      }
    } else {
      const bool mu = rc && !rc->ucls[0].empty();
      const uint16_t* cm = mu ? rc->ucls[p].data() : me.cls.data();
      for (int s = 0; s < NS; ++s) {
        const int i = cm[s];
        if (i == 0xFFFF) continue;
        const float f = mu ? scale * m * share(s) : scale;
        const float* t = v + 16 * i;
        out[s] += f * (t[0] - t[1 + (s >> 2 & 3)] - t[5 + (s & 3)] + t[9] * ro[s]);
      }
    }
    const uint64_t t9 = __rdtsc();
    pf[kLift] += t9 - tc;
    if (sd) pf[kSdAll] += t9 - t0u;        // the whole visit of a showdown-only unit
    else if (flush) pf[kGenAll] += t9 - t0u;   // ... of a river unit on a board with a flush suit (or dsplit)
  }

  // groups=4: one river card with the river per hand (exact card removal) and the strategy tables per class.
  void river_exactpay(int node, int kt, int kr, int p, const float* rp, const float* ro, const float* w, float* out,
                      Arena& ar, float scale, uint32_t tvis) {
    const int q = 1 - p;
    const Side& me = side(kt, kr, p);
    const Side& op = side(kt, kr, q);
    const BoardCS& e = ecs(kt, kr);
    const Side& xm = e.s[p];
    const Side& xo = e.s[q];
    const int Hm = xm.B, Ho = xo.B, H8 = (Hm + 7) & ~7, Ho8 = (Ho + 7) & ~7;
    Mark mk(ar);
    float* x0 = ar.get(Ho8);
    float* x0inv = ar.get(Ho8);
    float* ush = ar.get(static_cast<size_t>(8) * Ho8);
    float any = 0;
    for (int j = 0; j < Ho8; ++j) x0[j] = x0inv[j] = 0.0f;
    for (int j = 0; j < 8 * Ho8; ++j) ush[j] = 0.0f;
    for (int j = 0; j < Ho; ++j) {
      const int h = xo.hand[j];
      x0[j] = ro[h];
      any += x0[j];
      x0inv[j] = x0[j] > 0 ? 1.0f / x0[j] : 0.0f;
      ush[8 * j + (h >> 2 & 3)] = 1.0f;
      ush[8 * j + 4 + (h & 3)] = 1.0f;
    }
    if (any == 0 && !record_average(p)) return;
    float* W = ar.get(static_cast<size_t>(8) * H8);
    float* st = ar.get(static_cast<size_t>(3) * H8);
    float *gs = st, *pia = st + H8, *wn = st + 2 * H8;
    float* v = ar.get(static_cast<size_t>(16) * Hm);
    uint16_t* mapm = reinterpret_cast<uint16_t*>(ar.get((Hm + 1) / 2 + 1));
    uint16_t* mapo = reinterpret_cast<uint16_t*>(ar.get((Ho + 1) / 2 + 1));
    float* csum = ar.get(me.B);
    for (int i = 0; i < me.B; ++i) csum[i] = 0.0f;
    for (int k = 0; k < 8 * H8; ++k) W[k] = 0.0f;
    for (int k = 0; k < 3 * H8; ++k) st[k] = 0.0f;
    for (int k = 0; k < Hm; ++k) {
      const int h = xm.hand[k];
      W[8 * k + (h >> 2 & 3)] = 1.0f;
      W[8 * k + 4 + (h & 3)] = 1.0f;
      gs[k] = ro[h];
      pia[k] = rp[h];
      mapm[k] = me.cls[h];
      wn[k] = w[h];
      csum[mapm[k]] += w[h];
    }
    for (int k = 0; k < Hm; ++k) wn[k] = csum[mapm[k]] > 0 ? wn[k] / csum[mapm[k]] : 0.0f;
    for (int j = 0; j < Ho; ++j) mapo[j] = op.cls[xo.hand[j]];
    RCtx c;
    c.p = p;
    c.me = &xm;
    c.op = &xo;
    c.Bm = Hm;
    c.Bo = Ho;
    const int rho = kt * 49 + kr;
    // float tables: pointers to the unit's entries; half=1: the whole tables and entry offsets (no pointer is formed
    // from a float offset into a half-sized table)
    const bool keep = SR[p] && (o.avgp < 0 || o.avgp == p);
    c.Rme = o.half ? RR[p] : RR[p] + roff[p][rho];
    c.Rop = o.half ? RR[q] : RR[q] + roff[q][rho];
    c.Sme = !keep ? nullptr : o.half ? SR[p] : SR[p] + roff[p][rho];
    if (o.half) {
      c.eRm = c.eSm = roff[p][rho];
      c.eRo = roff[q][rho];
      c.Rsm = RRs[p] + static_cast<size_t>(trep[rho]) * G.rows[2][p];
      c.Ssm = SRs[p] + static_cast<size_t>(trep[rho]) * G.rows[2][p];
    }
    c.d = discounts(tvis, o, 2);
    c.W = W;
    c.ush = ush;
    c.Gs = gs;
    c.x0inv = x0inv;
    c.mapm = mapm;
    c.mapo = mapo;
    c.Tm = me.B;
    c.To = op.B;
    c.wn = wn;
    river_run(progs[prog_of[node]], c, x0, pia, v, ar);
    if (G.banded) {
      for (int k = 0; k < Hm; ++k) out[xm.hand[k]] += scale * v[k];
      return;
    }
    for (int k = 0; k < Hm; ++k) {
      const int h = xm.hand[k];
      const float* t = v + 16 * k;
      out[h] += scale * (t[0] - t[1 + (h >> 2 & 3)] - t[5 + (h & 3)] + t[9] * gs[k]);
    }
  }

  // ---- turn and flop, per hand ----
  static void hand_update(float* R, float* S, const float* sg, const float* cv, const float* rp, float* out, int A,
                          const Disc& d, bool locked, bool avg = true, uint32_t mask = 0) {
    for (int h = 0; h < NS; ++h) out[h] = 0.0f;
    for (int a = 0; a < A; ++a) {
      if (mask >> a & 1) continue;   // a closed action: no value was computed
      const float* s = sg + static_cast<size_t>(a) * NS;
      const float* w = cv + static_cast<size_t>(a) * NS;
#pragma omp simd
      for (int h = 0; h < NS; ++h) out[h] += s[h] * w[h];
    }
    if (locked) return;
    for (int a = 0; a < A; ++a) {
      if (mask >> a & 1) continue;
      float* r = R + static_cast<size_t>(a) * NS;
      const float* w = cv + static_cast<size_t>(a) * NS;
#pragma omp simd
      for (int h = 0; h < NS; ++h) {
        const float old = r[h];
        r[h] = old * (old > 0 ? d.dp : d.dn) + (w[h] - out[h]);
      }
      if (!avg) continue;
      float* ss = S + static_cast<size_t>(a) * NS;
      const float* s = sg + static_cast<size_t>(a) * NS;
#pragma omp simd
      for (int h = 0; h < NS; ++h) ss[h] = ss[h] * d.ds + s[h] * rp[h];
    }
  }

  // kt: the turn card of the game; ks: the dealt turn card (kt, or one tied to it).
  #include "select45.h"
  void turn_cfr(int node, int kt, int ks, int p, const float* rp, const float* ro, float* out, Arena& ar) {
    const Node& nd = G.nd[node];
    const int q = 1 - p;
    switch (nd.type) {
      case NodeType::kFold:
        fold_grid(ro, nd.player == p ? -double(nd.added[p]) : double(nd.pot - nd.added[p]), out, G.nlive[1-p]);
        return;
      case NodeType::kShowdown:
        if (o.exact_ai) return ai.apply(p, kt, ro, out);
        [[fallthrough]];
      case NodeType::kChance:
        river_batch(node, kt, ks, p, rp, ro, out, ar);
        if (o.checkdown) {
          // If E is the compatible equity mass and M is total compatible
          // mass, ai_ev = final_pot * E - cost[p] * M. A bet at the
          // root means each seat contributes a different remaining amount.
          const float cost = ai.cost[p];
          const float w = nd.pot / double(ai.pot);
          float ai_ev[NS], mass[NS];
          ai.apply(p, kt, ro, ai_ev);
          fold_grid(ro, 1, mass, G.nlive[1-p]);
#pragma omp simd
          for (int h = 0; h < NS; ++h)
            out[h] += float(o.checkdown) * (w * ai_ev[h] + (w * cost - nd.added[p]) * mass[h]);
        }
        return;
      default: break;
    }
    const int A = nd.num_children;
    Choice45* bet = o.pick_turn && bet_node45[node]>=0 ? &table45[bet_node45[node]+kt] : nullptr;
    const uint32_t closed = bet ? bet->closed : amask[node];
    Mark mk(ar);
    if (nd.player == p) {
      const size_t off = (static_cast<size_t>(kt) * G.rows[1][p] + G.rowoff[node]) * NS;
      float* sg = ar.get(static_cast<size_t>(A) * NS);
      float* tmp = ar.get(NS);
      regret_match(RT[p] + off, sg, A, NS, tmp, -1, closed);
      if (use_on) {   // usage: the mover's reach by action
        double* u = useacc.data() + static_cast<size_t>(g_tcard) * nU + urow[node];
        {
          float own = 0.0f, opp = 0.0f;
#pragma omp simd reduction(+ : own, opp)
          for (int h = 0; h < NS; ++h) {
            own += rp[h];
            opp += ro[h];
          }
          jacc[static_cast<size_t>(g_tcard) * G.nd.size() + node] += static_cast<double>(own) * opp;
        }
        for (int a = 0; a < A; ++a) {
          const float* s = sg + static_cast<size_t>(a) * NS;
          float m = 0.0f;
#pragma omp simd reduction(+ : m)
          for (int h = 0; h < NS; ++h) m += rp[h] * s[h];
          u[a] += m;
        }
      }
      float* cv = ar.get(static_cast<size_t>(A) * NS);
      float* rpa = ar.get(NS);
      for (int a = 0; a < A; ++a) {
        if (closed >> a & 1) continue;
        const float* s = sg + static_cast<size_t>(a) * NS;
#pragma omp simd
        for (int h = 0; h < NS; ++h) rpa[h] = rp[h] * s[h];
        turn_cfr(nd.first_child + a, kt, ks, p, rpa, ro, cv + static_cast<size_t>(a) * NS, ar);
      }
      if (bet && done<o.pick_at) collect45(*bet,A,rp,sg,cv);
      if (o.turncls) {
        const Disc d = discounts(tT[ks], o, 1);
        const uint16_t* tc = tcls[kt].data();
        const int nc = ntc[kt];
        for (int h = 0; h < NS; ++h) out[h] = 0.0f;
        for (int a = 0; a < A; ++a) {
          if (closed >> a & 1) continue;
          const float* s = sg + static_cast<size_t>(a) * NS;
          const float* w = cv + static_cast<size_t>(a) * NS;
#pragma omp simd
          for (int h = 0; h < NS; ++h) out[h] += s[h] * w[h];
        }
        float* wt = ar.get(NS);
        float* ws = ar.get(nc);
        float* acc = ar.get(nc);
        const float* pr = G.range[p];
        for (int c = 0; c < nc; ++c) ws[c] = 0.0f;
        for (int h = 0; h < NS; ++h) {
          wt[h] = tc[h] == 0xFFFF ? 0.0f : rp[h] + 1e-4f * pr[h];
          if (tc[h] != 0xFFFF) ws[tc[h]] += wt[h];
        }
        float* R = RT[p] + off;
        for (int a = 0; a < A; ++a) {
          if (closed >> a & 1) continue;
          const float* w = cv + static_cast<size_t>(a) * NS;
          for (int c = 0; c < nc; ++c) acc[c] = 0.0f;
          for (int h = 0; h < NS; ++h)
            if (tc[h] != 0xFFFF) acc[tc[h]] += wt[h] * (w[h] - out[h]);
          for (int c = 0; c < nc; ++c) acc[c] = ws[c] > 0.0f ? acc[c] / ws[c] : 0.0f;
          float* r = R + static_cast<size_t>(a) * NS;
          for (int h = 0; h < NS; ++h) {
            if (tc[h] == 0xFFFF) continue;
            const float old = r[h];
            r[h] = old * (old > 0 ? d.dp : d.dn) + acc[tc[h]];
          }
        }
      } else
      hand_update(RT[p] + off, ST[p] + off, sg, cv, rp, out, A, discounts(tT[ks], o, 1), frzT,
                  o.avg_river != 0 && (o.avgp < 0 || o.avgp == p), closed);
    } else {
      const size_t off = (static_cast<size_t>(kt) * G.rows[1][q] + G.rowoff[node]) * NS;
      float* sg = ar.get(static_cast<size_t>(A) * NS);
      float* tmp = ar.get(NS);
#if defined(__aarch64__)
      // At an opponent turn decision only child reaches are needed.
      if (!closed && A >= 2 && A <= 6) {
        const float* r = RT[q] + off;
        switch (A) {
          case 2: match_opp_packed<2>(r, ro, sg, NS, NS); break;
          case 3: match_opp_packed<3>(r, ro, sg, NS, NS); break;
          case 4: match_opp_packed<4>(r, ro, sg, NS, NS); break;
          case 5: match_opp_packed<5>(r, ro, sg, NS, NS); break;
          case 6: match_opp_packed<6>(r, ro, sg, NS, NS); break;
        }
        float* cv = ar.get(NS);
        std::fill_n(out, NS, 0.f);
        for (int a=0; a<A; ++a) {
          turn_cfr(nd.first_child+a, kt, ks, p, rp, sg+a*NS, cv, ar);
#pragma omp simd
          for (int h=0; h<NS; ++h) out[h] += cv[h];
        }
        return;
      }
#endif
      regret_match(RT[q] + off, sg, A, NS, tmp, -1, closed);
      float* roa = ar.get(NS);
      float* cv = ar.get(NS);
      for (int h = 0; h < NS; ++h) out[h] = 0.0f;
      for (int a = 0; a < A; ++a) {
        if (closed >> a & 1) continue;
        const float* s = sg + static_cast<size_t>(a) * NS;
#pragma omp simd
        for (int h = 0; h < NS; ++h) roa[h] = ro[h] * s[h];
        turn_cfr(nd.first_child + a, kt, ks, p, rp, roa, cv, ar);
#pragma omp simd
        for (int h = 0; h < NS; ++h) out[h] += cv[h];
      }
    }
  }

  // A traverser's disjoint turn subgames can all run at once. Gather
  // flop reaches before updating regrets, then reduce in the original order.
  std::vector<int> deals;
  std::vector<float> batch_buf;
  float* deal_ptr(int node) { return batch_buf.data() + size_t(leaf_of[node]) * 51 * NS; }

  // Compact reaches stay in the same slot order through the turn.
  // At a river or all-in, restore the original 4x4 blocks exactly.
  void turn_live(int node,int kt,int p,const float* rp,const float* ro,float* out,Arena& ar) {
    const Node& nd=G.nd[node];
    const int q=1-p, n=turn_slots[p].n;
    if (nd.type==NodeType::kFold)
      return turn_slots[p].fold(turn_slots[q],ro,nd.player==p ? -double(nd.added[p]) : double(nd.pot-nd.added[p]),out);
    Mark mk(ar);
    if (nd.type!=NodeType::kDecision) {
      float* x=ar.get(NS), *v=ar.get(NS);
      std::fill_n(x,NS,0.f);
      for (int j=0;j<G.nlive[q];++j) x[ai.slots[q][j]]=ro[j];
      if (nd.type==NodeType::kShowdown) ai.apply(p,kt,x,v);
      else {
        float* own=ar.get(NS);
        std::fill_n(own,NS,0.f);
        for (int j=0;j<G.nlive[p];++j) own[ai.slots[p][j]]=rp[j];
        river_batch(node,kt,kt,p,own,x,v,ar);
      }
      for (int j=0;j<G.nlive[p];++j) out[j]=v[ai.slots[p][j]];
      std::fill(out+G.nlive[p],out+n,0.f);
      return;
    }
    const int A=nd.num_children, t=nd.player, w=turn_slots[t].n;
    const size_t off=(size_t(kt)*G.rows[1][t]+G.rowoff[node])*w;
    float* r=RT[t]+off;
    float* sg=ar.get(A*w), *reach=ar.get(w);
    Choice45* bet=o.pick_turn && bet_node45[node]>=0 ? &table45[bet_node45[node]+kt] : nullptr;
    const uint32_t closed=bet ? bet->closed : amask[node];
    regret_match(r,sg,A,w,reach,-1,closed);
    float* children=ar.get((t==p ? A : 1)*n);
    const float* parent=t==p ? rp : ro;
    std::fill_n(out,n,0.f);
    for (int a=0;a<A;++a) {
      if (closed >> a & 1) continue;
      const float* s=sg+a*w;
#pragma omp simd
      for (int i=0;i<w;++i) reach[i]=parent[i]*s[i];
      float* cv=children+(t==p?a*n:0);
      turn_live(nd.first_child+a,kt,p,t==p?reach:rp,t==p?ro:reach,cv,ar);
      if (t==p) {
#pragma omp simd
        for(int i=0;i<n;++i) out[i]+=s[i]*cv[i];
      } else {
#pragma omp simd
        for(int i=0;i<n;++i) out[i]+=cv[i];
      }
    }
    if (t==p && !frzT) {
      if (bet && done<o.pick_at) collect45(*bet,A,rp,sg,children,n);
      auto d=discounts(tT[kt],o,1);
      for (int a=0;a<A;++a) {
        if (closed >> a & 1) continue;
#pragma omp simd
        for (int i=0;i<n;++i) {
          const float old=r[a*n+i];
          r[a*n+i]=old*(old>0?d.dp:d.dn)+(children[a*n+i]-out[i]);
        }
      }
    }
  }
  void turn_group(int node, int gi, int p, const float* rp, const float* ro, float* rows) {
    const Node& nd = G.nd[node];
    const bool sd = nd.type == NodeType::kShowdown;
    Arena& ar = arena[omp_get_thread_num()];
    if (o.tclass && tgrp[gi].size() > 1 && tsel.empty()) {
      // one traversal for the class: the members' reaches, in the owner's slots, averaged
      Mark m2(ar);
      Tick tk(kTask);
      const int k0 = sT[tgrp[gi][0]], own = town[k0];
      const float inv = 1.0f / static_cast<float>(tgrp[gi].size());
      float* rpm = ar.get(NS);
      float* rom = ar.get(NS);
      float* tmp = ar.get(NS);
      for (int h = 0; h < NS; ++h) rpm[h] = rom[h] = 0.0f;
      for (int idx : tgrp[gi]) {
        const int kt = sT[idx];
        if (kt == own) {
          for (int h = 0; h < NS; ++h) {
            rpm[h] += rp[h];
            rom[h] += ro[h];
          }
        } else {
          const int16_t* m = tsl[kt].data();
          for (int h = 0; h < NS; ++h)
            if (m[h] >= 0) {
              rpm[m[h]] += rp[h];
              rom[m[h]] += ro[h];
            }
        }
      }
      for (int h = 0; h < NS; ++h) {
        rpm[h] *= inv;
        rom[h] *= inv;
      }
      for (int h : G.withc[G.card[own]]) rpm[h] = rom[h] = 0.0f;
      g_tcard = k0;
      if (sd) river_batch(node, own, k0, p, rpm, rom, tmp, ar);
      else turn_cfr(nd.first_child, own, k0, p, rpm, rom, tmp, ar);
      for (int idx : tgrp[gi]) {
        const int kt = sT[idx];
        float* row = rows + static_cast<size_t>(idx) * NS;
        if (kt == own) {
          std::memcpy(row, tmp, NS * sizeof(float));
        } else {
          const int16_t* m = tsl[kt].data();
          for (int h = 0; h < NS; ++h) row[h] = m[h] >= 0 ? tmp[m[h]] : 0.0f;
        }
        for (int h : G.withc[G.card[kt]]) row[h] = 0.0f;
      }
      return;
    }
    for (int idx : tgrp[gi]) {
      Mark m2(ar);
      Tick tk(kTask);
      const int kt = sT[idx], own = town[kt], ct = G.card[kt];
      g_tcard = kt;
      float* rp2 = ar.get(NS);
      float* ro2 = ar.get(NS);
      float* row = rows + static_cast<size_t>(idx) * NS;
      if (turn_slots[p].n) {
        const int q=1-p;
        for(int i=0;i<G.nlive[p];++i) {
          int h=ai.slots[p][i];
          rp2[i]=(g.c1[h]==ct || g.c2[h]==ct)?0.f:rp[h];
        }
        for(int i=0;i<G.nlive[q];++i) {
          int h=ai.slots[q][i];
          ro2[i]=(g.c1[h]==ct || g.c2[h]==ct)?0.f:ro[h];
        }
        std::fill(rp2+G.nlive[p],rp2+turn_slots[p].n,0.f);
        std::fill(ro2+G.nlive[q],ro2+turn_slots[q].n,0.f);
        float* v=ar.get(turn_slots[p].n);
        turn_live(nd.first_child,kt,p,rp2,ro2,v,ar);
        std::fill_n(row,NS,0.f);
        for(int i=0;i<G.nlive[p];++i) row[ai.slots[p][i]]=v[i];
      } else if (own == kt) {
        std::memcpy(rp2, rp, NS * sizeof(float));
        std::memcpy(ro2, ro, NS * sizeof(float));
        for (int h : G.withc[ct]) rp2[h] = ro2[h] = 0.0f;
        if (sd) river_batch(node, kt, kt, p, rp2, ro2, row, ar);
        else turn_cfr(nd.first_child, kt, kt, p, rp2, ro2, row, ar);
      } else {
        const int16_t* m = tsl[kt].data();
        for (int h = 0; h < NS; ++h) rp2[h] = ro2[h] = 0.0f;
        for (int h = 0; h < NS; ++h)
          if (m[h] >= 0) {
            rp2[m[h]] = rp[h];
            ro2[m[h]] = ro[h];
          }
        for (int h : G.withc[G.card[own]]) rp2[h] = ro2[h] = 0.0f;
        float* tmp = ar.get(NS);
        if (sd) river_batch(node, own, kt, p, rp2, ro2, tmp, ar);
        else turn_cfr(nd.first_child, own, kt, p, rp2, ro2, tmp, ar);
        for (int h = 0; h < NS; ++h) row[h] = m[h] >= 0 ? tmp[m[h]] : 0.0f;
      }
      for (int h : G.withc[ct]) row[h] = 0.0f;
    }
  }

  void batch_turns(int p) {
    if (batch_buf.empty()) {
      if (!o.exact_ai || o.inner || o.usage || o.prof)
        throw std::runtime_error("batch needs exact_ai without nested parallelism or instrumentation");
      batch_buf.resize(size_t(nleaf)*51*NS);
      for (int i = 0; i < int(G.nd.size()); ++i)
        if (leaf_of[i] >= 0) deals.push_back(i);
    }
    flop_cfr(0, p, G.range[p], G.range[1-p], nullptr);
    // With one fixed flop strategy, this seat's range at a turn deal is
    // constant across all iterations and independent of the other seat's
    // strategy. If every hand has exactly zero reach, training this subgame
    // cannot affect either player's value with the lock in place. Its batch
    // rows stay zero. The separate best-response traversals still visit it.
    if (o.skip_locked_zero && done == 0 && p == 0) {
      const size_t before = deals.size();
      deals.erase(std::remove_if(deals.begin(), deals.end(), [&](int node) {
        const float* reach = deal_ptr(node) + o.lock * NS;
        return std::all_of(reach, reach + NS, [](float x) { return x == 0.f; });
      }), deals.end());
      std::printf("{\"skipped_turn_deals\": %zu, \"turn_deals\": %zu}\n", before - deals.size(), before);
    }
    const int width = int(tgrp.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < int(deals.size()) * width; ++i) {
      const int node = deals[i/width];
      float* buf = deal_ptr(node);
      turn_group(node, i%width, p, buf, buf+NS, buf+2*NS);
    }
  }

  // The turn deal below a flop node: `node` is a chance node (its child is the turn's first decision) or a flop
  // all-in showdown. One task per sampled turn card.
  void deal_turn(int node, int p, const float* rp, const float* ro, float* out) {
    if (mastering) {
      master_leaf(node, p, ro, out);
      return;
    }
    const Node& nd = G.nd[node];
    const bool sd = nd.type == NodeType::kShowdown;
    const bool live = !frozenv.empty();   // a group of turn cards solved against the other cards' fixed rows
    if (live && sd) {   // a flop showdown runs over every turn card: its row is a constant (L's flop strategy is fixed)
      if (p != o.lock) sd_const(node, ro, out);
      else
        for (int h = 0; h < NS; ++h) out[h] = 0.0f;
      return;
    }
    Arena& ar0 = arena[0];
    Mark mk(ar0);
    const int ns = static_cast<int>(sT.size());
    float* rows = o.batch ? deal_ptr(node)+2*NS : ar0.get(static_cast<size_t>(ns) * NS);
    if (!o.batch) {
      // one task per owner: the turn cards tied to it are solved one after the other in its game
      // (inner=1 and fewer cards than threads: the cards one after the other, each card's river units in parallel)
#pragma omp parallel for schedule(dynamic, 1) if (!(o.inner && static_cast<int>(tgrp.size()) < o.threads))
      for (int gi = 0; gi < static_cast<int>(tgrp.size()); ++gi)
        turn_group(node, gi, p, rp, ro, rows);
    }
    // (not in a cut run's group: there both flop strategies are fixed and the values that go up are not used)
    if (nscopy && tsel.empty())   // siso: a copy's values are the copied card's, hands permuted (kt = 49: position == turn card)
      for (int idx = 0; idx < ns; ++idx) {
        const int t = sT[idx];
        if (scp[t] < 0) continue;
        const float* src = rows + static_cast<size_t>(scp[t]) * NS;
        float* row = rows + static_cast<size_t>(idx) * NS;
        const int16_t* m = sperm[t].data();
        if (o.siso == 2) {   // check: the copy was dealt as well; how far is its own row from the permuted one?
          for (int h = 0; h < NS; ++h) {
            if (!(G.ok16[h >> 4] >> (h & 15) & 1)) continue;   // hands only (other slots hold no values)
            const float x = src[m[h]];
            sdbg[0] = std::max(sdbg[0], static_cast<double>(std::fabs(row[h] - x)));
            sdbg[1] = std::max(sdbg[1], static_cast<double>(std::fabs(x)));
            sdbg[2] += std::fabs(row[h] - x);
            sdbg[3] += std::fabs(x);
          }
          continue;
        }
        for (int h = 0; h < NS; ++h) row[h] = m[h] >= 0 ? src[m[h]] : 0.0f;
      }
    for (int h = 0; h < NS; ++h) out[h] = 0.0f;
    for (int idx = 0; idx < ns; ++idx) {
      const float* row = rows + static_cast<size_t>(idx) * NS;
      const float wt = wTv[sT[idx]];
#pragma omp simd
      for (int h = 0; h < NS; ++h) out[h] += wt * row[h];
    }
    if (o.turn_baseline == 1) baseline[p][node].correct(sT, rows, ro, out, o.turn_center);
    if (o.turn_baseline == 2) {
      // Compare estimates of the same vector, using the same observed cards.
      // Weight each squared counterfactual error by its initial hand frequency.
      float* sample = ar0.get(probe.size() * NS);
      float estimate[NS] = {};
      const float weight = 49.0f / probe.size();
      for (size_t i = 0; i < probe.size(); ++i) {
        const float* row = rows + probe[i] * NS;
        std::copy_n(row, NS, sample + i * NS);
        for (int h = 0; h < NS; ++h) estimate[h] += weight * row[h];
      }
      auto error = [&]() {
        double mse = 0;
        for (int h = 0; h < NS; ++h) {
          const double diff = (estimate[h] - out[h]) * scT[h];
          mse += G.range[p][h] * diff * diff;
        }
        return mse;
      };
      raw_error += error();
      baseline[p][node].correct(probe, sample, ro, estimate, o.turn_center);
      corrected_error += error();
    }
    if (live && p != o.lock) {
      // The other player's values on the cards outside the group: a card that copies a live card (siso) has that
      // card's row with the hands permuted; any other card has its fixed row.
      const int lf = leaf_of[node];
      for (int t = 0; t < 49; ++t) {
        if (pos_of[t] >= 0) continue;
        if (scp[t] >= 0 && pos_of[scp[t]] >= 0) {
          const float* src = rows + static_cast<size_t>(pos_of[scp[t]]) * NS;
          const int16_t* m = sperm[t].data();
          for (int h = 0; h < NS; ++h)
            if (m[h] >= 0) out[h] += src[m[h]];
        } else {
          const float* fr = &frozenv[(static_cast<size_t>(lf) * 49 + t) * NS];
#pragma omp simd
          for (int h = 0; h < NS; ++h) out[h] += fr[h];
        }
      }
    }
#pragma omp simd
    for (int h = 0; h < NS; ++h) out[h] *= scT[h];
  }

  // For the first 20 passes both players use the prior on the flop
  // while training turn and river. Only the final pass starts the free
  // flop's regret and average tables, using the prior for its first play.
  static constexpr int burn = 20;
#include "prior.h"

  // RF stores the running advantage sum during the second half of the
  // fixed opening. Scratch holds second moments, SF is untouched.
  std::vector<std::vector<float>> seed_sq;
  void seed_regrets(int node, const float* sg, const float* cv, const float* rp,
                    const float* out, int A) {
    constexpr int first = burn / 2, n = burn - first;
    if (done < first) return;
    if (seed_sq.empty()) seed_sq.resize(G.nd.size());
    if (done == first) seed_sq[node].resize(A * NS);
    float* r = RF[node], *q = seed_sq[node].data();
    for (int a = 0; a < A; ++a) {
      for (int h = 0; h < NS; ++h) {
        const int i = a*NS + h;
        const float d = cv[i] - out[h];
        r[i] = (done == first ? 0.0f : r[i]) + d;
        q[i] += d*d;
      }
    }
    if (done+1 < burn) return;
    for (int h = 0; h < NS; ++h) {
      float var = 0;
      for (int a = 0; a < A; ++a) {
        const int i = a*NS + h;
        var += std::max(0.0f, q[i] - r[i]*r[i]/n);
      }
      const float amp = std::sqrt(var / A);
      for (int a = 0; a < A; ++a) {
        const int i = a*NS + h;
        r[i] = float(o.seed_weight)*amp*sg[i];
        SF[node][i] = rp[h]*sg[i];
      }
    }
  }

  void flop_cfr(int node, int p, const float* rp, const float* ro, float* out) {
    const Node& nd = G.nd[node];
    if (!out && nd.type != NodeType::kDecision) {
      if (nd.type == NodeType::kChance) {
        float* buf = deal_ptr(node);
        std::copy_n(rp, NS, buf);
        std::copy_n(ro, NS, buf+NS);
      }
      return;
    }
    switch (nd.type) {
      case NodeType::kFold:
        fold_grid(ro, nd.player == p ? -double(nd.added[p]) : double(nd.pot - nd.added[p]), out, G.nlive[1-p]);
        if (o.mixk > 0) mix_keep(p, node, out);
        return;
      case NodeType::kShowdown:
      case NodeType::kChance:
        if (o.exact_ai && nd.type == NodeType::kShowdown) ai.apply(p, AllIn::flop, ro, out);
        else deal_turn(node, p, rp, ro, out);
        if (o.mixk > 0) mix_keep(p, node, out);
        return;
      default: break;
    }
    const int A = nd.num_children;
    Arena& ar = arena[0];
    Mark mk(ar);
    float* sg = ar.get(static_cast<size_t>(A) * NS);
    float* tmp = ar.get(NS);
    const bool locked = o.lock == nd.player || o.lock == 3;
    const bool predicted = !opening.empty() && !opening[node].empty();
    const bool warm = predicted && done < burn;
    if (warm) sg = opening[node].data();
    else if (locked) average_rows(SF[node], sg, A, NS, tmp);
    else if (o.flop_delay > 1) {
      // Regret and average updates continue on every pass. Both traversers
      // use the same snapshot until the actor completes another block.
      sg = MF[node];
      if (kF[nd.player] % o.flop_delay == 0) regret_match(RF[node], sg, A, NS, tmp);
    } else if (o.fpred > 0) {   // matched to the regrets plus the predicted change
      float* rt = ar.get(static_cast<size_t>(A) * NS);
      const float lam = static_cast<float>(o.fpred);
      const float* R = RF[node];
      const float* M = MF[node];
#pragma omp simd
      for (int i = 0; i < A * NS; ++i) rt[i] = R[i] + lam * M[i];
      regret_match(rt, sg, A, NS, tmp);
    } else regret_match(RF[node], sg, A, NS, tmp);
    if (nd.player == p) {
      if (out && o.mixk > 0 && !locked)   // the strategy this player plays in this iteration
        std::memcpy(&mixS[p][(static_cast<size_t>(done % o.mixk) * G.rows[0][p] + G.rowoff[node]) * NS], sg,
                    static_cast<size_t>(A) * NS * sizeof(float));
      float* cv = ar.get(static_cast<size_t>(A) * NS);
      float* rpa = ar.get(NS);
      for (int a = 0; a < A; ++a) {
        const float* s = sg + static_cast<size_t>(a) * NS;
        for (int h = 0; h < NS; ++h) rpa[h] = rp[h] * s[h];
        flop_cfr(nd.first_child + a, p, rpa, ro, out ? cv + static_cast<size_t>(a) * NS : nullptr);
      }
      if (!out) return;
      if (!sorb.empty())   // siso: hands of one orbit are the same hand; their values are averaged
        for (int a = 0; a < A; ++a) {
          float* w = cv + static_cast<size_t>(a) * NS;
          for (const auto& orb : sorb) {
            float m = 0.0f;
            for (int sl : orb) m += w[sl];
            m /= static_cast<float>(orb.size());
            for (int sl : orb) w[sl] = m;
          }
        }
      if (local_br63) {
        std::copy_n(cv, NS, out);
        for (int a=1; a<A; ++a)
          for (int h=0; h<NS; ++h) out[h]=std::max(out[h], cv[size_t(a)*NS+h]);
        return;
      }
      if (node==0 && locked && frzT) root_actions63.assign(cv,cv+size_t(A)*NS);
      // With only a shared opening prefix, the later raises train from
      // traversal one and keep their own update count throughout.
      Disc local = o.transfer && !predicted ? discounts(done, o) : dF;
      const bool seeded = predicted && o.variance_seed && !locked;
      if (seeded && !warm) local.dp = discounts(done,o).dp;
      hand_update(RF[node], SF[node], sg, cv, rp, out, A, local, locked || (warm && (seeded || done+1 < burn)));
      if (warm && seeded) seed_regrets(node, sg, cv, rp, out, A);
      if (o.fpred > 0 && !locked) {   // the regret change of this iteration (out holds the node's value)
        const float rho = static_cast<float>(o.fpred_ema), one = 1.0f - rho;
        for (int a = 0; a < A; ++a) {
          float* m = MF[node] + static_cast<size_t>(a) * NS;
          const float* w = cv + static_cast<size_t>(a) * NS;
#pragma omp simd
          for (int h = 0; h < NS; ++h) m[h] = rho * m[h] + one * (w[h] - out[h]);
        }
      }
      if (!locked)
        for (size_t gi = 0; gi < SFx.size(); ++gi) {
          const double ta = kF[p];
          const float ds = static_cast<float>(std::pow(ta / (ta + 1), o.gammas[gi]));
          for (int a = 0; a < A; ++a) {
            float* ss = SFx[gi][node] + static_cast<size_t>(a) * NS;
            const float* s = sg + static_cast<size_t>(a) * NS;
#pragma omp simd
            for (int h = 0; h < NS; ++h) ss[h] = ss[h] * ds + s[h] * rp[h];
          }
        }
    } else {
      float* roa = ar.get(NS);
      float* cv = ar.get(NS);
      if (out) for (int h = 0; h < NS; ++h) out[h] = 0.0f;
      for (int a = 0; a < A; ++a) {
        const float* s = sg + static_cast<size_t>(a) * NS;
        // Explore checks and first bets in the opponent reach during
        // training. The actor's average still records the unmodified policy.
        if (o.opponent_mix && nd.added[0] == 0 && nd.added[1] == 0) {
          const float eps = o.opponent_mix;
#pragma omp simd
          for (int h = 0; h < NS; ++h)
            roa[h] = ro[h] * ((1 - eps) * s[h] + eps / A);
        } else {
          for (int h = 0; h < NS; ++h) roa[h] = ro[h] * s[h];
        }
        flop_cfr(nd.first_child + a, p, rp, roa, out ? cv : nullptr);
        if (!out) continue;
        for (int h = 0; h < NS; ++h) out[h] += cv[h];
      }
    }
  }

  void mix_keep(int p, int node, const float* out) {
    std::memcpy(&mixV[p][(static_cast<size_t>(done % o.mixk) * nexit + exit_of[node]) * NS], out, NS * sizeof(float));
  }

  // mixk: the mixture of a player's last iterates that does best against the worst of the kept scenarios, written
  // as a flop strategy file beside the average (the other player's nodes hold that player's own mixture).
  void write_mix(const std::string& path) {
    const int K = o.mixk;
    std::vector<int> slots;   // the kept iterations, oldest first
    for (int it = std::max(1, done - K + 1); it <= done; ++it)
      if (mixIt[(it - 1) % K] == it) slots.push_back((it - 1) % K);
    const int nk = static_cast<int>(slots.size());
    if (nk < 2) throw std::runtime_error("mixk: fewer than two iterations kept");
    const int J = o.mixown > 0 ? std::min(o.mixown, nk) : nk;
    std::vector<std::vector<float>> mixed(G.nd.size());   // per flop decision node: the written strategy
    std::vector<float> tmp(NS);
    std::printf("{\"mix\": {\"kept\": %d, \"candidates\": %d", nk, J);
    for (int p = 0; p < 2; ++p) {
      const int rows = G.rows[0][p];
      // a candidate's own reach of every flop node (its probabilities on the path, without the range)
      auto reaches = [&](const float* S, std::vector<std::vector<float>>& r) {
        r.assign(G.nd.size(), std::vector<float>());
        r[0].assign(NS, 1.0f);
        for (size_t u = 0; u < G.nd.size(); ++u) {
          const Node& nd = G.nd[u];
          if (nd.chance_depth != 0 || r[u].empty() || nd.type != NodeType::kDecision) continue;
          for (int a = 0; a < nd.num_children; ++a) {
            const int c = nd.first_child + a;
            r[c] = r[u];
            if (nd.player == p) {
              const float* s = S + (static_cast<size_t>(G.rowoff[u]) + a) * NS;
              for (int h = 0; h < NS; ++h) r[c][h] *= s[h];
            }
          }
        }
      };
      // payoff of a strategy (by its reaches) in scenario k: sum over exits and hands of range x reach x value
      auto payoff = [&](const std::vector<std::vector<float>>& r, int k) {
        double v = 0;
        const float* V = &mixV[p][static_cast<size_t>(slots[k]) * nexit * NS];
        for (size_t u = 0; u < G.nd.size(); ++u) {
          if (G.nd[u].chance_depth != 0 || exit_of[u] < 0 || r[u].empty()) continue;
          const float* vv = V + static_cast<size_t>(exit_of[u]) * NS;
          const float* rr = r[u].data();
          const float* rg = G.range[p];
          double s = 0;
          for (int h = 0; h < NS; ++h) s += static_cast<double>(rg[h]) * rr[h] * vv[h];
          v += s;
        }
        return v / G.Z;
      };
      std::vector<std::vector<std::vector<float>>> R(J);
      std::vector<double> B(static_cast<size_t>(J) * nk);
      for (int j = 0; j < J; ++j) {
        reaches(&mixS[p][static_cast<size_t>(slots[nk - J + j]) * rows * NS], R[j]);
        for (int k = 0; k < nk; ++k) B[static_cast<size_t>(j) * nk + k] = payoff(R[j], k);
      }
      // the solve's own average as a strategy table of this player (for the comparison and the regulariser)
      std::vector<float> avg(static_cast<size_t>(rows) * NS, 0.0f);
      for (size_t u = 0; u < G.nd.size(); ++u) {
        const Node& nd = G.nd[u];
        if (nd.chance_depth != 0 || nd.type != NodeType::kDecision || nd.player != p) continue;
        average_rows(SF[u], &avg[static_cast<size_t>(G.rowoff[u]) * NS], nd.num_children, NS, tmp.data());
      }
      std::vector<std::vector<float>> Ravg;
      reaches(avg.data(), Ravg);
      std::vector<double> bavg(nk);
      for (int k = 0; k < nk; ++k) bavg[k] = payoff(Ravg, k);
      // maximin by regret matching+ on the matrix (rows: this player's candidates, maximising; columns: scenarios)
      std::vector<double> lam(J, 1.0 / J), mu(nk, 1.0 / nk), rl(J, 0.0), rm(nk, 0.0), sl(J, 0.0), sm(nk, 0.0);
      double scale = 0;
      for (double x : B) scale = std::max(scale, std::fabs(x));
      const int T = 20000;
      for (int it = 1; it <= T; ++it) {
        std::vector<double> ul(J, 0.0), um(nk, 0.0);
        double val = 0;
        for (int j = 0; j < J; ++j)
          for (int k = 0; k < nk; ++k) {
            const double b = B[static_cast<size_t>(j) * nk + k];
            ul[j] += b * mu[k];
            um[k] -= b * lam[j];
          }
        for (int j = 0; j < J; ++j) val += lam[j] * ul[j];
        double zl = 0, zm = 0;
        for (int j = 0; j < J; ++j) { rl[j] = std::max(0.0, rl[j] + ul[j] - val); zl += rl[j]; }
        for (int k = 0; k < nk; ++k) { rm[k] = std::max(0.0, rm[k] + um[k] + val); zm += rm[k]; }
        for (int j = 0; j < J; ++j) { lam[j] = zl > 0 ? rl[j] / zl : 1.0 / J; sl[j] += it * lam[j]; }
        for (int k = 0; k < nk; ++k) { mu[k] = zm > 0 ? rm[k] / zm : 1.0 / nk; sm[k] += it * mu[k]; }
      }
      double zs = 0;
      for (double x : sl) zs += x;
      for (int j = 0; j < J; ++j) lam[j] = sl[j] / zs;
      auto worst = [&](const std::vector<double>& row) {
        double w = 1e300, m = 0;
        for (int k = 0; k < nk; ++k) { w = std::min(w, row[k]); m += row[k] / nk; }
        return std::make_pair(w, m);
      };
      std::vector<double> bmix(nk, 0.0), blast(nk);
      int support = 0;
      for (int j = 0; j < J; ++j) {
        support += lam[j] > 1e-3;
        for (int k = 0; k < nk; ++k) bmix[k] += lam[j] * B[static_cast<size_t>(j) * nk + k];
      }
      for (int k = 0; k < nk; ++k) blast[k] = B[static_cast<size_t>(J - 1) * nk + k];
      const auto wm = worst(bmix), wa = worst(bavg), wl = worst(blast);
      std::printf(", \"p%d\": {\"mixture_worst_mean\": [%.4f, %.4f], \"average_worst_mean\": [%.4f, %.4f], "
                  "\"last_worst_mean\": [%.4f, %.4f], \"support\": %d}",
                  p, wm.first, wm.second, wa.first, wa.second, wl.first, wl.second, support);
      // the mixture as a behavioural strategy: at a node, the candidates weighted with their reach of it
      const float reg = static_cast<float>(o.mixreg);
      for (size_t u = 0; u < G.nd.size(); ++u) {
        const Node& nd = G.nd[u];
        if (nd.chance_depth != 0 || nd.type != NodeType::kDecision || nd.player != p) continue;
        const int A = nd.num_children;
        std::vector<float> num(static_cast<size_t>(A) * NS, 0.0f), den(NS, 0.0f);
        auto add = [&](const std::vector<std::vector<float>>& r, const float* S, float w) {
          if (w <= 0 || r[u].empty()) return;
          for (int h = 0; h < NS; ++h) den[h] += w * r[u][h];
          for (int a = 0; a < A; ++a) {
            const float* s = S + (static_cast<size_t>(G.rowoff[u]) + a) * NS;
            float* n = &num[static_cast<size_t>(a) * NS];
            for (int h = 0; h < NS; ++h) n[h] += w * r[u][h] * s[h];
          }
        };
        for (int j = 0; j < J; ++j)
          add(R[j], &mixS[p][static_cast<size_t>(slots[nk - J + j]) * rows * NS], static_cast<float>(lam[j]) * (1 - reg));
        add(Ravg, avg.data(), reg);
        std::vector<float>& sg = mixed[u];
        sg.assign(static_cast<size_t>(A) * NS, 0.0f);
        for (int h = 0; h < NS; ++h) {
          float sum = 0;
          for (int a = 0; a < A; ++a) {
            float x = den[h] > 0 ? num[static_cast<size_t>(a) * NS + h] / den[h] : avg[(static_cast<size_t>(G.rowoff[u]) + a) * NS + h];
            if (x < 1e-9f) x = 0.0f;
            sg[static_cast<size_t>(a) * NS + h] = x;
            sum += x;
          }
          for (int a = 0; a < A; ++a)
            sg[static_cast<size_t>(a) * NS + h] = sum > 0 ? sg[static_cast<size_t>(a) * NS + h] / sum : 1.0f / A;
        }
      }
    }
    std::printf("}}\n");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    for (size_t u = 0; u < G.nd.size(); ++u)
      if (SF[u]) std::fwrite(mixed[u].data(), sizeof(float), mixed[u].size(), f);
    std::fclose(f);
  }

  #include "ev63.h"

  void iterate() {
    const double t0 = now_s();
    if (o.mixk > 0) mixIt[done % o.mixk] = done + 1;
    frzR = o.flopx > 1 && done % o.flopx != 0;
    frzT = frzR && !o.flopx_turn;
    draw();
    for (int p = 0; p < 2; ++p) {
      dF = discounts(kF[p], o);
      Arena& ar = arena[0];
      Mark mk(ar);
      float* out = ar.get(NS);
      if (o.batch) batch_turns(p);
      flop_cfr(0, p, G.range[p], G.range[1 - p], out);
      if (opening.empty() || done+1 >= burn) ++kF[p];
    }
    ++done;
    if (o.pick_turn && done==o.pick_at) narrow45();
    solve_s += now_s() - t0;
  }

  // The flop strategies as probabilities (the average, or the fixed one of a locked player), node by node.
  using FlopRows = std::vector<std::vector<float>>;
  FlopRows earlier;
  FlopRows flop_rows(int which = -1) {
    FlopRows rows(G.nd.size());
    std::vector<float> tmp(NS);
    const std::vector<float*>& T = which < 0 ? SF : SFx[which];
    for (size_t i = 0; i < G.nd.size(); ++i) {
      if (!SF[i]) continue;
      const int A = G.nd[i].num_children;
      auto& sg = rows[i];
      sg.resize(static_cast<size_t>(A) * NS);
      average_rows(T[i], sg.data(), A, NS, tmp.data());
      // The strategy written is the output: probabilities below 1e-9 are dropped and the rest rescaled. (Averages
      // have long tails; probabilities near the float range's lower end once broke a lock-game solve.)
      for (int h = 0; h < NS; ++h) {
        float sum = 0;
        for (int a = 0; a < A; ++a) {
          float& x = sg[static_cast<size_t>(a) * NS + h];
          if (x < 1e-9f) x = 0.0f;
          sum += x;
        }
        if (sum > 0)
          for (int a = 0; a < A; ++a) sg[static_cast<size_t>(a) * NS + h] /= sum;
      }
    }
    return rows;
  }

  // Project a short forward step in each player's realization plan onto
  // legal behavior. A check or raise by the opponent conveys no information
  // about which of our snapshots supplied our private reach.
  void forecast(FlopRows& rows) const {
    using Reach = std::array<double, 2>;  // now, then
    std::vector<Reach> unit(NS, {1., 1.});
    std::vector<std::array<const Reach*, 2>> before(G.nd.size(), {unit.data(), unit.data()});
    std::vector<std::vector<Reach>> after(G.nd.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      if (!SF[i]) continue;
      const Node& nd = G.nd[i];
      const int p = nd.player, A = nd.num_children;
      const Reach* own = before[i][p];
      after[i].resize(rows[i].size());
      for (int a = 0; a < A; ++a) {
        const int c = nd.first_child + a;
        if (SF[c]) {
          before[c] = before[i];
          before[c][p] = after[i].data() + a*NS;
        }
      }
      for (int h = 0; h < NS; ++h) {
        double mass = 0;
        for (int a = 0; a < A; ++a) {
          const int j = a*NS + h;
          auto& r = after[i][j];
          r = {own[h][0]*rows[i][j], own[h][1]*earlier[i][j]};
          mass += std::max(0., 1.5*r[0] - .5*r[1]);
        }
        if (mass == 0) continue;
        // Projection can create new sub-threshold probabilities.
        const double cutoff = 1e-9*mass;
        for (int a = 0; a < A; ++a) {
          const auto& r = after[i][a*NS+h];
          const double w = 1.5*r[0] - .5*r[1];
          if (w > 0 && w < cutoff) mass -= w;
        }
        for (int a = 0; a < A; ++a) {
          const int j = a*NS + h;
          const auto& r = after[i][j];
          const double w = 1.5*r[0] - .5*r[1];
          rows[i][j] = w < cutoff ? 0.f : w/mass;
        }
      }
    }
  }

  void save_flop(const std::string& path, int which = -1) {
    auto rows = flop_rows(which);
    if (!earlier.empty() && done > o.forecast_at && which < 0 && path == o.save_flop) forecast(rows);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    for (const auto& sg : rows) if (!sg.empty()) std::fwrite(sg.data(), sizeof(float), sg.size(), f);
    std::fclose(f);
  }
  // siso: the largest difference, within an orbit of hands, of a player's flop table entries (0: symmetric)
  double flop_asymmetry(int player) const {
    double worst = 0;
    for (size_t i = 0; i < G.nd.size(); ++i) {
      if (!SF[i] || G.nd[i].player != player) continue;
      for (int a = 0; a < G.nd[i].num_children; ++a) {
        const float* t = SF[i] + static_cast<size_t>(a) * NS;
        for (const auto& orb : sorb)
          for (int sl : orb) worst = std::max(worst, static_cast<double>(std::fabs(t[sl] - t[orb[0]])));
      }
    }
    return worst;
  }

  // floor: the loaded strategy is mixed with this share of uniform play at every node (sfloor).
  void load_flop(const std::string& path, int player, double floor = 0) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<float> sg;
    for (size_t i = 0; i < G.nd.size(); ++i) {
      if (!SF[i]) continue;
      const size_t n = static_cast<size_t>(G.nd[i].num_children) * NS;
      sg.resize(n);
      if (std::fread(sg.data(), sizeof(float), n, f) != n) throw std::runtime_error("short flop file " + path);
      if (G.nd[i].player != player) continue;
      if (floor > 0) {
        const float u = static_cast<float>(floor / G.nd[i].num_children), k = static_cast<float>(1.0 - floor);
        for (float& x : sg) x = k * x + u;
      }
      std::memcpy(SF[i], sg.data(), n * sizeof(float));
    }
    const bool extra = std::fgetc(f) != EOF;
    std::fclose(f);
    if (extra) throw std::runtime_error("flop file " + path + " does not match this config's flop tree");
  }

  // The suit-symmetric export stores representatives only. Bind it to
  // the game, including the ranges that determine which suits can share.
  uint64_t state_magic() const {
    if (!o.siso) return 0x66756c6c63667231ull;
    if (o.siso == 1 && o.groups == 0 && !o.ttie && !o.rtie && !o.dsplit && o.rmerge)
      return game_hash() ^ 0x66756c6c63667234ull;
    if (o.siso != 1 || o.groups != 1 || o.ttie || o.rtie || o.dsplit || !o.rmerge)
      throw std::runtime_error("symmetric state requires canonical grouped river tables");
    return game_hash() ^ 0x66756c6c63667233ull;
  }

  // The average tables of every street, as they are (sums, not probabilities), with a small header that fixes the
  // layout. A saved profile can be evaluated later with another flop strategy put in place of its own.
  void save_state(const std::string& path) {
    if (!o.avg_river) throw std::runtime_error("save_state needs avg_river=1");
    if (o.half) throw std::runtime_error("save_state is for float tables (half=0)");
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint64_t hdr[6] = {state_magic(), G.nd.size(), static_cast<uint64_t>(G.rows[1][0]),
                             static_cast<uint64_t>(G.rows[1][1]), rsize[0], rsize[1]};
    std::fwrite(hdr, sizeof(uint64_t), 6, f);
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (SF[i]) std::fwrite(SF[i], sizeof(float), static_cast<size_t>(G.nd[i].num_children) * NS, f);
    for (int p = 0; p < 2; ++p) {
      std::fwrite(ST[p], sizeof(float), static_cast<size_t>(49) * G.rows[1][p] * NS, f);
      std::fwrite(SR[p], sizeof(float), rsize[p], f);
    }
    std::fclose(f);
  }
  size_t rr_bytes(int p) const { return (o.half ? (rsize[p] + 1) / 2 : rsize[p]) * sizeof(float); }
  void regret_header(uint64_t* h) const {
    h[0] = 0x66756c6c63667232ull;
    h[1] = G.nd.size();
    h[2] = static_cast<uint64_t>(G.rows[1][0]);
    h[3] = static_cast<uint64_t>(G.rows[1][1]);
    h[4] = rsize[0];
    h[5] = rsize[1];
    h[6] = static_cast<uint64_t>(o.half);
    h[7] = static_cast<uint64_t>(G.rows[2][0]) << 32 | static_cast<uint64_t>(G.rows[2][1]);
  }
  void save_regrets(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    uint64_t hdr[8];
    regret_header(hdr);
    std::fwrite(hdr, sizeof(uint64_t), 8, f);
    const uint32_t kf[2] = {static_cast<uint32_t>(kF[0]), static_cast<uint32_t>(kF[1])};
    std::fwrite(kf, sizeof(uint32_t), 2, f);
    std::fwrite(cntT, sizeof(uint32_t), 49, f);
    std::fwrite(cntR.data(), sizeof(uint32_t), cntR.size(), f);
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (RF[i]) std::fwrite(RF[i], sizeof(float), static_cast<size_t>(G.nd[i].num_children) * NS, f);
    for (int p = 0; p < 2; ++p) {
      std::fwrite(RT[p], sizeof(float), static_cast<size_t>(49) * G.rows[1][p] * NS, f);
      std::fwrite(RR[p], 1, rr_bytes(p), f);
      if (o.half) std::fwrite(RRs[p], sizeof(float), static_cast<size_t>(49) * 49 * G.rows[2][p], f);
    }
    if (std::fclose(f)) throw std::runtime_error("could not finish " + path);
  }
  // Expand a checkpoint trained with shared river policies. The earlier
  // streets are unabstracted in both games and use the same slot indices.
  void expand_regrets(const std::string& path, double scale, double scale_flop) {
    if (o.groups || (o.promote ? o.half || o.expand_split >= 0 : !o.half) ||
        o.ttie || o.rtie || o.dsplit || !o.rmerge || o.siso == 2 ||
        o.expand_split > 2 || !(scale > 0 && scale <= 1))
      throw std::runtime_error("Expected untied per-hand targets with expand_split (16-bit) or promote (32-bit)");
    Opts opt;
    opt.groups = o.promote ? 0 : 1;
    opt.threads = o.threads;
    opt.siso = o.siso;
    opt.half = 1;
    opt.dsplit = o.promote ? 0 : o.expand_split;
    opt.avg_river = 0;
    Solver src(G, opt);
    src.load_regrets(path, scale, scale_flop);
    for (size_t i = 0; i < RF.size(); ++i)
      if (RF[i]) std::copy_n(src.RF[i], size_t(G.nd[i].num_children) * NS, RF[i]);
    std::copy_n(src.cntT, 49, cntT);
    for (int p = 0; p < 2; ++p) {
      kF[p] = src.kF[p];
      std::copy_n(src.RT[p], size_t(49) * G.rows[1][p] * NS, RT[p]);
    }
    // Each shared update is a mean over a class. Every hand in it
    // inherits that mean and its visit count, with no multiplicity factor.
    for (int tr = 0; tr < 49 * 49; ++tr)
      cntR[tr] = src.cntR[src.trep[tr]];
#pragma omp parallel for schedule(dynamic, 4)
    for (int tr = 0; tr < 49 * 49; ++tr) {
      const int t = tr / 49, r = tr % 49;
      if (t == r || scp[t] >= 0) continue;
      for (int p = 0; p < 2; ++p) {
        const Side& full = side(t, r, p);
        if (o.promote) {
          // Identical hand layout. Each scale belongs to the whole
          // decision, indexed by its first action row.
          for (size_t i = 0; i < G.nd.size(); ++i) {
            const Node& nd = G.nd[i];
            if (nd.type != NodeType::kDecision || nd.chance_depth != 2 || nd.player != p) continue;
            const size_t row = G.rowoff[i], pos = roff[p][tr] + row * full.B;
            const int size = nd.num_children * full.B;
            const float unit = src.RRs[p][size_t(tr) * G.rows[2][p] + row];
            half_load(src.RR[p], pos, size, RR[p] + pos);
            for (int j = 0; j < size; ++j) RR[p][pos + j] *= unit;
          }
          continue;
        }
        const Side& old = src.side(t, r, p);
        uint16_t idx[NS];
        for (int h = 0; h < NS; ++h)
          if (full.cls[h] != 0xffff) idx[full.cls[h]] = old.cls[h];
        const size_t n = G.rows[2][p];
        std::copy_n(src.RRs[p] + src.trep[tr] * n, n, RRs[p] + tr * n);
        const char* a = reinterpret_cast<const char*>(src.RR[p]) + 2 * src.roff[p][tr];
        char* b = reinterpret_cast<char*>(RR[p]) + 2 * roff[p][tr];
        for (size_t j = 0; j < n; ++j) {
          for (int k = 0; k < full.B; ++k) std::memcpy(b + 2*k, a + 2*idx[k], 2);
          a += 2 * old.B;
          b += 2 * full.B;
        }
      }
    }
    // This short-lived solver has its own large anonymous mappings.
    for (int p = 0; p < 2; ++p) {
      const size_t nt = size_t(49) * G.rows[1][p] * NS * sizeof(float);
      const size_t ns = size_t(49) * 49 * G.rows[2][p] * sizeof(float);
      munmap(src.RT[p], nt);
      munmap(src.ST[p], nt);
      munmap(src.RR[p], src.rr_bytes(p));
      munmap(src.RRs[p], ns);
      munmap(src.SRs[p], ns);
    }
    for (auto& a : src.arena) std::free(a.base);
    for (auto* v : src.RF) std::free(v);
    for (auto* v : src.SF) std::free(v);
    std::free(src.scT);
  }

  void load_regrets(const std::string& path, double scale, double scale_flop) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    uint64_t hdr[8], want[8];
    regret_header(want);
    if (std::fread(hdr, sizeof(uint64_t), 8, f) != 8 || std::memcmp(hdr, want, sizeof hdr))
      throw std::runtime_error("regret file " + path + " does not match this config and these options");
    // A factor of zero is a reset: the table and its update counts are those of a fresh solve (zeroed outright, the
    // packed half-precision blocks as well: their entries are stored divided by the block's scale, and a zero scale
    // with the old entries left in place would still steer regret matching; review round 6).
    const float sc = static_cast<float>(scale);
    auto cnt = [&](uint32_t x) {
      return x && scale > 0 ? std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(scale * x))) : 0u;
    };
    uint32_t kf[2];
    bool ok = std::fread(kf, sizeof(uint32_t), 2, f) == 2;
    ok = ok && std::fread(cntT, sizeof(uint32_t), 49, f) == 49;
    ok = ok && std::fread(cntR.data(), sizeof(uint32_t), cntR.size(), f) == cntR.size();
    const float scf = static_cast<float>(scale_flop);
    auto cntf = [&](uint32_t x) {
      return x && scale_flop > 0 ? std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(scale_flop * x))) : 0u;
    };
    kF[0] = static_cast<int>(cntf(kf[0]));
    kF[1] = static_cast<int>(cntf(kf[1]));
    for (int t = 0; t < 49; ++t) cntT[t] = cnt(cntT[t]);
    for (uint32_t& x : cntR) x = cnt(x);
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (RF[i]) {
        const size_t n = static_cast<size_t>(G.nd[i].num_children) * NS;
        ok = ok && std::fread(RF[i], sizeof(float), n, f) == n;
        if (scale_flop > 0) for (size_t k = 0; ok && k < n; ++k) RF[i][k] *= scf;
        else std::memset(RF[i], 0, n * sizeof(float));
      }
    for (int p = 0; p < 2; ++p) {
      const size_t nt = static_cast<size_t>(49) * G.rows[1][p] * NS;
      ok = ok && std::fread(RT[p], sizeof(float), nt, f) == nt;
      if (scale > 0) for (size_t k = 0; ok && k < nt; ++k) RT[p][k] *= sc;
      else std::memset(RT[p], 0, nt * sizeof(float));
      ok = ok && std::fread(RR[p], 1, rr_bytes(p), f) == rr_bytes(p);
      if (o.half) {   // the entries are stored divided by their block's scale: the scale takes the factor
        const size_t ns = static_cast<size_t>(49) * 49 * G.rows[2][p];
        ok = ok && std::fread(RRs[p], sizeof(float), ns, f) == ns;
        for (size_t k = 0; ok && k < ns; ++k) RRs[p][k] *= sc;
      } else {
        for (size_t k = 0; ok && k < rsize[p]; ++k) RR[p][k] *= sc;
      }
      if (!(scale > 0)) {
        std::memset(RR[p], 0, rr_bytes(p));
        if (o.half) std::memset(RRs[p], 0, static_cast<size_t>(49) * 49 * G.rows[2][p] * sizeof(float));
      }
    }
    char one;
    ok = ok && std::fread(&one, 1, 1, f) == 0;   // and nothing after
    std::fclose(f);
    if (!ok) throw std::runtime_error("regret file " + path + " has the wrong length");
  }
  void load_state(const std::string& path) {
    if (!o.avg_river) throw std::runtime_error("load_state needs avg_river=1");
    if (o.half) throw std::runtime_error("load_state is for float tables (half=0)");
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    uint64_t hdr[6];
    const uint64_t want[6] = {state_magic(), G.nd.size(), static_cast<uint64_t>(G.rows[1][0]),
                              static_cast<uint64_t>(G.rows[1][1]), rsize[0], rsize[1]};
    if (std::fread(hdr, sizeof(uint64_t), 6, f) != 6 || std::memcmp(hdr, want, sizeof hdr))
      throw std::runtime_error("state file " + path + " does not match this config and these options");
    bool ok = true;
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (SF[i]) {
        const size_t n = static_cast<size_t>(G.nd[i].num_children) * NS;
        ok = ok && std::fread(SF[i], sizeof(float), n, f) == n;
      }
    for (int p = 0; p < 2; ++p) {
      const size_t nt = static_cast<size_t>(49) * G.rows[1][p] * NS;
      ok = ok && std::fread(ST[p], sizeof(float), nt, f) == nt;
      ok = ok && std::fread(SR[p], sizeof(float), rsize[p], f) == rsize[p];
    }
    std::fclose(f);
    if (!ok) throw std::runtime_error("short state file " + path);
  }

  // =================== exact evaluation in the unabstracted game ===================
  void build_exact() {
    if (!ex.empty()) return;
    ex.resize(49 * 49);
#pragma omp parallel for schedule(dynamic, 8)
    for (int ab = 0; ab < 49 * 49; ++ab) {
      const int a = ab / 49, b = ab % 49;
      if (a < b) build_board(G, G.card[a], G.card[b], 0, 0, ex[ab], true);
    }
  }
  const BoardCS& ecs(int a, int b) const { return a < b ? ex[a * 49 + b] : ex[b * 49 + a]; }

  struct BCtx {
    int p;
    int mode;             // bits: best response on the flop (1), the turn (2), the river (4); else the own average
    const Side* me;       // exact sides
    const Side* op;
    const uint16_t* pcm;  // my exact class -> my class in the solver's structure
    const uint16_t* pco;
    int Bpm, Bpo;         // the solver's class counts
    const float* Sme;
    const float* Sop;
    const uint8_t *m1, *m2, *o1, *o2;  // cards of the exact classes
    Arena* ar;
    size_t eSm = 0, eSo = 0;  // half=1: Sme and Sop are the whole tables; these are the entry offsets
  };

  // River exact classes are individual hands, sorted in increasing strength.
  static void br_sparse(const BCtx& c, double base, double pot, const float* x, float* v) {
    for (int i = 0; i < c.me->B; ++i) {
      double value = 0;
      for (int j = 0; j < c.op->B; ++j) {
        if (!disjoint(c.m1[i], c.m2[i], c.o1[j], c.o2[j])) continue;
        double win = j < c.me->lo[i] ? pot : j < c.me->hi[i] ? 0.5 * pot : 0;
        value += x[j] * (base + win);
      }
      v[i] = value;
    }
  }

  void fold_grid(const float* x, double u, float* v, int nlive = NS) const {
    auto f = [&](const float* r, float* y) { fold_grid_sweep(r, u, y, nlive); };
    if (G.banded && nlive > kSparse) return split_reach(NS, x, NS, v, f);
    f(x, v);
  }

  void br_fold(const BCtx& c, double u, const float* x, float* v) const {
    auto f = [&](const float* r, float* y) { br_fold_sweep(c, u, r, y); };
    if (G.banded && c.op->B > kSparse) return split_reach(c.op->B, x, c.me->B, v, f);
    f(x, v);
  }

  void br_show(const BCtx& c, double pot, double added, const float* x, float* v) const {
    auto f = [&](const float* r, float* y) { br_show_sweep(c, pot, added, r, y); };
    if (G.banded && c.op->B > kSparse) return split_reach(c.op->B, x, c.me->B, v, f);
    f(x, v);
  }

  static void br_fold_sweep(const BCtx& c, double u, const float* x, float* v) {
    if (c.op->B <= kSparse) return br_sparse(c, u, 0, x, v);
    double tot = 0, acc[52] = {0};
    const int Bo = c.op->B, B = c.me->B;
    for (int j = 0; j < Bo; ++j) {
      const double xj = x[j];
      if (xj == 0) continue;
      tot += xj;
      acc[c.o1[j]] += xj;
      acc[c.o2[j]] += xj;
    }
    const int16_t* same = c.me->same.data();
    for (int i = 0; i < B; ++i)
      v[i] = static_cast<float>(u * (tot - acc[c.m1[i]] - acc[c.m2[i]] + (same[i] >= 0 ? x[same[i]] : 0.0f)));
  }

  static void br_show_sweep(const BCtx& c, double pot, double added, const float* x, float* v) {
    if (c.op->B <= kSparse) return br_sparse(c, -added, pot, x, v);
    const Side& me = *c.me;
    const int B = me.B, Bo = c.op->B;
    double tot = 0, acc[52] = {0};
    int k = 0;
    const int ne = 2 * B;
    for (int e = 0; e < ne; ++e) {
      const int pos = me.evpos[e];
      while (k < pos) {
        const double xk = x[k];
        if (xk != 0) {
          tot += xk;
          acc[c.o1[k]] += xk;
          acc[c.o2[k]] += xk;
        }
        ++k;
      }
      const int slot = me.evslot[e], i = slot >> 1;
      // The upper prefix includes the identical hand. Restore its double subtraction
      // before rounding, so a tiny compatible tie or win survives a much larger blocker.
      const double val = tot - acc[c.m1[i]] - acc[c.m2[i]];
      if (!(slot & 1)) v[i] = val;
      else v[i] += val + (me.same[i] >= 0 ? x[me.same[i]] : 0.0f);
    }
    while (k < Bo) {
      const double xk = x[k];
      if (xk != 0) {
        tot += xk;
        acc[c.o1[k]] += xk;
        acc[c.o2[k]] += xk;
      }
      ++k;
    }
    const double hp = 0.5 * pot;
    const int16_t* same = me.same.data();
    for (int i = 0; i < B; ++i) {
      const double xs = same[i] >= 0 ? x[same[i]] : 0.0f;
      v[i] = static_cast<float>(hp * v[i] - added * (tot - acc[c.m1[i]] - acc[c.m2[i]] + xs));
    }
  }

  // A river node's block of an average table as floats (half=1: a converted copy; the block's scale cancels in
  // the average).
  const float* avg_block(const float* T, size_t eoff, int node, int A, int W, Arena& ar) {
    const size_t off = static_cast<size_t>(G.rowoff[node]) * W;
    if (!o.half) return T + off;
    if (o.wide_average == 1) return T + eoff + off;
    float* b = ar.get(static_cast<size_t>(A) * W);
    if (o.wide_average == 24) load24(T,eoff+off,b,A*W);
    else half_load(T, eoff + off, A * W, b);
    return b;
  }

  void br_river(int node, const BCtx& c, const float* x, float* v) {
    const Node& nd = G.nd[node];
    const int B = c.me->B, Bo = c.op->B;
    if (nd.type == NodeType::kFold) {
      br_fold(c, nd.player == c.p ? -double(nd.added[c.p]) : double(nd.pot - nd.added[c.p]), x, v);
      return;
    }
    if (nd.type == NodeType::kShowdown) {
      br_show(c, nd.pot, nd.added[c.p], x, v);
      return;
    }
    const int A = nd.num_children;
    Arena& ar = *c.ar;
    Mark mk(ar);
    if (nd.player == c.p) {
      float* cv = ar.get(B);
      if (c.mode & 4) {
        for (int a = 0; a < A; ++a) {
          br_river(nd.first_child + a, c, x, a ? cv : v);
          if (a)
            for (int i = 0; i < B; ++i) v[i] = std::max(v[i], cv[i]);
        }
      } else {
        float* sg = ar.get(static_cast<size_t>(A) * c.Bpm);
        float* tmp = ar.get(c.Bpm);
        average_rows(avg_block(c.Sme, c.eSm, node, A, c.Bpm, *c.ar), sg, A, c.Bpm, tmp);
        for (int i = 0; i < B; ++i) v[i] = 0.0f;
        for (int a = 0; a < A; ++a) {
          br_river(nd.first_child + a, c, x, cv);
          const float* s = sg + static_cast<size_t>(a) * c.Bpm;
          for (int i = 0; i < B; ++i) v[i] += s[c.pcm[i]] * cv[i];
        }
      }
    } else {
      float* sg = ar.get(static_cast<size_t>(A) * c.Bpo);
      float* tmp = ar.get(c.Bpo);
      average_rows(avg_block(c.Sop, c.eSo, node, A, c.Bpo, *c.ar), sg, A, c.Bpo, tmp);
      float* xa = ar.get(Bo);
      float* cv = ar.get(B);
      for (int i = 0; i < B; ++i) v[i] = 0.0f;
      for (int a = 0; a < A; ++a) {
        const float* s = sg + static_cast<size_t>(a) * c.Bpo;
        float any = 0;
        for (int j = 0; j < Bo; ++j) {
          xa[j] = x[j] * s[c.pco[j]];
          any += xa[j];
        }
        if (any == 0) continue;
        br_river(nd.first_child + a, c, xa, cv);
        for (int i = 0; i < B; ++i) v[i] += cv[i];
      }
    }
  }

  static std::vector<uint8_t>& tls_cards() {
    static thread_local std::vector<uint8_t> v;
    return v;
  }
  static std::vector<uint16_t>& tls_pc() {
    static thread_local std::vector<uint16_t> v;
    return v;
  }

  void br_entry(int node, int kt, int kr, int p, int mode, const float* ro, double* out, Arena& ar) {
    const BoardCS& b = ecs(kt, kr);
    const Side& me = b.s[p];
    const Side& op = b.s[1 - p];
    const int q = 1 - p, B = me.B, Bo = op.B;
    Mark mk(ar);
    float* x0 = ar.get(Bo);
    float any = 0;
    for (int j = 0; j < Bo; ++j) {
      x0[j] = ro[op.hand[j]];
      any += x0[j];
    }
    if (any == 0) return;
    // the tables: this runout's, or those of the runout it is solved as (a tied turn card), then a tied unit's
    const int tw = town[kt], rw = triv[kt][kr], rho = tw * 49 + rw;
    const Side& pm = side(tw, rw, p);
    const Side& po = side(tw, rw, q);
    const int16_t* tm16 = tw == kt ? nullptr : tsl[kt].data();
    std::vector<uint8_t>& buf = tls_cards();
    buf.resize(static_cast<size_t>(2) * (B + Bo));
    std::vector<uint16_t>& pc = tls_pc();
    pc.resize(B + Bo);
    for (int i = 0; i < B; ++i) {
      buf[i] = g.c1[me.hand[i]];
      buf[B + i] = g.c2[me.hand[i]];
      pc[i] = pm.cls[tm16 ? tm16[me.hand[i]] : me.hand[i]];
    }
    for (int j = 0; j < Bo; ++j) {
      buf[2 * B + j] = g.c1[op.hand[j]];
      buf[2 * B + Bo + j] = g.c2[op.hand[j]];
      pc[B + j] = po.cls[tm16 ? tm16[op.hand[j]] : op.hand[j]];
    }
    if (!tperm[p][rho].empty()) {
      const uint16_t *tm = tperm[p][rho].data(), *to = tperm[q][rho].data();
      for (int i = 0; i < B; ++i) pc[i] = tm[pc[i]];
      for (int j = 0; j < Bo; ++j) pc[B + j] = to[pc[B + j]];
    }
    BCtx c;
    c.p = p;
    c.mode = mode;
    c.me = &me;
    c.op = &op;
    c.pcm = pc.data();
    c.pco = pc.data() + B;
    c.Bpm = pm.B;
    c.Bpo = po.B;
    c.Sme = !SR[p] ? nullptr : o.half ? SR[p] : SR[p] + roff[p][rho];
    c.Sop = !SR[q] ? nullptr : o.half ? SR[q] : SR[q] + roff[q][rho];
    if (o.half) {   // the whole tables and entry offsets
      c.eSm = roff[p][rho];
      c.eSo = roff[q][rho];
    }
    c.m1 = buf.data();
    c.m2 = buf.data() + B;
    c.o1 = buf.data() + 2 * B;
    c.o2 = buf.data() + 2 * B + Bo;
    c.ar = &ar;
    float* v = ar.get(B);
    const Node& nd = G.nd[node];
    if (nd.type == NodeType::kShowdown) br_show(c, nd.pot, nd.added[p], x0, v);
    else br_river(node, c, x0, v);
    for (int i = 0; i < B; ++i) out[me.hand[i]] += v[i];
  }

  // Player q's average strategy at a turn node of turn card kt, in kt's own slot order (a tied turn card reads its
  // owner's table through the relabelling).
  void turn_avg(int q, int kt, int node, float* sg, int A, float* tmp, Arena& ar) {
    const int own = town[kt];
    const float* T = ST[q] + (static_cast<size_t>(own) * G.rows[1][q] + G.rowoff[node]) * NS;
    if (own == kt) {
      average_rows(T, sg, A, NS, tmp);
      return;
    }
    Mark mk(ar);
    float* so = ar.get(static_cast<size_t>(A) * NS);
    average_rows(T, so, A, NS, tmp);
    const int16_t* m = tsl[kt].data();
    for (int a = 0; a < A; ++a)
      for (int h = 0; h < NS; ++h)
        sg[static_cast<size_t>(a) * NS + h] = m[h] >= 0 ? so[static_cast<size_t>(a) * NS + m[h]] : 1.0f / A;
  }

  void br_turn(int node, int kt, int p, int mode, const float* ro, float* out, Arena& ar) {
    const Node& nd = G.nd[node];
    const int q = 1 - p;
    switch (nd.type) {
      case NodeType::kFold:
        fold_grid(ro, nd.player == p ? -double(nd.added[p]) : double(nd.pot - nd.added[p]), out, G.nlive[1-p]);
        return;
      case NodeType::kShowdown:
      case NodeType::kChance: {
        const int target = nd.type == NodeType::kChance ? nd.first_child : node;
        double sum[NS] = {};
        for (int kr = 0; kr < 49; ++kr)
          if (kr != kt) br_entry(target, kt, kr, p, mode, ro, sum, ar);
        for (int h = 0; h < NS; ++h) out[h] = static_cast<float>(sum[h] / 44.0);
        return;
      }
      default: break;
    }
    const int A = nd.num_children;
    Mark mk(ar);
    if (nd.player == p) {
      float* cv = ar.get(NS);
      if (mode & 2) {
        for (int a = 0; a < A; ++a) {
          br_turn(nd.first_child + a, kt, p, mode, ro, a ? cv : out, ar);
          if (a)
            for (int h = 0; h < NS; ++h) out[h] = std::max(out[h], cv[h]);
        }
      } else {
        float* sg = ar.get(static_cast<size_t>(A) * NS);
        float* tmp = ar.get(NS);
        turn_avg(p, kt, node, sg, A, tmp, ar);
        for (int h = 0; h < NS; ++h) out[h] = 0.0f;
        for (int a = 0; a < A; ++a) {
          br_turn(nd.first_child + a, kt, p, mode, ro, cv, ar);
          const float* s = sg + static_cast<size_t>(a) * NS;
          for (int h = 0; h < NS; ++h) out[h] += s[h] * cv[h];
        }
      }
    } else {
      float* sg = ar.get(static_cast<size_t>(A) * NS);
      float* tmp = ar.get(NS);
      turn_avg(q, kt, node, sg, A, tmp, ar);
      float* roa = ar.get(NS);
      float* cv = ar.get(NS);
      for (int h = 0; h < NS; ++h) out[h] = 0.0f;
      for (int a = 0; a < A; ++a) {
        const float* s = sg + static_cast<size_t>(a) * NS;
        for (int h = 0; h < NS; ++h) roa[h] = ro[h] * s[h];
        br_turn(nd.first_child + a, kt, p, mode, roa, cv, ar);
        for (int h = 0; h < NS; ++h) out[h] += cv[h];
      }
    }
  }

  void br_deal(int node, int p, int mode, const float* ro, float* out) {
    const Node& nd = G.nd[node];
    const bool sd = nd.type == NodeType::kShowdown;
    if (mastering) {
      master_values(node, ro, out, lam_avg);
      return;
    }
    if (capturing && sd) {   // a flop showdown has no strategy below it: no cut
      for (int h = 0; h < NS; ++h) out[h] = 0.0f;
      return;
    }
    Arena& ar0 = arena[0];
    Mark mk(ar0);
    float* rows = ar0.get(static_cast<size_t>(49) * NS);
    // siso: a copied turn card kt has no tables. The stored strategy on it is the copied card's (own) with the hands
    // permuted (sperm[kt]: kt's slot -> the slot of the same hand in own's game). The best response against that is
    // taken exactly: the opponent's reach is carried into own's game, the values are carried back. Nothing here
    // assumes that the reach is symmetric. siso=2 (the copies are dealt and have tables): the copy's own row is
    // used, and its distance from the row through the copied card is recorded (ebr).
#pragma omp parallel for schedule(dynamic, 1)
    for (int kt = 0; kt < 49; ++kt) {
      if (capturing && !incap[kt]) continue;   // a cut run: only the group's cards (and their copies) have tables
      Arena& ar = arena[omp_get_thread_num()];
      Mark m2(ar);
      const int ct = G.card[kt];
      float* row = rows + static_cast<size_t>(kt) * NS;
      auto one = [&](int own, const float* ro2, float* dst) {   // the turn card `own` with reach ro2 -> dst
        if (sd) {
          double sum[NS] = {};
          for (int kr = 0; kr < 49; ++kr)
            if (kr != own) br_entry(node, own, kr, p, mode, ro2, sum, ar);
          for (int h = 0; h < NS; ++h) dst[h] = static_cast<float>(sum[h] / 44.0);
        } else {
          br_turn(nd.first_child, own, p, mode, ro2, dst, ar);
        }
      };
      float* ro2 = ar.get(NS);
      const bool copy = scp[kt] >= 0;
      if (!copy || o.siso == 2 || xreplay) {   // xreplay: a copy on its own board (tied to the card it copies)
        std::memcpy(ro2, ro, NS * sizeof(float));
        for (int h : G.withc[ct]) ro2[h] = 0.0f;
        one(kt, ro2, row);
      }
      if (copy) {
        const int own = scp[kt];
        const int16_t* m = sperm[kt].data();
        float* tmp = ar.get(NS);
        for (int h = 0; h < NS; ++h) ro2[h] = 0.0f;
        for (int h = 0; h < NS; ++h)
          if (m[h] >= 0) ro2[m[h]] = ro[h];
        for (int h : G.withc[G.card[own]]) ro2[h] = 0.0f;
        one(own, ro2, tmp);
        if (xreplay) {   // the row stays the physical one; how far is the row through the copied card?
          double d0 = 0, d1 = 0;
          for (int h = 0; h < NS; ++h) {
            if (!(G.ok16[h >> 4] >> (h & 15) & 1) || m[h] < 0) continue;
            d0 = std::max(d0, static_cast<double>(std::fabs(row[h] - tmp[m[h]])));
            d1 = std::max(d1, static_cast<double>(std::fabs(tmp[m[h]])));
          }
#pragma omp critical
          {
            xdiff[0] = std::max(xdiff[0], d0);
            xdiff[1] = std::max(xdiff[1], d1);
          }
        } else if (o.siso == 2) {
          double d0 = 0, d1 = 0;
          for (int h = 0; h < NS; ++h) {
            if (!(G.ok16[h >> 4] >> (h & 15) & 1) || m[h] < 0) continue;
            d0 = std::max(d0, static_cast<double>(std::fabs(row[h] - tmp[m[h]])));
            d1 = std::max(d1, static_cast<double>(std::fabs(tmp[m[h]])));
          }
#pragma omp critical
          {
            ebr[0] = std::max(ebr[0], d0);
            ebr[1] = std::max(ebr[1], d1);
          }
        } else {
          for (int h = 0; h < NS; ++h) row[h] = m[h] >= 0 ? tmp[m[h]] : 0.0f;
        }
      }
      for (int h : G.withc[ct]) row[h] = 0.0f;
    }
    if (capturing) {   // the rows are the cut; nothing goes up
      const int lf = leaf_of[node];
      for (int kt = 0; kt < 49; ++kt)
        if (incap[kt])
          std::memcpy(&cutbuf[(static_cast<size_t>(lf) * 49 + kt) * NS], rows + static_cast<size_t>(kt) * NS,
                      NS * sizeof(float));
      for (int h = 0; h < NS; ++h) out[h] = 0.0f;
      return;
    }
    std::vector<double> sum(NS, 0.0);
    for (int kt = 0; kt < 49; ++kt) {
      const float* row = rows + static_cast<size_t>(kt) * NS;
      for (int h = 0; h < NS; ++h) sum[h] += row[h];
    }
    for (int h = 0; h < NS; ++h)
      out[h] = (G.ok16[h >> 4] >> (h & 15) & 1) ? static_cast<float>(sum[h] / 45.0) : 0.0f;
  }

  // flopfix: the evaluated player follows its flop table (the average, or a locked strategy) and best-responds after.
  // Optional offline screen. At a flop exit the best response depends on the
  // opponent's realization probabilities only. Save the rows in DFS order.
  FILE* exit_rows = nullptr;
  void emit_exit(const float* out) {
    if (exit_rows && std::fwrite(out, sizeof(float), NS, exit_rows) != NS)
      throw std::runtime_error("short write to exits");
  }
  void br_flop(int node, int p, int mode, bool flopfix, const float* ro, float* out) {
    const Node& nd = G.nd[node];
    switch (nd.type) {
      case NodeType::kFold:
        fold_grid(ro, nd.player == p ? -double(nd.added[p]) : double(nd.pot - nd.added[p]), out, G.nlive[1-p]);
        emit_exit(out);
        return;
      case NodeType::kShowdown:
      case NodeType::kChance:
        br_deal(node, p, mode, ro, out);
        emit_exit(out);
        return;
      default: break;
    }
    const int A = nd.num_children;
    Arena& ar = arena[0];
    Mark mk(ar);
    if (nd.player == p) {
      float* cv = ar.get(NS);
      if ((mode & 1) && !flopfix) {
        for (int a = 0; a < A; ++a) {
          br_flop(nd.first_child + a, p, mode, flopfix, ro, a ? cv : out);
          if (a)
            for (int h = 0; h < NS; ++h) out[h] = std::max(out[h], cv[h]);
        }
      } else {
        float* sg = ar.get(static_cast<size_t>(A) * NS);
        float* tmp = ar.get(NS);
        average_rows(SF[node], sg, A, NS, tmp);
        for (int h = 0; h < NS; ++h) out[h] = 0.0f;
        for (int a = 0; a < A; ++a) {
          br_flop(nd.first_child + a, p, mode, flopfix, ro, cv);
          const float* s = sg + static_cast<size_t>(a) * NS;
          for (int h = 0; h < NS; ++h) out[h] += s[h] * cv[h];
        }
      }
    } else {
      float* sg = ar.get(static_cast<size_t>(A) * NS);
      float* tmp = ar.get(NS);
      average_rows(SF[node], sg, A, NS, tmp);
      float* roa = ar.get(NS);
      float* cv = ar.get(NS);
      for (int h = 0; h < NS; ++h) out[h] = 0.0f;
      for (int a = 0; a < A; ++a) {
        const float* s = sg + static_cast<size_t>(a) * NS;
        for (int h = 0; h < NS; ++h) roa[h] = ro[h] * s[h];
        br_flop(nd.first_child + a, p, mode, flopfix, roa, cv);
        for (int h = 0; h < NS; ++h) out[h] += cv[h];
      }
    }
  }

  double root_value(int p, int mode, bool flopfix) {
    std::vector<float> out(NS);
    if (!o.exits.empty() && !flopfix && (mode == 7 || mode == 0)) {
      const auto path = o.exits + "." + std::to_string(done) + "." + std::to_string(p) + "." + std::to_string(mode);
      exit_rows = std::fopen(path.c_str(), "wb");
      if (!exit_rows) throw std::runtime_error("cannot write " + path);
      emit_exit(G.range[p]);
      if (std::fwrite(&G.Z, sizeof(double), 1, exit_rows) != 1) throw std::runtime_error("write to exits");
    }
    br_flop(0, p, mode, flopfix, G.range[1 - p], out.data());
    if (exit_rows) {
      if (std::fclose(exit_rows)) throw std::runtime_error("error closing exits");
      exit_rows = nullptr;
    }
    double s = 0;
    for (int h = 0; h < NS; ++h) s += double(G.range[p][h]) * out[h];
    return s / G.Z;
  }

  struct Eval {
    double br[2] = {0, 0}, ev[2] = {0, 0}, lbr[2] = {0, 0}, pot = 0, secs = 0;
    double xbr[2] = {0, 0};   // xcheck: br again, on the copies' physical boards
    double part[2][2] = {{0, 0}, {0, 0}};
    double expl_pct() const { return 100.0 * (br[0] + br[1] - pot) / 2 / pot; }
  };
  // The average profile in the unabstracted game: each player's best-response value against it; with_ev, the value
  // of following it; with a locked player q, also q's best value with its flop fixed (lbr[q]).
  Eval evaluate(bool with_ev, bool parts = false) {
    if (any_mask) throw std::runtime_error("evaluation with closed actions is not supported (the flop strategy is judged by a lock solve)");
    if (!o.avg_river) throw std::runtime_error("evaluate needs avg_river=1");
    const double t0 = now_s();
    build_exact();
    Eval e;
    e.pot = G.pot0;
    for (int p = 0; p < 2; ++p) {
      if (o.avgp == p) continue;   // its opponent's averages were not kept
      e.br[p] = root_value(p, 7, false);
      if (with_ev) e.ev[p] = root_value(p, 0, false);
      if (o.lock == p) e.lbr[p] = root_value(p, 7, true);
      if (parts) {  // where the best responder gains: deviations on the river only, on turn and river, anywhere
        e.part[0][p] = root_value(p, 4, false);
        e.part[1][p] = root_value(p, 6, false);
      }
    }
    if (o.xcheck && nscopy && o.siso == 1) {
      // The replay: for the evaluation only, a copied turn card t becomes a tied turn card of the card u it copies
      // (town, tsl, triv: the lookup that tied turn cards have always used). br_turn / br_entry then run on t's own
      // board: its runouts, its hands, its showdowns; only the strategy tables are read at u's, hand by hand.
      for (int t = 0; t < 49; ++t) {
        if (scp[t] < 0) continue;
        town[t] = scp[t];
        tsl[t] = sperm[t];
        for (int r = 0; r < 49; ++r)
          if (r != t) triv[t][r] = G.cidx[4 * card_rank(G.card[r]) + sq[t][card_suit(G.card[r])]];
      }
      xreplay = true;
      for (int p = 0; p < 2; ++p)
        if (o.avgp != p) e.xbr[p] = root_value(p, 7, false);
      xreplay = false;
      for (int t = 0; t < 49; ++t) {
        if (scp[t] < 0) continue;
        town[t] = t;
        tsl[t].clear();
        for (int r = 0; r < 49; ++r) triv[t][r] = r;
      }
    }
    e.secs = now_s() - t0;
    return e;
  }

  // =================== the judge by turn card: cuts and their master game ===================
  static constexpr uint64_t kCutMagic = 0x3474756366ull;   // "fcut4"

  // A fingerprint of the game the rows belong to: the flop, the pot, both root ranges as they weigh, and the whole
  // betting tree (every node's kind, actor, pot, chips added, stacks and children), which also fixes the order of
  // the flop leaves. Two configs that differ in any of these give different rows for the same flop tables.
  uint64_t game_hash() const {
    uint64_t h = 1469598103934665603ull;
    auto eat = [&](const void* ptr, size_t n) {
      const unsigned char* b = static_cast<const unsigned char*>(ptr);
      for (size_t k = 0; k < n; ++k) h = (h ^ b[k]) * 1099511628211ull;
    };
    eat(G.flop, sizeof G.flop);
    eat(&G.pot0, sizeof G.pot0);
    eat(&G.Z, sizeof G.Z);
    for (int p = 0; p < 2; ++p) eat(G.range[p], NS * sizeof(float));
    for (const Node& nd : G.nd) {
      const int v[13] = {static_cast<int>(nd.type), nd.player, nd.street, nd.chance_depth, nd.pot, nd.added[0],
                         nd.added[1],                nd.stack[0], nd.stack[1], nd.first_child, nd.num_children,
                         nd.parent, static_cast<int>(G.nd.size())};
      eat(v, sizeof v);
    }
    return h;
  }

  // A fingerprint of a player's flop strategy as loaded (the bytes of its flop tables). A cut's rows hold L's reach
  // under the flop file it was made with, so a cut may only meet cuts, fixed rows and a master of the same file.
  uint64_t flop_hash(int player) const {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < G.nd.size(); ++i) {
      if (!SF[i] || G.nd[i].player != player) continue;
      const unsigned char* b = reinterpret_cast<const unsigned char*>(SF[i]);
      const size_t n = static_cast<size_t>(G.nd[i].num_children) * NS * sizeof(float);
      for (size_t k = 0; k < n; ++k) h = (h ^ b[k]) * 1099511628211ull;
    }
    return h;
  }

  // The pages of the turn and river tables go back to the system; the tables read as zero again.
  void release_tables() {
    for (int p = 0; p < 2; ++p) {
      const size_t nt = static_cast<size_t>(49) * G.rows[1][p] * NS, nr = o.half ? (rsize[p] + 1) / 2 : rsize[p];
      const size_t ns = static_cast<size_t>(49) * 49 * G.rows[2][p];
      if (RT[p] && nt) madvise(RT[p], nt * sizeof(float), MADV_DONTNEED);
      if (ST[p] && nt) madvise(ST[p], nt * sizeof(float), MADV_DONTNEED);
      if (RR[p] && nr) madvise(RR[p], nr * sizeof(float), MADV_DONTNEED);
      if (SR[p] && nr) madvise(SR[p], nr * sizeof(float), MADV_DONTNEED);
      if (RRs[p] && ns) madvise(RRs[p], ns * sizeof(float), MADV_DONTNEED);
      if (SRs[p] && ns) madvise(SRs[p], ns * sizeof(float), MADV_DONTNEED);
    }
  }

  // A cut file: which locked player, which turn cards it has rows of, and the rows [leaf][turn card][NS].
  void write_cut(const std::string& path, int locked, const char* mask, const std::vector<float>& rows) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint64_t hdr[6] = {kCutMagic, static_cast<uint64_t>(nleaf), static_cast<uint64_t>(NS),
                             static_cast<uint64_t>(locked), flop_hash(locked), game_hash()};
    std::fwrite(hdr, sizeof(uint64_t), 6, f);
    std::fwrite(mask, 1, 49, f);
    std::fwrite(rows.data(), sizeof(float), rows.size(), f);
    std::fclose(f);
  }
  void read_cut(const std::string& path, int locked, char* mask, std::vector<float>& rows) const {
    const uint64_t want[6] = {kCutMagic, static_cast<uint64_t>(nleaf), static_cast<uint64_t>(NS),
                              static_cast<uint64_t>(locked), flop_hash(locked), game_hash()};
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    uint64_t hdr[6];
    if (std::fread(hdr, sizeof(uint64_t), 6, f) != 6 || std::memcmp(hdr, want, sizeof hdr))
      throw std::runtime_error("cut file " + path + " does not match this game (flop, pot, ranges, tree), locked "
                               "player and flop strategy");
    rows.resize(static_cast<size_t>(nleaf) * 49 * NS);
    if (std::fread(mask, 1, 49, f) != 49 || std::fread(rows.data(), sizeof(float), rows.size(), f) != rows.size())
      throw std::runtime_error("short cut file " + path);
    std::fclose(f);
  }

  // A flop showdown's row for the player who is not locked: L's reach there never changes, so it is taken once,
  // from the exact evaluator.
  void sd_const(int node, const float* ro, float* out) {
    std::vector<float>& c = sdrow[node];
    if (c.empty()) {
      c.resize(NS);
      const bool m = mastering;
      mastering = false;
      br_deal(node, 1 - o.lock, 7, ro, c.data());
      mastering = m;
    }
    std::memcpy(out, c.data(), NS * sizeof(float));
  }

  // q's best-response rows against the other player's average strategy on the turn cards `incap` -> cutbuf.
  double capture(int q) {
    const double t0 = now_s();
    std::vector<float> tmp(NS);
    capturing = true;
    br_flop(0, q, 6, true, G.range[1 - q], tmp.data());
    capturing = false;
    return now_s() - t0;
  }

  // The cut run. The rows written are always q's exact best responses against a later-street strategy that L holds
  // in the tables at that moment, at L's reach under its flop file; the three ways differ in how that strategy is
  // found.
  //  lock=3 (avgp=L): both flop strategies are fixed, so every turn card is a game of its own. A group of `tg` dealt
  //    cards is solved for `iters` iterations from nothing, its rows are kept (a card that copies one of them, siso:
  //    through the copied card with the hands permuted, as br_deal always does it), the tables are released.
  //  lock=L, no tpart: the lock game on every turn card, as the options say (sampling, ties); rows of every card.
  //  lock=L, tpart=i/n, frozen: the lock game with the i-th of n groups of dealt cards live and the other player's
  //    values on every other card taken from the fixed rows; rows of the group (and of its copies).
  void cut_run(int iters, int tg, const std::string& path, double& eval_s) {
    const int L = o.avgp, q = 1 - L;
    if ((L != 0 && L != 1) || (o.lock != 3 && o.lock != L))
      throw std::runtime_error("cut_out needs avgp=<the locked player> and lock=3 or lock=<the locked player>");
    if (o.siso == 2 || !o.avg_river) throw std::runtime_error("cut_out: not with siso=2 or avg_river=0");
    build_exact();
    cutbuf.assign(static_cast<size_t>(nleaf) * 49 * NS, 0.0f);
    std::vector<int> dealt;
    for (int t = 0; t < 49; ++t)
      if (scp[t] < 0) dealt.push_back(t);
    char mask[49];
    eval_s = 0;
    auto mark = [&]() {   // the live cards and the cards that copy them
      for (int t = 0; t < 49; ++t) incap[t] = 0;
      for (int t : tsel) incap[t] = 1;
      for (int t = 0; t < 49; ++t)
        if (scp[t] >= 0 && incap[scp[t]]) incap[t] = 1;
    };
    if (o.lock == 3) {
      if (o.kt < 49 || o.ttie > 0 || o.tmem > 0)
        throw std::runtime_error("cut_out with lock=3: every turn card is its own game (no kt, ttie, tmem)");
      for (size_t g0 = 0; g0 < dealt.size(); g0 += static_cast<size_t>(tg)) {
        tsel.assign(dealt.begin() + static_cast<long>(g0),
                    dealt.begin() + static_cast<long>(std::min(dealt.size(), g0 + static_cast<size_t>(tg))));
        for (int it = 0; it < iters; ++it) iterate();
        mark();
        eval_s += capture(q);
        if (o.save_state.empty()) release_tables();
        else if (tsel.size() < dealt.size()) throw std::runtime_error("cut_out with save_state: one group (tgroup=49)");
      }
      tsel.clear();
      for (int t = 0; t < 49; ++t) mask[t] = 1;
    } else if (o.tpart.empty()) {
      for (int it = 0; it < iters; ++it) iterate();
      for (int t = 0; t < 49; ++t) incap[t] = mask[t] = 1;
      eval_s += capture(q);
    } else {
      if (o.kt < 49 || o.ttie > 0 || o.tmem > 0)
        throw std::runtime_error("cut_out with tpart: the group's cards are solved as they are (no kt, ttie, tmem)");
      int gi = 0, gn = 0;
      if (std::sscanf(o.tpart.c_str(), "%d/%d", &gi, &gn) != 2 || gn < 1 || gi < 0 || gi >= gn)
        throw std::runtime_error("tpart=i/n with 0 <= i < n");
      if (o.frozen.empty()) throw std::runtime_error("tpart needs frozen=<a cut of every card>");
      char fm[49];
      read_cut(o.frozen, L, fm, frozenv);
      for (int t = 0; t < 49; ++t)
        if (!fm[t]) throw std::runtime_error("frozen: the cut must have rows of every turn card");
      tsel.clear();
      for (size_t i = static_cast<size_t>(gi); i < dealt.size(); i += static_cast<size_t>(gn)) tsel.push_back(dealt[i]);
      if (tsel.empty()) throw std::runtime_error("tpart: an empty group");
      for (int it = 0; it < iters; ++it) iterate();
      mark();
      for (int t = 0; t < 49; ++t) mask[t] = incap[t];
      eval_s += capture(q);
      tsel.clear();
      if (gn == 1 && o.xcheck) {
        // A check: with one group every card has tables, so the evaluator of judge.py can run on them as they are.
        // The master of this one cut must print the same number.
        const bool fz = !frozenv.empty();
        std::vector<float> keepf;
        keepf.swap(frozenv);
        std::printf("{\"check_br\": %.6f}\n", root_value(q, 7, false));
        if (fz) keepf.swap(frozenv);
      }
    }
    write_cut(path, L, mask, cutbuf);
  }

  void master_load(const std::vector<std::string>& files) {
    if (o.lock != 0 && o.lock != 1) throw std::runtime_error("cut_in needs lock=0 or lock=1");
    for (const std::string& path : files) {
      cuts.emplace_back();
      cmask.emplace_back();
      read_cut(path, o.lock, cmask.back().data(), cuts.back());
    }
    if (cuts.empty() || cuts.size() > kMaxCuts) throw std::runtime_error("cut_in: 1 to 64 cut files");
    for (int t = 0; t < 49; ++t) {
      bool any = false;
      for (const auto& m : cmask) any = any || m[t];
      if (!any) throw std::runtime_error("cut_in: no cut has rows of turn card " + std::to_string(t));
    }
    lamR.assign(static_cast<size_t>(nleaf) * 49 * cuts.size(), 0.0f);
    lamS.assign(lamR.size(), 0.0f);
    build_exact();
    mastering = true;
  }
  static constexpr size_t kMaxCuts = 64;

  // A mixture from a row of regrets (regret matching) or of average sums; uniform where there is nothing.
  // Only the cuts that have rows of turn card t take part.
  void mix(const float* src, float* lam, int t, bool avg) const {
    const int K = static_cast<int>(cuts.size());
    float s = 0.0f;
    int n = 0;
    for (int k = 0; k < K; ++k) {
      lam[k] = !cmask[k][t] ? 0.0f : avg ? src[k] : pos(src[k]);
      s += lam[k];
      n += cmask[k][t] != 0;
    }
    for (int k = 0; k < K; ++k)
      lam[k] = !cmask[k][t] ? 0.0f : s > 1e-30f ? lam[k] / s : 1.0f / static_cast<float>(n);
  }

  // The other player's values at a flop leaf of the master game: at each turn card the mixture of the cuts' rows
  // (avg: by L's average mixture, else by its current one). A flop showdown has one row, which is a constant
  // because L's flop strategy is fixed: it is taken once from the exact evaluator.
  void master_values(int node, const float* ro, float* out, bool avg) {
    if (G.nd[node].type == NodeType::kShowdown) {
      sd_const(node, ro, out);
      return;
    }
    const int lf = leaf_of[node], K = static_cast<int>(cuts.size());
    std::vector<double> acc(NS, 0.0);
    float lam[kMaxCuts];
    for (int t = 0; t < 49; ++t) {
      const size_t e = (static_cast<size_t>(lf) * 49 + t) * K;
      mix(avg ? &lamS[e] : &lamR[e], lam, t, avg);
      for (int k = 0; k < K; ++k) {
        if (lam[k] == 0.0f) continue;
        const float* row = &cuts[k][(static_cast<size_t>(lf) * 49 + t) * NS];
        const double w = lam[k];
        for (int h = 0; h < NS; ++h) acc[h] += w * row[h];
      }
    }
    for (int h = 0; h < NS; ++h)
      out[h] = (G.ok16[h >> 4] >> (h & 15) & 1) ? static_cast<float>(acc[h] / 45.0) : 0.0f;
  }

  // A flop leaf in an iteration of the master game. The other player traverses: its values under L's current
  // mixture. L traverses: at each turn card the mixture's regrets are updated against the other player's reach ro
  // (L wants the other player's value small); L's flop strategy is fixed, so nothing goes back up.
  void master_leaf(int node, int p, const float* ro, float* out) {
    if (p != o.lock) {
      master_values(node, ro, out, false);
      return;
    }
    for (int h = 0; h < NS; ++h) out[h] = 0.0f;
    if (G.nd[node].type == NodeType::kShowdown) return;
    const int lf = leaf_of[node], K = static_cast<int>(cuts.size());
    const Disc d = dF;
#pragma omp parallel for schedule(static)
    for (int t = 0; t < 49; ++t) {
      float lam[kMaxCuts];
      double g[kMaxCuts], v = 0;
      const size_t e = (static_cast<size_t>(lf) * 49 + t) * K;
      mix(&lamR[e], lam, t, false);
      for (int k = 0; k < K; ++k) {
        g[k] = 0;
        if (!cmask[k][t]) continue;
        const float* row = &cuts[k][(static_cast<size_t>(lf) * 49 + t) * NS];
        double s = 0;
        for (int h = 0; h < NS; ++h) s += static_cast<double>(ro[h]) * row[h];
        g[k] = s;
        v += lam[k] * s;
      }
      for (int k = 0; k < K; ++k) {
        if (!cmask[k][t]) continue;
        float& r = lamR[e + k];
        r = r * (r > 0 ? d.dp : d.dn) + static_cast<float>(v - g[k]);
        lamS[e + k] = lamS[e + k] * d.ds + lam[k];
      }
    }
  }

  void master_iterate() {
    const double t0 = now_s();
    const int order[2] = {1 - o.lock, o.lock};
    for (int p : order) {
      dF = discounts(kF[p], o);
      Arena& ar = arena[0];
      Mark mk(ar);
      float* out = ar.get(NS);
      flop_cfr(0, p, G.range[p], G.range[1 - p], out);
      ++kF[p];
    }
    ++done;
    solve_s += now_s() - t0;
  }

  // The other player's exact flop best response against L's average mixture: the upper bound.
  double master_value() {
    lam_avg = true;
    const double v = root_value(1 - o.lock, 1, false);
    lam_avg = false;
    return v;
  }

  // The other player's value when it follows its average flop strategy of the master game and L answers with its
  // best single cut at every leaf and turn card. With master_value() it brackets the value of the master game (how
  // far the master's own iteration is from done); it is NOT a bound of the lock game.
  double master_floor_rec(int node, const float* rl, const float* rq) {
    const Node& nd = G.nd[node];
    const int q = 1 - o.lock;
    std::vector<float> tmp(NS);
    auto dot = [&](const float* row) {
      double s = 0;
      for (int h = 0; h < NS; ++h) s += static_cast<double>(rq[h]) * row[h];
      return s;
    };
    if (nd.type == NodeType::kFold) {
      fold_grid(rl, nd.player == q ? -double(nd.added[q]) : double(nd.pot - nd.added[q]), tmp.data(), G.nlive[1-q]);
      return dot(tmp.data());
    }
    if (nd.type == NodeType::kShowdown) {
      master_values(node, rl, tmp.data(), false);
      return dot(tmp.data());
    }
    if (nd.type == NodeType::kChance) {
      const int lf = leaf_of[node], K = static_cast<int>(cuts.size());
      double tot = 0;
      for (int t = 0; t < 49; ++t) {
        double best = 0;
        bool first = true;
        for (int k = 0; k < K; ++k) {
          if (!cmask[k][t]) continue;
          const double s = dot(&cuts[k][(static_cast<size_t>(lf) * 49 + t) * NS]);
          if (first || s < best) best = s;
          first = false;
        }
        tot += best;
      }
      return tot / 45.0;
    }
    const int A = nd.num_children;
    std::vector<float> sg(static_cast<size_t>(A) * NS), r2(NS);
    average_rows(SF[node], sg.data(), A, NS, tmp.data());
    double tot = 0;
    for (int a = 0; a < A; ++a) {
      const float* s = sg.data() + static_cast<size_t>(a) * NS;
      const float* base = nd.player == q ? rq : rl;
      for (int h = 0; h < NS; ++h) r2[h] = base[h] * s[h];
      tot += nd.player == q ? master_floor_rec(nd.first_child + a, rl, r2.data())
                            : master_floor_rec(nd.first_child + a, r2.data(), rq);
    }
    return tot;
  }
  double master_floor() { return master_floor_rec(0, G.range[o.lock], G.range[1 - o.lock]) / G.Z; }

  // ---- the test of the mixing step ----
  double test_weight(int lf, int t) const { return o.mlam[static_cast<size_t>(7 * lf + t) % o.mlam.size()]; }
  // The master's weights are set, not solved: the first of two cuts gets test_weight at every leaf and turn card.
  void master_fix_weights() {
    if (cuts.size() != 2 || o.mlam.empty()) throw std::runtime_error("mlam: two cuts and at least one weight");
    for (int lf = 0; lf < nleaf; ++lf)
      for (int t = 0; t < 49; ++t) {
        const size_t e = (static_cast<size_t>(lf) * 49 + t) * 2;
        lamS[e] = static_cast<float>(test_weight(lf, t));
        lamS[e + 1] = 1.0f - lamS[e];
      }
  }
  // Player p's root best-response row (mode 7, or 1 inside the master with L's average mixture), hand by hand.
  void write_vec(const std::string& path, int p) {
    std::vector<float> out(NS);
    build_exact();
    if (mastering) lam_avg = true;
    br_flop(0, p, mastering ? 1 : 7, false, G.range[1 - p], out.data());
    lam_avg = false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fwrite(out.data(), sizeof(float), NS, f);
    std::fclose(f);
  }
  // L's later-street strategy on turn card t below flop leaf lf := "the tables in memory with weight w, the state
  // file's with weight 1 - w, drawn once at the leaf and turn card and kept to the end" (w the test weight; 1 where
  // the mask cut has no rows of that card). The behavioural form of that mixed strategy is written into the
  // tables: at a node of L, for each hand, action a gets  w piA sA(a) + (1 - w) piB sB(a),  piA / piB being the
  // hand's own reach from the leaf to the node under each of the two average strategies (Kuhn's construction; the
  // row is a table of sums again, so the readers normalise it). Exact when every hand has its own row (groups=0).
  struct BlendCtx {
    int L, t;
    float w;
    const float* bT;
    const float* bR;
  };
  void blend_river(int node, const BlendCtx& c, int r, int B, const float* pa, const float* pb, size_t roffLR) {
    const Node& nd = G.nd[node];
    if (nd.type != NodeType::kDecision) return;
    const int A = nd.num_children;
    if (nd.player != c.L) {
      for (int a = 0; a < A; ++a) blend_river(nd.first_child + a, c, r, B, pa, pb, roffLR);
      return;
    }
    const size_t off = roffLR + static_cast<size_t>(G.rowoff[node]) * B;
    std::vector<float> sa(static_cast<size_t>(A) * B), sb(sa.size()), tmp(B), qa(B), qb(B);
    average_rows(SR[c.L] + off, sa.data(), A, B, tmp.data());
    average_rows(c.bR + off, sb.data(), A, B, tmp.data());
    for (int a = 0; a < A; ++a) {
      for (int k = 0; k < B; ++k) {
        qa[k] = pa[k] * sa[static_cast<size_t>(a) * B + k];
        qb[k] = pb[k] * sb[static_cast<size_t>(a) * B + k];
        SR[c.L][off + static_cast<size_t>(a) * B + k] = c.w * qa[k] + (1.0f - c.w) * qb[k];
      }
      blend_river(nd.first_child + a, c, r, B, qa.data(), qb.data(), roffLR);
    }
  }
  void blend_turn(int node, const BlendCtx& c, const float* pa, const float* pb) {
    const Node& nd = G.nd[node];
    if (nd.type == NodeType::kChance) {   // the river deal: the hands' reaches go to their rows on each river
      for (int r = 0; r < 49; ++r) {
        if (r == c.t) continue;
        const Side& sd = side(c.t, r, c.L);
        std::vector<float> qa(sd.B, 0.0f), qb(sd.B, 0.0f);
        for (int sl = 0; sl < NS; ++sl)
          if (sd.cls[sl] != 0xFFFF) {
            qa[sd.cls[sl]] = pa[sl];
            qb[sd.cls[sl]] = pb[sl];
          }
        blend_river(nd.first_child, c, r, sd.B, qa.data(), qb.data(), roff[c.L][c.t * 49 + r]);
      }
      return;
    }
    if (nd.type != NodeType::kDecision) return;
    const int A = nd.num_children;
    if (nd.player != c.L) {
      for (int a = 0; a < A; ++a) blend_turn(nd.first_child + a, c, pa, pb);
      return;
    }
    const size_t off = (static_cast<size_t>(c.t) * G.rows[1][c.L] + G.rowoff[node]) * NS;
    std::vector<float> sa(static_cast<size_t>(A) * NS), sb(sa.size()), tmp(NS), qa(NS), qb(NS);
    average_rows(ST[c.L] + off, sa.data(), A, NS, tmp.data());
    average_rows(c.bT + off, sb.data(), A, NS, tmp.data());
    for (int a = 0; a < A; ++a) {
      for (int h = 0; h < NS; ++h) {
        qa[h] = pa[h] * sa[static_cast<size_t>(a) * NS + h];
        qb[h] = pb[h] * sb[static_cast<size_t>(a) * NS + h];
        ST[c.L][off + static_cast<size_t>(a) * NS + h] = c.w * qa[h] + (1.0f - c.w) * qb[h];
      }
      blend_turn(nd.first_child + a, c, qa.data(), qb.data());
    }
  }
  void blend_state(const std::string& path, int L, const std::string& mask_cut) {
    if (o.half || o.groups != 0 || nscopy || o.mlam.empty() || o.rtie > 0 || o.ttie > 0 || (L != 0 && L != 1))
      throw std::runtime_error("blend: float tables, groups=0, no siso, no ties, blendp=<player> and mlam");
    char mask[49];
    for (int t = 0; t < 49; ++t) mask[t] = 1;
    if (!mask_cut.empty()) {
      std::vector<float> dummy;
      read_cut(mask_cut, L, mask, dummy);
    }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    uint64_t hdr[6];
    const uint64_t want[6] = {0x66756c6c63667231ull, G.nd.size(), static_cast<uint64_t>(G.rows[1][0]),
                              static_cast<uint64_t>(G.rows[1][1]), rsize[0], rsize[1]};
    if (std::fread(hdr, sizeof(uint64_t), 6, f) != 6 || std::memcmp(hdr, want, sizeof hdr))
      throw std::runtime_error("state file " + path + " does not match this config and these options");
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (SF[i]) std::fseek(f, static_cast<long>(static_cast<size_t>(G.nd[i].num_children) * NS * sizeof(float)), SEEK_CUR);
    std::vector<float> bT, bR;
    for (int p = 0; p < 2; ++p) {
      const size_t nt = static_cast<size_t>(49) * G.rows[1][p] * NS;
      if (p != L) {
        std::fseek(f, static_cast<long>((nt + rsize[p]) * sizeof(float)), SEEK_CUR);
        continue;
      }
      bT.resize(nt);
      bR.resize(rsize[p]);
      if (std::fread(bT.data(), sizeof(float), nt, f) != nt || std::fread(bR.data(), sizeof(float), rsize[p], f) != rsize[p])
        throw std::runtime_error("short state file " + path);
    }
    std::fclose(f);
    std::vector<float> one(NS, 1.0f);
    for (size_t i = 0; i < G.nd.size(); ++i) {
      if (leaf_of[i] < 0) continue;
      for (int t = 0; t < 49; ++t) {
        if (!mask[t]) continue;   // the second strategy has nothing on this card: the first one stays
        BlendCtx c{L, t, static_cast<float>(test_weight(leaf_of[i], t)), bT.data(), bR.data()};
        blend_turn(G.nd[i].first_child, c, one.data(), one.data());
      }
    }
  }
  // L's average mixture of the rows, as a cut of every turn card. The other player's value against the mixed
  // strategy is at most these rows (they are upper bounds, not exact rows), so they can stand for it wherever a cut
  // is read.
  void write_mixture(const std::string& path) {
    const int K = static_cast<int>(cuts.size());
    std::vector<float> rows(static_cast<size_t>(nleaf) * 49 * NS, 0.0f);
    float lam[kMaxCuts];
    for (int lf = 0; lf < nleaf; ++lf)
      for (int t = 0; t < 49; ++t) {
        const size_t e = (static_cast<size_t>(lf) * 49 + t) * K;
        mix(&lamS[e], lam, t, true);
        std::vector<double> acc(NS, 0.0);
        for (int k = 0; k < K; ++k) {
          if (lam[k] == 0.0f) continue;
          const float* row = &cuts[k][(static_cast<size_t>(lf) * 49 + t) * NS];
          for (int h = 0; h < NS; ++h) acc[h] += static_cast<double>(lam[k]) * row[h];
        }
        float* dst = &rows[(static_cast<size_t>(lf) * 49 + t) * NS];
        for (int h = 0; h < NS; ++h) dst[h] = static_cast<float>(acc[h]);
      }
    char mask[49];
    for (int t = 0; t < 49; ++t) mask[t] = 1;
    write_cut(path, o.lock, mask, rows);
  }
};

#include "refine.h"

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: fullcfr config.json [key=value ...]\n");
    return 2;
  }
  try {
    const Json cfg = load_json_file(argv[1]);
    Opts o;
    std::string fixed_flop;
    int with_ev = 0, prof = 0, flop_nodes = 0, refine = 0;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      const auto eq = a.find('=');
      if (eq == std::string::npos) throw std::runtime_error("bad option: " + a);
      const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
      if (k == "iters") o.iters = std::stoi(v);
      else if (k == "refine") refine = std::stoi(v);
      else if (k == "kt") o.kt = std::stoi(v);
      else if (k == "kr") o.kr = std::stod(v);
      else if (k == "kf") o.kf = std::stod(v);
      else if (k == "galloc") o.galloc = std::stod(v);
      else if (k == "avgp") o.avgp = std::stoi(v);
      else if (k == "wide_average") o.wide_average = std::stoi(v);
      else if (k == "half") o.half = std::stoi(v);
      else if (k == "ttie") o.ttie = std::stod(v);
      else if (k == "siso") o.siso = std::stoi(v);
      else if (k == "tmem") o.tmem = std::stoi(v);
      else if (k == "groups") {
        o.groups = std::stoi(v);
        if (o.groups == 4) {
          o.groups = 1;
          o.exactpay = 1;
        }
        if (o.groups != 0 && o.groups != 1)
          throw std::runtime_error("groups: 0 (a class is a hand), 1 (rank-pair classes) or 4 (per-hand river with "
                                   "per-class tables); the coarse-bucket ablations ran at commit c948b62f7");
      }
      else if (k == "nb") o.nb = std::stoi(v);
      else if (k == "dsplit") o.dsplit = std::stoi(v);
      else if (k == "threads") o.threads = std::stoi(v);
      else if (k == "exact_ai") o.exact_ai = std::stoi(v);
      else if (k == "write_prior") o.write_prior = v;
      else if (k == "ip_features") o.ip_features = v;
      else if (k == "save_unprojected") o.save_unprojected = v;
      else if (k == "prior") o.prior = v;
      else if (k == "rich") o.rich = std::stoi(v);
      else if (k == "turn_center") o.turn_center = std::stoi(v);
      else if (k == "keep_average") o.keep_average = std::stoi(v);
      else if (k == "checkdown") o.checkdown = std::stod(v);
      else if (k == "river_rate") o.river_rate = std::stod(v);
      else if (k == "turn_baseline") o.turn_baseline = std::stoi(v);
      else if (k == "eval_every") o.eval_every = std::stoi(v);
      else if (k == "avg_river") o.avg_river = std::stoi(v);
      else if (k == "alpha") o.alpha = std::stod(v);
      else if (k == "beta") o.beta = std::stod(v);
      else if (k == "gamma") o.gamma = std::stod(v);
      else if (k == "gamma_t") o.gamma_t = std::stod(v);
      else if (k == "gamma_r") o.gamma_r = std::stod(v);
      else if (k == "seed") o.seed = std::stoull(v);
      else if (k == "time_s") o.time_s = std::stod(v);
      else if (k == "own_weight") o.own_weight = std::stoi(v);
      else if (k == "fast") o.fast = std::stoi(v);
      else if (k == "lock") o.lock = std::stoi(v);
      else if (k == "load_flop") o.load_flop = v;
      else if (k == "save_flop") o.save_flop = v;
      else if (k == "save_state") o.save_state = v;
      else if (k == "load_state") o.load_state = v;
      else if (k == "direct") o.direct = std::stoi(v);
      else if (k == "packed") o.packed = std::stoi(v);
      else if (k == "expand_split") o.expand_split = std::stoi(v);
      else if (k == "promote") o.promote = std::stoi(v);
      else if (k == "load_regrets") o.load_regrets = v;
      else if (k == "factor_ai") o.factor_ai = std::stoi(v);
      else if (k == "opponent_mix") o.opponent_mix = std::stof(v);
      else if (k == "seed_weight") o.seed_weight = std::stod(v);
      else if (k == "variance_seed") o.variance_seed = std::stoi(v);
      else if (k == "consensus") o.consensus = std::stoi(v);
      else if (k == "pick_turn") o.pick_turn = std::stoi(v);
      else if (k == "pick_at") o.pick_at = std::stoi(v);
      else if (k == "forecast_at") o.forecast_at = std::stoi(v);
      else if (k == "transfer") o.transfer = std::stoi(v);
      else if (k == "batch") o.batch = std::stoi(v);
      else if (k == "skip_locked_zero") o.skip_locked_zero = std::stoi(v);
      else if (k == "exits") o.exits = v;
      else if (k == "save_regrets") o.save_regrets = v;
      else if (k == "regret_scale") o.regret_scale = std::stod(v);
      else if (k == "regret_scale_flop") o.regret_scale_flop = std::stod(v);
      else if (k == "snaps") {
        size_t pos = 0;
        while (pos < v.size()) {
          const size_t c = v.find(',', pos);
          o.snaps.push_back(std::stoi(v.substr(pos, c == std::string::npos ? std::string::npos : c - pos)));
          if (c == std::string::npos) break;
          pos = c + 1;
        }
      }
      else if (k == "ev") with_ev = std::stoi(v);
      else if (k == "fixed_flop") fixed_flop = v;
      else if (k == "prof") prof = o.prof = std::stoi(v);
      else if (k == "xcheck") o.xcheck = std::stoi(v);
      else if (k == "trainsub") o.trainsub = std::stoi(v);
      else if (k == "rtie") o.rtie = std::stod(v);
      else if (k == "rtmax") o.rtmax = std::stod(v);
      else if (k == "ttmax") o.ttmax = std::stod(v);
      else if (k == "gammas") {
        size_t pos = 0;
        while (pos < v.size()) {
          const size_t c = v.find(',', pos);
          o.gammas.push_back(std::stod(v.substr(pos, c == std::string::npos ? std::string::npos : c - pos)));
          if (c == std::string::npos) break;
          pos = c + 1;
        }
      }
      else if (k == "prune") o.prune = std::stod(v);
      else if (k == "lazy") o.lazy = std::stod(v);
      else if (k == "flop_delay") o.flop_delay = std::stoi(v);
      else if (k == "fpred") o.fpred = std::stod(v);
      else if (k == "mixk") o.mixk = std::stoi(v);
      else if (k == "tclass") o.tclass = std::stoi(v);
      else if (k == "suitavg") o.suitavg = std::stoi(v);
      else if (k == "turncls") o.turncls = std::stoi(v);
      else if (k == "mixown") o.mixown = std::stoi(v);
      else if (k == "mixreg") o.mixreg = std::stod(v);
      else if (k == "fpred_ema") o.fpred_ema = std::stod(v);
      else if (k == "flop_nodes") flop_nodes = std::stoi(v);
      else if (k == "lazy_max") o.lazy_max = std::stoi(v);
      else if (k == "lazy_joint") o.lazy_joint = std::stoi(v);
      else if (k == "lazy_sd") o.lazy_sd = std::stod(v);
      else if (k == "sd_thin") o.sd_thin = std::stoi(v);
      else if (k == "cut_out") o.cut_out = v;
      else if (k == "blend") o.blend = v;
      else if (k == "blend_mask") o.blend_mask = v;
      else if (k == "blendp") o.blendp = std::stoi(v);
      else if (k == "vec_out") o.vec_out = v;
      else if (k == "vec_p") o.vec_p = std::stoi(v);
      else if (k == "mlam") {
        size_t pos = 0;
        while (pos < v.size()) {
          const size_t c = v.find(',', pos);
          o.mlam.push_back(std::stod(v.substr(pos, c == std::string::npos ? std::string::npos : c - pos)));
          if (c == std::string::npos) break;
          pos = c + 1;
        }
      }
      else if (k == "load_flop_o") o.load_flop_o = v;
      else if (k == "tgroup") o.tgroup = std::stoi(v);
      else if (k == "tpart") o.tpart = v;
      else if (k == "inner") o.inner = std::stoi(v);
      else if (k == "frozen") o.frozen = v;
      else if (k == "rows_out") o.rows_out = v;
      else if (k == "miters") o.miters = std::stoi(v);
      else if (k == "sfloor") o.sfloor = std::stod(v);
      else if (k == "cut_in") {
        size_t pos = 0;
        while (pos < v.size()) {
          const size_t c = v.find(',', pos);
          o.cut_in.push_back(v.substr(pos, c == std::string::npos ? std::string::npos : c - pos));
          if (c == std::string::npos) break;
          pos = c + 1;
        }
      }
      else if (k == "rmerge") o.rmerge = std::stoi(v);
      else if (k == "usage") o.usage = std::stoi(v);
      else if (k == "usage_out") o.usage_out = v;
      else if (k == "adapt_it") o.adapt_it = std::stoi(v);
      else if (k == "adapt_th") o.adapt_th = std::stod(v);
      else if (k == "adapt_rel") o.adapt_rel = std::stod(v);
      else if (k == "adapt_eps") o.adapt_eps = std::stod(v);
      else if (k == "adapt_imp") o.adapt_imp = std::stod(v);
      else if (k == "adapt_pot") o.adapt_pot = std::stoi(v);
      else if (k == "adapt_top") o.adapt_top = std::stoi(v);
      else if (k == "mask_cfg") o.mask_cfg = v;
      else if (k == "unmask_it") o.unmask_it = std::stoi(v);
      else if (k == "mask_cfg2") o.mask_cfg2 = v;
      else if (k == "mask_split") o.mask_split = std::stoi(v);
      else if (k == "flopx") o.flopx = std::stoi(v);
      else if (k == "flopx_turn") o.flopx_turn = std::stoi(v);
      else throw std::runtime_error("unknown option: " + k);
    }
    if (o.adapt_it > 0 && o.usage <= 0) o.usage = std::max(1, o.adapt_it / 2);
    const double t0 = now_s();
    Game G;
    build_game(cfg, G);
    if (flop_nodes == 1) {   // the flop's decision nodes in the order of a flop strategy file (for tools that read one)
      for (size_t i = 0; i < G.nd.size(); ++i) {
        const Node& nd = G.nd[i];
        if (nd.type != NodeType::kDecision || nd.chance_depth != 0) continue;
        std::printf("{\"flop_node\": %zu, \"player\": %d, \"hist\": \"%s\", \"children\": [", i, nd.player,
                    G.tree->history(static_cast<int>(i), {}).c_str());
        for (int a = 0; a < nd.num_children; ++a) {
          const Node& c = G.nd[nd.first_child + a];
          std::printf("%s[\"%s\", %d]", a ? ", " : "", c.token.c_str(),
                      c.type == NodeType::kDecision ? nd.first_child + a : -1);
        }
        std::printf("]}\n");
      }
      return 0;
    }
    if (refine && (refine < 0 || o.groups != 1 || o.siso != 1 || o.half || !o.avg_river || o.avgp != -1 ||
                   o.ttie || o.rtie || o.dsplit || !o.rmerge || o.lock != -1 || !o.mask_cfg.empty() ||
                   !o.mask_cfg2.empty() || o.save_state.empty() || o.eval_every >= 0 ||
                   !o.cut_in.empty() || !o.cut_out.empty() || (!o.iters && o.load_state.empty())))
      throw std::runtime_error("refine requires an unlocked grouped float profile, siso=1, eval_every=-1, save_state");
    if (flop_nodes == 2 || (o.direct && o.packed && !o.half && !o.save_flop.empty() && o.eval_every < 0 && o.lock < 0)) {
      // Conservative even for suit copies. Every live hand
      // occurs on 47*46 legal ordered runouts. Count both ranges before
      // allocating, including when just one of them is wide.
      size_t bytes = 0;
      for (int p = 0; p < 2; ++p)
        bytes += sizeof(float) * ((o.avg_river ? 2 : 1) * size_t(47*46) * G.rows[2][p] * G.nlive[p] +
                                     2 * (size_t(49) * G.rows[1][p] * NS + size_t(G.rows[0][p]) * NS));
      if (flop_nodes == 2) {
        std::printf("{\"table_bytes\":%zu,\"nodes\":%zu}\n",bytes,G.nd.size());
        return 0;
      }
      if (bytes >= 4000000000ULL)
        throw std::runtime_error("Search tables need " + std::to_string(bytes) +
                                 " bytes. Use --sample for a smaller search.");
    }
    Solver S(G, o);
    if (!o.write_prior.empty()) {
      S.load_flop(o.load_flop, 0);
      S.load_flop(o.load_flop, 1);
      S.prior_table(o.write_prior, true, true);
      return 0;
    }
    if (!o.prior.empty()) S.prior_table(o.prior, false, o.rich);
    if (!o.load_state.empty()) S.load_state(o.load_state);
    if (!o.blend.empty()) S.blend_state(o.blend, o.blendp, o.blend_mask);
    if (o.lock >= 0) {
      if (o.load_flop.empty()) throw std::runtime_error("lock needs load_flop");
      if (o.lock == 2) {
        // both players' flop strategies replaced (an evaluation of a loaded profile with another flop strategy)
        if (o.iters != 0) throw std::runtime_error("lock=2 is for evaluation only (iters=0)");
        S.load_flop(o.load_flop, 0);
        S.load_flop(o.load_flop, 1);
        o.lock = S.o.lock = -1;
      } else if (o.lock == 3 && !o.load_flop_o.empty()) {
        if (o.avgp != 0 && o.avgp != 1) throw std::runtime_error("load_flop_o needs avgp=<the locked player>");
        S.load_flop(o.load_flop, o.avgp);
        S.load_flop(o.load_flop_o, 1 - o.avgp, o.sfloor);
      } else if (o.lock == 3) {
        S.load_flop(o.load_flop, 0);
        S.load_flop(o.load_flop, 1);
      } else {
        S.load_flop(o.load_flop, o.lock);
      }
      if (o.siso) {   // how far the loaded strategies are from the symmetry that the lock solve then assumes
        std::printf("{\"flop_asymmetry\": [%.3g, %.3g]}\n", S.flop_asymmetry(0), S.flop_asymmetry(1));
        std::fflush(stdout);
      }
    }
    if (o.expand_split >= 0 || o.promote)
      S.expand_regrets(o.load_regrets, o.regret_scale, o.regret_scale_flop >= 0 ? o.regret_scale_flop : o.regret_scale);
    else if (!o.load_regrets.empty())
      S.load_regrets(o.load_regrets, o.regret_scale, o.regret_scale_flop >= 0 ? o.regret_scale_flop : o.regret_scale);
    const double setup_s = now_s() - t0;
    long bsum[2] = {0, 0}, bmax[2] = {0, 0};
    for (int a = 0; a < 49; ++a)
      for (int b = a + 1; b < 49; ++b)
        for (int p = 0; p < 2; ++p) {
          bsum[p] += S.side(a, b, p).B;
          bmax[p] = std::max<long>(bmax[p], S.side(a, b, p).B);
        }
    std::printf("{\"setup\": {\"nodes\": %zu, \"hands\": [%d, %d], \"rows\": [[%d, %d], [%d, %d], [%d, %d]], "
                "\"classes_mean\": [%.1f, %.1f], \"classes_max\": [%ld, %ld], \"storage_gb\": %.3f, \"setup_s\": %.3f, "
                "\"groups\": %d, \"kt\": %d, \"kr\": %d, \"threads\": %d, \"lock\": %d, \"tied_units\": %d, "
                "\"siso\": [%d, %d], \"compact_turn\": [%d, %d]}}\n",
                G.nd.size(), G.nlive[0], G.nlive[1], G.rows[0][0], G.rows[0][1], G.rows[1][0], G.rows[1][1],
                G.rows[2][0], G.rows[2][1], bsum[0] / 1176.0, bsum[1] / 1176.0, bmax[0], bmax[1],
                S.storage_bytes() / 1e9, setup_s, o.groups, o.kt, static_cast<int>(o.kr), o.threads, o.lock, S.ntied + 1000 * S.ntturn,
                S.sgroup, S.nscopy, S.turn_slots[0].n, S.turn_slots[1].n);
    std::fflush(stdout);
    if (!o.cut_out.empty()) {
      double eval_s = 0;
      S.cut_run(o.iters, o.tgroup > 0 ? o.tgroup : o.threads, o.cut_out, eval_s);
      std::printf("{\"cut\": {\"leaves\": %d, \"dealt\": %d, \"group\": %d, \"iters\": %d, \"solve_s\": %.3f, "
                  "\"eval_s\": %.2f, \"peak_rss_gb\": %.3f}}\n",
                  S.nleaf, 49 - S.nscopy, o.tgroup > 0 ? o.tgroup : o.threads, o.iters, S.solve_s, eval_s,
                  peak_rss_bytes() / 1e9);
      if (!o.save_state.empty()) S.save_state(o.save_state);
      return 0;
    }
    if (!o.cut_in.empty()) {
      S.master_load(o.cut_in);
      if (!o.mlam.empty()) {   // the mixing test: the weights are given
        S.master_fix_weights();
        std::printf("{\"master\": {\"iter\": 0, \"cuts\": %zu, \"br\": %.6f, \"floor\": 0, \"pot\": %.0f, "
                    "\"solve_s\": 0}}\n", S.cuts.size(), S.master_value(), G.pot0);
        if (!o.vec_out.empty()) S.write_vec(o.vec_out, 1 - o.lock);
        if (!o.rows_out.empty()) S.write_mixture(o.rows_out);
        return 0;
      }
      const int step = std::max(1, o.miters / 4);
      for (int it = 1; it <= o.miters; ++it) {
        S.master_iterate();
        if (it % step == 0 || it == o.miters) {
          std::printf("{\"master\": {\"iter\": %d, \"cuts\": %zu, \"br\": %.6f, \"floor\": %.6f, \"pot\": %.0f, "
                      "\"solve_s\": %.3f}}\n",
                      it, S.cuts.size(), S.master_value(), S.master_floor(), G.pot0, S.solve_s);
          std::fflush(stdout);
        }
      }
      if (!o.save_flop.empty()) S.save_flop(o.save_flop);
      if (!o.rows_out.empty()) S.write_mixture(o.rows_out);
      if (!o.vec_out.empty()) S.write_vec(o.vec_out, 1 - o.lock);
      return 0;
    }
    auto report = [&]() {
      const Solver::Eval e = S.evaluate(with_ev != 0, with_ev == 2);
      if (with_ev == 2)
        std::printf("{\"gain_pct\": {\"river_only\": %.5f, \"turn_and_river\": %.5f, \"anywhere\": %.5f}}\n",
                    100 * (e.part[0][0] + e.part[0][1] - e.ev[0] - e.ev[1]) / 2 / e.pot,
                    100 * (e.part[1][0] + e.part[1][1] - e.ev[0] - e.ev[1]) / 2 / e.pot,
                    100 * (e.br[0] + e.br[1] - e.ev[0] - e.ev[1]) / 2 / e.pot);
      if (o.xcheck)
        std::printf("{\"xcheck\": {\"iter\": %d, \"br\": [%.6f, %.6f], \"br_physical\": [%.6f, %.6f], "
                    "\"max_row_diff\": %.6g, \"max_row_value\": %.6g}}\n",
                    S.done, e.br[0], e.br[1], e.xbr[0], e.xbr[1], S.xdiff[0], S.xdiff[1]);
      std::printf("{\"iter\": %d, \"solve_s\": %.3f, \"expl_pct\": %.5f, \"br\": [%.6f, %.6f], \"ev\": [%.6f, %.6f], "
                  "\"lbr\": [%.6f, %.6f], \"pot\": %.0f, \"eval_s\": %.2f, \"peak_rss_gb\": %.3f}\n",
                  S.done, S.solve_s, e.expl_pct(), e.br[0], e.br[1], e.ev[0], e.ev[1], e.lbr[0], e.lbr[1], e.pot,
                  e.secs, peak_rss_bytes() / 1e9);
      std::fflush(stdout);
    };
    const int use_end = o.adapt_it > 0 ? o.adapt_it : o.iters;   // the usage window ends here
    for (int it = 1; it <= o.iters; ++it) {
      if (o.usage > 0 && it == std::max(1, use_end - o.usage + 1)) S.usage_start();
      S.iterate();
      if (it == o.forecast_at) {
        if (o.lock >= 0 || (!o.prior.empty() && it < Solver::burn))
          throw std::runtime_error("flop forecast requires a free strategy");
        S.earlier = S.flop_rows();
      }
      if (o.usage > 0 && it == use_end) {
        S.usage_report(o.usage_out);
        if (o.adapt_it > 0) S.adapt_prune();
        S.use_on = false;
      }
      if (o.unmask_it > 0 && it == o.unmask_it) S.unmask();
      if (!o.save_flop.empty() && std::find(o.snaps.begin(), o.snaps.end(), it) != o.snaps.end()) {
        S.save_flop(o.save_flop + ".it" + std::to_string(it));
        for (size_t gi = 0; gi < o.gammas.size(); ++gi) {
          char gb[32];
          std::snprintf(gb, sizeof gb, ".g%g", o.gammas[gi]);
          S.save_flop(o.save_flop + gb + ".it" + std::to_string(it), static_cast<int>(gi));
        }
        std::printf("{\"snap\": %d, \"solve_s\": %.3f, \"total_s\": %.3f}\n", it, S.solve_s, now_s() - t0);
        std::fflush(stdout);
      }
      if (o.eval_every > 0 && it % o.eval_every == 0 && it != o.iters) report();
      if (o.time_s > 0 && now_s() - t0 >= o.time_s) break;
    }
    if (!o.prior.empty() && S.done < Solver::burn)
      throw std::runtime_error("ended before warm start finished");
    if (prof) {
      uint64_t t[kProfN] = {0};
      for (int th = 0; th < 64; ++th)
        for (int k = 0; k < kProfN; ++k) t[k] += g_prof[th][k];
      const double hz = t[kTask] > 0 ? t[kTask] / (S.solve_s * o.threads) : 1;  // cycles per second, roughly
      std::printf("{\"prof\": {\"task_s\": %.3f, \"pre_s\": %.3f, \"prep_s\": %.3f, \"tree_s\": %.3f, \"lift_s\": %.3f, "
                  "\"batches\": %llu, \"rivers_block\": %llu, \"rivers_generic\": %llu, \"rivers_showdown\": %llu, "
                  "\"batches_skipped\": %llu, \"showdown_units_s\": %.3f, \"flush_units_s\": %.3f, "
                  "\"river_forward_s\": %.3f, \"river_terminals_s\": %.3f, \"river_backward_s\": %.3f}}\n",
                  t[kTask] / hz, t[kPre] / hz, t[kPrep] / hz, t[kTree] / hz, t[kLift] / hz,
                  (unsigned long long)t[kNBatch], (unsigned long long)t[kNBlock], (unsigned long long)t[kNGen],
                  (unsigned long long)t[kNSd], (unsigned long long)t[kNSkip], t[kSdAll] / hz, t[kGenAll] / hz,
                  t[kRvFwd] / hz, t[kRvTerm] / hz, t[kRvBack] / hz);
    }
    if (prof) {
      for (int kind = 0; kind < 2; ++kind) {
        std::printf("{\"importance\": \"%s\", \"count_by_decade\": [", kind ? "showdown" : "river");
        for (int bk = 0; bk < 16; ++bk) {
          uint64_t n = 0;
          for (int th = 0; th < 64; ++th) n += g_impn[th][kind][bk];
          std::printf("%s%llu", bk ? ", " : "", (unsigned long long)n);
        }
        std::printf("], \"sum_by_decade\": [");
        for (int bk = 0; bk < 16; ++bk) {
          double x = 0;
          for (int th = 0; th < 64; ++th) x += g_imps[th][kind][bk];
          std::printf("%s%.4g", bk ? ", " : "", x);
        }
        std::printf("]}\n");
      }
    }
    if (o.siso == 2)
      std::printf("{\"siso_check\": {\"max_abs_diff\": %.4g, \"max_abs_value\": %.4g, \"mean_ratio\": %.4g, "
                  "\"eval_max_abs_diff\": %.4g, \"eval_max_abs_value\": %.4g}}\n",
                  S.sdbg[0], S.sdbg[1], S.sdbg[3] > 0 ? S.sdbg[2] / S.sdbg[3] : 0.0, S.ebr[0], S.ebr[1]);
    if (!o.save_flop.empty() && o.mixk > 0) S.write_mix(o.save_flop + ".mix");
    if (!o.save_flop.empty()) {
      if (!o.save_unprojected.empty()) {
        if (o.save_unprojected == o.save_flop) throw std::runtime_error("use separate average and forecast files");
        S.save_flop(o.save_unprojected);
      }
      S.save_flop(o.save_flop);
      for (size_t gi = 0; gi < o.gammas.size(); ++gi) {
        char gb[32];
        std::snprintf(gb, sizeof gb, ".g%g", o.gammas[gi]);
        S.save_flop(o.save_flop + gb, static_cast<int>(gi));
      }
    }
    if (S.done > 0) S.display63();
    if (refine) refine_profile(S, refine, o.save_state);
    else if (!o.save_state.empty()) S.save_state(o.save_state);
    if (!o.save_regrets.empty()) S.save_regrets(o.save_regrets);
    if (!o.vec_out.empty()) S.write_vec(o.vec_out, o.vec_p);
    if (o.eval_every >= 0) report();
    else
      std::printf("{\"iter\": %d, \"solve_s\": %.3f, \"peak_rss_gb\": %.3f}\n", S.done, S.solve_s,
                  peak_rss_bytes() / 1e9);
    if (o.turn_baseline == 2)
      std::printf("{\"raw_sse\": %.10g, \"corrected_sse\": %.10g}\n", S.raw_error, S.corrected_error);
    if (!fixed_flop.empty()) {
      if (o.lock >= 0 || !with_ev || o.eval_every < 0 || o.avgp >= 0)
        throw std::runtime_error("fixed_flop needs an unlocked reference with both EVs");
      // Replace only one seat's flop at a time. The reference continuation
      // tables and the other seat's entire profile stay untouched.
      for (int p = 0; p < 2; ++p) {
        std::vector<float> original;
        for (size_t i = 0; i < G.nd.size(); ++i)
          if (S.SF[i] && G.nd[i].player == p)
            original.insert(original.end(), S.SF[i], S.SF[i] + G.nd[i].num_children * NS);
        S.load_flop(fixed_flop, p);
        const double fixed = S.root_value(p, 0, false);
        std::printf("{\"fixed_player\": %d, \"fixed_ev\": %.9f}\n", p, fixed);
        size_t off = 0;
        for (size_t i = 0; i < G.nd.size(); ++i)
          if (S.SF[i] && G.nd[i].player == p) {
            const size_t n = static_cast<size_t>(G.nd[i].num_children) * NS;
            std::copy_n(original.data() + off, n, S.SF[i]);
            off += n;
          }
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
