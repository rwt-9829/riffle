#include "solver.h"
#include "config.h"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "json.h"
#include "packed.h"

namespace nlhe {
namespace {

// Per-thread bump allocator for traversal temporaries.
class Arena {
 public:
  explicit Arena(size_t floats) : buf_(new float[floats + 16]), cap_(floats) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(buf_.get());
    data_ = reinterpret_cast<float*>((address + 63) & ~uintptr_t(63));
  }
  float* alloc(size_t n) {
    n = (n + 15) & ~size_t(15);
    if (top_ + n > cap_) throw std::runtime_error("arena exhausted");
    float* p = data_ + top_;
    top_ += n;
    return p;
  }
  size_t mark() const { return top_; }
  void reset(size_t m) { top_ = m; }

 private:
  std::unique_ptr<float[]> buf_;
  float* data_;
  size_t cap_, top_ = 0;
};

Arena& arena() {
  thread_local Arena a(size_t(1) << 23);  // 32 MiB of floats per thread
  return a;
}

struct Scope {
  size_t m;
  Scope() : m(arena().mark()) {}
  ~Scope() { arena().reset(m); }
};

}  // namespace

// engine-wp3 change 4: consecutive hands sharing their first card c add to cs[c] in a run; no hand of the run holds c
// as its second card (a hand's two cards differ), so the run's sum stays in a register and is stored at the run's end:
// every accumulator receives the same terms in the same order as the loop tot += r(h), cs[c0(h)] += r(h),
// cs[c1(h)] += r(h) over ascending h, without the store-to-load chain through cs[c] (hands are ordered by first card).
void card_masses(const std::array<uint8_t, 2>* hc, const float* r, int b, int e, double& tot, double* cs) {
  double t = tot;
  int h = b;
  while (h < e) {
    const int c = hc[h][0];
    double a = cs[c];
    do {
      const double x = r[h];
      t += x;
      a += x;
      cs[hc[h][1]] += x;
      ++h;
    } while (h < e && hc[h][0] == c);
    cs[c] = a;
  }
  tot = t;
}

namespace {
std::atomic<bool> g_mass_supports{true};
std::atomic<bool> g_allin1_packs{true};

// Equal high four exponent bits put nonnegative binary32 reaches on a
// grid spanning at most 24 + 15 bits (also in the subnormal band).
// Summing <=1326 hands adds at most 11 bits. Card removal within a band
// is therefore exact in binary64. Only combine nonnegative disjoint
// masses across bands, never subtract two rounded sums across scales.
struct BandedMass {
  static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == sizeof(uint32_t));
  static_assert(std::numeric_limits<double>::digits >= 50 && kNumHands <= 2048);
  struct Band { double total, card[kNumCards]; };
  Band data[16];
  unsigned active = 0;

  static unsigned band(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return (bits >> 27) & 15;
  }
  void add(int a, int b, float x) {
    if (x == 0) return;
    unsigned k = band(x);
    Band& d = data[k];
    if (!(active & (1u << k))) {
      d = {};
      active |= 1u << k;
    }
    d.total += x;
    d.card[a] += x;
    d.card[b] += x;
  }
  double compatible(int a, int b, float self = 0) const {
    double sum = 0;
    for (unsigned bits = active; bits; bits &= bits - 1) {
      const unsigned k = __builtin_ctz(bits);
      const Band& d = data[k];
      sum += d.total - d.card[a] - d.card[b] + (k == band(self) ? self : 0.f);
    }
    return sum;
  }
};

// Reach may alias an output. Read all reaches before writing any row,
// and consume the row's own add-back before overwriting that row.
template <class Cards, class Write>
void banded_rows(int n, const float* r, Cards cards, Write write) {
  BandedMass mass;
  for (int i = 0; i < n; ++i) mass.add(cards(i)[0], cards(i)[1], r[i]);
  for (int i = 0; i < n; ++i) write(i, mass.compatible(cards(i)[0], cards(i)[1], r[i]));
}

// Fixed action counts keep the reduction and probabilities in SIMD registers.
// The action summation order is identical to the generic implementation.
// Normalizations treat a total below FLT_MIN (a float32 subnormal) as zero, with the uniform fallback:
// with gamma-4 average discounting, a hand with vanishing reach can decay its accumulated weight into the
// subnormal range, where 1 / total overflows to inf and 0 * inf gives NaN (seen in a river label solve at
// 529 its). Normal totals are untouched: 1 / FLT_MIN is finite.
constexpr float kMinTotal = std::numeric_limits<float>::min();

template <int A, bool Positive>
void strategy_rows(const float* __restrict S, float* __restrict sigma, int n, int lo = 0, int hi = -1) {
  if (hi < 0) hi = n;
  const float uni = 1.0f / A;
#pragma omp simd
  for (int h = lo; h < hi; ++h) {
    float x[A], total = 0.0f;
    for (int a = 0; a < A; ++a) {
      x[a] = Positive ? std::max(S[static_cast<size_t>(a) * n + h], 0.0f)
                      : S[static_cast<size_t>(a) * n + h];
      total += x[a];
    }
    const bool pos = total >= kMinTotal;
    const float base = pos ? 0.0f : uni;
    const float inv = (1.0f / (pos ? total : 1.0f)) * (pos ? 1.0f : 0.0f);
    for (int a = 0; a < A; ++a) sigma[static_cast<size_t>(a) * n + h] = x[a] * inv + base;
  }
}

template <bool Positive>
bool small_strategy_rows(const float* S, float* sigma, int A, int n, int lo = 0, int hi = -1) {
  switch (A) {
    case 1: strategy_rows<1, Positive>(S, sigma, n, lo, hi); return true;
    case 2: strategy_rows<2, Positive>(S, sigma, n, lo, hi); return true;
    case 3: strategy_rows<3, Positive>(S, sigma, n, lo, hi); return true;
    case 4: strategy_rows<4, Positive>(S, sigma, n, lo, hi); return true;
    case 5: strategy_rows<5, Positive>(S, sigma, n, lo, hi); return true;
    default: return false;
  }
}

// Update all actions for a SIMD batch of hands while their values are hot.
// The new policy is reused by the opponent and by the next own traversal.
template <int A, bool Sum = true, bool WritePolicy = true>
void dcfr_update(float* __restrict R, float* __restrict S, float* __restrict policy,
                 const float* __restrict cv, const float* __restrict rp, float* __restrict out,
                 int n, float dp, float dn, float ds, int lo = 0, int hi = -1) {
  if (hi < 0) hi = n;
#pragma omp simd
  for (int h = lo; h < hi; ++h) {
    float value = 0.0f;
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      value += policy[i] * cv[i];
    }
    float x[A], total = 0.0f;
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      const float old = R[i];
      const float r = old * (old > 0 ? dp : dn) + (cv[i] - value);
      R[i] = r;
      if constexpr (Sum) S[i] = S[i] * ds + policy[i] * rp[h];
      if constexpr (WritePolicy) {
        x[a] = std::max(r, 0.0f);
        total += x[a];
      }
    }
    if constexpr (WritePolicy) {
      const float inv = total >= kMinTotal ? 1.0f / total : 0.0f;
      const float base = total >= kMinTotal ? 0.0f : 1.0f / A;
      for (int a = 0; a < A; ++a)
        policy[static_cast<size_t>(a) * n + h] = x[a] * inv + base;
    }
    out[h] = value;
  }
}

// Fused PCFR+ update: computes expected value, updates R/M/S, and refreshes cached policy = RM(R + M) in one pass.
template <int A, bool Sum = true>
void pcfr_update(float* __restrict R, float* __restrict M, float* __restrict S, float* __restrict policy,
                 const float* __restrict cv, const float* __restrict rp, float* __restrict out,
                 int n, float dp, float ds, int lo = 0, int hi = -1) {
  if (hi < 0) hi = n;
#pragma omp simd
  for (int h = lo; h < hi; ++h) {
    float value = 0.0f;
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      value += policy[i] * cv[i];
    }
    float x[A], total = 0.0f;
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      const float inst = cv[i] - value;
      const float r = std::max(R[i] * dp + inst, 0.0f);
      R[i] = r;
      M[i] = inst;
      if constexpr (Sum) S[i] = S[i] * ds + policy[i] * rp[h];
      x[a] = std::max(r + inst, 0.0f);
      total += x[a];
    }
    const float inv = total >= kMinTotal ? 1.0f / total : 0.0f;
    const float base = total >= kMinTotal ? 0.0f : 1.0f / A;
    for (int a = 0; a < A; ++a)
      policy[static_cast<size_t>(a) * n + h] = x[a] * inv + base;
    out[h] = value;
  }
}

// sigma[a][h] = max(R,0)/sum_a max(R,0), uniform where the sum is zero.
void regret_match(const float* R, float* sigma, int A, int n) {
  if (small_strategy_rows<true>(R, sigma, A, n)) return;
  Scope sc;
  float* tot = arena().alloc(n);
  float* base = arena().alloc(n);
  std::fill(tot, tot + n, 0.0f);
  for (int a = 0; a < A; ++a) {
    const float* r = R + static_cast<size_t>(a) * n;
    for (int h = 0; h < n; ++h) tot[h] += std::max(r[h], 0.0f);
  }
  const float uni = 1.0f / A;
  for (int h = 0; h < n; ++h) {
    const bool pos = tot[h] >= kMinTotal;
    base[h] = pos ? 0.0f : uni;
    tot[h] = pos ? 1.0f / tot[h] : 0.0f;
  }
  for (int a = 0; a < A; ++a) {
    const float* r = R + static_cast<size_t>(a) * n;
    float* s = sigma + static_cast<size_t>(a) * n;
    for (int h = 0; h < n; ++h) s[h] = std::max(r[h], 0.0f) * tot[h] + base[h];
  }
}

void average_strategy_rows(const float* S, float* sigma, int A, int n) {
  if (small_strategy_rows<false>(S, sigma, A, n)) return;
  Scope sc;
  float* tot = arena().alloc(n);
  float* base = arena().alloc(n);
  std::fill(tot, tot + n, 0.0f);
  for (int a = 0; a < A; ++a) {
    const float* x = S + static_cast<size_t>(a) * n;
    for (int h = 0; h < n; ++h) tot[h] += x[h];
  }
  const float uni = 1.0f / A;
  for (int h = 0; h < n; ++h) {
    const bool pos = tot[h] >= kMinTotal;
    base[h] = pos ? 0.0f : uni;
    tot[h] = pos ? 1.0f / tot[h] : 0.0f;
  }
  for (int a = 0; a < A; ++a) {
    const float* x = S + static_cast<size_t>(a) * n;
    float* s = sigma + static_cast<size_t>(a) * n;
    for (int h = 0; h < n; ++h) s[h] = x[h] * tot[h] + base[h];
  }
}

// Preserve the legacy kernels for the full-support case (including key off).
template <bool Positive>
void support_strategy(const float* S, float* out, int A, int n,
                      const std::vector<std::pair<int, int>>& spans) {
  if (spans.size() == 1 && spans[0].first == 0 && spans[0].second == n) {
    if constexpr (Positive) regret_match(S, out, A, n);
    else average_strategy_rows(S, out, A, n);
    return;
  }
  for (const auto& span : spans) {
    if (small_strategy_rows<Positive>(S, out, A, n, span.first, span.second)) continue;
    for (int h = span.first; h < span.second; ++h) {
      float total = 0;
      for (int a = 0; a < A; ++a) total += Positive ? std::max(S[a * n + h], 0.0f) : S[a * n + h];
      const float inv = total >= kMinTotal ? 1.0f / total : 0.0f;
      const float base = total >= kMinTotal ? 0.0f : 1.0f / A;
      for (int a = 0; a < A; ++a)
        out[a * n + h] = (Positive ? std::max(S[a * n + h], 0.0f) : S[a * n + h]) * inv + base;
    }
  }
}

bool any_reach(const float* x, int n) {
  // Root reaches are usually live, often in the first few hands.
  for (int h = 0; h < n; ++h) if (x[h] > 0) return true;
  return false;
}

}  // namespace

Solver::Solver(const Tree& tree, const std::array<std::vector<double>, 2>& ranges, SolverParams params)
    : Solver(tree, ranges, std::move(params), {}) {}

Solver::Solver(const Tree& tree, const std::array<std::vector<double>, 2>& ranges, SolverParams params,
               const std::vector<size_t>& river_rows)
    : tree_(tree), prm_(params) {
#if defined(__i386__) || defined(__x86_64__)
  if (prm_.compact && (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c") || !__builtin_cpu_supports("fma")))
    throw std::runtime_error("compact storage requires AVX2, F16C and FMA");
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) prm_.batch_showdown = false;
#endif
  const State& root = tree.root();
  root_board_ = root.board;
  const uint64_t bmask = card_mask(root_board_);
  if ((bmask & prm_.deck) != bmask) throw std::runtime_error("board card outside the deck");
  deck_n_ = __builtin_popcountll(prm_.deck);
  const auto& H = hands();
  std::vector<uint8_t> listed;  // SolverParams::hand_list as a 1326 mask (empty: no list)
  if (!prm_.hand_list.empty()) {
    listed.assign(kNumHands, 0);
    for (int h : prm_.hand_list) {
      if (h < 0 || h >= kNumHands) throw std::runtime_error("hand_list: hand id out of range");
      listed[h] = 1;
    }
  }
  if (prm_.hand_support) {
    if (root.street != kFlop || prm_.compact || prm_.algo != Algo::kDCFR ||
        prm_.keep_all_hands || !prm_.hand_list.empty())
      throw std::runtime_error("hand_support: flop DCFR, float storage and root-support hands only");
    for (const Node& nd : tree.nodes()) {
      if (nd.chance_depth > 1 || (nd.type == NodeType::kChance && nd.chance_depth != 0) ||
          (nd.type == NodeType::kShowdown && (!prm_.allin_matrix ||
             (nd.chance_depth == 1 && !prm_.allin_turn_matrix))))
        throw std::runtime_error("hand_support: flop-limited or turn-limited tree with matrix-backed showdowns only");
    }
  }
  for (int h = 0; h < kNumHands; ++h) {
    uint64_t m = (1ull << H.cards[h][0]) | (1ull << H.cards[h][1]);
    if ((m & bmask) || (m & ~prm_.deck)) continue;
    if (!listed.empty()) {
      if (!listed[h]) {
        if (ranges[0][h] > 0 || ranges[1][h] > 0)
          throw std::runtime_error("hand_list: a hand with positive reach is not listed");
        continue;
      }
    } else if (!prm_.keep_all_hands && ranges[0][h] <= 0 && ranges[1][h] <= 0) {
      continue;
    }
    hand_id_.push_back(h);
    hc_.push_back({static_cast<uint8_t>(H.cards[h][0]), static_cast<uint8_t>(H.cards[h][1])});
    range_[0].push_back(static_cast<float>(std::max(0.0, ranges[0][h])));
    range_[1].push_back(static_cast<float>(std::max(0.0, ranges[1][h])));
  }
  n_ = static_cast<int>(hand_id_.size());
  for (int q = 0; q < 2; ++q) {
    int begin = -1;
    for (int h = 0; h <= n_; ++h) {
      const bool live = h < n_ && (!prm_.hand_support || ranges[q][hand_id_[h]] > 0);
      if (live) {
        support_rows_[q].push_back(h);
        if (begin < 0) begin = h;
      } else if (begin >= 0) {
        support_spans_[q].push_back({begin, h});
        begin = -1;
      }
    }
  }
  mass_spans_build();
  if (n_ == 0) throw std::runtime_error("empty ranges");
  double maxpot = 0;
  for (const Node& nd : tree.nodes()) maxpot = std::max(maxpot, double(nd.pot));
  for (int p = 0; p < 2; ++p) {
    regret_bound_[p] = std::max(double(std::numeric_limits<float>::min()), maxpot * std::accumulate(range_[1-p].begin(), range_[1-p].end(), 0.0) / 32752.0);
    sum_bound_[p] = std::max(std::numeric_limits<float>::min(), *std::max_element(range_[p].begin(), range_[p].end()) / 32752.0f);
  }
  if (root.street == kPreflop)
    for (const Node& nd : tree.nodes())
      if (nd.type == NodeType::kShowdown || nd.type == NodeType::kChance)
        throw std::runtime_error("preflop runouts/chance are not supported yet (use depth-limited preflop trees)");
  for (const Node& nd : tree.nodes())
    if (nd.chance_depth > 2) throw std::runtime_error("at most two chance levels are supported");
  with_card_.assign(kNumCards, {});
  for (int i = 0; i < n_; ++i) {
    with_card_[hc_[i][0]].push_back(i);
    with_card_[hc_[i][1]].push_back(i);
  }
  for (int c = 0; c < kNumCards; ++c)
    if (!(bmask >> c & 1) && (prm_.deck >> c & 1)) cand_.push_back(c);
  // bench_r5/hybrid (research, opt-in): NLHE_CARD_SUBSET="c1,c2,..." (card indices) below a flop root deals turn and
  // river cards from the subset only; each hand's chance sums are rescaled to its number of unblocked subset cards.
  if (const char* sub = std::getenv("NLHE_CARD_SUBSET"); sub && *sub && root_board_.size() == 3) {
    uint64_t sm = 0;
    for (const char* q = sub; *q;) {
      char* e;
      long c = std::strtol(q, &e, 10);
      if (e == q) break;
      sm |= 1ull << c;
      q = *e ? e + 1 : e;
    }
    const int kfull = static_cast<int>(cand_.size());
    std::vector<int> keep;
    for (int c : cand_)
      if (sm >> c & 1) keep.push_back(c);
    if (keep.size() < 5) throw std::runtime_error("NLHE_CARD_SUBSET: at least 5 cards off the board");
    cand_ = keep;
    const int m = static_cast<int>(cand_.size());
    for (int l = 0; l < 2; ++l) sub_scale_[l].assign(n_, 1.0);
    for (int h = 0; h < n_; ++h) {
      const int b = int(sm >> hc_[h][0] & 1) + int(sm >> hc_[h][1] & 1);
      sub_scale_[0][h] = double(kfull - 2) / (m - b);
      sub_scale_[1][h] = double(kfull - 3) / (m - 1 - b);
    }
    sub_on_ = true;
  }
  K_ = static_cast<int>(cand_.size());
  init_suit_iso();
  if (const char* sp = std::getenv("NLHE_CARD_SAMPLE"); sp && *sp && root_board_.size() == 3) {
    int seed = 1;
    if (std::sscanf(sp, "%d,%d,%d", &samp_kt_, &samp_kr_, &seed) < 2 || samp_kt_ < 3 || samp_kr_ < 3 || samp_kt_ > K_ ||
        samp_kr_ > K_ - 1)
      throw std::runtime_error("NLHE_CARD_SAMPLE: Kt,Kr[,seed] with 3 <= Kt <= cards, 3 <= Kr < cards");
    samp_rng_ += 0x632BE59BD9B4E019ull * static_cast<uint64_t>(seed);
    samp_river_.assign(K_, 0);
    samp_tpos_.assign(1, K_);
    samp_rorder_.resize(K_);
    samp_rpos_.assign(K_, K_ - 1);
    if (const char* cv = std::getenv("NLHE_CARD_SAMPLE_CV")) samp_cv_ = std::atoi(cv);
    if (const char* until = std::getenv("NLHE_CARD_SAMPLE_UNTIL")) samp_until_ = std::max(0, std::atoi(until));
    if (const char* sp2 = std::getenv("NLHE_CARD_SAMPLE_PHASE2"); sp2 && *sp2) {
      if (std::sscanf(sp2, "%d,%d", &samp_kt2_, &samp_kr2_) != 2 || samp_kt2_ < 3 || samp_kr2_ < 3 ||
          samp_kt2_ > K_ || samp_kr2_ > K_ - 1)
        throw std::runtime_error("NLHE_CARD_SAMPLE_PHASE2: Kt2,Kr2 with 3 <= Kt2 <= cards, 3 <= Kr2 < cards");
    }
    if (samp_cv_ && prm_.threads > 1) throw std::runtime_error("NLHE_CARD_SAMPLE_CV needs threads = 1");
  }
  skip_avg_until_ = prm_.skip_avg_until;
  if (skip_avg_until_ <= 0) {
    if (const char* sa = std::getenv("NLHE_SKIP_AVG_UNTIL"); sa && *sa) skip_avg_until_ = std::max(0, std::atoi(sa));
  }

  // Final boards reachable from the root, indexed like decision-node slots.
  const int root_size = static_cast<int>(root_board_.size());
  int levels = 5 - root_size;
  if (root.street == kPreflop) levels = 0;  // preflop runouts not supported yet
  int nboards = levels == 0 ? 1 : levels == 1 ? K_ : K_ * K_;
  if (levels > 2) nboards = 0;
  // A flop root without a chance node (depth-limited at the flop: every flop-end line is a leaf) whose all-in
  // showdowns are all served by the all-in equity matrix (allin_matrix, below) reads no final board, so its K x K turn
  // + river boards (2,352 at the full deck: ~30 MB and a 1,081-hand eval7 + sort each) are not precomputed (the
  // depth-limited flop, flop_dl.h; 2026-10-08). Every other tree precomputes as before. boards_ is then empty:
  // final_boards() == 0 (nlhe_test flopdl).
  if (root_size == 3 && prm_.allin_matrix &&
      std::none_of(tree.nodes().begin(), tree.nodes().end(),
                   [](const Node& nd) { return nd.chance_depth > 0 || nd.type == NodeType::kChance; }))
    nboards = 0;
  // E2 (allin_turn_matrix): a flop root whose deepest nodes are at chance depth 1 (a turn subtree whose street ends are
  // leaves or all-in showdowns, A1's trees) reads no final board either when the per-card matrices serve its depth-1
  // showdowns and allin_matrix its depth-0 ones (nlhe_test e2).
  if (root_size == 3 && prm_.allin_matrix && prm_.allin_turn_matrix &&
      std::none_of(tree.nodes().begin(), tree.nodes().end(), [](const Node& nd) {
        return nd.chance_depth > 1 || (nd.chance_depth > 0 && nd.type == NodeType::kChance);
      }))
    nboards = 0;
  boards_.assign(nboards, {});
  if (root.street != kPreflop && levels <= 2) {
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads)
    for (int b = 0; b < nboards; ++b) {
      std::vector<int> cards = root_board_;
      if (levels >= 1) {
        int k1 = levels == 1 ? b : b / K_;
        cards.push_back(cand_[k1]);
        if (levels == 2) {
          int k2 = b % K_;
          if (k2 == k1) continue;
          cards.push_back(cand_[k2]);
        }
      }
      uint64_t m = card_mask(cards);
      std::vector<std::pair<uint32_t, uint16_t>> v;
      int seven[7];
      for (int i = 0; i < 5; ++i) seven[i] = cards[i];
      for (int i = 0; i < n_; ++i) {
        if ((m >> hc_[i][0] & 1) || (m >> hc_[i][1] & 1)) continue;
        seven[5] = hc_[i][0];
        seven[6] = hc_[i][1];
        v.push_back({eval7(seven, 7), static_cast<uint16_t>(i)});
      }
      std::sort(v.begin(), v.end());
      BoardEval& be = boards_[b];
      be.idx.resize(v.size());
      be.c0.resize(v.size());
      be.c1.resize(v.size());
      for (size_t i = 0; i < v.size(); ++i) {
        be.idx[i] = v[i].second;
        be.c0[i] = hc_[v[i].second][0];
        be.c1[i] = hc_[v[i].second][1];
        if (i == 0 || v[i].first != v[i - 1].first) be.group.push_back(static_cast<int>(i));
      }
      be.group.push_back(static_cast<int>(v.size()));
      for (int g = 0; g + 1 < static_cast<int>(be.group.size()); ++g) {
        be.group_card_offset.push_back(be.group_cards.size());
        bool seen[kNumCards] = {};
        for (int k = be.group[g]; k < be.group[g + 1]; ++k) seen[be.c0[k]] = seen[be.c1[k]] = true;
        for (int c = 0; c < kNumCards; ++c) if (seen[c]) be.group_cards.push_back(c);
      }
      be.group_card_offset.push_back(be.group_cards.size());
    }
  }

  if (prm_.compact && prm_.algo != Algo::kDCFR) throw std::runtime_error("compact storage requires DCFR");
  // Storage for decision nodes.
  base_.assign(tree.num_decision_nodes(), 0);
  stride_.assign(tree.num_decision_nodes(), 0);
  slot_stride_.assign(tree.num_decision_nodes(), 0);
  if (!river_rows.empty()) {
    if (root.street != kRiver || river_rows.size() != base_.size() || prm_.compact)
      throw std::runtime_error("invalid river evaluation layout");
    size_t total = 0;
    for (const Node& nd : tree.nodes()) if (nd.type == NodeType::kDecision) {
      const size_t i = nd.storage;
      base_[i] = river_rows[i] * n_;
      stride_[i] = static_cast<size_t>(nd.num_children) * n_;
      total = std::max(total, base_[i] + stride_[i]);
    }
    ssum_.assign(total, 0.0f);
    allin_slot_.assign(tree.nodes().size(), -1);
    prm_.batch_showdown = false;
    restored_iteration_ = 0;  // no regrets, never allow a training pass
    return;
  }
  size_t total = 0, total16 = 0, total0 = 0;
  if (const char* fe = std::getenv("NLHE_FAST"); fe && *fe && root_board_.size() == 3) {
    const int f = std::atoi(fe);
    fast_samp_sd_ = f & 1;
    fast_noavg_ = (f & 2) && prm_.algo == Algo::kDCFR;
  }
  has_leaf_sub_.assign(tree.nodes().size(), 0);
  for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
    const Node& nd = tree.node(i);
    if (nd.type != NodeType::kLeaf) continue;
    if (nd.chance_depth == 1 && root_size == 3) deep_leaves_ = true;
    for (int cur = i; cur >= 0 && !has_leaf_sub_[cur]; cur = tree.node(cur).parent)
      has_leaf_sub_[cur] = 1;
  }
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
      const Node& nd = tree.node(i);
      if (nd.type != NodeType::kDecision) continue;
      const bool keep_avg = nd.chance_depth == 0 || has_leaf_sub_[i];
      if (fast_noavg_ ? keep_avg != (pass == 0) : pass == 1) continue;
      size_t slots = nd.chance_depth == 0 ? 1 : nd.chance_depth == 1 ? K_ : size_t(K_) * K_;
      stride_[nd.storage] = static_cast<size_t>(nd.num_children) * n_;
      if (prm_.river_major && nd.chance_depth > 0 && root_size + nd.chance_depth == 5) continue;
      size_t& count = prm_.compact && root_size + nd.chance_depth == 5 && nd.chance_depth > 0 ? total16 : total;
      base_[nd.storage] = count;
      slot_stride_[nd.storage] = stride_[nd.storage];
      count += slots * stride_[nd.storage];
    }
    if (pass == 0) total0 = total;
  }
  if (prm_.river_major) {
    size_t river_stride = 0;
    size_t& count = prm_.compact ? total16 : total;
    for (const Node& nd : tree.nodes()) {
      if (nd.type != NodeType::kDecision || nd.chance_depth == 0 || root_size + nd.chance_depth != 5) continue;
      base_[nd.storage] = count + river_stride;
      river_stride += stride_[nd.storage];
    }
    const size_t slots = root_size == 4 ? K_ : size_t(K_) * K_;
    for (const Node& nd : tree.nodes())
      if (nd.type == NodeType::kDecision && nd.chance_depth > 0 && root_size + nd.chance_depth == 5)
        slot_stride_[nd.storage] = river_stride;
    count += slots * river_stride;
  }
  if (!fast_noavg_) total0 = total;
  if (prm_.algo == Algo::kDCFR || prm_.algo == Algo::kPCFRPlus) {
    const size_t policy_total = (prm_.algo == Algo::kPCFRPlus || deep_leaves_) ? total : total0;
    policy_.resize(policy_total);
    for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
      const Node& nd = tree.node(i);
      if (nd.type != NodeType::kDecision) continue;
      if (fast_noavg_ && !deep_leaves_ && nd.chance_depth > 0 && !has_leaf_sub_[i]) continue;
      if (prm_.compact && root_size + nd.chance_depth == 5 && nd.chance_depth > 0) continue;
      size_t slots = nd.chance_depth == 0 ? 1 : nd.chance_depth == 1 ? K_ : size_t(K_) * K_;
      for (size_t slot = 0; slot < slots; ++slot)
        std::fill_n(policy_.data() + base_[nd.storage] + slot * slot_stride_[nd.storage], stride_[nd.storage], 1.0f / nd.num_children);
    }
  }
  // First-touch the large independent tables on separate cores. This avoids
  // serial page-fault/zeroing work on the cold product path.
#pragma omp parallel sections num_threads(std::min(3, prm_.threads)) if (total16 >= (1u << 20) && !omp_in_parallel())
  {
#pragma omp section
    regret16_.assign(total16, 0);
#pragma omp section
    if (!fast_noavg_) ssum16_.assign(total16, 0);
#pragma omp section
    if (!fast_noavg_ && !prm_.recompute_river_policy) policy16_.assign(total16, 0);
  }
  if (total16) {
    scale_stride_ = levels == 1 ? K_ : K_ * K_;
    regret_scale_.assign(static_cast<size_t>(tree.num_decision_nodes()) * scale_stride_, 1.0f);
    if (!fast_noavg_) {
      // Empty sums need no range. In particular gamma=0 must not inherit a
      // scale of one that would round uniformly tiny first-update reaches away.
      sum_scale_.assign(regret_scale_.size(), 0.0f);
      sum_override_.resize(regret_scale_.size());
      for (const Node& nd : tree.nodes()) {
        if (prm_.recompute_river_policy) break;
        if (nd.type != NodeType::kDecision || !nd.chance_depth || root_size + nd.chance_depth != 5) continue;
        size_t slots = nd.chance_depth == 1 ? K_ : size_t(K_) * K_;
        for (size_t slot = 0; slot < slots; ++slot)
          std::fill_n(policy16_.data() + base_[nd.storage] + slot * slot_stride_[nd.storage], stride_[nd.storage], pack_probability(1.0f / nd.num_children));
      }
    }
  }
  regret_.assign(total, 0.0f);
  ssum_.assign(total0, 0.0f);
  if (prm_.algo != Algo::kDCFR) pred_.assign(total, 0.0f);
  leaf_slot_.assign(tree.nodes().size(), -1);
  for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
    const Node& nd = tree.node(i);
    if (nd.type != NodeType::kLeaf) continue;
    leaf_slot_[i] = static_cast<int>(leaf_nodes_.size());
    if (nd.chance_depth == 1 && root_size == 3) {
      // A1 (flop_expand.h): a turn-end leaf below a flop root, one item per turn card (cand_ order).
      deep_leaves_ = true;
      for (int k = 0; k < K_; ++k) {
        leaf_nodes_.push_back(i);
        leaf_card_.push_back(k);
      }
      continue;
    }
    if (nd.chance_depth != 0)
      throw std::runtime_error("leaves below chance nodes are supported at chance depth 1 below a flop root only");
    leaf_nodes_.push_back(i);
    leaf_card_.push_back(-1);
  }
  leaf_reach_[0].assign(leaf_nodes_.size() * n_, 0.0f);
  leaf_reach_[1].assign(leaf_nodes_.size() * n_, 0.0f);
  allin_slot_.assign(tree.nodes().size(), -1);
  if ((root_board_.size() == 4 || root_board_.size() == 3) && prm_.allin_matrix) {
    for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
      const Node& nd = tree.node(i);
      if (nd.type != NodeType::kShowdown || nd.chance_depth != 0) continue;
      allin_slot_[i] = static_cast<int>(allin_nodes_.size());
      allin_nodes_.push_back(i);
    }
    if (!allin_nodes_.empty()) {
      eqm_ = std::make_unique<EquityMatrix>(root_board_, prm_.deck, hand_id_, prm_.threads);
      for (int q = 0; q < 2; ++q) {
        allin_reach_[q].assign(allin_nodes_.size() * n_, 0.0f);
        allin_wr_[q].assign(allin_nodes_.size() * n_, 0.0f);
      }
    }
  }
  if (prm_.allin_turn_matrix && root_size == 3) {
    // E2: the chance-depth-1 all-in showdowns below a flop root, one matrix per turn card.
    allin1_slot_.assign(tree.nodes().size(), -1);
    for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
      const Node& nd = tree.node(i);
      if (nd.type != NodeType::kShowdown || nd.chance_depth != 1) continue;
      allin1_slot_[i] = static_cast<int>(allin1_nodes_.size());
      allin1_nodes_.push_back(i);
    }
    if (allin1_nodes_.empty()) {
      allin1_slot_.clear();
    } else {
      const size_t B = allin1_nodes_.size();
      eqm1_.resize(K_);
      allin1_loc_.resize(K_);
      allin1_rows_.resize(K_);
      allin1_off_.assign(K_ + 1, 0);
      std::vector<std::vector<int>> ids(K_);
      for (int k = 0; k < K_; ++k) {
        for (int h = 0; h < n_; ++h)
          if (hc_[h][0] != cand_[k] && hc_[h][1] != cand_[k]) {
            for (int q = 0; q < 2; ++q)
              if (!prm_.hand_support || ranges[q][hand_id_[h]] > 0) allin1_rows_[k][q].push_back(ids[k].size());
            allin1_loc_[k].push_back(h);
            ids[k].push_back(hand_id_[h]);
          }
        allin1_off_[k + 1] = allin1_off_[k] + B * ids[k].size();
      }
      // engine-wp3: the turn cards' matrices built concurrently, one card per task, each matrix's build serial inside
      // the task (threads 1: its parallel region would be nested). The entries are exact counts of runouts (multiples of
      // 1/2, EquityMatrix), the same whichever threads accumulate them, so each matrix is the threaded build's bit for
      // bit; a matrix's own thread count only steers its products' row blocks, which allin1_products runs inside its
      // parallel loop (serial) or with one thread, so threads 1 changes no product.
      std::exception_ptr err;
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads) if (prm_.threads > 1 && !omp_in_parallel())
      for (int k = 0; k < K_; ++k) {
        try {
          std::vector<int> board = root_board_;
          board.push_back(cand_[k]);
          eqm1_[k] = std::make_unique<EquityMatrix>(board, prm_.deck, ids[k], 1);
        } catch (...) {
#pragma omp critical(allin1_build_err)
          if (!err) err = std::current_exception();
        }
      }
      if (err) std::rethrow_exception(err);
      for (int q = 0; q < 2; ++q) {
        allin1_x_[q].assign(allin1_off_[K_], 0.0f);
        allin1_wr_[q].assign(allin1_off_[K_], 0.0f);
      }
      allin1_pack_build();
    }
  }
  river_slot_.assign(tree.nodes().size(), -1);
  if (root_board_.size() == 4 && prm_.threads > 1) {
    for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
      const Node& nd = tree.node(i);
      // Turn all-in runouts already handled by the equity matrix are excluded.
      if (nd.chance_depth == 0 &&
          (nd.type == NodeType::kChance || (nd.type == NodeType::kShowdown && allin_slot_[i] < 0))) {
        river_slot_[i] = river_nodes_.size();
        river_nodes_.push_back(i);
      }
    }
    const size_t count = river_nodes_.size() * n_;
    river_rp_.resize(count);
    river_ro_.resize(count);
    river_values_.resize(count);
    river_rows_.resize(count * K_);
  }
  // Local indices avoid clearing a whole-tree cache for each river job.
  batch_index_.assign(tree.nodes().size(), -1);
  batch_nodes_.resize(tree.nodes().size());
  batch_lanes_.resize(tree.nodes().size());
  for (int root = 0; root < static_cast<int>(tree.nodes().size()); ++root) {
    const Node& nd = tree.node(root);
    if (!prm_.batch_showdown || nd.type != NodeType::kDecision || root_size + nd.chance_depth != 5 ||
        nd.chance_depth == 0 || tree.node(nd.parent).type != NodeType::kChance) continue;
    auto& nodes = batch_nodes_[root];
    std::function<void(int)> visit = [&](int node) {
      batch_index_[node] = nodes.size();
      nodes.push_back(node);
      const Node& n = tree.node(node);
      for (int a = 0; a < n.num_children; ++a) visit(n.first_child + a);
    };
    visit(root);
    // Keep the depth-first fallback for unusually large betting abstractions.
    // This bounds the additional live arena storage of a forward river pass.
    if (static_cast<size_t>(n_) * nodes.size() * 6 > (size_t(1) << 22)) {
      nodes.clear();
      continue;
    }
    for (int p = 0; p < 2; ++p) {
      auto& lanes = batch_lanes_[root][p];
      lanes.resize(1);
      std::function<void(int, int)> reaches = [&](int node, int lane) {
        const Node& n = tree.node(node);
        if (n.type != NodeType::kDecision) { lanes[lane].push_back(node); return; }
        for (int a = 0; a < n.num_children; ++a) {
          int child_lane = lane;
          if (n.player != p) { child_lane = lanes.size(); lanes.emplace_back(); }
          reaches(n.first_child + a, child_lane);
        }
      };
      reaches(root, 0);
      lanes.erase(std::remove_if(lanes.begin(), lanes.end(), [](const auto& x) { return x.empty(); }), lanes.end());
      // Showdown first within each shared reach, then pack those lanes first.
      for (auto& lane : lanes)
        std::stable_partition(lane.begin(), lane.end(), [&](int n) { return tree.node(n).type == NodeType::kShowdown; });
      std::stable_partition(lanes.begin(), lanes.end(), [&](const auto& lane) { return tree.node(lane[0]).type == NodeType::kShowdown; });
    }
  }

}

// A river pass keeps the opponent policy fixed. Reach rows shared by several
// terminals are swept only once (e.g. a traverser's fold/call pair).
struct Solver::RiverBatch {
  struct Lane {
    const float* reach;
    const std::vector<int>* terminals;
    bool showdown = false;
  };
  std::vector<float*> reach, value;
  std::vector<float> max_reach;
  std::vector<Lane> lanes;
};

void Solver::river_batch(int node, const Deal& d, int p, const float* rp, const float* ro,
                         float* out, int evaluation) {
  Scope sc;
  // One batch object per thread, its vectors cleared and value-initialized again for each pass: the same contents as
  // a fresh RiverBatch without four heap allocations per river subtree (exact-speed E3, 2026-10-16). river_batch is
  // never re-entered on a thread (the passes below it run with this batch and never start another).
  thread_local RiverBatch batch;
  // E3's assumption, checked on every pass (engine-speed, 2026-10-16; exact-speed's review): a nested river_batch on
  // this thread would clear the batch the outer pass still reads, so it aborts instead.
  thread_local bool batch_busy = false;
  if (batch_busy) {
    std::fprintf(stderr, "Solver::river_batch re-entered on one thread (the reused batch would be overwritten)\n");
    std::abort();
  }
  struct BusyGuard {
    bool& b;
    explicit BusyGuard(bool& x) : b(x) { b = true; }
    ~BusyGuard() { b = false; }
  } busy_guard(batch_busy);
  const auto& nodes = batch_nodes_[node];
  batch.reach.clear();
  batch.value.clear();
  batch.max_reach.clear();
  batch.lanes.clear();
  batch.reach.resize(nodes.size());
  batch.value.resize(nodes.size());
  batch.max_reach.resize(nodes.size());
  batch.reach[0] = const_cast<float*>(ro);
  batch.max_reach[0] = any_reach(ro, n_);
  // Reach rows outlive the forward pass; decoded opponent policies do not.
  // Reserving the rows first lets each node reuse the same policy scratch.
  for (int i : nodes) {
    if (i != node && tree_.node(tree_.node(i).parent).player != p)
      batch.reach[batch_index_[i]] = arena().alloc(n_);
  }
  for (int i : nodes) {
    const Node& nd = tree_.node(i);
    const int j = batch_index_[i];
    float* reach = batch.reach[j];
    if (nd.type == NodeType::kDecision) {
      if (!evaluation && nd.player != p && batch.max_reach[j] > 0 && compact(d) && !nopol_node(i, d) && nd.num_children <= 5) {
        float* child[5];
        float maxima[5];
        for (int a = 0; a < nd.num_children; ++a) child[a] = batch.reach[batch_index_[nd.first_child + a]];
        const uint16_t* policy = policy16_.data() + offset(i, d);
        switch (nd.num_children) {
          case 1: packed_reaches<1>(policy, reach, child, maxima, n_); break;
          case 2: packed_reaches<2>(policy, reach, child, maxima, n_); break;
          case 3: packed_reaches<3>(policy, reach, child, maxima, n_); break;
          case 4: packed_reaches<4>(policy, reach, child, maxima, n_); break;
          case 5: packed_reaches<5>(policy, reach, child, maxima, n_); break;
        }
        for (int a = 0; a < nd.num_children; ++a) batch.max_reach[batch_index_[nd.first_child + a]] = maxima[a];
        continue;
      }
      Scope policy_scope;
      float* sigma = nullptr;
      if (nd.player != p && batch.max_reach[j] > 0) {
        if (evaluation) {
          sigma = arena().alloc(static_cast<size_t>(nd.num_children) * n_);
          if (noavg_node(i, d)) current_strategy(i, d, nd.player, sigma);
          else average_strategy_rows(ssum_at(i, d), sigma, nd.num_children, n_);
        } else if (prm_.algo == Algo::kDCFR || prm_.algo == Algo::kPCFRPlus) sigma = policy_at(i, d);
        else {
          sigma = arena().alloc(static_cast<size_t>(nd.num_children) * n_);
          current_strategy(i, d, nd.player, sigma);
        }
      }
      for (int a = 0; a < nd.num_children; ++a) {
        const int child = batch_index_[nd.first_child + a];
        batch.max_reach[child] = batch.max_reach[j];
        if (sigma && batch.max_reach[j] > 0) {
          float* r = batch.reach[child];
          const float* s = sigma + static_cast<size_t>(a) * n_;
          // Only the sign of the maximum matters. An OR of the per-hand
          // tests avoids a serial float max dependency across the whole row.
          int live = 0;
#pragma omp simd reduction(|:live)
          for (int h = 0; h < n_; ++h) { r[h] = reach[h] * s[h]; live |= r[h] > 0; }
          batch.reach[child] = r;
          batch.max_reach[child] = live;
        } else batch.reach[child] = reach;
      }
    }
  }
  float* zero = arena().alloc(n_);
  std::fill_n(zero, n_, 0.0f);
  batch.lanes.reserve(batch_lanes_[node][p].size());
  for (const auto& terminals : batch_lanes_[node][p]) {
    const int j = batch_index_[terminals[0]];
    const bool live = batch.max_reach[j] > 0;
    for (size_t t = 0; t < terminals.size(); ++t) {
      // The sweep copies each input lane before writing any terminal output.
      // Backward traversal uses cached liveness, never the opponent reach.
      // Keep the caller's input immutable; internal rows can hold one result.
      float* v = live ? (t == 0 && batch.reach[j] != ro ? batch.reach[j] : arena().alloc(n_)) : zero;
      batch.value[batch_index_[terminals[t]]] = v;
    }
    if (live) batch.lanes.push_back({batch.reach[j], &terminals, tree_.node(terminals[0]).type == NodeType::kShowdown});
  }
  int begin = 0;
  while (begin < static_cast<int>(batch.lanes.size())) {
    int count = 1;
    // Keep the shared reaches, using the scalar terminal sweep for banded removal.
    while (!banded_mass_ && count < 4 && begin + count < static_cast<int>(batch.lanes.size())) ++count;
    if (count == 1) {
      // A partially filled SIMD block is more expensive than the scalar
      // sweep for a lone reach, especially for fold-only lanes.
      const auto& lane = batch.lanes[begin];
      const auto& terminals = *lane.terminals;
      if (terminals.size() == 2 && tree_.node(terminals[0]).type == NodeType::kShowdown &&
          tree_.node(terminals[1]).type == NodeType::kFold) {
        const Node& sd = tree_.node(terminals[0]);
        const Node& fold = tree_.node(terminals[1]);
        const double u = fold.player == p ? -fold.added[p] : fold.pot - fold.added[p];
        showdown_value(board_id(d), lane.reach, batch.value[batch_index_[terminals[0]]], sd.pot,
                       sd.added[p], true, batch.value[batch_index_[terminals[1]]], u);
      } else {
        Scope single_scope;
        const float* reach = lane.reach;
        if (terminals.size() > 1) {
          float* copy = arena().alloc(n_);
          std::memcpy(copy, reach, n_ * sizeof(float));
          reach = copy;
        }
        for (int terminal : terminals) {
          const Node& nd = tree_.node(terminal);
          float* value = batch.value[batch_index_[terminal]];
          if (nd.type == NodeType::kShowdown)
            showdown_value(board_id(d), reach, value, nd.pot, nd.added[p], true);
          else fold_value(d, reach, value, nd.player == p ? -nd.added[p] : nd.pot - nd.added[p]);
        }
      }
    } else terminal_batch(d, p, batch, begin, count);
    begin += count;
  }
  if (evaluation) br(node, d, p, ro, out, evaluation == 1, &batch);
  else cfr(node, d, p, rp, ro, out, &batch);
}

NLHE_X86_TARGET("avx2,fma")
void Solver::terminal_batch(const Deal& d, int p, RiverBatch& batch, int begin, int count) {
  constexpr int L = 4;
  Scope sc;
  const BoardEval& be = boards_[board_id(d)];
  const int m = be.idx.size();
  float* rs = arena().alloc(static_cast<size_t>(m) * L);
  float* val = arena().alloc(static_cast<size_t>(m) * L);
  const float* rows[L];
  for (int l = 0; l < L; ++l) rows[l] = batch.lanes[begin + std::min(l, count - 1)].reach;
  // Four independent terminals occupy the four double-precision SIMD lanes.
  int h = 0;
  if constexpr (L == 4) {
    for (; h + 4 <= m; h += 4) {
      __m128 a = _mm_loadu_ps(rows[0] + h), b = _mm_loadu_ps(rows[1] + h);
      __m128 c = _mm_loadu_ps(rows[2] + h), e = _mm_loadu_ps(rows[3] + h);
      _MM_TRANSPOSE4_PS(a, b, c, e);
      _mm_store_ps(rs + h * L, a); _mm_store_ps(rs + (h + 1) * L, b);
      _mm_store_ps(rs + (h + 2) * L, c); _mm_store_ps(rs + (h + 3) * L, e);
    }
  }
  for (; h < m; ++h)
    for (int l = 0; l < L; ++l) rs[h * L + l] = rows[l][h];
  __m256d tot = _mm256_setzero_pd();
  __m256d cs[kNumCards], gcs[kNumCards];
  for (int c = 0; c < kNumCards; ++c) cs[c] = gcs[c] = _mm256_setzero_pd();
  if (batch.lanes[begin].showdown) {
    for (int g = 0; g + 1 < static_cast<int>(be.group.size()); ++g) {
      const int b = be.group[g], e = be.group[g + 1];
      if (e - b == 1) {
        const int c0 = be.c0[b], c1 = be.c1[b];
        _mm_store_ps(val + b * L, _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_sub_pd(tot, cs[c0]), cs[c1])));
        const __m128 reach = _mm_load_ps(rs + b * L);
        if (_mm_testz_si128(_mm_castps_si128(reach), _mm_castps_si128(reach))) continue;
        const __m256d r = _mm256_cvtps_pd(reach);
        tot = _mm256_add_pd(tot, r);
        cs[c0] = _mm256_add_pd(cs[c0], r); cs[c1] = _mm256_add_pd(cs[c1], r);
        continue;
      }
      __m256d gsum = _mm256_setzero_pd();
      for (int k = b; k < e; ++k) {
        const int c0 = be.c0[k], c1 = be.c1[k];
        const __m128 reach = _mm_load_ps(rs + k * L);
        if (_mm_testz_si128(_mm_castps_si128(reach), _mm_castps_si128(reach))) continue;
        const __m256d r = _mm256_cvtps_pd(reach);
        gsum = _mm256_add_pd(gsum, r);
        gcs[c0] = _mm256_add_pd(gcs[c0], r); gcs[c1] = _mm256_add_pd(gcs[c1], r);
      }
      if (_mm256_testz_si256(_mm256_castpd_si256(gsum), _mm256_castpd_si256(gsum))) {
        for (int k = b; k < e; ++k)
          _mm_store_ps(val + k * L, _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_sub_pd(tot, cs[be.c0[k]]), cs[be.c1[k]])));
        continue;
      }
      for (int k = b; k < e; ++k) {
        const int c0 = be.c0[k], c1 = be.c1[k];
        const __m128 win = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_sub_pd(tot, cs[c0]), cs[c1]));
        const __m256d r = _mm256_cvtps_pd(_mm_load_ps(rs + k * L));
        const __m256d mass = _mm256_add_pd(_mm256_sub_pd(_mm256_sub_pd(gsum, gcs[c0]), gcs[c1]), r);
        const __m128 tie = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_set1_pd(0.5), mass));
        _mm_store_ps(val + k * L, _mm_add_ps(win, tie));
      }
      for (int j = be.group_card_offset[g]; j < be.group_card_offset[g + 1]; ++j) {
        const int c = be.group_cards[j];
        cs[c] = _mm256_add_pd(cs[c], gcs[c]); gcs[c] = _mm256_setzero_pd();
      }
      tot = _mm256_add_pd(tot, gsum);
    }
  } else {
    for (int k = 0; k < m; ++k) {
      const int c0 = be.c0[k], c1 = be.c1[k];
      const __m128 reach = _mm_load_ps(rs + k * L);
      if (_mm_testz_si128(_mm_castps_si128(reach), _mm_castps_si128(reach))) continue;
      const __m256d r = _mm256_cvtps_pd(reach);
      tot = _mm256_add_pd(tot, r);
      cs[c0] = _mm256_add_pd(cs[c0], r); cs[c1] = _mm256_add_pd(cs[c1], r);
    }
  }
  // Apply chip utilities while the four reach lanes are still in registers,
  // then transpose four hands directly into the backward pass's terminal rows.
  // Usually each reach has one showdown plus its sibling fold. The loop also
  // handles arbitrary numbers of terminals sharing a reach.
  size_t rounds = 0;
  for (int l = 0; l < count; ++l) rounds = std::max(rounds, batch.lanes[begin + l].terminals->size());
  float* dummy = arena().alloc(n_);
  // Most shared reaches have a showdown and a sibling fold. Compute the
  // compatible mass once for both payoffs, keeping the original double
  // arithmetic and the two float roundings of the winning mass.
  struct Payoff {
    __m256d pot, added, fu, mask;
    float* dst[L];
    bool all_show = true, all_fold = true;
  };
  auto describe = [&](size_t round) {
    Payoff f;
    alignas(32) double pots[L] = {}, adds[L] = {}, fold_u[L] = {};
    alignas(32) int64_t is_show[L] = {};
    for (int l = 0; l < L; ++l) {
      f.dst[l] = dummy;
      if (l >= count || round >= batch.lanes[begin + l].terminals->size()) continue;
      const int node = (*batch.lanes[begin + l].terminals)[round];
      const Node& nd = tree_.node(node);
      f.dst[l] = batch.value[batch_index_[node]];
      if (nd.type == NodeType::kShowdown) {
        pots[l] = nd.pot; adds[l] = nd.added[p]; is_show[l] = -1; f.all_fold = false;
      } else {
        fold_u[l] = nd.player == p ? -nd.added[p] : nd.pot - nd.added[p]; f.all_show = false;
      }
    }
    f.pot = _mm256_load_pd(pots); f.added = _mm256_load_pd(adds); f.fu = _mm256_load_pd(fold_u);
    f.mask = _mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i*>(is_show)));
    return f;
  };
  auto payoff = [] (const Payoff& f, __m256d mass, __m256d win) {
    if (f.all_fold) return _mm256_cvtpd_ps(_mm256_mul_pd(f.fu, mass));
    const __m256d show = _mm256_fmsub_pd(f.pot, win, _mm256_mul_pd(f.added, mass));
    if (f.all_show) return _mm256_cvtpd_ps(show);
    return _mm256_cvtpd_ps(_mm256_blendv_pd(_mm256_mul_pd(f.fu, mass), show, f.mask));
  };
  // Bound live descriptors/register pressure for larger, custom trees.
  for (size_t round = 0; round < rounds; round += 2) {
    Payoff f[2] = {describe(round), describe(round + 1)};
    const int nr = std::min(size_t(2), rounds - round);
    int k = 0;
    for (; k + 4 <= m; k += 4) {
      __m256d mass[4], win[4];
      for (int j = 0; j < 4; ++j) {
        const int h = k + j;
        const __m256d r = _mm256_cvtps_pd(_mm_load_ps(rs + h * L));
        mass[j] = _mm256_add_pd(_mm256_sub_pd(_mm256_sub_pd(tot, cs[be.c0[h]]), cs[be.c1[h]]), r);
        win[j] = batch.lanes[begin].showdown ? _mm256_cvtps_pd(_mm_load_ps(val + h * L)) : _mm256_setzero_pd();
      }
      for (int q = 0; q < nr; ++q) {
        __m128 a = payoff(f[q], mass[0], win[0]), b = payoff(f[q], mass[1], win[1]);
        __m128 c = payoff(f[q], mass[2], win[2]), e = payoff(f[q], mass[3], win[3]);
        _MM_TRANSPOSE4_PS(a, b, c, e);
        _mm_storeu_ps(f[q].dst[0] + k, a); _mm_storeu_ps(f[q].dst[1] + k, b);
        _mm_storeu_ps(f[q].dst[2] + k, c); _mm_storeu_ps(f[q].dst[3] + k, e);
      }
    }
    for (; k < m; ++k) {
      const __m256d r = _mm256_cvtps_pd(_mm_load_ps(rs + k * L));
      const __m256d mass = _mm256_add_pd(_mm256_sub_pd(_mm256_sub_pd(tot, cs[be.c0[k]]), cs[be.c1[k]]), r);
      const __m256d win = batch.lanes[begin].showdown ? _mm256_cvtps_pd(_mm_load_ps(val + k * L)) : _mm256_setzero_pd();
      for (int q = 0; q < nr; ++q) {
        alignas(16) float x[L];
        _mm_store_ps(x, payoff(f[q], mass, win));
        for (int l = 0; l < count; ++l) f[q].dst[l][k] = x[l];
      }
    }
    for (int q = 0; q < nr; ++q)
      for (int l = 0; l < count; ++l) std::fill(f[q].dst[l] + m, f[q].dst[l] + n_, 0.0f);
  }
}

size_t Solver::storage_bytes() const {
  size_t count = (regret_.size() + ssum_.size() + pred_.size() + policy_.size()) * sizeof(float)
               + (regret16_.size() + ssum16_.size() + policy16_.size()) * sizeof(uint16_t);
  for (const auto& imported : sum_override_) if (imported) count += imported->size() * sizeof(float);
  return count;
}

namespace {
// memcpy in 1-MiB blocks over the solver's threads (outside a parallel region): the product's snapshot copies are tens
// to hundreds of MiB.
void parallel_copy(void* dst, const void* src, size_t bytes, int threads) {
  constexpr size_t kBlock = size_t(1) << 20;
  const long blocks = static_cast<long>((bytes + kBlock - 1) / kBlock);
  const bool par = threads > 1 && blocks > 1 && !omp_in_parallel();
#pragma omp parallel for schedule(static) num_threads(threads) if (par)
  for (long b = 0; b < blocks; ++b) {
    const size_t at = static_cast<size_t>(b) * kBlock;
    std::memcpy(static_cast<char*>(dst) + at, static_cast<const char*>(src) + at, std::min(kBlock, bytes - at));
  }
}
}  // namespace

void Solver::save_average(AverageSnapshot* s) const {
  s->iteration = average_iteration();
  s->ssum.resize(ssum_.size());
  s->ssum16.resize(ssum16_.size());
  parallel_copy(s->ssum.data(), ssum_.data(), ssum_.size() * sizeof(float), prm_.threads);
  parallel_copy(s->ssum16.data(), ssum16_.data(), ssum16_.size() * sizeof(uint16_t), prm_.threads);
  s->sum_scale = sum_scale_;
  s->overrides.clear();
  for (size_t i = 0; i < sum_override_.size(); ++i)
    if (sum_override_[i]) s->overrides.emplace_back(i, *sum_override_[i]);
}

void Solver::restore_average(const AverageSnapshot& s) {
  if (shadow_swapped_ >= 0) throw std::runtime_error("restore_average while a shadow average is swapped in (swap_shadow)");
  if (s.iteration < 0) throw std::runtime_error("restore_average: an empty snapshot");
  if (s.ssum.size() != ssum_.size() || s.ssum16.size() != ssum16_.size() || s.sum_scale.size() != sum_scale_.size())
    throw std::runtime_error("restore_average: the snapshot is another solver's");
  parallel_copy(ssum_.data(), s.ssum.data(), ssum_.size() * sizeof(float), prm_.threads);
  parallel_copy(ssum16_.data(), s.ssum16.data(), ssum16_.size() * sizeof(uint16_t), prm_.threads);
  sum_scale_ = s.sum_scale;
  for (auto& o : sum_override_) o.reset();
  for (const auto& o : s.overrides) sum_override_[o.first] = std::make_unique<FloatBuffer>(o.second);
  restored_iteration_ = s.iteration == t_ ? -1 : s.iteration;
}

void Solver::allin_value(int node, int p, const float* ro, float* out) const {
  const Node& nd = tree_.node(node);
  const int si = allin_slot_[node];
  const float* wr = allin_wr_[p].data() + static_cast<size_t>(si) * n_;
  const double pot = nd.pot, added = nd.added[p], k = pot / eqm_->rivers_per_pair();
  if (banded_mass_) {
    // EquityMatrix already stores a literal zero for every conflicting pair.
    banded_rows(n_, ro, [&](int h) { return hc_[h]; }, [&](int h, double mass) {
      out[h] = static_cast<float>(p == 0 ? k * wr[h] - added * mass : (pot - added) * mass - k * wr[h]);
    });
    return;
  }
  double tot = 0, cs[kNumCards] = {0};
  for (const auto& span : mass_spans_[1-p]) card_masses(hc_.data(), ro, span.first, span.second, tot, cs);
  for (const auto& span : support_spans_[p])
    for (int h = span.first; h < span.second; ++h) {
      const double compat = tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
      out[h] = static_cast<float>(p == 0 ? k * wr[h] - added * compat : (pot - added) * compat - k * wr[h]);
    }
}

// E2: allin_value at a chance-depth-1 showdown below turn card d.k[0], from that card's matrix. ro is the traversal's
// opponent reach below the deal (zero on the hands holding the card); those hands get 0, as in the runout sweep.
void Solver::allin1_value(int node, const Deal& d, int p, const float* ro, float* out) const {
  const Node& nd = tree_.node(node);
  const int k = d.k[0];
  const EquityMatrix& W = *eqm1_[k];
  const int nk = W.n();
  const int* loc = allin1_loc_[k].data();
  const float* wr = allin1_wr_[p].data() + allin1_off_[k] + static_cast<size_t>(allin1_slot_[node]) * nk;
  const double pot = nd.pot, added = nd.added[p], kk = pot / W.rivers_per_pair();
  double tot = 0, cs[kNumCards] = {0};
  for (const auto& span : mass_spans_[1-p]) card_masses(hc_.data(), ro, span.first, span.second, tot, cs);
  std::fill(out, out + n_, 0.0f);
  for (int t : allin1_rows_[k][p]) {
    const int h = loc[t];
    const double compat = tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
    out[h] = static_cast<float>(p == 0 ? kk * wr[t] - added * compat : (pot - added) * compat - kk * wr[t]);
  }
}

// E2: the per-card products for the traverser (both players' for an evaluation, traverser < 0), after forward() has
// gathered the reaches. One card per task; each product runs serially inside the region (matvec_batch threads only
// outside one), with the same per-output arithmetic as a threaded product.
void Solver::allin1_products(int traverser) {
  const int B = static_cast<int>(allin1_nodes_.size());
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads) if (prm_.threads > 1 && !omp_in_parallel())
  for (int k = 0; k < K_; ++k) {
    if (iso_on_ && !iso_turn_is_canon_[k]) continue;
    if (samp_active_ && !(samp_turn_ >> k & 1)) continue;
    const size_t off = allin1_off_[k];
    for (int q = 0; q < 2; ++q) {
      if (traverser >= 0 && traverser != q) continue;
      const auto& rows = allin1_rows_[k][q];
      const int empty = 0;
      const int* ptr = rows.empty() ? &empty : rows.data();
      const float* x = allin1_x_[1-q].data() + off;
      float* out = allin1_wr_[q].data() + off;
      if (const EquityPack* pk = allin1_pack_.empty() ? nullptr : allin1_pack_[k][q].get()) {
        // engine-wp3 change 5: the packed product when every vector is zero outside the opponent's root support
        // (always, as the reaches there are zero; checked, else the full product below).
        const int nk = eqm1_[k]->n();
        bool zero = true;
        for (int b = 0; b < B && zero; ++b)
          for (int j : allin1_zero_[k][q]) zero &= x[static_cast<size_t>(b) * nk + j] == 0.0f;
        if (zero) {
          if (q == 0) pk->apply_rows(x, out, B, prm_.threads);
          else pk->apply_t_rows(x, out, B, prm_.threads);
          continue;
        }
      }
      if (rows.size() == static_cast<size_t>(eqm1_[k]->n())) {
        if (q == 0) eqm1_[k]->apply(x, out, B); else eqm1_[k]->apply_t(x, out, B);
      } else {
        if (q == 0) eqm1_[k]->apply_rows(x, out, B, ptr, rows.size());
        else eqm1_[k]->apply_t_rows(x, out, B, ptr, rows.size());
      }
    }
  }
}

void Solver::allin1_pack_build() {
  allin1_pack_.clear();
  allin1_zero_.clear();
  if (allin1_nodes_.empty() || !EquityPack::tile_products() || !g_allin1_packs.load()) return;
  allin1_pack_.resize(K_);
  allin1_zero_.resize(K_);
  for (int k = 0; k < K_; ++k) {
    const EquityMatrix& W = *eqm1_[k];
    const std::vector<int>& loc = allin1_loc_[k];
    for (int q = 0; q < 2; ++q) {
      std::vector<int> cols, zero;
      for (size_t t = 0; t < loc.size(); ++t)
        (range_[1 - q][loc[t]] != 0.0f ? cols : zero).push_back(static_cast<int>(t));
      // The packed width (EquityPack's layout): the longest lane's columns below n & ~7, times 8, plus the tail's.
      const int jt = W.n() & ~7;
      int lane[8] = {0}, tail = 0;
      for (int j : cols) ++(j < jt ? lane[j & 7] : tail);
      const long np = 8L * *std::max_element(lane, lane + 8) + tail;
      if (5 * np > 4L * W.n()) continue;  // saves less than a fifth of the columns: the full product
      const auto entry = [&W](int i, int j) { return W.entry(i, j); };
      allin1_pack_[k][q] = std::make_unique<EquityPack>(W.n(), allin1_rows_[k][q], cols, entry,
                                                        q == 0 ? EquityPack::kW : EquityPack::kWt);
      allin1_zero_[k][q] = std::move(zero);
    }
  }
}

size_t Solver::allin_turn_bytes() const {
  size_t b = 0;
  for (const auto& w : eqm1_) b += 2 * static_cast<size_t>(w->n()) * w->n() * sizeof(float);
  for (int q = 0; q < 2; ++q) b += (allin1_x_[q].size() + allin1_wr_[q].size()) * sizeof(float);
  return b;
}


// Regrets above the river are unchanged until their children return. Thus
// these reaches are exactly the ones the ordinary depth-first pass would use.
void Solver::collect_rivers(int node, int p, const float* rp, const float* ro, bool average) {
  const int slot = river_slot_[node];
  if (slot >= 0) {
    std::memcpy(river_rp_.data() + static_cast<size_t>(slot) * n_, rp, n_ * sizeof(float));
    std::memcpy(river_ro_.data() + static_cast<size_t>(slot) * n_, ro, n_ * sizeof(float));
    return;
  }
  const Node& nd = tree_.node(node);
  if (nd.type != NodeType::kDecision) return;
  if (!average && !update_average_ && nd.player == p) {
    for (int a = 0; a < nd.num_children; ++a) collect_rivers(nd.first_child + a, p, rp, ro, false);
    return;
  }
  Scope sc;
  float* sigma = arena().alloc(static_cast<size_t>(nd.num_children) * n_);
  float* reach = arena().alloc(n_);
  if (average) average_rows(node, Deal{}, sigma);
  else current_rows(node, Deal{}, sigma);
  const float* actor = nd.player == p ? rp : ro;
  for (int a = 0; a < nd.num_children; ++a) {
    const float* s = sigma + static_cast<size_t>(a) * n_;
    for (int h = 0; h < n_; ++h) reach[h] = actor[h] * s[h];
    if (nd.player == p) collect_rivers(nd.first_child + a, p, reach, ro, average);
    else collect_rivers(nd.first_child + a, p, rp, reach, average);
  }
}

void Solver::solve_rivers(int p, int evaluation) {
  collect_rivers(0, p, range_[p].data(), range_[1 - p].data(), evaluation != 0);
  const int rivers = river_nodes_.size(), jobs = rivers * K_;
  // Match the large tables' layout when assigning independent river jobs.
  // Adjacent workers visit different subtrees instead of neighbouring
  // runouts of one subtree (whose compact scales share cache lines).
  // Keep fine-grained jobs for load balance and the original reduction order.
#pragma omp parallel num_threads(prm_.threads)
  {
#pragma omp for schedule(dynamic)
    for (int job = 0; job < jobs; ++job) {
      Scope sc;
      const int slot = prm_.river_major ? job % rivers : job / K_;
      const int k = prm_.river_major ? job / rivers : job % K_;
      const Node& nd = tree_.node(river_nodes_[slot]);
      const size_t offset = static_cast<size_t>(slot) * n_;
      float* rp = arena().alloc(n_);
      float* ro = arena().alloc(n_);
      Deal d;
      d.depth = 1;
      d.k[0] = k;
      deal_reach(d, river_rp_.data() + offset, rp);
      deal_reach(d, river_ro_.data() + offset, ro);
      float* row = arena().alloc(n_);
      if (!any_reach(ro, n_)) {
        if (nd.type == NodeType::kChance && !evaluation) accumulate(nd.first_child, d, p, rp);
        std::fill(row, row + n_, 0.0f);
      } else if (nd.type == NodeType::kChance) {
        if (evaluation) br(nd.first_child, d, p, ro, row, evaluation == 1);
        else cfr(nd.first_child, d, p, rp, ro, row);
      } else {
        showdown_value(k, ro, row, nd.pot, nd.added[p], true);
      }
      undo_order(d, row, river_rows_.data() + (static_cast<size_t>(slot) * K_ + k) * n_);
    }
    const double scale = 1.0 / (deck_n_ - 8);
#pragma omp for schedule(static)
    for (size_t slot = 0; slot < river_nodes_.size(); ++slot) {
      const float* rows = river_rows_.data() + slot * K_ * n_;
      float* out = river_values_.data() + slot * n_;
      alignas(64) double sum[kNumHands] = {};
      for (int k = 0; k < K_; ++k) {
        const float* row = rows + static_cast<size_t>(k) * n_;
#pragma omp simd
        for (int h = 0; h < n_; ++h) sum[h] += row[h];
      }
#pragma omp simd
      for (int h = 0; h < n_; ++h) out[h] = static_cast<float>(sum[h] * scale);
    }
  }
}

void Solver::refresh_policy(int node, const Deal& d) {
  if (nopol_node(node, d)) return;
  float* policy = policy_at(node, d);
  support_strategy<true>(regret_at(node, d), policy, tree_.node(node).num_children, n_,
                         support_spans_[tree_.node(node).player]);
  if (compact(d)) pack_probabilities(policy, policy16_.data() + offset(node, d), tree_.node(node).num_children * n_);
}

float* Solver::regret_at(int node, const Deal& d) {
  if (!compact(d)) return regret_.data() + offset(node, d);
  const int count = tree_.node(node).num_children * n_;
  float* out = arena().alloc(count);
  unpack_rows(regret16_.data() + offset(node, d), out, count, regret_scale_[scale_slot(node, d)]);
  return out;
}
float* Solver::ssum_at(int node, const Deal& d) const {
  if (!compact(d)) return const_cast<float*>(ssum_.data()) + offset(node, d);
  const auto& imported = sum_override_[scale_slot(node, d)];
  if (imported) return imported->data();
  const int count = tree_.node(node).num_children * n_;
  float* out = arena().alloc(count);
  unpack_rows(ssum16_.data() + offset(node, d), out, count, sum_scale_[scale_slot(node, d)]);
  return out;
}
float* Solver::policy_at(int node, const Deal& d) {
  if (nopol_node(node, d)) {  // bench_r6/fastexact: no stored policy below the flop, regret matching on the fly
    const int A = tree_.node(node).num_children;
    float* out = arena().alloc(static_cast<size_t>(A) * n_);
    if (prm_.hand_support) std::fill_n(out, static_cast<size_t>(A) * n_, 0.0f);
    support_strategy<true>(regret_at(node, d), out, A, n_, support_spans_[tree_.node(node).player]);
    return out;
  }
  if (!compact(d)) return policy_.data() + offset(node, d);
  const int A = tree_.node(node).num_children, count = A * n_;
  float* out = arena().alloc(count);
  const uint16_t* packed = policy16_.data() + offset(node, d);
  switch (A) {
    case 1: unpack_policy<1>(packed, out, n_); return out;
    case 2: unpack_policy<2>(packed, out, n_); return out;
    case 3: unpack_policy<3>(packed, out, n_); return out;
    case 4: unpack_policy<4>(packed, out, n_); return out;
    case 5: unpack_policy<5>(packed, out, n_); return out;
  }
  unpack_probabilities(packed, out, count);
  // Rounded probabilities still describe a normalized behavioral strategy.
  float* normalized = arena().alloc(count);
  average_strategy_rows(out, normalized, A, n_);
  return normalized;
}
void Solver::save_sum(int node, const Deal& d, const float* s) {
  if (!compact(d)) return;
  const int count = tree_.node(node).num_children * n_;
  const float scale = packed_scale(s, count);
  sum_scale_[scale_slot(node, d)] = scale;
  pack_rows(s, ssum16_.data() + offset(node, d), count, 1.0f / scale);
  sum_override_[scale_slot(node, d)].reset();
}
void Solver::save_state(int node, const Deal& d, const float* r, const float* s, const float* policy) {
  if (!compact(d)) return;
  const int count = tree_.node(node).num_children * n_;
  const float scale = packed_scale(r, count);
  regret_scale_[scale_slot(node, d)] = scale;
  pack_rows(r, regret16_.data() + offset(node, d), count, 1.0f / scale);
  if (noavg_node(node, d)) return;
  if (update_average_) save_sum(node, d, s);
  else sum_override_[scale_slot(node, d)].reset();
  if (policy && !nopol_node(node, d)) pack_probabilities(policy, policy16_.data() + offset(node, d), count);
}

float Solver::strategy_scale(int q) const {
  if (prm_.algo != Algo::kPDCFRPlus) return 1.0f;
  if (k_[q] == 0) return prm_.alpha == 0 ? 0.5f : 0.0f;
  const double x = std::pow(static_cast<double>(k_[q]), prm_.alpha);
  return static_cast<float>(x / (x + 1));
}

// Current strategy of player q at a decision node (regret matching on the
// possibly discounted and predicted regrets).
void Solver::current_strategy(int node, const Deal& d, int q, float* sigma) {
  const int A = tree_.node(node).num_children, n = n_;
  if (prm_.algo == Algo::kDCFR || prm_.algo == Algo::kPCFRPlus) {
    std::memcpy(sigma, policy_at(node, d), static_cast<size_t>(A) * n * sizeof(float));
    return;
  }
  Scope sc;
  float* R = regret_at(node, d);
  const float* M = pred_at(node, d);
  float* x = arena().alloc(static_cast<size_t>(A) * n);
  const float sc_q = strategy_scale(q);
  for (size_t i = 0; i < static_cast<size_t>(A) * n; ++i) x[i] = R[i] * sc_q + M[i];
  regret_match(x, sigma, A, n);
}

// River decision tables and traversal vectors share strength order. The
// public/local hand order is restored only when crossing a chance boundary.
void Solver::deal_reach(const Deal& d, const float* src, float* dst) const {
  if (sorted_hands(d)) {
    const auto& idx = boards_[board_id(d)].idx;
    for (size_t k = 0; k < idx.size(); ++k) dst[k] = src[idx[k]];
    std::fill(dst + idx.size(), dst + n_, 0.0f);
  } else {
    std::memcpy(dst, src, n_ * sizeof(float));
    for (int h : with_card_[cand_[d.k[d.depth - 1]]]) dst[h] = 0.0f;
  }
}

void Solver::undo_order(const Deal& d, const float* src, float* dst) const {
  std::fill(dst, dst + n_, 0.0f);
  const auto& idx = boards_[board_id(d)].idx;
  for (size_t k = 0; k < idx.size(); ++k) dst[idx[k]] = src[k];
}

int Solver::cand_index(int card) const {
  auto it = std::find(cand_.begin(), cand_.end(), card);
  if (it == cand_.end()) throw std::runtime_error("dealt card not available: " + card_str(card));
  return static_cast<int>(it - cand_.begin());
}

bool Solver::deal_blocks(const Deal& d, int h) const {
  for (int i = 0; i < d.depth; ++i) {
    int c = cand_[d.k[i]];
    if (hc_[h][0] == c || hc_[h][1] == c) return true;
  }
  return false;
}

// The joint reach mass sum over compatible (h, o) of rp(h) ro(o), by the inclusion-exclusion over cards, and exactly
// 0 when no pair of compatible hands has positive reach on both sides: the pairs are counted in integers by the same
// inclusion-exclusion (sl.cpp pair_mass_1326), because the float subtractions can leave a rounding residue where no
// pair exists (the degenerate-range audit, 2026-10-15: T1 full A3's river_gen stopped on such a subgame). Where a
// pair exists the value is the formula's, bit for bit.
double Solver::compat_mass(const float* rp, const float* ro) const {
  if (banded_mass_) {
    double z = 0;
    banded_rows(n_, ro, [&](int h) { return hc_[h]; }, [&](int h, double mass) { z += rp[h] * mass; });
    return z;
  }
  double tot = 0, cs[kNumCards] = {0};
  long n1 = 0, c1[kNumCards] = {0};
  for (int h = 0; h < n_; ++h) {
    tot += ro[h];
    cs[hc_[h][0]] += ro[h];
    cs[hc_[h][1]] += ro[h];
    if (ro[h] > 0) {
      ++n1;
      ++c1[hc_[h][0]];
      ++c1[hc_[h][1]];
    }
  }
  double z = 0;
  long pairs = 0;
  for (int h = 0; h < n_; ++h) {
    z += rp[h] * (tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h]);
    if (rp[h] > 0) pairs += n1 - c1[hc_[h][0]] - c1[hc_[h][1]] + (ro[h] > 0);
  }
  return pairs > 0 ? z : 0.0;
}

// The error of an evaluation whose joint reach mass is not positive: no deal of both hands is possible (or the mass
// cancelled to <= 0 in rounding), so the subgame has probability zero and no value; never a NaN or a residue's ratio.
static std::runtime_error zero_joint_error(const char* where) {
  return std::runtime_error(std::string("zero joint reach mass in ") + where +
                            ": no compatible pair of hands has positive reach for both players (a probability-zero "
                            "subgame has no value)");
}

void Solver::fold_value(const Deal& d, const float* ro, float* out, double u, int p) const {
  if (u == 0) { std::fill(out, out + n_, 0.0f); return; }
  if (banded_mass_) {
    const auto* order = sorted_hands(d) ? &boards_[board_id(d)].idx : nullptr;
    const int m = order ? static_cast<int>(order->size()) : n_;
    banded_rows(m, ro, [&](int i) { return hc_[order ? (*order)[i] : i]; },
                [&](int i, double mass) { out[i] = static_cast<float>(u * mass); });
    std::fill(out + m, out + n_, 0.f);
    return;
  }
  if (sorted_hands(d)) {
    const BoardEval& be = boards_[board_id(d)];
    const int m = be.idx.size();
    double tot = 0, cs[kNumCards] = {};
    for (int h = 0; h < m; ++h) {
      const double r = ro[h];
      if (r == 0) continue;
      tot += r;
      cs[be.c0[h]] += r;
      cs[be.c1[h]] += r;
    }
#pragma omp simd
    for (int h = 0; h < m; ++h)
      out[h] = static_cast<float>(u * (tot - cs[be.c0[h]] - cs[be.c1[h]] + ro[h]));
    std::fill(out + m, out + n_, 0.0f);
    return;
  }
  double tot = 0, cs[kNumCards] = {0};
  if (p >= 0) {
    for (const auto& span : mass_spans_[1-p]) card_masses(hc_.data(), ro, span.first, span.second, tot, cs);
    for (const auto& span : support_spans_[p])
      for (int h = span.first; h < span.second; ++h)
        out[h] = static_cast<float>(u * (tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h]));
  } else {
    for (int h = 0; h < n_; ++h) {
      const double r = ro[h];
      tot += r; cs[hc_[h][0]] += r; cs[hc_[h][1]] += r;
    }
    for (int h = 0; h < n_; ++h)
      out[h] = static_cast<float>(u * (tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h]));
  }
}

void Solver::showdown_value(int board, const float* ro, float* out, double pot, double added, bool sorted, float* fold_out, double fold_u, double* acc) const {
  const BoardEval& be = boards_[board];
  const int m = static_cast<int>(be.idx.size());
  const uint16_t* idx = be.idx.data();
  const uint8_t* c0 = be.c0.data();
  const uint8_t* c1 = be.c1.data();
  Scope sc;
  const float* rs = ro;
  if (!sorted) {
    float* gathered = arena().alloc(m);
    for (int k = 0; k < m; ++k) gathered[k] = ro[idx[k]];
    rs = gathered;
  }
  float* val = arena().alloc(m);
  double tot = 0, cs[kNumCards] = {0}, gcs[kNumCards] = {0};
  const int ng = static_cast<int>(be.group.size()) - 1;
  if (banded_mass_) {
    BandedMass all, prefix;
    for (int i = 0; i < m; ++i) all.add(c0[i], c1[i], rs[i]);
    // Sorted storage may alias rs. Unsorted reaches were gathered above.
    if (out) std::fill(out + (sorted ? m : 0), out + n_, 0.f);
    if (fold_out) std::fill(fold_out + (sorted ? m : 0), fold_out + n_, 0.f);
    double before[kNumHands];
    for (int g = 0; g < ng; ++g) {
      const int b = be.group[g], e = be.group[g + 1];
      for (int i = b; i < e; ++i) before[i] = prefix.compatible(c0[i], c1[i]);
      for (int i = b; i < e; ++i) prefix.add(c0[i], c1[i], rs[i]);
      for (int i = b; i < e; ++i) {
        // Average the disjoint weaker and weaker-or-tied masses.
        const double win = .5 * (before[i] + prefix.compatible(c0[i], c1[i], rs[i]));
        const double mass = all.compatible(c0[i], c1[i], rs[i]);
        const float payoff = static_cast<float>(pot * win - added * mass);
        const int h = sorted ? i : idx[i];
        if (acc) acc[h] += payoff;
        else out[h] = payoff;
        if (fold_out) fold_out[h] = static_cast<float>(fold_u * mass);
      }
    }
    return;
  }
  for (int g = 0; g < ng; ++g) {
    const int b = be.group[g], e = be.group[g + 1];
    if (e - b == 1) {
      val[b] = static_cast<float>(tot - cs[c0[b]] - cs[c1[b]]);
      const double r = rs[b];
      if (r == 0) continue;
      tot += r;
      cs[c0[b]] += r;
      cs[c1[b]] += r;
      continue;
    }
    double gsum = 0;
    for (int k = b; k < e; ++k) {
      const double r = rs[k];
      if (r == 0) continue;
      gsum += r;
      gcs[c0[k]] += r;
      gcs[c1[k]] += r;
    }
    // Exactly zero reaches cannot contribute to this tie group. This only
    // skips terminal arithmetic; CFR accumulation/discounting is unchanged.
    if (gsum == 0) {
#pragma omp simd
      for (int k = b; k < e; ++k) val[k] = static_cast<float>(tot - cs[c0[k]] - cs[c1[k]]);
      continue;
    }
#pragma omp simd
    for (int k = b; k < e; ++k) {
      val[k] = static_cast<float>(tot - cs[c0[k]] - cs[c1[k]]);
      val[k] += static_cast<float>(0.5 * (gsum - gcs[c0[k]] - gcs[c1[k]] + rs[k]));
    }
    // Merge each distinct card once, rather than updating/clearing it for
    // every hand in this tie group. All reductions remain in double precision.
    for (int j = be.group_card_offset[g]; j < be.group_card_offset[g + 1]; ++j) {
      const int c = be.group_cards[j];
      cs[c] += gcs[c];
      gcs[c] = 0;
    }
    tot += gsum;
  }
  if (fold_out) {
    std::fill(fold_out, fold_out + n_, 0.0f);
    if (fold_u != 0) {
      if (sorted) {
#pragma omp simd
        for (int k = 0; k < m; ++k)
          fold_out[k] = static_cast<float>(fold_u * (tot - cs[c0[k]] - cs[c1[k]] + rs[k]));
      } else {
        for (int k = 0; k < m; ++k)
          fold_out[idx[k]] = static_cast<float>(fold_u * (tot - cs[c0[k]] - cs[c1[k]] + rs[k]));
      }
    }
  }
  if (sorted) {
#pragma omp simd
    for (int k = 0; k < m; ++k)
      out[k] = static_cast<float>(pot * val[k] - added * (tot - cs[c0[k]] - cs[c1[k]] + rs[k]));
    std::fill(out + m, out + n_, 0.0f);
    return;
  }
  if (acc) {  // showdown_node's runout sum: the float values the scatter below writes, added to acc (no fold_out)
    for (int k = 0; k < m; ++k)
      acc[idx[k]] += static_cast<float>(pot * val[k] - added * (tot - cs[c0[k]] - cs[c1[k]] + rs[k]));
    return;
  }
  std::fill(out, out + n_, 0.0f);
  for (int k = 0; k < m; ++k)
    out[idx[k]] = static_cast<float>(pot * val[k] - added * (tot - cs[c0[k]] - cs[c1[k]] + rs[k]));
}

// A traverser's fold and river call have the same opponent reach. Obtain
// both values from one sweep, reusing its card-removal totals for the fold.
bool Solver::terminal_pair(int node, const Deal& d, int p, const float* ro, float* cv) const {
  const Node& nd = tree_.node(node);
  if (root_board_.size() + d.depth != 5 || nd.num_children < 2) return false;
  const Node& fold = tree_.node(nd.first_child);
  const Node& call = tree_.node(nd.first_child + 1);
  if (fold.type != NodeType::kFold || call.type != NodeType::kShowdown) return false;
  showdown_value(board_id(d), ro, cv + n_, call.pot, call.added[p], sorted_hands(d), cv, -fold.added[p]);
  return true;
}

void Solver::showdown_node(int node, const Deal& d, int p, const float* ro, float* out) const {
  const Node& nd = tree_.node(node);
  const double pot = nd.pot, added = nd.added[p];
  const int have = static_cast<int>(root_board_.size()) + d.depth;
  if (have == 5) {
    showdown_value(board_id(d), ro, out, pot, added, sorted_hands(d));
    return;
  }
  alignas(64) double acc[kNumHands] = {};
  // Each runout adds its showdown values to the hands valid on its final board (exact-speed E1, 2026-10-16): the
  // sweep reads only those hands (BoardEval::idx), so the copy of ro with the dealt cards' hands zeroed, the zero
  // values of blocked hands and the per-hand deal_blocks test of the earlier code changed nothing; each hand's double
  // sum still receives the same float values in the same runout order (bit for bit).
  auto run_board = [&](const Deal& d2) { showdown_value(board_id(d2), ro, nullptr, pot, added, false, nullptr, 0, acc); };
  double scale;
  if (5 - have == 1) {
    scale = 1.0 / (deck_n_ - have - 4);
    const uint64_t sm = samp_active_ && fast_samp_sd_ && d.depth == 1 ? samp_river_[d.k[0]] : 0;
    for (int k = 0; k < K_; ++k) {
      if (d.depth == 1 && k == d.k[0]) continue;
      if (sm && !(sm >> k & 1)) continue;
      Deal d2 = d;
      d2.k[d.depth] = k;
      d2.depth = d.depth + 1;
      run_board(d2);
    }
    if (sm) {  // bench_r6/fastexact: the runout over the iteration's sampled river cards, rescaled per hand like chance()
      const int smp = __builtin_popcountll(sm);
      uint64_t cm = 0;
      for (int k = 0; k < K_; ++k)
        if (sm >> k & 1) cm |= 1ull << cand_[k];
      for (int h = 0; h < n_; ++h) {
        const int b = int(cm >> hc_[h][0] & 1) + int(cm >> hc_[h][1] & 1);
        acc[h] *= double(K_ - 3) / (smp - b);
      }
    }
  } else {
    scale = 1.0 / ((double(deck_n_) - have - 4) * (double(deck_n_) - have - 5));
    for (int k1 = 0; k1 < K_; ++k1)
      for (int k2 = 0; k2 < K_; ++k2) {
        if (k1 == k2) continue;
        Deal d2;
        d2.depth = 2;
        d2.k[0] = k1;
        d2.k[1] = k2;
        run_board(d2);
      }
  }
  if (sub_on_) {
    for (int h = 0; h < n_; ++h)
      acc[h] *= 5 - have == 1 ? sub_scale_[d.depth][h] : sub_scale_[0][h] * sub_scale_[1][h];
  }
  for (int h = 0; h < n_; ++h) out[h] = static_cast<float>(acc[h] * scale);
}

namespace {
std::atomic<bool> g_forward_blocks{true};
}  // namespace

void Solver::set_forward_blocks(bool on) { g_forward_blocks.store(on); }

// The pass below a depth-0 chance node for turn card k (one task of forward's per-card loop).
void Solver::forward_card(int node, int k, const float* r0, const float* r1, bool average, const FwdMode& m) {
  Scope sc;
  float* q0 = m.reach[0] ? arena().alloc(n_) : nullptr;
  float* q1 = m.reach[1] ? arena().alloc(n_) : nullptr;
  Deal d2;
  d2.k[0] = k;
  d2.depth = 1;
  if (q0) deal_reach(d2, r0, q0);
  if (q1) deal_reach(d2, r1, q1);
  forward(tree_.node(node).first_child, d2, q0, q1, average, m);
}

void Solver::forward(int node, const Deal& d, const float* r0, const float* r1, bool average, const FwdMode& m) {
  const bool cards = deep_leaves_ || !allin1_nodes_.empty();
  if (node == 0 && d.depth == 0 && cards && !fwd_defer_ && prm_.threads > 1 && !omp_in_parallel() &&
      g_forward_blocks.load(std::memory_order_relaxed)) {
    // engine-wp3: a top-level pass collects the depth-0 chance nodes in its walk, then runs all their (node, card)
    // blocks in one parallel loop (one region per pass instead of one per expanded line). The blocks write disjoint
    // items (each node's leaf items and all-in slots, per card) and read only policies, which no pass writes, and the
    // reaches at their node (copied when collected: the walk reuses its buffers), so every value written is the
    // per-node loop's bit for bit.
    std::vector<FwdDeferred> blocks;
    fwd_defer_ = &blocks;
    try {
      forward(node, d, r0, r1, average, m);
    } catch (...) {
      fwd_defer_ = nullptr;
      throw;
    }
    fwd_defer_ = nullptr;
    int active_kc[64];
    int n_akc = 0;
    for (int kc = 0; kc < K_; ++kc) {
      if (iso_on_ && !iso_turn_is_canon_[kc]) continue;
      if (samp_active_ && !(samp_turn_ >> kc & 1)) continue;
      active_kc[n_akc++] = kc;
    }
    const int nb = static_cast<int>(blocks.size()) * n_akc;
    std::exception_ptr err;  // rethrown after the region, as below
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads) if (nb > 1)
    for (int t = 0; t < nb; ++t) {
      try {
        const FwdDeferred& b = blocks[t / n_akc];
        const int kc = active_kc[t % n_akc];
        forward_card(b.node, kc, b.r[0].empty() ? nullptr : b.r[0].data(), b.r[1].empty() ? nullptr : b.r[1].data(),
                     average, m);
      } catch (...) {
#pragma omp critical(fwd_err)
        if (!err) err = std::current_exception();
      }
    }
    if (err) std::rethrow_exception(err);
    return;
  }
  const Node& nd = tree_.node(node);
  if (nd.type == NodeType::kLeaf) {
    if (!m.leaves) return;
    const int li = leaf_slot_[node] + (d.depth ? d.k[0] : 0);  // A1: below a deal, the dealt card's item
    std::memcpy(leaf_reach_[0].data() + static_cast<size_t>(li) * n_, r0, sizeof(float) * n_);
    std::memcpy(leaf_reach_[1].data() + static_cast<size_t>(li) * n_, r1, sizeof(float) * n_);
    return;
  }
  if (nd.type == NodeType::kShowdown && allin_slot_[node] >= 0) {
    const int si = allin_slot_[node];
    if (m.allin[0]) std::memcpy(allin_reach_[0].data() + static_cast<size_t>(si) * n_, r0, sizeof(float) * n_);
    if (m.allin[1]) std::memcpy(allin_reach_[1].data() + static_cast<size_t>(si) * n_, r1, sizeof(float) * n_);
    return;
  }
  if (nd.type == NodeType::kShowdown && d.depth == 1 && !allin1_slot_.empty() && allin1_slot_[node] >= 0) {
    // E2: the reaches at a chance-depth-1 showdown, gathered into turn card d.k[0]'s matrix order.
    const int k = d.k[0];
    const std::vector<int>& loc = allin1_loc_[k];
    const size_t at = allin1_off_[k] + static_cast<size_t>(allin1_slot_[node]) * loc.size();
    const float* rq[2] = {r0, r1};
    for (int q = 0; q < 2; ++q) {
      if (!m.allin[q]) continue;
      float* x = allin1_x_[q].data() + at;
      const float* r = rq[q];
      for (size_t t = 0; t < loc.size(); ++t) x[t] = r[loc[t]];
    }
    return;
  }
  if (nd.type == NodeType::kChance && cards && d.depth == 0) {
    // A1: the turn cards below an expanded flop-end leaf, each with its own leaf items (hands holding the card get
    // zero reach, as in the traversal's chance()); E2: likewise for the chance-depth-1 all-in showdowns. The cards'
    // passes write disjoint items (leaf item leaf_slot_ + k, card k's all-in block): one task per card.
    if (fwd_defer_) {  // engine-wp3: collected by the top-level pass (above), run after its walk
      fwd_defer_->push_back(FwdDeferred{node, {}});
      if (m.reach[0]) fwd_defer_->back().r[0].assign(r0, r0 + n_);
      if (m.reach[1]) fwd_defer_->back().r[1].assign(r1, r1 + n_);
      return;
    }
    std::exception_ptr err;  // an exception (e.g. an exhausted arena) is rethrown after the region, as flop_dl's for_items does
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads) if (prm_.threads > 1 && !omp_in_parallel())
    for (int k = 0; k < K_; ++k) {
      if (iso_on_ && !iso_turn_is_canon_[k]) continue;
      if (samp_active_ && !(samp_turn_ >> k & 1)) continue;
      try {
        forward_card(node, k, r0, r1, average, m);
      } catch (...) {
#pragma omp critical(fwd_err)
        if (!err) err = std::current_exception();
      }
    }
    if (err) std::rethrow_exception(err);
    return;
  }
  if (nd.type != NodeType::kDecision) return;  // leaves below other chance nodes are unsupported
  const int A = nd.num_children, n = n_;
  if (!m.reach[nd.player]) {
    // The actor's reach is not wanted: no policy read, no products; the other player's reach passes unchanged.
    for (int a = 0; a < A; ++a) forward(nd.first_child + a, d, r0, r1, average, m);
    return;
  }
  Scope sc;
  const float* sigma;
  if (!average && (prm_.algo == Algo::kDCFR || prm_.algo == Algo::kPCFRPlus) && !lock_at(node, d)) {
    sigma = policy_at(node, d);  // current_rows' rows without its copy (DCFR/PCFR+ store the policy; no lock here)
  } else {
    float* rows = arena().alloc(static_cast<size_t>(A) * n);
    if (average) average_rows(node, d, rows);
    else current_rows(node, d, rows);
    sigma = rows;
  }
  float* r2 = arena().alloc(n);
  if (prm_.hand_support) std::fill_n(r2, n, 0.0f);
  const float* actor = nd.player == 0 ? r0 : r1;
  for (int a = 0; a < A; ++a) {
    const float* s = sigma + static_cast<size_t>(a) * n;
    for (const auto& span : support_spans_[nd.player])
      for (int h = span.first; h < span.second; ++h) r2[h] = actor[h] * s[h];
    if (nd.player == 0) forward(nd.first_child + a, d, r2, r1, average, m);
    else forward(nd.first_child + a, d, r0, r2, average, m);
  }
}

void Solver::set_leaf_every(int k, int phase) {
  const int every = std::max(1, k);
  if (phase < 0 || phase >= every)
    throw std::invalid_argument("leaf refresh phase " + std::to_string(phase) + " not in [0, " +
                                std::to_string(every) + ")");
  leaf_every_ = every;
  leaf_phase_ = phase;
}

void Solver::set_leaf_freeze_after(int t) {
  if (t < 0) throw std::invalid_argument("leaf freeze iteration " + std::to_string(t) + " < 0");
  leaf_freeze_ = t;
}

void Solver::set_search_reg(double tau0, int anneal_end) {
  if (!std::isfinite(tau0) || tau0 < 0) throw std::invalid_argument("search_reg: tau0 must be finite and >= 0");
  if (anneal_end < 1) throw std::invalid_argument("search_reg: anneal_end must be >= 1");
  if (tau0 > 0 && prm_.algo != Algo::kDCFR) throw std::invalid_argument("search_reg: DCFR only");
  reg_tau0_ = tau0;
  reg_end_ = anneal_end;
}

void Solver::set_search_mmd(const MmdParams& m) {
  if (!shadow_.empty()) throw std::runtime_error("search_mmd: not with shadow averages (its average is the last iterate)");
  if (!(std::isfinite(m.eta) && m.eta > 0)) throw std::invalid_argument("search_mmd: eta must be finite and > 0");
  if (!(std::isfinite(m.theta) && m.theta >= 0)) throw std::invalid_argument("search_mmd: theta must be finite and >= 0");
  if (m.theta_end < 0) throw std::invalid_argument("search_mmd: theta_end must be >= 0 (0 = constant theta)");
  if (!(m.magnet_rate >= 0 && m.magnet_rate <= 1)) throw std::invalid_argument("search_mmd: magnet_rate must be in [0, 1]");
  if (m.magnet_every < 0) throw std::invalid_argument("search_mmd: magnet_every must be >= 0 (0 = off)");
  if (m.magnet_rate > 0 && m.magnet_every > 0)
    throw std::invalid_argument("search_mmd: magnet_rate and magnet_every are exclusive (one magnet rule)");
  if (prm_.algo != Algo::kDCFR) throw std::invalid_argument("search_mmd: DCFR storage only (stored policies)");
  if (prm_.compact) throw std::invalid_argument("search_mmd: not with compact storage");
  if (t_ != 0) throw std::invalid_argument("search_mmd: a fresh solver only (iteration 0)");
  set_simultaneous(true);  // one snapshot per iteration; throws for a tree with decisions after a chance node
  mmd_on_ = true;
  mmd_ = m;
  mmd_logp_.assign(regret_.size(), 0.0);
  mmd_logmu_.assign(regret_.size(), 0.0);
  for (int i = 0; i < static_cast<int>(tree_.nodes().size()); ++i) {
    const Node& nd = tree_.node(i);
    if (nd.type != NodeType::kDecision) continue;
    const size_t off = offset(i, Deal{}), len = static_cast<size_t>(nd.num_children) * n_;
    const double u = -std::log(static_cast<double>(nd.num_children));
    for (size_t j = 0; j < len; ++j) {
      mmd_logp_[off + j] = u;
      mmd_logmu_[off + j] = u;
      policy_[off + j] = static_cast<float>(std::exp(u));
      ssum_[off + j] = policy_[off + j];
    }
  }
  for (int q = 0; q < 2; ++q) {
    double s = 0;
    for (float x : range_[q]) s += x;
    mmd_root_mass_[q] = s;
  }
}

double Solver::mmd_theta() const {
  if (mmd_.theta_end <= 0) return mmd_.theta;
  const double x = std::max(0.0, 1.0 - static_cast<double>(t_) / mmd_.theta_end);
  return mmd_.theta * x * x;
}

void Solver::mmd_check() const {
  if (reg_tau0_ > 0) throw std::runtime_error("search_mmd: not with set_search_reg (R2S's E)");
  if (!simultaneous_) throw std::runtime_error("search_mmd: its updates are simultaneous (set_simultaneous was cleared)");
  if (pending_traverse_ || leaf_freeze_ > 0) throw std::runtime_error("search_mmd: not with the R1S variants");
  if (!leaf_nodes_.empty() && (!leaf_share_ || leaf_every_ != 1 || leaf_avg_ || leaf_kappa_ >= 0 || leaf_cons_))
    throw std::runtime_error("search_mmd: needs leaf_share, leaf_every 1 and current-iterate leaf beliefs (no "
                             "average, modified or consistent leaves): one fresh leaf query per update");
}

// The R2S arm M update of a traverser decision node (set_search_mmd; chance depth 0, so serial). Per hand: the value
// <pi, cv> in float with the policy before the update (dcfr_update's order); then, where the opponent's compatible mass
// m_h is above the floor, the mirror-descent step on the double logits, the float policy (= the average sum) and the
// magnet; other rows are left unchanged.
__attribute__((noinline)) void Solver::mmd_update(int node, int p, const float* ro, float* sigma, const float* cv,
                                                  float* out) {
  const Node& nd = tree_.node(node);
  const int A = nd.num_children, n = n_;
  double tot = 0, cs[kNumCards] = {0};
  long n1 = 0, c1[kNumCards] = {0};  // the opponent's hands with positive reach, in all and per card
  for (int h = 0; h < n; ++h) {
    tot += ro[h];
    cs[hc_[h][0]] += ro[h];
    cs[hc_[h][1]] += ro[h];
    if (ro[h] > 0) {
      ++n1;
      ++c1[hc_[h][0]];
      ++c1[hc_[h][1]];
    }
  }
  const size_t off = offset(node, Deal{});
  double* L = mmd_logp_.data() + off;
  double* mu = mmd_logmu_.data() + off;
  float* S = ssum_.data() + off;
  const double eta = mmd_.eta, theta = mmd_theta(), pot = nd.pot, scale = 1.0 / (1.0 + eta * theta);
  const double floor = 1e-30 * mmd_root_mass_[1 - p];
  const double r = mmd_.magnet_rate;
  const bool reset = mmd_.magnet_every > 0 && t_ % mmd_.magnet_every == 0;
  std::vector<double> z(A), y(A);
  long entries = 0;
  for (int h = 0; h < n; ++h) {
    float value = 0.0f;
    for (int a = 0; a < A; ++a) value += sigma[static_cast<size_t>(a) * n + h] * cv[static_cast<size_t>(a) * n + h];
    out[h] = value;
    const double m = tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
    // above the floor, and some opponent hand of positive reach disjoint from h (an integer count: a rounding residue
    // above the floor never divides)
    if (!(m > floor) || n1 - c1[hc_[h][0]] - c1[hc_[h][1]] + (ro[h] > 0) <= 0) continue;
    double zmax = -std::numeric_limits<double>::infinity();
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      const double q = cv[i] / (pot * m);
      z[a] = (L[i] + eta * q + eta * theta * mu[i]) * scale;
      if (!std::isfinite(z[a]))
        throw std::runtime_error("search_mmd: non-finite logit at \"" + tree_.history(node, {}) + "\"");
      zmax = std::max(zmax, z[a]);
    }
    double s = 0;
    for (int a = 0; a < A; ++a) s += std::exp(z[a] - zmax);
    const double lse = zmax + std::log(s);
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      L[i] = z[a] - lse;
      sigma[i] = static_cast<float>(std::exp(L[i]));
      S[i] = sigma[i];
    }
    if (r > 0) {
      double ymax = -std::numeric_limits<double>::infinity();
      for (int a = 0; a < A; ++a) {
        const size_t i = static_cast<size_t>(a) * n + h;
        y[a] = (1 - r) * mu[i] + r * L[i];
        ymax = std::max(ymax, y[a]);
      }
      double sy = 0;
      for (int a = 0; a < A; ++a) sy += std::exp(y[a] - ymax);
      const double ly = ymax + std::log(sy);
      for (int a = 0; a < A; ++a) mu[static_cast<size_t>(a) * n + h] = y[a] - ly;
    } else if (reset) {
      for (int a = 0; a < A; ++a) mu[static_cast<size_t>(a) * n + h] = L[static_cast<size_t>(a) * n + h];
    }
    entries += A;
  }
  ++mmd_updates_;
  mmd_entries_ += entries;
}

void Solver::set_simultaneous(bool on) {
  simultaneous_ = on;
  sim_rows_.clear();
  if (!on) return;
  for (int i = 0; i < static_cast<int>(tree_.nodes().size()); ++i) {
    const Node& nd = tree_.node(i);
    if (nd.type != NodeType::kDecision) continue;
    if (nd.chance_depth != 0)
      throw std::runtime_error("simultaneous updates: decision nodes after a chance node (depth-limited trees only)");
    if (nd.player == 0)
      sim_rows_.emplace_back(offset(i, Deal{}), static_cast<size_t>(nd.num_children) * n_);
  }
}

void Solver::set_leaf_pending_traverse(bool on) {
  if (on && deep_leaves_) throw std::runtime_error("leaf_pending_traverse: depth-0 leaves only (not with A1's deep leaves)");
  pending_traverse_ = on;
  leaf_below_.assign(tree_.nodes().size(), 0);
  if (!on) return;
  for (int i = 0; i < static_cast<int>(tree_.nodes().size()); ++i) {
    const Node& nd = tree_.node(i);
    if (nd.type != NodeType::kLeaf || nd.chance_depth != 0) continue;
    for (int j = i; j >= 0 && !leaf_below_[j]; j = tree_.node(j).parent) leaf_below_[j] = 1;
  }
}

void Solver::set_leaf_pending_stats(bool on) {
  if (on && deep_leaves_) throw std::runtime_error("leaf pending statistics: depth-0 leaves only (not with A1's deep leaves)");
  pending_stats_on_ = on;
  pending_.assign(leaf_nodes_.size(), LeafPendingRow{});
  for (size_t i = 0; i < leaf_nodes_.size(); ++i) pending_[i].node = leaf_nodes_[i];
}

std::vector<LeafPendingRow> Solver::leaf_pending_stats() const { return pending_; }

// The correction a traversal of player p would have delivered at this leaf, recorded when the traversal skips it
// (accumulate() below a zero-reach opponent action): the leaf's C and M stay as they are, so it arrives late.
void Solver::pending_skip(int node, int p) {
  const int li = leaf_slot_[node];
  if (li < 0 || leaf_cons_C_[p].empty() || pending_.empty()) return;
  const std::vector<float>& v = (*leaf_val_[p])[li];
  const std::vector<double>& C = leaf_cons_C_[p][li];
  const std::vector<double>& M = leaf_cons_M_[p][li];
  const double added = tree_.node(node).added[p], w = leaf_cons_w_[p];
  double s = 0;
  for (int h = 0; h < n_; ++h) s += std::fabs(((v[h] - added) * M[h] - C[h]) / w);
  pending_[li].skipped[p] += s;
  ++pending_[li].skips[p];
}

EvalResult Solver::evaluate_last_leaves() {
  if (leaf_nodes_.empty() || !has_leaf_table(leaf_last_[0]))
    throw std::runtime_error(
        "evaluate_last_leaves: no stored leaf values (needs leaf_every > 1 or a freeze, and a run)");
  eval_last_leaves_ = true;
  try {
    const EvalResult r = evaluate();
    eval_last_leaves_ = false;
    return r;
  } catch (...) {
    eval_last_leaves_ = false;
    throw;
  }
}

void Solver::prepare_leaves(bool average, int traverser) {
  // All-in runout values must use the same strategies as the traversal that
  // consumes them: current strategies in CFR updates (traverser >= 0), average
  // strategies for evaluation. Leaf beliefs may independently use averages.
  // E2's chance-depth-1 showdowns take the same pass and rule (allin1_nodes_ is empty when allin_turn_matrix is off).
  const bool allin_any = !allin_nodes_.empty() || !allin1_nodes_.empty();
  if (leaf_nodes_.empty() && !allin_any) return;
  const bool allin_average = traverser < 0;
  // Stored values are reused between scheduled refreshes (leaf_every), after a freeze (set_leaf_freeze_after) and,
  // for evaluate_last_leaves(), in an evaluation. (Neither depends on the passes below.)
  const bool frozen = leaf_freeze_ > 0 && t_ > leaf_freeze_;
  const bool stale = has_leaf_table(leaf_last_[0]) &&
                     ((traverser >= 0 && ((leaf_every_ > 1 && (t_ - 1) % leaf_every_ != leaf_phase_) || frozen)) ||
                      (traverser < 0 && eval_last_leaves_));
  const bool shared = leaf_share_ && traverser == 1 && has_leaf_table(leaf_raw_[0]);
  const bool refresh = !leaf_nodes_.empty() && !shared && !stale;
  // In an update (traverser p >= 0) the products read only the opponent's all-in reaches (W x_1 for p = 0, W^T x_0
  // for p = 1), and the leaf reaches are read only by a leaf refresh: the passes write just those (FwdMode), every
  // written value bit for bit the full pass's. The leaf trace reads leaf_reach_ at every update, and an evaluation
  // (traverser < 0) both products: those keep the full passes. (forward_reaches, the readers of leaf_range, is a full
  // pass of its own.)
  const bool slim = traverser >= 0 && !leaf_trace_on_;
  FwdMode allin_mode, leaf_mode;
  if (slim) {
    const int o = 1 - traverser;
    const bool feeds_leaves = refresh && average == allin_average;  // this pass is also the refresh's pass
    allin_mode.reach[traverser] = feeds_leaves;
    allin_mode.reach[o] = true;
    allin_mode.leaves = feeds_leaves;
    allin_mode.allin[traverser] = false;
    allin_mode.allin[o] = true;
    leaf_mode.allin[0] = leaf_mode.allin[1] = !allin_any;  // the products ran before this pass (or there are none)
  }
  if (allin_any) {
    forward(0, Deal{}, range_[0].data(), range_[1].data(), allin_average, allin_mode);
    const int B = static_cast<int>(allin_nodes_.size());
    if (B > 0) {
      const int empty = 0;
      const int* r0 = support_rows_[0].empty() ? &empty : support_rows_[0].data();
      const int* r1 = support_rows_[1].empty() ? &empty : support_rows_[1].data();
      if (traverser != 1) {
        if (support_rows_[0].size() == static_cast<size_t>(n_)) eqm_->apply(allin_reach_[1].data(), allin_wr_[0].data(), B);
        else eqm_->apply_rows(allin_reach_[1].data(), allin_wr_[0].data(), B, r0, support_rows_[0].size());
      }
      if (traverser != 0) {
        if (support_rows_[1].size() == static_cast<size_t>(n_)) eqm_->apply_t(allin_reach_[0].data(), allin_wr_[1].data(), B);
        else eqm_->apply_t_rows(allin_reach_[0].data(), allin_wr_[1].data(), B, r1, support_rows_[1].size());
      }
    }
    if (!allin1_nodes_.empty()) {
      const auto a0 = std::chrono::steady_clock::now();
      allin1_products(traverser);
      stats_.allin_turn_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
    }
  }
  if (leaf_nodes_.empty()) return;
  bool fresh = false;
  if (shared) {
    // Reuse this iteration's raw values (computed before player 0's update).
    leaf_val_[0] = leaf_raw_[0];
    leaf_val_[1] = leaf_raw_[1];
  } else if (stale) {
    // Between refreshes (leaf_every): the last leaf-function values.
    leaf_val_[0] = leaf_last_[0];
    leaf_val_[1] = leaf_last_[1];
    if (leaf_share_ && traverser == 0) {
      leaf_raw_[0] = leaf_val_[0];
      leaf_raw_[1] = leaf_val_[1];
    }
  } else {
    if (!allin_any || average != allin_average)
      forward(0, Deal{}, range_[0].data(), range_[1].data(), average, leaf_mode);
    if (!leaf_fn_) throw std::runtime_error("depth-limit leaves without a leaf function");
    const bool sub_samp = (samp_active_ || iso_on_) && deep_leaves_;
    std::vector<size_t> active_idx;
    std::vector<LeafItem> items;
    if (sub_samp) {
      for (size_t i = 0; i < leaf_nodes_.size(); ++i)
        if (leaf_card_[i] < 0 ||
            ((!iso_on_ || iso_turn_is_canon_[leaf_card_[i]]) && (!samp_active_ || (samp_turn_ >> leaf_card_[i] & 1))))
          active_idx.push_back(i);
      items.resize(active_idx.size());
      for (size_t j = 0; j < active_idx.size(); ++j) {
        const size_t i = active_idx[j];
        const Node& nd = tree_.node(leaf_nodes_[i]);
        items[j].node = leaf_nodes_[i];
        items[j].board = root_board_;
        if (leaf_card_[i] >= 0) items[j].board.push_back(cand_[leaf_card_[i]]);
        items[j].pot = nd.pot;
        items[j].stack[0] = nd.stack[0];
        items[j].stack[1] = nd.stack[1];
        items[j].reach[0] = leaf_reach_[0].data() + i * n_;
        items[j].reach[1] = leaf_reach_[1].data() + i * n_;
      }
    } else {
      items.resize(leaf_nodes_.size());
      for (size_t i = 0; i < leaf_nodes_.size(); ++i) {
        const Node& nd = tree_.node(leaf_nodes_[i]);
        items[i].node = leaf_nodes_[i];
        items[i].board = root_board_;
        if (leaf_card_[i] >= 0) items[i].board.push_back(cand_[leaf_card_[i]]);  // A1: a turn-end leaf's turn card
        items[i].pot = nd.pot;
        items[i].stack[0] = nd.stack[0];
        items[i].stack[1] = nd.stack[1];
        items[i].reach[0] = leaf_reach_[0].data() + i * n_;
        items[i].reach[1] = leaf_reach_[1].data() + i * n_;
      }
    }
    // The leaf function writes into the value tables as they stand (their earlier contents, as before the tables were
    // shared). The holders reassigned right after this call let go first, so a table is copied only while a holder
    // that keeps its contents still shares it (leaf_cons_last_ of the other player, or every holder in an evaluation).
    if (leaf_share_ && traverser == 0) leaf_raw_[0].reset(), leaf_raw_[1].reset();
    if (traverser >= 0 && (leaf_every_ > 1 || leaf_freeze_ > 0)) leaf_last_[0].reset(), leaf_last_[1].reset();
    if (leaf_kappa_ >= 0 && traverser >= 0 && leaf_cons_) leaf_cons_last_[traverser].reset();
    LeafTable& v0 = own_leaf_table(leaf_val_[0]);
    LeafTable& v1 = own_leaf_table(leaf_val_[1]);
    v0.resize(leaf_nodes_.size());
    v1.resize(leaf_nodes_.size());
    const auto l0 = std::chrono::steady_clock::now();
    if (sub_samp) {
      LeafTable sv0(items.size()), sv1(items.size());
      leaf_fn_(items, sv0.data(), sv1.data());
      for (size_t j = 0; j < active_idx.size(); ++j) {
        v0[active_idx[j]] = std::move(sv0[j]);
        v1[active_idx[j]] = std::move(sv1[j]);
      }
    } else {
      leaf_fn_(items, v0.data(), v1.data());
    }
    stats_.leaf_fn_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count();
    ++stats_.leaf_calls;
    fresh = true;
    if (leaf_share_ && traverser == 0) {
      leaf_raw_[0] = leaf_val_[0];
      leaf_raw_[1] = leaf_val_[1];
    }
    if (traverser >= 0 && (leaf_every_ > 1 || leaf_freeze_ > 0)) {
      leaf_last_[0] = leaf_val_[0];
      leaf_last_[1] = leaf_val_[1];
    }
  }
  const size_t nleaves = leaf_nodes_.size();
  std::vector<std::vector<float>> raw_copy;
  if (leaf_trace_on_ && traverser >= 0) raw_copy = *leaf_val_[traverser];
  double c_used = 0;
  if (leaf_kappa_ >= 0 && traverser >= 0 && leaf_cons_) {
    // Mass-consistent variant: raw values here, the correction in leaf_value().
    const int q = traverser;
    const double w = std::pow(k_[q] + 1.0, leaf_kappa_);
    c_used = leaf_W_[q] / w;
    leaf_cons_w_[q] = w;
    leaf_W_[q] += w;
    leaf_cons_last_[q] = leaf_val_[q];
  } else if (leaf_kappa_ >= 0 && traverser >= 0) {
    // Modified CFR-AVG extrapolation, tracked per traverser:
    // v_t = s_t + c_t (s_t - s_{t-1}), c_t = W_{t-1}/w_t (optionally capped),
    // s_t = raw values (optionally EMA-smoothed).
    const int q = traverser;
    const double tt = k_[q] + 1;  // this traverser's update index
    const double w = std::pow(tt, leaf_kappa_), W_prev = leaf_W_[q];
    double c = W_prev / w;
    if (leaf_cap_ > 0) c = std::min(c, leaf_cap_);
    c_used = c;
    for (int pl = 0; pl < 2; ++pl) {
      auto& prev = leaf_prev_[q][pl];
      auto& sm = leaf_smooth_[q][pl];
      LeafTable& val = own_leaf_table(leaf_val_[pl]);  // written below: a copy while raw / last values share it
      if (sm.size() != nleaves) sm.resize(nleaves);
      if (prev.size() != nleaves) prev.resize(nleaves);
      for (size_t i = 0; i < nleaves; ++i) {
        std::vector<float>& v = val[i];
        if (v.empty()) continue;
        if (sm[i].empty()) sm[i] = v;
        else if (leaf_ema_ < 1) {
          for (const auto& span : support_spans_[pl])
            for (int h = span.first; h < span.second; ++h)
              sm[i][h] = static_cast<float>((1 - leaf_ema_) * sm[i][h] + leaf_ema_ * v[h]);
        } else {
          sm[i] = v;
        }
        if (prev[i].empty()) prev[i] = sm[i];
        for (const auto& span : support_spans_[pl])
          for (int h = span.first; h < span.second; ++h) v[h] = static_cast<float>(sm[i][h] + c * (sm[i][h] - prev[i][h]));
        prev[i] = sm[i];
      }
    }
    leaf_W_[q] = W_prev + w;
  }
  if (leaf_trace_on_ && traverser >= 0) trace_leaves(traverser, fresh, c_used, raw_copy);
}

void Solver::trace_leaves(int q, bool fresh, double c, const std::vector<std::vector<float>>& raw) {
  const size_t nleaves = leaf_nodes_.size();
  const std::vector<std::vector<float>>& used = *leaf_val_[q];
  const double pot = tree_.node(0).pot, tt = k_[q] + 1;
  const double w = std::pow(tt, leaf_kappa_ >= 0 ? leaf_kappa_ : 2.0);
  auto& pr = trace_prev_raw_[q];
  auto& pu = trace_prev_used_[q];
  auto& cw = trace_cum_w_[q];
  auto& cu = trace_cum_u_[q];
  if (cw.empty()) {
    cw.assign(nleaves, std::vector<double>(n_, 0.0));
    cu = cw;
  }
  trace_W_[q] += w;
  trace_n_[q] += 1;
  LeafTraceRow row;
  row.t = t_;
  row.q = q;
  row.fresh = fresh;
  row.c = c;
  double sw = 0, s_raw = 0, s_used = 0, s_off = 0, s_lw = 0, s_lu = 0;
  const int o = 1 - q;
  for (size_t i = 0; i < nleaves; ++i) {
    const float* rq = leaf_reach_[q].data() + i * n_;
    const float* ro = leaf_reach_[o].data() + i * n_;
    double tot = 0, cs[kNumCards] = {0};
    for (int h = 0; h < n_; ++h) {
      tot += ro[h];
      cs[hc_[h][0]] += ro[h];
      cs[hc_[h][1]] += ro[h];
    }
    double own_total = 0;
    for (int h = 0; h < n_; ++h) own_total += rq[h];
    for (int h = 0; h < n_; ++h) {
      cw[i][h] += w * used[i][h];
      cu[i][h] += used[i][h];
      const double m = tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
      if (!pr.empty() && m > 0) {
        const double cf = std::fabs(raw[i][h] - pr[i][h]) / pot * m;
        if (cf > row.max_cf_change) {
          row.max_cf_change = cf;
          row.max_cf_leaf = leaf_nodes_[i];
          row.max_cf_own_total = own_total;
          row.max_cf_own_hand = rq[h];
        }
      }
      const double om = rq[h] * m;
      if (!(om > 0)) continue;
      const double dr = pr.empty() ? 0.0 : (raw[i][h] - pr[i][h]) / pot;
      const double du = pu.empty() ? 0.0 : (used[i][h] - pu[i][h]) / pot;
      const double off = (used[i][h] - raw[i][h]) / pot;
      const double lw = (cw[i][h] / trace_W_[q] - raw[i][h]) / pot;
      const double lu = (cu[i][h] / trace_n_[q] - raw[i][h]) / pot;
      sw += om;
      s_raw += om * dr * dr;
      s_used += om * du * du;
      s_off += om * off * off;
      s_lw += om * lw * lw;
      s_lu += om * lu * lu;
      row.max_raw_change = std::max(row.max_raw_change, std::fabs(dr));
      row.max_used_change = std::max(row.max_used_change, std::fabs(du));
    }
  }
  if (sw > 0) {
    row.raw_change = std::sqrt(s_raw / sw);
    row.used_change = std::sqrt(s_used / sw);
    row.offset = std::sqrt(s_off / sw);
    row.lag_w = std::sqrt(s_lw / sw);
    row.lag_u = std::sqrt(s_lu / sw);
  }
  pr = raw;
  pu = used;
  leaf_trace_.push_back(row);
}

double Solver::leaf_cons_residual() const {
  double worst = 0;
  long checked = 0;
  for (int p = 0; p < 2; ++p) {
    if (leaf_cons_C_[p].empty() || !has_leaf_table(leaf_cons_last_[p])) continue;
    for (size_t i = 0; i < leaf_nodes_.size(); ++i) {
      if (leaf_cons_stamp_[p][i] != k_[p] - 1) continue;
      const double added = tree_.node(leaf_nodes_[i]).added[p];
      for (int h = 0; h < n_; ++h) {
        const double C = leaf_cons_C_[p][i][h], M = leaf_cons_M_[p][i][h];
        worst = std::max(worst, std::fabs(C - ((*leaf_cons_last_[p])[i][h] - added) * M) / (1 + std::fabs(C)));
        checked += M != 0;
      }
    }
  }
  return checked ? worst : -1.0;
}

void Solver::leaf_value(int node, const Deal& d, int p, const float* ro, float* out, bool traversal) {
  const int li = leaf_slot_[node] + (d.depth ? d.k[0] : 0);  // A1: the item of the turn card dealt above the leaf
  const std::vector<float>& v = (*leaf_val_[p])[li];
  const double added = tree_.node(node).added[p];
  double tot = 0, cs[kNumCards] = {0};
  for (const auto& span : mass_spans_[1-p]) card_masses(hc_.data(), ro, span.first, span.second, tot, cs);
  if (traversal && leaf_cons_ && leaf_kappa_ >= 0) {
    // Mass-consistent modified CFR-AVG (set_leaf_consistent).
    auto& Cs = leaf_cons_C_[p];
    auto& Ms = leaf_cons_M_[p];
    if (Cs.empty()) {
      Cs.assign(leaf_nodes_.size(), std::vector<double>(n_, 0.0));
      Ms = Cs;
      leaf_cons_stamp_[p].assign(leaf_nodes_.size(), -1);
    }
    const int prev_visit = leaf_cons_stamp_[p][li];
    leaf_cons_stamp_[p][li] = k_[p];
    std::vector<double>& C = Cs[li];
    std::vector<double>& M = Ms[li];
    const double w = leaf_cons_w_[p];
    if (pending_stats_on_ && !pending_.empty()) {
      // Before the update below: this visit's bilinear term and the correction it delivers (lumped: the player's
      // previous traversal skipped the leaf, so a late correction arrives with it).
      double bil = 0, corr = 0;
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) {
          const double base = v[h] - added;
          bil += std::fabs(base * (tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h]));
          corr += std::fabs((base * M[h] - C[h]) / w);
        }
      pending_[li].bilinear[p] += bil;
      pending_[li].delivered[p] += corr;
      if (prev_visit != k_[p] - 1) pending_[li].lumped[p] += corr;
      ++pending_[li].visits[p];
    }
    for (const auto& span : support_spans_[p])
      for (int h = span.first; h < span.second; ++h) {
        const double m = tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
        const double base = v[h] - added;
        const float o = static_cast<float>(base * m + (base * M[h] - C[h]) / w);
        out[h] = o;
        C[h] += w * o;
        M[h] += w * m;
      }
    return;
  }
  for (const auto& span : support_spans_[p])
    for (int h = span.first; h < span.second; ++h)
    out[h] = static_cast<float>((v[h] - added) * (tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h]));
}

void Solver::set_average_strategy(int node, const std::vector<int>& dealt, const float* probs) {
  Scope sc;
  const Node& nd = tree_.node(node);
  Deal d;
  d.depth = static_cast<int>(dealt.size());
  for (int i = 0; i < d.depth; ++i)
    d.k[i] = cand_index(dealt[i]);
  float* S = ssum_at(node, d);
  const bool sorted = sorted_hands(d);
  const auto* idx = sorted ? &boards_[board_id(d)].idx : nullptr;
  const int count = sorted ? idx->size() : n_;
  for (int a = 0; a < nd.num_children; ++a)
    for (int h = 0; h < count; ++h)
      S[static_cast<size_t>(a) * n_ + h] = probs[static_cast<size_t>(a) * kNumHands + hand_id_[sorted ? (*idx)[h] : h]];
  if (compact(d)) {
    auto imported = std::make_unique<FloatBuffer>(S, S + static_cast<size_t>(nd.num_children) * n_);
    sum_override_[scale_slot(node, d)] = std::move(imported);
  }
}

void Solver::set_lock(int node, const float* probs) {
  if (prm_.hand_support) throw std::runtime_error("hand_support: fixed root supports, no root replacement or locks");
  if (!shadow_.empty()) throw std::runtime_error("set_lock: not with shadow averages (add_shadow_average)");
  const Node& nd = tree_.node(node);
  if (nd.type != NodeType::kDecision || nd.chance_depth != 0)
    throw std::runtime_error("set_lock: " + tree_.history(node, {}) + " is not a decision node before the first chance node");
  const int A = nd.num_children;
  for (int h = 0; h < n_; ++h) {
    double sum = 0;
    for (int a = 0; a < A; ++a) {
      const float x = probs[static_cast<size_t>(a) * kNumHands + hand_id_[h]];
      if (!std::isfinite(x) || x < 0)
        throw std::runtime_error("set_lock: invalid probability at \"" + tree_.history(node, {}) + "\"");
      sum += x;
    }
    if (std::fabs(sum - 1) > 1e-5)
      throw std::runtime_error("set_lock: row of hand " + std::to_string(hand_id_[h]) + " sums to " +
                               std::to_string(sum) + " at \"" + tree_.history(node, {}) + "\"");
  }
  if (lock_slot_.empty()) lock_slot_.assign(tree_.nodes().size(), -1);
  int slot = lock_slot_[node];
  if (slot < 0) {
    slot = static_cast<int>(lock_full_.size());
    lock_slot_[node] = slot;
    lock_full_.emplace_back();
    lock_local_.emplace_back();
  }
  lock_full_[slot].assign(probs, probs + static_cast<size_t>(A) * kNumHands);
  // Depth 0 is in local hand order (never strength-sorted).
  std::vector<float>& local = lock_local_[slot];
  local.resize(static_cast<size_t>(A) * n_);
  for (int a = 0; a < A; ++a)
    for (int h = 0; h < n_; ++h)
      local[static_cast<size_t>(a) * n_ + h] = probs[static_cast<size_t>(a) * kNumHands + hand_id_[h]];
}

void Solver::clear_locks() {
  lock_slot_.clear();
  lock_full_.clear();
  lock_local_.clear();
}

void Solver::average_rows(int node, const Deal& d, float* sigma) const {
  const int A = tree_.node(node).num_children;
  if (const float* lk = lock_at(node, d)) {
    std::memcpy(sigma, lk, static_cast<size_t>(A) * n_ * sizeof(float));
    return;
  }
  if (noavg_node(node, d)) {
    if (prm_.hand_support) std::fill_n(sigma, static_cast<size_t>(A) * n_, 0.0f);
    support_strategy<true>(const_cast<Solver*>(this)->regret_at(node, d), sigma, A, n_, support_spans_[tree_.node(node).player]);
    return;
  }
  support_strategy<false>(ssum_at(node, d), sigma, A, n_, support_spans_[tree_.node(node).player]);
}

void Solver::current_rows(int node, const Deal& d, float* sigma) {
  if (const float* lk = lock_at(node, d)) {
    std::memcpy(sigma, lk, static_cast<size_t>(tree_.node(node).num_children) * n_ * sizeof(float));
    return;
  }
  current_strategy(node, d, tree_.node(node).player, sigma);
}

std::vector<float> Solver::depth0_tables(int node) const {
  const Node& nd = tree_.node(node);
  if (nd.type != NodeType::kDecision || nd.chance_depth != 0) throw std::runtime_error("depth0_tables: not a depth-0 decision node");
  const size_t off = base_[nd.storage], len = stride_[nd.storage];
  std::vector<float> out;
  for (const FloatBuffer* b : {&regret_, &ssum_, &policy_, &pred_})
    if (b->size() >= off + len) out.insert(out.end(), b->begin() + off, b->begin() + off + len);
  return out;
}

void Solver::init_suit_iso() {
  const char* ev = std::getenv("NLHE_SUIT_ISO");
  if (!ev || std::atoi(ev) == 0 || root_board_.size() != 3 || sub_on_) return;
  uint32_t bmask[4] = {0, 0, 0, 0};
  for (int c : root_board_) bmask[card_suit(c)] |= 1u << card_rank(c);
  std::vector<int> hand_local(kNumHands, -1);
  for (int h = 0; h < n_; ++h) hand_local[hand_id_[h]] = h;
  auto build_swap_perm = [&](int s1, int s2) -> std::vector<int> {
    std::vector<int> perm(n_, -1);
    auto swap_card = [&](int c) {
      int u = card_suit(c);
      if (u == s1) u = s2;
      else if (u == s2) u = s1;
      return (card_rank(c) << 2) | u;
    };
    for (int h = 0; h < n_; ++h) {
      int c0 = swap_card(hc_[h][0]), c1 = swap_card(hc_[h][1]);
      int gh = hands().index[c0][c1];
      int lh = hand_local[gh];
      if (lh < 0) return {};
      perm[h] = lh;
    }
    return perm;
  };
  bool eq[4][4] = {};
  std::vector<int> swap_perm[4][4];
  for (int s1 = 0; s1 < 4; ++s1) {
    eq[s1][s1] = true;
    for (int s2 = s1 + 1; s2 < 4; ++s2) {
      if (bmask[s1] != bmask[s2]) continue;
      auto perm = build_swap_perm(s1, s2);
      if (perm.empty()) continue;
      bool ok = true;
      for (int p = 0; p < 2 && ok; ++p)
        for (int h = 0; h < n_; ++h) {
          float a = range_[p][h], b = range_[p][perm[h]];
          if (std::fabs(a - b) > 1e-6f * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)))) {
            ok = false;
            break;
          }
        }
      if (ok) {
        eq[s1][s2] = eq[s2][s1] = true;
        swap_perm[s1][s2] = perm;
        swap_perm[s2][s1] = perm;
      }
    }
  }
  bool any_eq = false;
  for (int s1 = 0; s1 < 4; ++s1)
    for (int s2 = s1 + 1; s2 < 4; ++s2)
      if (eq[s1][s2]) any_eq = true;
  if (!any_eq) return;
  int card_to_k[kNumCards];
  std::fill_n(card_to_k, kNumCards, -1);
  for (int k = 0; k < K_; ++k) card_to_k[cand_[k]] = k;
  int flop_rep[4];
  for (int s = 0; s < 4; ++s) {
    flop_rep[s] = s;
    for (int s0 = 0; s0 < s; ++s0)
      if (eq[s0][s]) { flop_rep[s] = s0; break; }
  }
  iso_turn_is_canon_.assign(K_, 0);
  iso_turn_perms_.assign(K_, {});
  for (int k = 0; k < K_; ++k) {
    int c = cand_[k], r = card_rank(c), s = card_suit(c);
    int rep_s = flop_rep[s];
    if (s == rep_s) {
      iso_turn_is_canon_[k] = 1;
      iso_turn_canon_.push_back(k);
    } else {
      int kc = card_to_k[(r << 2) | rep_s];
      iso_turn_perms_[kc].push_back(swap_perm[rep_s][s]);
    }
  }
  iso_riv_canon_.assign(K_, {});
  iso_riv_is_canon_.assign(K_, std::vector<uint8_t>(K_, 0));
  iso_riv_perms_.assign(K_, std::vector<std::vector<std::vector<int>>>(K_));
  for (int kt : iso_turn_canon_) {
    int ts = card_suit(cand_[kt]);
    int riv_rep[4];
    for (int s = 0; s < 4; ++s) {
      riv_rep[s] = s;
      if (s == ts) continue;
      for (int s0 = 0; s0 < s; ++s0)
        if (s0 != ts && eq[s0][s]) { riv_rep[s] = s0; break; }
    }
    for (int kr = 0; kr < K_; ++kr) {
      if (kr == kt) continue;
      int c = cand_[kr], r = card_rank(c), s = card_suit(c);
      int rep_s = riv_rep[s];
      if (s == rep_s) {
        iso_riv_is_canon_[kt][kr] = 1;
        iso_riv_canon_[kt].push_back(kr);
      } else {
        int kc = card_to_k[(r << 2) | rep_s];
        iso_riv_perms_[kt][kc].push_back(swap_perm[rep_s][s]);
      }
    }
  }
  iso_on_ = true;
}

template <class F>
void Solver::chance(int node, const Deal& d, int p, const float* rp, const float* ro, float* out, F&& child_fn) {
  const Node& nd = tree_.node(node);
  const int child = nd.first_child;
  const int have = static_cast<int>(root_board_.size()) + d.depth;
  const double scale = 1.0 / (deck_n_ - have - 4);
  const int nk = K_ - (d.depth == 1);
  const uint64_t smask = samp_active_ ? samp_mask(d) : 0;
  const bool use_iso = iso_on_ && (d.depth == 0 || d.depth == 1) && samp_cv_ == 0;
  const bool need_cv = (!use_iso && smask && samp_cv_ > d.depth);
  int active_i[64], active_k[64];
  int na = 0;
  for (int i = 0; i < nk; ++i) {
    const int k = i + (d.depth == 1 && i >= d.k[0]);
    if (use_iso) {
      const bool is_c = d.depth == 0 ? (iso_turn_is_canon_[k] != 0) : (iso_riv_is_canon_[d.k[0]][k] != 0);
      if (!is_c) continue;
    }
    if (smask && !(smask >> k & 1)) continue;
    active_i[na] = i;
    active_k[na] = k;
    ++na;
  }
  Scope sc;
  float* rows = arena().alloc(static_cast<size_t>(need_cv ? nk : na) * n_);
  if (need_cv) std::fill_n(rows, static_cast<size_t>(nk) * n_, 0.0f);
  const bool par = !omp_in_parallel() && prm_.threads > 1 && na > 1;
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads) if (par)
  for (int ai = 0; ai < na; ++ai) {
    Scope inner;
    const int k = active_k[ai];
    const int c = cand_[k];
    float* rp2 = rp ? arena().alloc(n_) : nullptr;
    float* ro2 = arena().alloc(n_);
    Deal d2 = d;
    d2.k[d.depth] = k;
    d2.depth = d.depth + 1;
    if (rp) deal_reach(d2, rp, rp2);
    deal_reach(d2, ro, ro2);
    float* row = rows + static_cast<size_t>(need_cv ? active_i[ai] : ai) * n_;
    if (sorted_hands(d2)) {
      float* ordered = arena().alloc(n_);
      child_fn(child, d2, rp2, ro2, ordered);
      undo_order(d2, ordered, row);
    } else {
      child_fn(child, d2, rp2, ro2, row);
      for (int h : with_card_[c]) row[h] = 0;
    }
  }
  alignas(64) double sum[kNumHands];
  std::fill_n(sum, n_, 0.0);
  if (use_iso) {
    for (int ai = 0; ai < na; ++ai) {
      const int k = active_k[ai];
      const float* row = rows + static_cast<size_t>(ai) * n_;
      for (const auto& span : support_spans_[p])
#pragma omp simd
        for (int h = span.first; h < span.second; ++h) sum[h] += row[h];
      const auto& perms = d.depth == 0 ? iso_turn_perms_[k] : iso_riv_perms_[d.k[0]][k];
      for (const auto& perm : perms) {
        for (const auto& span : support_spans_[p])
          for (int h = span.first; h < span.second; ++h) sum[h] += row[perm[h]];
      }
    }
    if (smask) {
      const int total_c = d.depth == 0 ? static_cast<int>(iso_turn_canon_.size())
                                       : static_cast<int>(iso_riv_canon_[d.k[0]].size());
      const int smp_c = __builtin_popcountll(smask);
      const double mult = static_cast<double>(total_c) / static_cast<double>(smp_c);
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) sum[h] *= mult;
    }
  } else if (!need_cv) {
    for (int ai = 0; ai < na; ++ai) {
      const float* row = rows + static_cast<size_t>(ai) * n_;
      for (const auto& span : support_spans_[p])
#pragma omp simd
        for (int h = span.first; h < span.second; ++h) sum[h] += row[h];
    }
  }
  if (!use_iso && smask && samp_cv_ > d.depth) {
    const uint64_t key = (static_cast<uint64_t>(node) << 8 | static_cast<uint64_t>(d.depth ? d.k[0] + 1 : 0)) << 1 | p;
    std::vector<float>& B = samp_base_[key];
    if (B.empty()) B.assign(static_cast<size_t>(nk) * n_, 0.0f);
    alignas(64) double all[kNumHands] = {};
    std::fill(sum, sum + n_, 0.0);
    for (int i = 0; i < nk; ++i) {
      const int k = i + (d.depth == 1 && i >= d.k[0]);
      float* b = B.data() + static_cast<size_t>(i) * n_;
      const float* row = rows + static_cast<size_t>(i) * n_;
      const bool on = smask >> k & 1;
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) {
          all[h] += b[h];
          if (on) {
            sum[h] += row[h] - b[h];
            b[h] = row[h];
          }
        }
    }
    const int smp = __builtin_popcountll(smask);
    uint64_t cm = 0;
    for (int k = 0; k < K_; ++k)
      if (smask >> k & 1) cm |= 1ull << cand_[k];
    for (const auto& span : support_spans_[p])
      for (int h = span.first; h < span.second; ++h) {
        const int bl = int(cm >> hc_[h][0] & 1) + int(cm >> hc_[h][1] & 1);
        sum[h] = all[h] + sum[h] * double(nk - 2) / (smp - bl);
      }
  } else if (!use_iso && smask) {
    // per hand: (cards it does not block among all nk [+1 at depth 1 counted via blocked]) / (sampled cards it does not block)
    int full = 0, smp = __builtin_popcountll(smask);
    for (int i = 0; i < nk; ++i) ++full;
    uint64_t cm = 0;  // sampled cards as a card mask
    for (int k = 0; k < K_; ++k)
      if (smask >> k & 1) cm |= 1ull << cand_[k];
    for (const auto& span : support_spans_[p])
      for (int h = span.first; h < span.second; ++h) {
        const int b = int(cm >> hc_[h][0] & 1) + int(cm >> hc_[h][1] & 1);
        sum[h] *= double(full - 2) / (smp - b);
      }
  }
  if (sub_on_) {
    const double* ss = sub_scale_[d.depth].data();
    for (const auto& span : support_spans_[p])
      for (int h = span.first; h < span.second; ++h) sum[h] *= ss[h];
  }
  for (const auto& span : support_spans_[p])
#pragma omp simd
    for (int h = span.first; h < span.second; ++h) out[h] = static_cast<float>(sum[h] * scale);
}

void Solver::cfr(int node, const Deal& d, int p, const float* rp, const float* ro, float* out, RiverBatch* batch) {
  if (rivers_ready_ && river_slot_[node] >= 0) {
    std::memcpy(out, river_values_.data() + static_cast<size_t>(river_slot_[node]) * n_, n_ * sizeof(float));
    return;
  }
  if (prm_.batch_showdown && !batch && !batch_nodes_[node].empty()) {
    river_batch(node, d, p, rp, ro, out, 0);
    return;
  }
  if (batch && batch->value[batch_index_[node]]) {
    std::memcpy(out, batch->value[batch_index_[node]], n_ * sizeof(float));
    return;
  }
  if (prm_.hand_support) {
    std::fill_n(out, n_, 0.0f);
  }
  const Node& nd = tree_.node(node);
  switch (nd.type) {
    case NodeType::kFold: {
      const double u = (nd.player == p) ? -nd.added[p] : nd.pot - nd.added[p];
      fold_value(d, ro, out, u, p);
      return;
    }
    case NodeType::kShowdown:
      if (allin_slot_[node] >= 0 && d.depth == 0) allin_value(node, p, ro, out);
      else if (d.depth == 1 && !allin1_slot_.empty() && allin1_slot_[node] >= 0) allin1_value(node, d, p, ro, out);
      else showdown_node(node, d, p, ro, out);
      return;
    case NodeType::kLeaf:
      leaf_value(node, d, p, ro, out, true);
      return;
    case NodeType::kChance:
      chance(node, d, p, rp, ro, out, [&](int c, const Deal& d2, const float* rp2, const float* ro2, float* o2) {
        cfr(c, d2, p, rp2, ro2, o2);
      });
      return;
    case NodeType::kDecision:
      break;
  }
  // A locked node (set_lock) plays lambda and is never read or written (cfr_locked).
  if (const float* lk = lock_at(node, d)) {
    cfr_locked(node, d, p, rp, ro, out, lk);
    return;
  }
  const int A = nd.num_children, n = n_;
  Scope sc;
  const bool noavg = noavg_node(node, d);
  const bool nopol = nopol_node(node, d);
  const bool ua = update_average_ && !noavg;
  const bool fused = compact(d) && A <= 5 && !noavg && !sum_override_[scale_slot(node, d)];
  float* R = nd.player == p && !fused ? regret_at(node, d) : nullptr;
  const bool stored_pol = (prm_.algo == Algo::kDCFR || prm_.algo == Algo::kPCFRPlus);
  float* sigma = batch && nd.player != p ? nullptr :
      stored_pol ? policy_at(node, d) : arena().alloc(static_cast<size_t>(A) * n);
  if (!stored_pol && !(batch && nd.player != p)) current_strategy(node, d, nd.player, sigma);
  // Experimental river DCFR. A chance event replaces the intended open with
  // a uniform action. The opponent sees the action, never the chance event.
  float* intended = nullptr;
  if (prm_.open_mix > 0 && nd.commit[0] == nd.commit[1]) {
    if (batch || fused || prm_.algo != Algo::kDCFR || nopol || compact(d))
      throw std::runtime_error("open_mix requires float DCFR without batching");
    intended = sigma;
    sigma = arena().alloc(static_cast<size_t>(A) * n);
    const float u = prm_.open_mix / A;
    for (int i = 0; i < A * n; ++i) sigma[i] = (1 - prm_.open_mix) * intended[i] + u;
  }
  float* cv = arena().alloc(static_cast<size_t>(nd.player == p ? A : 1) * n);
  float* r2 = arena().alloc(n);
  if (prm_.hand_support) std::fill_n(r2, n, 0.0f);
  // dl-speed P1: children with at least kParMin decision nodes in their subtree run as tasks (par_active_: inside
  // update_player's task-parallel traversal of a chance-free tree); the rest inline. Each child reads its own copy
  // of the reach (the serial loop reused one buffer) and writes its own values, combined below as in the serial loop.
  constexpr int kParMin = 2;
  const bool spawn = par_active_ && !batch && d.depth == 0 && sub_decisions_[node] > kParMin;
  if (nd.player == p) {
    const bool need_r2 = ua || !leaf_nodes_.empty();
    const int first = !batch && terminal_pair(node, d, p, ro, cv) ? 2 : 0;
    if (spawn) {
      float* r2s = need_r2 ? arena().alloc(static_cast<size_t>(A) * n) : nullptr;
      for (int a = first; a < A; ++a) {
        const float* s = sigma + static_cast<size_t>(a) * n;
        float* r2a = need_r2 ? r2s + static_cast<size_t>(a) * n : const_cast<float*>(rp);
        if (need_r2 && prm_.hand_support) std::fill_n(r2a, n, 0.0f);
        if (need_r2)
          for (const auto& span : support_spans_[p])
            for (int h = span.first; h < span.second; ++h) r2a[h] = rp[h] * s[h];
        const int child = nd.first_child + a;
        float* cva = cv + static_cast<size_t>(a) * n;
        if (sub_decisions_[child] >= kParMin) {
#pragma omp task default(none) firstprivate(child, r2a, cva, p, ro) shared(d)
          cfr(child, d, p, r2a, ro, cva, nullptr);
        } else {
          cfr(child, d, p, r2a, ro, cva, nullptr);
        }
      }
#pragma omp taskwait
    } else
    for (int a = first; a < A; ++a) {
      if (batch && batch->value[batch_index_[nd.first_child + a]]) {
        std::memcpy(cv + static_cast<size_t>(a) * n, batch->value[batch_index_[nd.first_child + a]], n * sizeof(float));
        continue;
      }
      const float* s = sigma + static_cast<size_t>(a) * n;
      const float* child_rp = rp;
      if (need_r2) {
        for (const auto& span : support_spans_[p])
          for (int h = span.first; h < span.second; ++h) r2[h] = rp[h] * s[h];
        child_rp = r2;
      }
      cfr(nd.first_child + a, d, p, child_rp, ro, cv + static_cast<size_t>(a) * n, batch);
    }
    if (intended) {
      // Reaches, exported averages and upstream values use the mixed policy.
      // Regrets compare intended actions. The uniform term cancels in their
      // differences, leaving a common (1-epsilon) factor.
      float* S = ua ? ssum_at(node, d) : nullptr;
      float* baseline = arena().alloc(n);
      std::fill_n(baseline, n, 0.0f);
      std::fill_n(out, n, 0.0f);
      for (int a = 0; a < A; ++a)
        for (int h = 0; h < n; ++h) {
          const int i = a*n + h;
          baseline[h] += intended[i] * cv[i];
          out[h] += sigma[i] * cv[i];
          if (ua) S[i] = dstrat_ * S[i] + rp[h] * sigma[i];
        }
      for (int a = 0; a < A; ++a)
        for (int h = 0; h < n; ++h) {
          const int i = a*n + h;
          R[i] = (R[i] > 0 ? dpos_ : dneg_) * R[i] + (1 - prm_.open_mix) * (cv[i] - baseline[h]);
        }
      regret_match(R, intended, A, n);
      return;
    }
    // R2S arm M (set_search_mmd): one test when off; the default kernels below are unchanged.
    if (mmd_on_ && d.depth == 0) {
      mmd_update(node, p, ro, sigma, cv, out);
      return;
    }
    // R2S arm E (set_search_reg): one test when off; the default kernels below are unchanged.
    if (reg_tau0_ > 0 && d.depth == 0) {
      const double tau = reg_tau(node);
      if (tau > 0) {
        reg_update(node, d, p, rp, ro, R, sigma, cv, out, tau);
        return;
      }
    }
    if (fused) {
      const size_t off = offset(node, d), si = scale_slot(node, d);
      auto* next_policy = nopol ? nullptr : policy16_.data() + off;
      const float rs = regret_bound_[p] * (k_[p] + 1);
      // An imported probability table is a physical sum of one, even when
      // the root ranges are tiny. Retain enough scale for that existing sum.
      const float ss = std::max(sum_bound_[p] * (k_[p] + 1),
                                sum_scale_[si] * static_cast<float>(dstrat_) + sum_bound_[p]);
#define PACKED_UPDATE_IMPL(A, SUM) packed_update<A, SUM>(regret16_.data() + off, ssum16_.data() + off, next_policy, sigma, cv, rp, out, n, dpos_, dneg_, dstrat_, regret_scale_[si], sum_scale_[si], rs, ss)
#define PACKED_UPDATE(A) if (ua) { PACKED_UPDATE_IMPL(A, true); } else { PACKED_UPDATE_IMPL(A, false); }
      switch (A) {
        case 1: PACKED_UPDATE(1); break;
        case 2: PACKED_UPDATE(2); break;
        case 3: PACKED_UPDATE(3); break;
        case 4: PACKED_UPDATE(4); break;
        case 5: PACKED_UPDATE(5); break;
      }
#undef PACKED_UPDATE
#undef PACKED_UPDATE_IMPL
      regret_scale_[si] = rs;
      sum_scale_[si] = ss;
      return;
    }
    if (prm_.algo == Algo::kDCFR && A <= 5) {
      float* S = ua ? ssum_at(node, d) : nullptr;
      float* policy = sigma;
      const float dp = dpos_, dn = dneg_, ds = dstrat_;
      const bool wp = !nopol;
      for (const auto& span : support_spans_[p]) switch (A) {
        case 1: if (ua) dcfr_update<1, true, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else if (wp) dcfr_update<1, false, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else dcfr_update<1, false, false>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                break;
        case 2: if (ua) dcfr_update<2, true, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else if (wp) dcfr_update<2, false, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else dcfr_update<2, false, false>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                break;
        case 3: if (ua) dcfr_update<3, true, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else if (wp) dcfr_update<3, false, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else dcfr_update<3, false, false>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                break;
        case 4: if (ua) dcfr_update<4, true, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else if (wp) dcfr_update<4, false, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else dcfr_update<4, false, false>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                break;
        case 5: if (ua) dcfr_update<5, true, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else if (wp) dcfr_update<5, false, true>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                else dcfr_update<5, false, false>(R, S, policy, cv, rp, out, n, dp, dn, ds, span.first, span.second);
                break;
      }
      save_state(node, d, R, S, wp ? policy : nullptr);
      return;
    }
    if (prm_.algo == Algo::kPCFRPlus && A <= 5) {
      float* M = pred_at(node, d);
      float* S = ua ? ssum_at(node, d) : nullptr;
      float* policy = sigma;
      const float dp = static_cast<float>(dpos_), ds = static_cast<float>(dstrat_);
      for (const auto& span : support_spans_[p]) switch (A) {
        case 1: if (ua) pcfr_update<1, true>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                else pcfr_update<1, false>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                break;
        case 2: if (ua) pcfr_update<2, true>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                else pcfr_update<2, false>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                break;
        case 3: if (ua) pcfr_update<3, true>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                else pcfr_update<3, false>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                break;
        case 4: if (ua) pcfr_update<4, true>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                else pcfr_update<4, false>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                break;
        case 5: if (ua) pcfr_update<5, true>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                else pcfr_update<5, false>(R, M, S, policy, cv, rp, out, n, dp, ds, span.first, span.second);
                break;
      }
      return;
    }
    std::fill(out, out + n, 0.0f);
    for (int a = 0; a < A; ++a) {
      const float* s = sigma + static_cast<size_t>(a) * n;
      const float* v = cv + static_cast<size_t>(a) * n;
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) out[h] += s[h] * v[h];
    }
    float* S = ua ? ssum_at(node, d) : nullptr;
    const float dp = static_cast<float>(dpos_), dn = static_cast<float>(dneg_), ds = static_cast<float>(dstrat_);
    if (prm_.algo == Algo::kDCFR) {
      for (int a = 0; a < A; ++a) {
        float* r = R + static_cast<size_t>(a) * n;
        float* sm = ua ? S + static_cast<size_t>(a) * n : nullptr;
        const float* s = sigma + static_cast<size_t>(a) * n;
        const float* v = cv + static_cast<size_t>(a) * n;
        for (const auto& span : support_spans_[p])
#pragma omp simd
          for (int h = span.first; h < span.second; ++h) {
            const float old = r[h];
            r[h] = old * (old > 0 ? dp : dn) + (v[h] - out[h]);
            if (ua) sm[h] = sm[h] * ds + s[h] * rp[h];
          }
      }
      save_state(node, d, R, S, nullptr);
      refresh_policy(node, d);
    } else {
      float* M = pred_at(node, d);
      for (int a = 0; a < A; ++a) {
        float* r = R + static_cast<size_t>(a) * n;
        float* m = M + static_cast<size_t>(a) * n;
        float* sm = ua ? S + static_cast<size_t>(a) * n : nullptr;
        const float* s = sigma + static_cast<size_t>(a) * n;
        const float* v = cv + static_cast<size_t>(a) * n;
        for (const auto& span : support_spans_[p])
#pragma omp simd
          for (int h = span.first; h < span.second; ++h) {
            const float inst = v[h] - out[h];
            r[h] = std::max(r[h] * dp + inst, 0.0f);
            m[h] = inst;
            if (ua) sm[h] = sm[h] * ds + s[h] * rp[h];
          }
      }
      if (prm_.algo == Algo::kPCFRPlus) {
        float* x = arena().alloc(static_cast<size_t>(A) * n);
        for (size_t i = 0; i < static_cast<size_t>(A) * n; ++i) x[i] = R[i] + M[i];
        support_strategy<true>(x, sigma, A, n, support_spans_[p]);
      }
    }
  } else if (spawn && A <= 32) {
    float* r2s = arena().alloc(static_cast<size_t>(A) * n);
    float* vs = arena().alloc(static_cast<size_t>(A) * n);
    bool skip[32];
    for (int a = 0; a < A; ++a) {
      const float* s = sigma + static_cast<size_t>(a) * n;
      float* r2a = r2s + static_cast<size_t>(a) * n;
      if (prm_.hand_support) std::fill_n(r2a, n, 0.0f);
      float max_reach = 0.0f;
      for (const auto& span : support_spans_[1-p])
#pragma omp simd reduction(max:max_reach)
        for (int h = span.first; h < span.second; ++h) {
          r2a[h] = ro[h] * s[h];
          max_reach = std::max(max_reach, r2a[h]);
        }
      const int child = nd.first_child + a;
      skip[a] = max_reach <= 0 && !(pending_traverse_ && leaf_below_[child]);
      float* va = vs + static_cast<size_t>(a) * n;
      const bool sk = skip[a];
      if (sub_decisions_[child] >= kParMin) {
#pragma omp task default(none) firstprivate(child, r2a, va, p, rp, sk) shared(d)
        {
          if (sk) accumulate(child, d, p, rp);
          else cfr(child, d, p, rp, r2a, va, nullptr);
        }
      } else if (sk) {
        accumulate(child, d, p, rp);
      } else {
        cfr(child, d, p, rp, r2a, va, nullptr);
      }
    }
#pragma omp taskwait
    std::fill(out, out + n, 0.0f);
    for (int a = 0; a < A; ++a) {
      if (skip[a]) continue;
      const float* va = vs + static_cast<size_t>(a) * n;
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) out[h] += va[h];
    }
  } else {
    std::fill(out, out + n, 0.0f);
    float* v = cv;
    for (int a = 0; a < A; ++a) {
      const float* s = batch ? nullptr : sigma + static_cast<size_t>(a) * n;
      float max_reach = 0.0f;
      if (batch) {
        const int i = batch_index_[nd.first_child + a];
        r2 = batch->reach[i];
        max_reach = batch->max_reach[i];
      } else {
        for (const auto& span : support_spans_[1-p])
#pragma omp simd reduction(max:max_reach)
          for (int h = span.first; h < span.second; ++h) {
            r2[h] = ro[h] * s[h];
            max_reach = std::max(max_reach, r2[h]);
          }
      }
      if (max_reach <= 0 && !(pending_traverse_ && leaf_below_[nd.first_child + a])) {
        // Opponent never takes this action: counterfactual values below are
        // zero, but the traverser's average strategy and regret discounting
        // must still advance exactly as in a full traversal. (Pending traverse:
        // a subtree with depth-limit leaves is traversed at zero reach instead,
        // to deliver their pending corrections.)
        accumulate(nd.first_child + a, d, p, rp);
        continue;
      }
      cfr(nd.first_child + a, d, p, rp, r2, v, batch);
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) out[h] += v[h];
    }
  }
}

double Solver::reg_tau(int node) const {
  if (!(reg_tau0_ > 0) || t_ >= reg_end_) return 0;
  const double x = 1.0 - static_cast<double>(t_) / reg_end_;
  return reg_tau0_ * tree_.node(node).pot * x * x;
}

// The R2S arm E update of a traverser decision node at chance depth 0 (set_search_reg; tau > 0, in chips): as
// dcfr_update (value <pi, cv> in float, DCFR discounts, average sum, regret matching), with the entropy-gradient
// term m_h tau (log pi~_a - <pi, log pi~>) subtracted from each instantaneous regret (double, then float). Hands
// without compatible opponent mass (m_h <= 0) get the plain increment (their term is zero). Serial (depth 0).
__attribute__((noinline)) void Solver::reg_update(int node, const Deal& d, int p, const float* rp, const float* ro,
                                                  float* R, float* sigma, const float* cv, float* out, double tau) {
  const int A = tree_.node(node).num_children, n = n_;
  double tot = 0, cs[kNumCards] = {0};
  for (int h = 0; h < n; ++h) {
    tot += ro[h];
    cs[hc_[h][0]] += ro[h];
    cs[hc_[h][1]] += ro[h];
  }
  float* S = update_average_ ? ssum_at(node, d) : nullptr;
  const float dp = static_cast<float>(dpos_), dn = static_cast<float>(dneg_), ds = static_cast<float>(dstrat_);
  constexpr double kMix = 1e-8;
  std::vector<double> lg(A);
  std::vector<float> x(A);
  long entries = 0;
  for (int h = 0; h < n; ++h) {
    float value = 0.0f;
    for (int a = 0; a < A; ++a) value += sigma[static_cast<size_t>(a) * n + h] * cv[static_cast<size_t>(a) * n + h];
    const double m = tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
    double base_lg = 0;
    const bool reg = m > 0;
    if (reg) {
      for (int a = 0; a < A; ++a) {
        const double pi = sigma[static_cast<size_t>(a) * n + h];
        lg[a] = std::log((1 - kMix) * pi + kMix / A);
        base_lg += pi * lg[a];
      }
      entries += A;
    }
    float total = 0.0f;
    for (int a = 0; a < A; ++a) {
      const size_t i = static_cast<size_t>(a) * n + h;
      const float old = R[i];
      float inst = cv[i] - value;
      if (reg) inst -= static_cast<float>(m * tau * (lg[a] - base_lg));
      const float r = old * (old > 0 ? dp : dn) + inst;
      R[i] = r;
      if (S) S[i] = S[i] * ds + sigma[i] * rp[h];
      x[a] = std::max(r, 0.0f);
      total += x[a];
    }
    const float inv = total >= kMinTotal ? 1.0f / total : 0.0f;
    const float base = total >= kMinTotal ? 0.0f : 1.0f / A;
    for (int a = 0; a < A; ++a) sigma[static_cast<size_t>(a) * n + h] = x[a] * inv + base;
    out[h] = value;
  }
  save_state(node, d, R, S, sigma);
  ++reg_updates_;
  reg_entries_ += entries;
}

// cfr() at a locked node (a depth-0 decision node, so never inside a river
// batch): lambda is the policy; the traverser's value is the lambda-weighted
// sum of its children (reach times lambda below, as cfr() passes it), the
// opponent's reach is multiplied by lambda; no regret, prediction, policy or
// average-sum entry of the node is read or written.
__attribute__((noinline)) void Solver::cfr_locked(int node, const Deal& d, int p, const float* rp, const float* ro,
                                                  float* out, const float* lk) {
  const Node& nd = tree_.node(node);
  const int A = nd.num_children, n = n_;
  Scope sc;
  float* cv = arena().alloc(static_cast<size_t>(nd.player == p ? A : 1) * n);
  float* r2 = arena().alloc(n);
  if (nd.player == p) {
    const bool need_r2 = update_average_ || !leaf_nodes_.empty();
    const int first = terminal_pair(node, d, p, ro, cv) ? 2 : 0;
    for (int a = first; a < A; ++a) {
      const float* s = lk + static_cast<size_t>(a) * n;
      if (need_r2)
        for (int h = 0; h < n; ++h) r2[h] = rp[h] * s[h];
      cfr(nd.first_child + a, d, p, need_r2 ? r2 : rp, ro, cv + static_cast<size_t>(a) * n);
    }
    std::fill(out, out + n, 0.0f);
    for (int a = 0; a < A; ++a) {
      const float* s = lk + static_cast<size_t>(a) * n;
      const float* v = cv + static_cast<size_t>(a) * n;
      for (int h = 0; h < n; ++h) out[h] += s[h] * v[h];
    }
    return;
  }
  std::fill(out, out + n, 0.0f);
  for (int a = 0; a < A; ++a) {
    const float* s = lk + static_cast<size_t>(a) * n;
    float max_reach = 0.0f;
    for (int h = 0; h < n; ++h) {
      r2[h] = ro[h] * s[h];
      max_reach = std::max(max_reach, r2[h]);
    }
    if (max_reach <= 0 && !(pending_traverse_ && leaf_below_[nd.first_child + a])) {
      accumulate(nd.first_child + a, d, p, rp);
      continue;
    }
    cfr(nd.first_child + a, d, p, rp, r2, cv);
    for (int h = 0; h < n; ++h) out[h] += cv[h];
  }
}

// accumulate() at a locked node: no update here; the reaches below are
// those of cfr().
__attribute__((noinline)) void Solver::accumulate_locked(int node, const Deal& d, int p, const float* rp,
                                                         const float* lk) {
  const Node& nd = tree_.node(node);
  const int A = nd.num_children, n = n_;
  Scope sc;
  float* r2 = update_average_ ? arena().alloc(n) : nullptr;
  for (int a = 0; a < A; ++a) {
    const float* s = lk + static_cast<size_t>(a) * n;
    if (r2)
      for (int h = 0; h < n; ++h) r2[h] = rp[h] * s[h];
    accumulate(nd.first_child + a, d, p, r2 ? r2 : rp);
  }
}

// Equivalent to cfr() with an all-zero opponent reach: discounts the
// traverser's regrets, adds zero instantaneous regret and accumulates the
// average strategy, without terminal evaluation.
void Solver::accumulate(int node, const Deal& d, int p, const float* rp) {
  // R2S arm M (set_search_mmd): below a zero-reach opponent action every row's opponent mass is zero, so M leaves the
  // traverser's rows (policy, logits, magnet; the average sum is the policy) unchanged: nothing to accumulate.
  if (mmd_on_) return;
  if (fast_noavg_ && !deep_leaves_ && (d.depth > 0 || tree_.node(node).type == NodeType::kChance)) return;  // bench_r6/fastexact
  const bool ua = update_average_ && !noavg_node(node, d);
  // The batched river pass has already performed this accumulation.
  if (rivers_ready_ && river_slot_[node] >= 0) return;
  const Node& nd = tree_.node(node);
  if (pending_stats_on_ && nd.type == NodeType::kLeaf && d.depth == 0) pending_skip(node, p);
  if (nd.type == NodeType::kChance) {
    // The dealt cards' subtrees own disjoint tables (and compact scales), so outside a parallel region they are
    // accumulated in parallel like chance() (exact-speed E2, 2026-10-16): a flop root's zero-reach branches otherwise
    // ran their whole turn and river accumulation on one thread. Each subtree's arithmetic is unchanged.
    const bool par = !omp_in_parallel() && prm_.threads > 1;
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads) if (par)
    for (int k = 0; k < K_; ++k) {
      if (d.depth == 1 && k == d.k[0]) continue;
      Scope sc;
      float* rp2 = arena().alloc(n_);
      Deal d2 = d;
      d2.k[d.depth] = k;
      d2.depth = d.depth + 1;
      deal_reach(d2, rp, rp2);
      accumulate(nd.first_child, d2, p, rp2);
    }
    return;
  }
  if (nd.type != NodeType::kDecision) return;
  const int A = nd.num_children, n = n_;
  if (nd.player != p) {
    for (int a = 0; a < A; ++a) accumulate(nd.first_child + a, d, p, rp);
    return;
  }
  if (const float* lk = lock_at(node, d)) {
    accumulate_locked(node, d, p, rp, lk);
    return;
  }
  Scope sc;
  float* sigma = arena().alloc(static_cast<size_t>(A) * n);
  current_strategy(node, d, p, sigma);
  float* R = regret_at(node, d);
  float* S = ua ? ssum_at(node, d) : nullptr;
  const float dp = static_cast<float>(dpos_), dn = static_cast<float>(dneg_), ds = static_cast<float>(dstrat_);
  float* M = prm_.algo == Algo::kDCFR ? nullptr : pred_at(node, d);
  for (int a = 0; a < A; ++a) {
    for (const auto& span : support_spans_[p])
#pragma omp simd
      for (int h = span.first; h < span.second; ++h) {
        const size_t i = static_cast<size_t>(a) * n + h;
        if (M) {
          R[i] = std::max(R[i] * dp, 0.0f);
          M[i] = 0.0f;
        } else {
          R[i] = R[i] * (R[i] > 0 ? dp : dn);
        }
        if (ua) S[i] = S[i] * ds + sigma[i] * rp[h];
      }
  }
  save_state(node, d, R, S, nullptr);
  if (!M || prm_.algo == Algo::kPCFRPlus) refresh_policy(node, d);
  float* r2 = arena().alloc(n);
  if (prm_.hand_support) std::fill_n(r2, n, 0.0f);
  for (int a = 0; a < A; ++a) {
    const float* sa = sigma + static_cast<size_t>(a) * n;
    if (ua) {
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) r2[h] = rp[h] * sa[h];
    } else r2 = const_cast<float*>(rp);
    accumulate(nd.first_child + a, d, p, r2);
  }
}

void Solver::br(int node, const Deal& d, int p, const float* ro, float* out, bool best, RiverBatch* batch) {
  if (rivers_ready_ && river_slot_[node] >= 0) {
    std::memcpy(out, river_values_.data() + static_cast<size_t>(river_slot_[node]) * n_, n_ * sizeof(float));
    return;
  }
  if (prm_.batch_showdown && !batch && !batch_nodes_[node].empty()) {
    river_batch(node, d, p, nullptr, ro, out, best ? 1 : 2);
    return;
  }
  if (batch && batch->value[batch_index_[node]]) {
    std::memcpy(out, batch->value[batch_index_[node]], n_ * sizeof(float));
    return;
  }
  if (prm_.hand_support) std::fill_n(out, n_, 0.0f);
  const Node& nd = tree_.node(node);
  switch (nd.type) {
    case NodeType::kFold: {
      const double u = (nd.player == p) ? -nd.added[p] : nd.pot - nd.added[p];
      fold_value(d, ro, out, u, p);
      return;
    }
    case NodeType::kShowdown:
      if (allin_slot_[node] >= 0 && d.depth == 0) allin_value(node, p, ro, out);
      else if (d.depth == 1 && !allin1_slot_.empty() && allin1_slot_[node] >= 0) allin1_value(node, d, p, ro, out);
      else showdown_node(node, d, p, ro, out);
      return;
    case NodeType::kLeaf:
      leaf_value(node, d, p, ro, out);
      return;
    case NodeType::kChance:
      chance(node, d, p, nullptr, ro, out, [&](int c, const Deal& d2, const float*, const float* ro2, float* o2) {
        br(c, d2, p, ro2, o2, best);
      });
      return;
    case NodeType::kDecision:
      break;
  }
  const int A = nd.num_children, n = n_;
  Scope sc;
  float* sigma = nullptr;
  // A best response keeps a locked node at lambda (constrained BR^lambda);
  // the nodes below it are still best-responded.
  const bool maximize = best && lock_at(node, d) == nullptr;
  if (!maximize || nd.player != p) {
    if (batch && nd.player != p) sigma = nullptr;
    else {
      sigma = arena().alloc(static_cast<size_t>(A) * n);
      average_rows(node, d, sigma);
    }
  }
  float* cv = arena().alloc(static_cast<size_t>(nd.player == p ? A : 1) * n);
  if (nd.player == p) {
    const int first = !batch && terminal_pair(node, d, p, ro, cv) ? 2 : 0;
    for (int a = first; a < A; ++a) br(nd.first_child + a, d, p, ro, cv + static_cast<size_t>(a) * n, best, batch);
    if (br_children_ && d.depth == 0) (*br_children_)[node].assign(cv, cv + static_cast<size_t>(A) * n);
    if (br_freeze_ && maximize) br_freeze_write(node, d, A, cv);  // probe-foa (freeze_unreached_br); null otherwise
    for (const auto& span : support_spans_[p])
      for (int h = span.first; h < span.second; ++h) {
        float v = maximize ? cv[h] : sigma[h] * cv[h];
        for (int a = 1; a < A; ++a) {
          const size_t i = static_cast<size_t>(a) * n + h;
          v = maximize ? std::max(v, cv[i]) : v + sigma[i] * cv[i];
        }
        out[h] = v;
      }
  } else {
    float* r2 = arena().alloc(n);
    if (prm_.hand_support) std::fill_n(r2, n, 0.0f);
    std::fill(out, out + n, 0.0f);
    for (int a = 0; a < A; ++a) {
      const float* s = batch ? nullptr : sigma + static_cast<size_t>(a) * n;
      float max_reach = 0.0f;
      if (batch) {
        const int i = batch_index_[nd.first_child + a];
        r2 = batch->reach[i];
        max_reach = batch->max_reach[i];
      } else {
        for (const auto& span : support_spans_[1-p])
#pragma omp simd reduction(max:max_reach)
          for (int h = span.first; h < span.second; ++h) {
            r2[h] = ro[h] * s[h];
            max_reach = std::max(max_reach, r2[h]);
          }
      }
      if (max_reach <= 0) continue;
      br(nd.first_child + a, d, p, r2, cv, best, batch);
      for (const auto& span : support_spans_[p])
        for (int h = span.first; h < span.second; ++h) out[h] += cv[h];
    }
  }
}

void Solver::run(int iterations) {
  run_impl(iterations, {});
}

void Solver::run_interruptible(int iterations, const std::function<bool()>& stop) {
  run_impl(iterations, stop);
}

void Solver::samp_draw(int kt, int kr) {
  auto rnd = [&](int n) {  // splitmix64
    uint64_t z = (samp_rng_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<int>((z ^ (z >> 31)) % static_cast<uint64_t>(n));
  };
  auto next = [&](std::vector<int>& order, int& pos, int skip, uint64_t taken, const std::vector<int>* pool) {
    for (;;) {
      if (pos >= static_cast<int>(order.size())) {
        order.clear();
        if (pool) {
          for (int k : *pool)
            if (k != skip) order.push_back(k);
        } else {
          for (int k = 0; k < K_; ++k)
            if (k != skip) order.push_back(k);
        }
        for (int i = static_cast<int>(order.size()) - 1; i > 0; --i) std::swap(order[i], order[rnd(i + 1)]);
        pos = 0;
      }
      const int k = order[pos++];
      if (!(taken >> k & 1)) return k;
    }
  };
  samp_turn_ = 0;
  const std::vector<int>* tpool = iso_on_ ? &iso_turn_canon_ : nullptr;
  const int nt = iso_on_ ? std::min(kt, static_cast<int>(iso_turn_canon_.size())) : kt;
  for (int i = 0; i < nt; ++i) samp_turn_ |= 1ull << next(samp_torder_, samp_tpos_[0], -1, samp_turn_, tpool);
  for (int k = 0; k < K_; ++k) {
    if (!(samp_turn_ >> k & 1)) continue;
    samp_river_[k] = 0;
    const std::vector<int>* rpool = iso_on_ ? &iso_riv_canon_[k] : nullptr;
    const int nr = iso_on_ ? std::min(kr, static_cast<int>(iso_riv_canon_[k].size())) : kr;
    for (int i = 0; i < nr; ++i) samp_river_[k] |= 1ull << next(samp_rorder_[k], samp_rpos_[k], k, samp_river_[k], rpool);
  }
}

void Solver::run_impl(int iterations, const std::function<bool()>& stop) {
  omp_set_max_active_levels(1);
  if (restored_iteration_ >= 0)
    throw std::runtime_error("run after restore_average: the average no longer matches the regrets");
  if (shadow_swapped_ >= 0) throw std::runtime_error("run while a shadow average is swapped in (swap_shadow)");
  if (mmd_on_) mmd_check();
  std::vector<float> out(n_);
  int discard_through = 0;
  if (!stop && prm_.skip_discarded_average && prm_.reset_average_pow4 && !leaf_avg_ && leaf_nodes_.empty()) {
    // Existing reset semantics: completed-update count 4^j resets the sum
    // on update 4^j+1. Only omit sums if this run crosses that reset.
    for (int64_t reset = 4; reset < int64_t(t_) + iterations; reset *= 4)
      if (reset >= t_) discard_through = static_cast<int>(reset);
  }
  for (int it = 0; it < iterations; ++it) {
    if (stop && stop()) break;
    ++t_;
    update_average_ = (t_ > discard_through) && (t_ > skip_avg_until_);
    if (samp_kt_) {
      if (!samp_until_ || t_ <= samp_until_) {
        if (!deep_leaves_ || leaf_every_ <= 1 || (t_ - 1) % leaf_every_ == leaf_phase_ || !samp_turn_)
          samp_draw(samp_kt_, samp_kr_);
        samp_active_ = true;
      } else if (samp_kt2_) {
        if (!deep_leaves_ || leaf_every_ <= 1 || (t_ - 1) % leaf_every_ == leaf_phase_ || !samp_turn_)
          samp_draw(samp_kt2_, samp_kr2_);
        samp_active_ = true;
      }
    }
    if (simultaneous_) update_simultaneous(out.data());
    else for (int p = 0; p < 2; ++p) update_player(p, out.data());
    samp_active_ = false;
  }
  update_average_ = true;
}

// One iteration of coherent simultaneous updates (set_simultaneous): player 1's traversal reads player 0's policy
// rows as they were before player 0's update (both players' deltas against one snapshot), then player 0's updated
// rows are put back. Only policies are read across players (regrets and averages are each player's own), so this
// equals computing both deltas first and applying them together.
void Solver::update_simultaneous(float* out) {
  if (prm_.algo != Algo::kDCFR) throw std::runtime_error("simultaneous updates need DCFR (stored policies)");
  if (!river_nodes_.empty()) throw std::runtime_error("simultaneous updates: depth-limited trees only");
  if (!leaf_nodes_.empty() && !leaf_share_)
    throw std::runtime_error("simultaneous updates need leaf_share (one leaf-value snapshot per iteration)");
  size_t total = 0;
  for (const auto& r : sim_rows_) total += r.second;
  sim_saved_.resize(total);
  size_t at = 0;
  for (const auto& r : sim_rows_) {
    std::memcpy(sim_saved_.data() + at, policy_.data() + r.first, r.second * sizeof(float));
    at += r.second;
  }
  update_player(0, out);
  at = 0;
  for (const auto& r : sim_rows_) {  // swap: policy_ <- player 0's rows before its update, saved <- after
    std::swap_ranges(policy_.data() + r.first, policy_.data() + r.first + r.second, sim_saved_.data() + at);
    at += r.second;
  }
  update_player(1, out);
  at = 0;
  for (const auto& r : sim_rows_) {
    std::memcpy(policy_.data() + r.first, sim_saved_.data() + at, r.second * sizeof(float));
    at += r.second;
  }
}

bool Solver::parallel_traverse_ok() {
  if (!par_traverse_ || prm_.threads <= 1 || omp_in_parallel()) return false;
  if (simultaneous_ || pending_traverse_ || pending_stats_on_ || mmd_on_ || reg_tau0_ > 0 || !lock_slot_.empty() ||
      prm_.compact || !river_nodes_.empty())
    return false;
  if (par_chance_free_ < 0) {
    const auto& nodes = tree_.nodes();
    bool free = true;
    for (const Node& nd : nodes) free &= nd.type != NodeType::kChance && nd.chance_depth == 0;
    par_chance_free_ = free;
    sub_decisions_.assign(nodes.size(), 0);
    std::function<int(int)> count = [&](int i) {
      const Node& nd = nodes[i];
      if (nd.type != NodeType::kDecision) return 0;
      int c = 1;
      for (int a = 0; a < nd.num_children; ++a) c += count(nd.first_child + a);
      return sub_decisions_[i] = c;
    };
    count(0);
    // Too little work for a parallel region per update: hands x decision nodes below kParWork (the region's start and
    // the tasks cost more than the serial traversal saves). A size rule, like matvec_batch's n >= 256.
    constexpr long kParWork = 8192;
    if (static_cast<long>(n_) * sub_decisions_[0] < kParWork) par_chance_free_ = 0;
  }
  return par_chance_free_ == 1;
}

int Solver::add_shadow_average(double gamma, int reset_base) {
  if (!std::isfinite(gamma) || gamma < 0) throw std::invalid_argument("add_shadow_average: gamma must be finite and >= 0");
  if (reset_base != 0 && reset_base != 4) throw std::invalid_argument("add_shadow_average: reset_base must be 0 (none) or 4");
  if (t_ != 0 || k_[0] != 0 || k_[1] != 0) throw std::runtime_error("add_shadow_average: the solver must not have run");
  if (prm_.compact) throw std::runtime_error("add_shadow_average: float storage only (compact false)");
  if (!lock_slot_.empty()) throw std::runtime_error("add_shadow_average: not with locks");
  if (mmd_on_) throw std::runtime_error("add_shadow_average: not with search_mmd (its average is the last iterate)");
  for (const Node& nd : tree_.nodes())
    if (nd.type == NodeType::kChance || nd.chance_depth != 0)
      throw std::runtime_error("add_shadow_average: a tree without chance nodes (a depth-limited street) is required");
  Shadow s;
  s.gamma = gamma;
  s.reset_base = reset_base;
  s.sum.assign(ssum_.size(), 0.0f);
  shadow_.push_back(std::move(s));
  return static_cast<int>(shadow_.size()) - 1;
}

void Solver::swap_shadow(int i) {
  if (i < 0 || i >= static_cast<int>(shadow_.size())) throw std::out_of_range("swap_shadow: no such shadow");
  if (shadow_swapped_ >= 0 && shadow_swapped_ != i)
    throw std::runtime_error("swap_shadow: another shadow is swapped in; swap it back first");
  if (restored_iteration_ >= 0)
    throw std::runtime_error("swap_shadow after restore_average: the own average is an earlier iteration's, the shadows "
                             "the latest");
  if (shadow_[i].sum.size() != ssum_.size()) throw std::logic_error("swap_shadow: the shadow's layout differs");
  ssum_.swap(shadow_[i].sum);
  shadow_swapped_ = shadow_swapped_ >= 0 ? -1 : i;
}

// The shadows' weights for this update of p (update_player's dstrat_ rule with each shadow's gamma and restart rule),
// then one pass over p's decision nodes with p's reach under the policies this update's traversal plays: every node's
// policy and reach are those cfr() / accumulate() read before any table of this update is written (the traversal
// updates a node only after its children, and a node's policy never depends on its descendants' tables).
void Solver::shadow_accumulate(int p) {
  const double tm = k_[p];
  std::vector<float> ds(shadow_.size());
  for (size_t i = 0; i < shadow_.size(); ++i) {
    double d = std::pow(tm / (tm + 1), shadow_[i].gamma);
    const int b = shadow_[i].reset_base, kk = k_[p];
    if (b == 4 && kk >= 4 && (kk & (kk - 1)) == 0 && __builtin_ctz(kk) % 2 == 0) d = 0.0;  // kk = 4^j
    ds[i] = static_cast<float>(d);
  }
  shadow_node(0, p, range_[p].data(), ds.data());
}

void Solver::shadow_node(int node, int p, const float* rp, const float* ds) {
  const Node& nd = tree_.node(node);
  if (nd.type != NodeType::kDecision) return;
  const int A = nd.num_children, n = n_;
  if (nd.player != p) {
    for (int a = 0; a < A; ++a) shadow_node(nd.first_child + a, p, rp, ds);
    return;
  }
  Scope sc;
  float* sigma = arena().alloc(static_cast<size_t>(A) * n);
  current_rows(node, Deal{}, sigma);
  const size_t off = offset(node, Deal{});
  for (size_t i = 0; i < shadow_.size(); ++i) {
    float* S = shadow_[i].sum.data() + off;
    const float d = ds[i];
    for (int a = 0; a < A; ++a) {
#pragma omp simd
      for (int h = 0; h < n; ++h) {
        const size_t j = static_cast<size_t>(a) * n + h;
        S[j] = S[j] * d + sigma[j] * rp[h];
      }
    }
  }
  float* r2 = arena().alloc(n);
  for (int a = 0; a < A; ++a) {
    const float* sa = sigma + static_cast<size_t>(a) * n;
    for (int h = 0; h < n; ++h) r2[h] = rp[h] * sa[h];
    shadow_node(nd.first_child + a, p, r2, ds);
  }
}

void Solver::update_player(int p, float* out) {
  if (!shadow_.empty()) shadow_accumulate(p);
  const double tm = k_[p];  // updates this player has completed
  // t^x / (t^x + 1) with the t = 0 case defined as the x -> 0 limit
  // for x = 0 (1/2) and 0 otherwise (avoids pow(0, negative) = inf).
  auto disc_pow = [&](double x) { return tm == 0 ? (x == 0 ? 1.0 : 0.0) : std::pow(tm, x); };
  const double pa = disc_pow(prm_.alpha), pb = disc_pow(prm_.beta);
  switch (prm_.algo) {
    case Algo::kDCFR:
      dpos_ = pa / (pa + 1);
      dneg_ = pb / (pb + 1);
      break;
    case Algo::kPCFRPlus:
      dpos_ = dneg_ = 1.0;
      break;
    case Algo::kPDCFRPlus:
      dpos_ = dneg_ = pa / (pa + 1);
      break;
  }
  dstrat_ = std::pow(tm / (tm + 1), prm_.gamma);
  if (prm_.reset_average_pow4 && k_[p] >= 4) {
    const int kk = k_[p];
    if ((kk & (kk - 1)) == 0 && (__builtin_ctz(kk) % 2 == 0)) dstrat_ = 0.0;  // kk = 4^j
  }
  const auto c0 = std::chrono::steady_clock::now();
  prepare_leaves(leaf_avg_ && t_ > 1, p);
  const auto c1 = std::chrono::steady_clock::now();
  if (!river_nodes_.empty() && !omp_in_parallel()) {
    solve_rivers(p);
    rivers_ready_ = true;
  }
  if (deep_leaves_ && leaf_cons_ && leaf_kappa_ >= 0 && leaf_cons_C_[p].empty()) {
    // A1: chance() visits a deep leaf's items (one per turn card) in parallel; leaf_value creates the mass-consistent
    // tables at a player's first visit, so they are created here, before the traversal (the same zero tables).
    leaf_cons_C_[p].assign(leaf_nodes_.size(), std::vector<double>(n_, 0.0));
    leaf_cons_M_[p] = leaf_cons_C_[p];
    leaf_cons_stamp_[p].assign(leaf_nodes_.size(), -1);
  }
  if (parallel_traverse_ok()) {
    // dl-speed P1: one task-parallel traversal (tasks spawned by cfr below the root; set_parallel_traverse).
    // leaf_value's mass-consistent tables are created at a player's first visit; create them here instead, before the
    // tasks (the same zero tables leaf_value would create; concurrent visits of different leaves must not race on it).
    if (leaf_cons_ && leaf_kappa_ >= 0 && leaf_cons_C_[p].empty() && !leaf_nodes_.empty()) {
      leaf_cons_C_[p].assign(leaf_nodes_.size(), std::vector<double>(n_, 0.0));
      leaf_cons_M_[p] = leaf_cons_C_[p];
      leaf_cons_stamp_[p].assign(leaf_nodes_.size(), -1);
    }
    par_active_ = true;
#pragma omp parallel num_threads(prm_.threads)
#pragma omp single
    cfr(0, Deal{}, p, range_[p].data(), range_[1 - p].data(), out);
    par_active_ = false;
  } else {
    cfr(0, Deal{}, p, range_[p].data(), range_[1 - p].data(), out);
  }
  rivers_ready_ = false;
  const auto c2 = std::chrono::steady_clock::now();
  stats_.boundary_s += std::chrono::duration<double>(c1 - c0).count();
  stats_.traverse_s += std::chrono::duration<double>(c2 - c1).count();
  ++k_[p];
}

void Solver::set_root_reach(const float* r0, const float* r1) {
  if (prm_.hand_support) throw std::runtime_error("hand_support: fixed root supports, no root replacement or locks");
  if (prm_.compact) throw std::runtime_error("set_root_reach needs compact = false");
  range_[0].assign(r0, r0 + n_);
  range_[1].assign(r1, r1 + n_);
  mass_spans_build();  // engine-wp3: the opponent masses' spans follow the new roots' supports
  // engine-wp3: and the packed turn all-in products' columns. NOTE (code review of 2026-11-18, item 2): this rebuilds
  // every pack on every call; free today (the per-leaf callers, flopdl's continuation_leaf and fullgame's sub_reach,
  // run with the turn all-in matrix off), but skip it when the zero pattern is unchanged before turning the matrix
  // on there.
  allin1_pack_build();
}

void Solver::set_allin1_packs(bool on) { g_allin1_packs.store(on); }

void Solver::set_mass_supports(bool on) { g_mass_supports.store(on); }

// engine-wp3 change 4: the spans of support_spans_[q] where q's root reach is nonzero. A player's reach anywhere in
// the tree is the root reach times strategy probabilities (finite, >= 0) and deal zeros, so it is +0 or -0 outside
// these spans; the opponent's card-removal masses (fold, all-in and leaf values) skip those hands, whose terms add a zero
// to accumulators that start at +0 and never become -0: the same sums bit for bit WHENEVER THE OLD RUN IS FINITE.
// (Not otherwise: a strategy probability that is NaN at a hand outside the root support, e.g. from a NaN leaf value
// or an imported average, made the old sums NaN (0 * NaN) and is skipped here; code review of 2026-11-18, item 1.)
// (set_mass_supports(false), test support: the spans are support_spans_.)
void Solver::mass_spans_build() {
  banded_mass_ = false;
  for (int q = 0; q < 2; ++q) {
    if (root_board_.size() >= 4) {
      float lo = std::numeric_limits<float>::max(), hi = 0;
      for (float x : range_[q]) if (x > 0) { lo = std::min(lo, x); hi = std::max(hi, x); }
      if (lo < 1.e-6 * hi) {
        // Preserve ordinary ranges with small tails. At most two hole cards
        // and one future river can block the opponent's root support. If
        // even that many copies of its heaviest card cannot account for
        // almost all the mass, every unconditioned row is well scaled.
        double total = 0, cards[kNumCards] = {};
        card_masses(hc_.data(), range_[q].data(), 0, n_, total, cards);
        const double largest = *std::max_element(cards, cards + kNumCards);
        banded_mass_ |= (7 - root_board_.size()) * largest >= (1 - 1.e-6) * total;
      }
    }
    mass_spans_[q].clear();
    if (!g_mass_supports.load()) {
      mass_spans_[q] = support_spans_[q];
      continue;
    }
    for (const auto& span : support_spans_[q]) {
      int begin = -1;
      for (int h = span.first; h <= span.second; ++h) {
        const bool live = h < span.second && range_[q][h] != 0.0f;
        if (live) {
          if (begin < 0) begin = h;
        } else if (begin >= 0) {
          mass_spans_[q].push_back({begin, h});
          begin = -1;
        }
      }
    }
  }
}

void Solver::external_update(int p, float* out) {
  if (mmd_on_) throw std::runtime_error("external_update: not with search_mmd (R2S's M updates both players at once)");
  if (restored_iteration_ >= 0)
    throw std::runtime_error("external_update after restore_average: the average no longer matches the regrets");
  if (shadow_swapped_ >= 0) throw std::runtime_error("external_update while a shadow average is swapped in");
  if (p == 0) ++t_;
  update_average_ = true;
  update_player(p, out);
}

void Solver::root_cfv(int p, bool best, float* out) {
  prepare_leaves(true);
  if (!river_nodes_.empty() && !omp_in_parallel()) {
    solve_rivers(p, best ? 1 : 2);
    rivers_ready_ = true;
  }
  br(0, Deal{}, p, range_[1 - p].data(), out, best);
  rivers_ready_ = false;
}

EvalResult Solver::evaluate() {
  omp_set_max_active_levels(1);
  prepare_leaves(true);
  EvalResult r;
  r.pot = tree_.node(0).pot;
  std::vector<float> out(n_);
  for (int p = 0; p < 2; ++p) {
    const float* rp = range_[p].data();
    const float* ro = range_[1 - p].data();
    const double z = compat_mass(rp, ro);
    if (!(z > 0)) throw zero_joint_error("evaluate()");
    for (int best = 0; best < 2; ++best) {
      if (!river_nodes_.empty() && !omp_in_parallel()) {
        solve_rivers(p, best ? 1 : 2);
        rivers_ready_ = true;
      }
      br(0, Deal{}, p, ro, out.data(), best != 0);
      rivers_ready_ = false;
      double s = 0;
      for (int h = 0; h < n_; ++h) s += static_cast<double>(rp[h]) * out[h];
      (best ? r.br[p] : r.ev[p]) = s / z;
      if (!std::isfinite(s / z)) throw std::runtime_error("non-finite value in evaluate()");
    }
  }
  return r;
}

void Solver::root_values(int p, bool best, double* out, uint8_t* valid) {
  omp_set_max_active_levels(1);
  prepare_leaves(true);
  std::vector<float> cfv(n_), cfv_br;
  const float* ro = range_[1 - p].data();
  br(0, Deal{}, p, ro, cfv.data(), best);
  if (!best) {
    // Hands never held by p have no meaningful average strategy: report the
    // best-response value (what the hand would earn if it were there).
    cfv_br.resize(n_);
    br(0, Deal{}, p, ro, cfv_br.data(), true);
    for (int h = 0; h < n_; ++h)
      if (range_[p][h] <= 0) cfv[h] = cfv_br[h];
  }
  double tot = 0, cs[kNumCards] = {0};
  long n1 = 0, c1[kNumCards] = {0};  // the opponent's hands with positive reach, in all and per card
  for (int h = 0; h < n_; ++h) {
    tot += ro[h];
    cs[hc_[h][0]] += ro[h];
    cs[hc_[h][1]] += ro[h];
    if (ro[h] > 0) {
      ++n1;
      ++c1[hc_[h][0]];
      ++c1[hc_[h][1]];
    }
  }
  std::fill(out, out + kNumHands, 0.0);
  if (valid) std::fill(valid, valid + kNumHands, 0);
  BandedMass exact;
  if (banded_mass_) for (int h = 0; h < n_; ++h) exact.add(hc_[h][0], hc_[h][1], ro[h]);
  for (int h = 0; h < n_; ++h) {
    if (prm_.hand_support && range_[p][h] <= 0) continue;
    const double m = banded_mass_ ? exact.compatible(hc_[h][0], hc_[h][1], ro[h])
                                  : tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
    // No opponent hand of positive reach is disjoint from h (an integer count: m's rounding residue never divides):
    // h's value is undefined and stays 0, not valid.
    if (m <= 0 || n1 - c1[hc_[h][0]] - c1[hc_[h][1]] + (ro[h] > 0) <= 0) continue;
    if (!std::isfinite(cfv[h])) throw std::runtime_error("non-finite root value");
    out[hand_id_[h]] = cfv[h] / m;
    if (valid) valid[hand_id_[h]] = 1;
  }
}

// probe-foa: root_values(p, false)'s body without the best-response substitution for hands with zero own reach.
void Solver::policy_values(int p, double* out, uint8_t* valid) {
  omp_set_max_active_levels(1);
  prepare_leaves(true);
  std::vector<float> cfv(n_);
  const float* ro = range_[1 - p].data();
  br(0, Deal{}, p, ro, cfv.data(), false);
  double tot = 0, cs[kNumCards] = {0};
  long n1 = 0, c1[kNumCards] = {0};
  for (int h = 0; h < n_; ++h) {
    tot += ro[h];
    cs[hc_[h][0]] += ro[h];
    cs[hc_[h][1]] += ro[h];
    if (ro[h] > 0) {
      ++n1;
      ++c1[hc_[h][0]];
      ++c1[hc_[h][1]];
    }
  }
  std::fill(out, out + kNumHands, 0.0);
  if (valid) std::fill(valid, valid + kNumHands, 0);
  BandedMass exact;
  if (banded_mass_) for (int h = 0; h < n_; ++h) exact.add(hc_[h][0], hc_[h][1], ro[h]);
  for (int h = 0; h < n_; ++h) {
    const double m = banded_mass_ ? exact.compatible(hc_[h][0], hc_[h][1], ro[h])
                                  : tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
    if (m <= 0 || n1 - c1[hc_[h][0]] - c1[hc_[h][1]] + (ro[h] > 0) <= 0) continue;
    if (!std::isfinite(cfv[h])) throw std::runtime_error("non-finite policy value");
    out[hand_id_[h]] = cfv[h] / m;
    if (valid) valid[hand_id_[h]] = 1;
  }
}

// EV from the tree root for each hand at one public node. The caller supplies
// the opponent's reach at this node, including action and board removal.
void Solver::node_policy_values(int node, const std::vector<int>& dealt, int p,
                                const std::vector<double>& opponent, std::vector<double>& values) {
  if (opponent.size() != kNumHands || dealt.size() > 2)
    throw std::runtime_error("invalid node reaches or deal");
  Deal d;
  d.depth = static_cast<int>(dealt.size());
  for (int i = 0; i < d.depth; ++i) d.k[i] = cand_index(dealt[i]);
  const uint64_t dead = card_mask(dealt) | card_mask(tree_.root().board);
  std::vector<float> reach(n_), cfv(n_);
  double total = 0, cards[kNumCards] = {};
  for (int h = 0; h < n_; ++h) {
    reach[h] = static_cast<float>(opponent[hand_id_[h]]);
    total += reach[h];
    for (int card : hc_[h]) cards[card] += reach[h];
  }
  if (sorted_hands(d)) {
    std::vector<float> sorted_reach(n_), sorted_cfv(n_);
    deal_reach(d, reach.data(), sorted_reach.data());
    br(node, d, p, sorted_reach.data(), sorted_cfv.data(), false);
    undo_order(d, sorted_cfv.data(), cfv.data());
  } else {
    br(node, d, p, reach.data(), cfv.data(), false);
  }
  values.assign(kNumHands, 0);
  BandedMass exact;
  if (banded_mass_) for (int h = 0; h < n_; ++h) exact.add(hc_[h][0], hc_[h][1], reach[h]);
  for (int h = 0; h < n_; ++h) {
    const int a = hc_[h][0], b = hc_[h][1];
    const double mass = banded_mass_ ? exact.compatible(a, b, reach[h]) : total - cards[a] - cards[b] + reach[h];
    if (mass > 0 && !(dead & ((1ull << a) | (1ull << b))))
      values[hand_id_[h]] = cfv[h] / mass;
  }
}

int Solver::freeze_unreached_br(int p) {
  if (prm_.compact) throw std::runtime_error("freeze_unreached_br: float storage only (compact false)");
  if (!lock_slot_.empty()) throw std::runtime_error("freeze_unreached_br: not with locks");
  if (shadow_swapped_ >= 0) throw std::runtime_error("freeze_unreached_br: not while a shadow average is swapped in");
  std::vector<uint8_t> z(n_, 0);
  int count = 0;
  for (int h = 0; h < n_; ++h)
    if (!(range_[p][h] > 0)) z[h] = 1, ++count;
  if (count == 0) return 0;
  omp_set_max_active_levels(1);
  prepare_leaves(true);
  std::vector<float> cfv(n_);
  br_freeze_ = z.data();
  try {
    br(0, Deal{}, p, range_[1 - p].data(), cfv.data(), true);
  } catch (...) {
    br_freeze_ = nullptr;
    throw;
  }
  br_freeze_ = nullptr;
  return count;
}

// At a decision node of p inside freeze_unreached_br's best-response pass (cv: the children's best-response values,
// [action][n_] in this deal's hand order): each marked hand's average-sum row becomes the indicator of its first
// maximal action, so average_strategy_rows reads exactly that pure action (sum 1). A sorted deal (a 5-card board) holds
// its rows in the board's hand order (boards_[board_id(d)].idx, as set_average_strategy maps them).
void Solver::br_freeze_write(int node, const Deal& d, int A, const float* cv) {
  float* S = ssum_at(node, d);
  const bool sorted = sorted_hands(d);
  const auto* idx = sorted ? &boards_[board_id(d)].idx : nullptr;
  const int count = sorted ? static_cast<int>(idx->size()) : n_;
  for (int k = 0; k < count; ++k) {
    if (!br_freeze_[sorted ? (*idx)[k] : k]) continue;
    int best = 0;
    for (int a = 1; a < A; ++a)
      if (cv[static_cast<size_t>(a) * n_ + k] > cv[static_cast<size_t>(best) * n_ + k]) best = a;
    for (int a = 0; a < A; ++a) S[static_cast<size_t>(a) * n_ + k] = a == best ? 1.0f : 0.0f;
  }
}

std::array<std::vector<double>, 2> Solver::node_ranges(int node, const std::vector<int>& dealt) const {
  Scope sc;
  std::vector<int> path;
  for (int i = node; i >= 0; i = tree_.node(i).parent) path.push_back(i);
  std::reverse(path.begin(), path.end());
  std::array<std::vector<double>, 2> r;
  for (int q = 0; q < 2; ++q) r[q].assign(range_[q].begin(), range_[q].end());
  Deal d;
  size_t used = 0;
  for (size_t k = 0; k + 1 < path.size(); ++k) {
    const Node& nd = tree_.node(path[k]);
    const int child = path[k + 1];
    if (nd.type == NodeType::kChance) {
      if (used >= dealt.size()) throw std::runtime_error("node_ranges: missing dealt card");
      const int c = dealt[used++];
      d.k[d.depth] = cand_index(c);
      d.depth += 1;
      for (int q = 0; q < 2; ++q)
        for (int h : with_card_[c]) r[q][h] = 0;
      continue;
    }
    const int A = nd.num_children, a = child - nd.first_child;
    std::vector<float> sigma(static_cast<size_t>(A) * n_);
    average_rows(path[k], d, sigma.data());
    if (sorted_hands(d)) {
      // River-level tables are stored in the board's strength order.
      const auto& idx = boards_[board_id(d)].idx;
      std::vector<double> nr(n_, 0.0);
      for (size_t j = 0; j < idx.size(); ++j)
        nr[idx[j]] = r[nd.player][idx[j]] * sigma[static_cast<size_t>(a) * n_ + j];
      r[nd.player] = nr;
    } else {
      for (int h = 0; h < n_; ++h) r[nd.player][h] *= sigma[static_cast<size_t>(a) * n_ + h];
    }
  }
  std::array<std::vector<double>, 2> out = {std::vector<double>(kNumHands, 0.0), std::vector<double>(kNumHands, 0.0)};
  for (int q = 0; q < 2; ++q)
    for (int h = 0; h < n_; ++h) out[q][hand_id_[h]] = r[q][h];
  return out;
}

std::vector<ContinuationBudget> Solver::continuation_budget() const {
  // Joint weight of compatible (h0, h1) pairs avoiding the cards in `bm` (1326 layout).
  // (exactly 0 when no compatible pair has positive weight on both sides: the pairs counted in integers)
  auto pair_mass = [](const std::array<std::vector<double>, 2>& r, uint64_t bm) {
    double tot = 0, cs[kNumCards] = {0};
    long n1 = 0, c1[kNumCards] = {0};
    for (int h = 0; h < kNumHands; ++h) {
      const auto& hc = hands().cards[h];
      if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
      tot += r[1][h];
      cs[hc[0]] += r[1][h];
      cs[hc[1]] += r[1][h];
      if (r[1][h] > 0) {
        ++n1;
        ++c1[hc[0]];
        ++c1[hc[1]];
      }
    }
    double z = 0;
    long pairs = 0;
    for (int h = 0; h < kNumHands; ++h) {
      const auto& hc = hands().cards[h];
      if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
      z += r[0][h] * (tot - cs[hc[0]] - cs[hc[1]] + r[1][h]);
      if (r[0][h] > 0) pairs += n1 - c1[hc[0]] - c1[hc[1]] + (r[1][h] > 0);
    }
    return pairs > 0 ? z : 0.0;
  };
  const uint64_t root_mask = card_mask(root_board_);
  const double z = pair_mass(node_ranges(0, {}), root_mask);
  if (!(z > 0)) throw zero_joint_error("continuation_budget()");
  const double pot0 = tree_.node(0).pot;
  const int have = static_cast<int>(root_board_.size());
  std::vector<ContinuationBudget> out;
  std::vector<int> dealt;
  for (int i = 0; i < static_cast<int>(tree_.nodes().size()); ++i) {
    const Node& nd = tree_.node(i);
    if (nd.type != NodeType::kChance && nd.type != NodeType::kLeaf) continue;
    const int street = nd.type == NodeType::kChance ? nd.street : nd.street + 1;
    // Sum over the chance cards dealt before this node; each ordered deal has
    // probability 1 / prod_j (deck - board - j - 4) given both hands.
    double p = 0;
    std::function<void(double)> deal = [&](double w) {
      if (static_cast<int>(dealt.size()) == nd.chance_depth) {
        p += w * pair_mass(node_ranges(i, dealt), root_mask | card_mask(dealt));
        return;
      }
      const double scale = 1.0 / (deck_n_ - have - static_cast<int>(dealt.size()) - 4);
      for (int c : cand_) {
        if (std::find(dealt.begin(), dealt.end(), c) != dealt.end()) continue;
        dealt.push_back(c);
        deal(w * scale);
        dealt.pop_back();
      }
    };
    deal(1.0);
    p /= z;
    auto it = std::find_if(out.begin(), out.end(), [&](const ContinuationBudget& b) { return b.street == street; });
    if (it == out.end()) {
      out.push_back(ContinuationBudget{street, 0, 0});
      it = out.end() - 1;
    }
    it->reach += p;
    it->pot_growth += p * nd.pot / pot0;
  }
  std::sort(out.begin(), out.end(),
            [](const ContinuationBudget& a, const ContinuationBudget& b) { return a.street < b.street; });
  return out;
}

double Solver::br_value(int p) {
  omp_set_max_active_levels(1);
  prepare_leaves(true);
  std::vector<float> out(n_);
  const float* rp = range_[p].data();
  const float* ro = range_[1 - p].data();
  const double z = compat_mass(rp, ro);
  if (!(z > 0)) throw zero_joint_error("br_value()");
  if (!river_nodes_.empty() && !omp_in_parallel()) {
    solve_rivers(p, 1);
    rivers_ready_ = true;
  }
  br(0, Deal{}, p, ro, out.data(), true);
  rivers_ready_ = false;
  double s = 0;
  for (int h = 0; h < n_; ++h) s += static_cast<double>(rp[h]) * out[h];
  if (!std::isfinite(s / z)) throw std::runtime_error("non-finite value in br_value()");
  return s / z;
}

double Solver::br_value_children(int p, std::vector<std::vector<float>>* children) {
  children->assign(tree_.nodes().size(), {});
  struct Reset {
    std::vector<std::vector<float>>** slot;
    ~Reset() { *slot = nullptr; }
  } reset{&br_children_};
  br_children_ = children;
  return br_value(p);
}

EvalResult Solver::evaluate_br() {
  omp_set_max_active_levels(1);
  prepare_leaves(true);
  EvalResult r;
  r.pot = tree_.node(0).pot;
  std::vector<float> out(n_);
  for (int p = 0; p < 2; ++p) {
    const float* rp = range_[p].data();
    const float* ro = range_[1 - p].data();
    const double z = compat_mass(rp, ro);
    if (!(z > 0)) throw zero_joint_error("evaluate_br()");
    if (!river_nodes_.empty() && !omp_in_parallel()) {
      solve_rivers(p, 1);
      rivers_ready_ = true;
    }
    br(0, Deal{}, p, ro, out.data(), true);
    rivers_ready_ = false;
    double s = 0;
    for (int h = 0; h < n_; ++h) s += static_cast<double>(rp[h]) * out[h];
    r.br[p] = s / z;
    if (!std::isfinite(r.br[p])) throw std::runtime_error("non-finite value in evaluate_br()");
  }
  return r;
}

std::vector<float> Solver::current_policy(int node) const {
  const Node& nd = tree_.node(node);
  if (nd.type != NodeType::kDecision || nd.chance_depth != 0)
    throw std::runtime_error("current_policy: not a decision node before the first chance node");
  Scope sc;
  const size_t count = static_cast<size_t>(nd.num_children) * n_;
  float* sigma = arena().alloc(count);
  // current_rows reads the stored policy (DCFR) or regret-matches into the arena; it writes no solver state.
  const_cast<Solver*>(this)->current_rows(node, Deal{}, sigma);
  return std::vector<float>(sigma, sigma + count);
}

std::vector<double> Solver::leaf_range(int node, int p) const {
  std::vector<double> out(kNumHands, 0.0);
  const int li = leaf_slot_[node];
  if (li < 0) throw std::runtime_error("not a leaf node");
  if (tree_.node(node).chance_depth != 0) throw std::runtime_error("leaf_range: a leaf below a chance node (A1)");
  for (int h = 0; h < n_; ++h) out[hand_id_[h]] = leaf_reach_[p][static_cast<size_t>(li) * n_ + h];
  return out;
}

const std::vector<int>& Solver::hand_cards_local(int h) const {
  thread_local std::vector<int> v(2);
  v[0] = hc_[h][0];
  v[1] = hc_[h][1];
  return v;
}

std::vector<float> Solver::average_strategy(int node, const std::vector<int>& dealt) const {
  Scope sc;
  const Node& nd = tree_.node(node);
  Deal d;
  d.depth = static_cast<int>(dealt.size());
  for (int i = 0; i < d.depth; ++i)
    d.k[i] = cand_index(dealt[i]);
  const int A = nd.num_children;
  if (const float* lk = lock_at(node, d)) {
    // The table the traversals read (local hand order), on the solver's hands; the hands outside the solver
    // (never traversed) keep the supplied values, so an unchanged lock returns lambda bit for bit.
    std::vector<float> full = lock_full_[lock_slot_[node]];
    for (int a = 0; a < A; ++a)
      for (int h = 0; h < n_; ++h)
        full[static_cast<size_t>(a) * kNumHands + hand_id_[h]] = lk[static_cast<size_t>(a) * n_ + h];
    return full;
  }
  std::vector<float> local(static_cast<size_t>(A) * n_, 1.0f / A);
  support_strategy<false>(ssum_at(node, d), local.data(), A, n_, support_spans_[nd.player]);
  std::vector<float> full(static_cast<size_t>(A) * kNumHands, 1.0f / A);
  const bool sorted = sorted_hands(d);
  const auto* idx = sorted ? &boards_[board_id(d)].idx : nullptr;
  const int count = sorted ? idx->size() : n_;
  for (int a = 0; a < A; ++a)
    for (int h = 0; h < count; ++h)
      full[static_cast<size_t>(a) * kNumHands + hand_id_[sorted ? (*idx)[h] : h]] = local[static_cast<size_t>(a) * n_ + h];
  return full;
}

void Solver::export_profile(const std::string& path, bool current_street_only) const {
  std::ofstream bin(path + ".bin", std::ios::binary);
  std::ostringstream js;
  const State& root = tree_.root();
  js << "{\"version\": 1, \"root\": {\"street\": \"" << street_name(root.street) << "\", \"board\": \""
     << cards_str(root.board) << "\", \"pot_start\": " << root.pot_start << ", \"commit\": [" << root.commit[0]
     << ", " << root.commit[1] << "], \"stack\": [" << root.stack[0] << ", " << root.stack[1]
     << "], \"to_act\": " << root.to_act << ", \"last_raise\": " << root.last_raise
     << ", \"num_raises\": " << root.num_raises << ", \"sb\": " << root.sb << ", \"bb\": " << root.bb << "}";
  js << ", \"ranges\": [";
  for (int p = 0; p < 2; ++p) {
    std::vector<double> full(kNumHands, 0.0);
    for (int h = 0; h < n_; ++h) full[hand_id_[h]] = range_[p][h];
    js << (p ? ", [" : "[");
    for (int h = 0; h < kNumHands; ++h) js << (h ? "," : "") << full[h];
    js << "]";
  }
  js << "], \"abstraction\": {";
  bool first_street = true;
  for (int s = root.street; s <= kRiver; ++s) {
    const StreetAbstraction& a = tree_.abstraction().street[s];
    js << (first_street ? "" : ", ") << "\"" << street_name(s) << "\": " << street_abstraction_to_json(a);
    first_street = false;
  }
  js << "}";
  if (current_street_only) js << ", \"scope\": \"current_street\"";
  if (!export_extra_.empty()) js << ", " << export_extra_;
  js << ", \"nodes\": [";
  size_t offset = 0;
  bool first = true;
  for (int i = 0; i < static_cast<int>(tree_.nodes().size()); ++i) {
    const Node& nd = tree_.node(i);
    if (nd.type != NodeType::kDecision || (current_street_only && nd.chance_depth != 0)) continue;
    std::vector<std::vector<int>> deals;
    if (nd.chance_depth == 0) deals.push_back({});
    else if (nd.chance_depth == 1)
      for (int c : cand_) deals.push_back({c});
    else
      for (int c1 : cand_)
        for (int c2 : cand_)
          if (c1 != c2) deals.push_back({c1, c2});
    std::vector<std::string> acts;
    for (int a = 0; a < nd.num_children; ++a) acts.push_back(tree_.node(nd.first_child + a).token);
    for (const auto& dealt : deals) {
      std::vector<int> board = root_board_;
      board.insert(board.end(), dealt.begin(), dealt.end());
      std::vector<float> s = average_strategy(i, dealt);
      bin.write(reinterpret_cast<const char*>(s.data()), sizeof(float) * s.size());
      js << (first ? "" : ", ") << "{\"key\": " << json_escape(cards_str(board) + "|" + tree_.history(i, dealt))
         << ", \"player\": " << int(nd.player) << ", \"actions\": [";
      for (size_t a = 0; a < acts.size(); ++a) js << (a ? ", " : "") << json_escape(acts[a]);
      js << "], \"offset\": " << offset << "}";
      offset += s.size();
      first = false;
    }
  }
  js << "]}\n";
  std::ofstream(path + ".json") << js.str();
}


// mvs_real research hooks (solver.h).
void Solver::mvs_values(int node, int p, const float* ro, bool best, float* out, const std::vector<int>* cards) {
  omp_set_max_active_levels(1);
  const Node& nd = tree_.node(node);
  if (nd.chance_depth != 0) throw std::runtime_error("mvs_values: chance depth 0 only");
  if (nd.type != NodeType::kChance || !cards) {
    br(node, Deal{}, p, ro, out, best);
    return;
  }
  const int m = static_cast<int>(cards->size());
  const double scale = 1.0 / (deck_n_ - static_cast<int>(root_board_.size()) - 4) * K_ / m;
  std::vector<float> rows(static_cast<size_t>(m) * n_);
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads)
  for (int i = 0; i < m; ++i) {
    Scope inner;
    Deal d2;
    d2.depth = 1;
    d2.k[0] = (*cards)[i];
    float* ro2 = arena().alloc(n_);
    deal_reach(d2, ro, ro2);
    float* row = rows.data() + static_cast<size_t>(i) * n_;
    br(nd.first_child, d2, p, ro2, row, best);
    for (int h : with_card_[cand_[d2.k[0]]]) row[h] = 0;
  }
  for (int h = 0; h < n_; ++h) {
    double s = 0;
    for (int i = 0; i < m; ++i) s += rows[static_cast<size_t>(i) * n_ + h];
    out[h] = static_cast<float>(s * scale);
  }
}

size_t Solver::mvs_offset(int node, int k0, int k1, const uint16_t** idx, int* count) const {
  if (prm_.compact) throw std::runtime_error("mvs_offset: float storage only");
  Deal d;
  d.depth = (k0 >= 0) + (k1 >= 0);
  d.k[0] = k0;
  d.k[1] = k1;
  if (sorted_hands(d)) {
    const auto& ix = boards_[board_id(d)].idx;
    *idx = ix.data();
    *count = static_cast<int>(ix.size());
  } else {
    *idx = nullptr;
    *count = n_;
  }
  return offset(node, d);
}

}  // namespace nlhe
