// The v1 populations' generator, checked per query (v1_generator.h).
#include "v1_generator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <tuple>

#include "cards.h"
#include "v1_generator_data.h"

namespace nlhe {
namespace {

// The KS / Hoeffding bands' false-rejection probability per test (a generator draw leaves a band with probability at
// most this: DKW-Massart P(D_n > e) <= 2 exp(-2 n e^2); Hoeffding P(share < q - t) <= exp(-2 n t^2)).
constexpr double kAlpha = 1e-9;
// Slack for the 6-significant-digit rounding of the generator's weights (it moves the empirical distribution by
// < 1e-5 in either test).
constexpr double kBandSlack = 1e-4;

double band(long n) { return std::sqrt(std::log(2.0 / kAlpha) / (2.0 * static_cast<double>(n))); }

bool in_list(const uint32_t* list, int n, uint32_t x) { return std::binary_search(list, list + n, x); }

// The valid hands of the board (full deck: every hand off the board).
std::vector<int> valid_hands(const std::vector<int>& board) {
  const uint64_t bm = card_mask(board);
  std::vector<int> v;
  for (int h = 0; h < kNumHands; ++h) {
    const auto& c = hands().cards[h];
    if (!(bm >> c[0] & 1) && !(bm >> c[1] & 1)) v.push_back(h);
  }
  return v;
}

// Python's round (half to even) of a double, as nlhe_panel's int(round(frac * n)).
long py_round(double x) { return static_cast<long>(std::nearbyint(x)); }

// The standard normal CDF.
double phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// Kolmogorov-Smirnov statistic of the sorted sample against the CDF F.
template <class F>
double ks(std::vector<double> x, F cdf) {
  std::sort(x.begin(), x.end());
  const double n = static_cast<double>(x.size());
  double d = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    const double f = cdf(x[i]);
    d = std::max(d, std::max((i + 1) / n - f, f - i / n));
  }
  return d;
}

std::string fmt(double x) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.4g", x);
  return b;
}

// Each family's test on one player's weights over the valid hands: "" when it passes, else the first failed test.
std::string test_uniform(const std::vector<double>& w) {
  for (double x : w)
    if (!(x > 0) || x != w[0]) return "not one positive weight on every valid hand";
  return "";
}

std::string test_top(const std::vector<double>& w, const std::vector<int>& valid, const std::vector<int>& order,
                     bool polarized) {
  const long n = static_cast<long>(valid.size());
  const long k = py_round((polarized ? v1gen::kPolarFrac : v1gen::kSparseFrac) * static_cast<double>(n));
  std::vector<double> want(kNumHands, 0.0);
  for (long i = 0; i < n; ++i)
    if (i >= n - k || (polarized && i < k)) want[order[i]] = 1.0;
  for (size_t i = 0; i < valid.size(); ++i)
    if (w[i] != want[valid[i]])
      return std::string("not 1 on the ") + (polarized ? "bottom and top " : "top ") + std::to_string(k) +
             " valid hands by strength and 0 elsewhere";
  return "";
}

// The rank-independence tests (contract-r9small, 2026-10-29; the contract-r9q review's RECOMMENDED 2; v1_generator.h).
// A lognormal / random draw weighs every hand by an i.i.d. draw, so its weights in the strength order (and the kept
// hands' strength ranks) are exchangeable; each test below leaves such a draw with probability at most kAlpha, for
// every n, with no slack (the 6-digit rounding is a monotone map of i.i.d. draws: exchangeability survives it).
std::string test_rank(const std::vector<double>& x, const char* what) {
  int64_t s = 0, tied = 0;
  v1_kendall(x, &s, &tied);
  const double e = v1_kendall_band(static_cast<long>(x.size())) + static_cast<double>(tied);
  if (std::fabs(static_cast<double>(s)) > e)
    return std::string(what) + " depend on hand strength: Kendall S " + std::to_string(s) + " outside +-" + fmt(e);
  return "";
}

// The kept hands' strength ranks (positions 0..n-1 in the strength order) against a uniform k-subset.
std::string test_kept_ranks(const std::vector<double>& x) {
  const long n = static_cast<long>(x.size());
  long k = 0;
  int64_t twice = 0;  // 2 (the kept ranks' sum - k (n - 1) / 2), exact
  for (long i = 0; i < n; ++i)
    if (x[i] > 0) ++k, twice += 2 * static_cast<int64_t>(i) - (n - 1);
  const double dev = 0.5 * static_cast<double>(twice), e = v1_rank_sum_band(k, n);
  if (std::fabs(dev) > e)
    return "kept hands depend on hand strength: their strength-rank sum is off its mean by " + fmt(dev) + ", outside +-" +
           fmt(e);
  return "";
}

// w: one player's weights over the valid hands (ascending hand index); ws: the same weights in the strength order.
std::string test_lognormal(const std::vector<double>& w, const std::vector<double>& ws) {
  std::vector<double> lx;
  lx.reserve(w.size());
  for (double x : w) {
    if (!(x > 0)) return "a weight <= 0";
    if (!v1_six_digits(x)) return "a weight with more than 6 significant digits";
    lx.push_back(std::log(x));
  }
  const double d = ks(lx, phi), e = band(static_cast<long>(lx.size())) + kBandSlack;
  if (d > e) return "log weights off N(0, 1): KS " + fmt(d) + " > " + fmt(e);
  return test_rank(ws, "weights");
}

std::string test_random(const std::vector<double>& w, const std::vector<double>& ws) {
  std::vector<double> kept;
  for (double x : w) {
    if (!(x >= 0 && x <= 1)) return "a weight outside [0, 1]";
    if (!v1_six_digits(x)) return "a weight with more than 6 significant digits";
    if (x > 0) kept.push_back(x);
  }
  const long n = static_cast<long>(w.size());
  const double share = static_cast<double>(kept.size()) / static_cast<double>(n), t = band(n);
  if (kept.empty() || share < 0.2 - t || share > 0.9 + t)
    return "kept share " + fmt(share) + " outside [0.2, 0.9] +- " + fmt(t);
  const double d = ks(kept, [](double x) { return std::min(1.0, std::max(0.0, x)); });
  const double e = band(static_cast<long>(kept.size())) + kBandSlack;
  if (d > e) return "kept weights off U(0, 1): KS " + fmt(d) + " > " + fmt(e);
  // Which hands are kept, and the kept weights' order, against the strength order.
  const std::string r = test_kept_ranks(ws);
  if (!r.empty()) return r;
  std::vector<double> kept_ws;
  for (double x : ws)
    if (x > 0) kept_ws.push_back(x);
  return test_rank(kept_ws, "kept weights");
}

// The class index (kClassNames) of a hand.
int hand_class(int h) {
  static const std::vector<int> table = [] {
    std::vector<int> t(kNumHands, -1);
    static const char* ranks = "23456789TJQKA";
    for (int i = 0; i < kNumHands; ++i) {
      const auto& c = hands().cards[i];
      const int hi = std::max(card_rank(c[0]), card_rank(c[1])), lo = std::min(card_rank(c[0]), card_rank(c[1]));
      std::string name{ranks[hi], ranks[lo]};
      if (hi != lo) name += card_suit(c[0]) == card_suit(c[1]) ? "s" : "o";
      for (int k = 0; k < 169; ++k)
        if (name == v1gen::kClassNames[k]) t[i] = k;
    }
    return t;
  }();
  return table[h];
}

std::string test_pfr(const std::vector<double>& w, const std::vector<int>& valid, int range) {
  for (size_t i = 0; i < valid.size(); ++i)
    if (w[i] != v1gen::kPfrV1[range].w[hand_class(valid[i])])
      return std::string("not PFR-v1 ") + v1gen::kPfrV1[range].name;
  return "";
}

}  // namespace

uint32_t v1_board_class(const std::vector<int>& board) {
  std::array<int, 4> perm = {0, 1, 2, 3};
  uint32_t best = 0;
  bool first = true;
  do {
    std::vector<int> k;
    for (int c : board) k.push_back(4 * card_rank(c) + perm[card_suit(c)]);
    std::sort(k.begin(), k.end());
    uint32_t v = 0;
    for (int c : k) v = (v << 6) | static_cast<uint32_t>(c);
    if (first || v < best) best = v;
    first = false;
  } while (std::next_permutation(perm.begin(), perm.end()));
  return best;
}

std::vector<int> v1_strength_order(const std::vector<int>& board) {
  const std::vector<int> v = valid_hands(board);
  std::vector<std::tuple<uint32_t, int, int, int>> key;
  key.reserve(v.size());
  for (int h : v) {
    const auto& c = hands().cards[h];
    int cards[7];
    cards[0] = c[0];
    cards[1] = c[1];
    for (size_t i = 0; i < board.size(); ++i) cards[2 + i] = board[i];
    key.emplace_back(eval7(cards, 2 + static_cast<int>(board.size())), std::max(c[0], c[1]) >> 2,
                     std::min(c[0], c[1]) >> 2, h);
  }
  std::sort(key.begin(), key.end());
  std::vector<int> order;
  for (const auto& k : key) order.push_back(std::get<3>(k));
  return order;
}

void v1_kendall(const std::vector<double>& x, int64_t* s, int64_t* tied) {
  int64_t sum = 0, ties = 0;
  for (size_t j = 1; j < x.size(); ++j)
    for (size_t i = 0; i < j; ++i) {
      if (x[j] > x[i]) ++sum;
      else if (x[j] < x[i]) --sum;
      else ++ties;
    }
  *s = sum;
  *tied = ties;
}

double v1_kendall_band(long n) {
  const double m = static_cast<double>(n);
  return std::sqrt(2.0 * (m * (m - 1) * (2 * m + 5) / 18.0) * std::log(2.0 / kAlpha));
}

double v1_rank_sum_band(long k, long n) {
  const double m = static_cast<double>(std::min(k, n - k)), nn = static_cast<double>(n);
  return std::sqrt(2.0 * (m * (nn * nn - 1) / 12.0) * std::log(2.0 / kAlpha));
}

bool v1_six_digits(double x) {
  char b[40];
  std::snprintf(b, sizeof(b), "%.5e", x);
  return std::strtod(b, nullptr) == x;
}

V1GeneratorCheck v1_generator_check(const State& root, const std::array<std::vector<double>, 2>& ranges) {
  V1GeneratorCheck out;
  const size_t need = root.street == kFlop ? 3 : root.street == kTurn ? 4 : root.street == kRiver ? 5 : 0;
  if (need == 0 || root.board.size() != need) {
    out.board = "not a flop, turn or river board";
    out.why = out.board;
    return out;
  }
  const uint32_t cls = v1_board_class(root.board);
  if (root.street == kFlop && in_list(v1gen::kFs184Flops, v1gen::kNumFs184Flops, cls))
    out.board = "an FS184-v1 flop class (v1's flop draw excludes them: round 3's product rule)";
  if (root.street == kTurn && in_list(v1gen::kCorpusTurns, v1gen::kNumCorpusTurns, cls))
    out.board = "a dealt-turn class of the candidate nets' training corpora (v1's turn draw excludes them)";

  const std::vector<int> valid = valid_hands(root.board);
  std::array<std::vector<double>, 2> w;
  for (int p = 0; p < 2; ++p)
    for (int h : valid) w[p].push_back(ranges[p][h]);
  std::string why;
  auto both = [&](const std::string& name, const std::function<std::string(int)>& test) {
    std::string r[2] = {test(0), test(1)};
    if (r[0].empty() && r[1].empty()) return true;
    why += (why.empty() ? "" : "; ") + name + ": " + (r[0].empty() ? "player 1 " + r[1] : "player 0 " + r[0]);
    return false;
  };
  // PFR-v1: the pot types the root admits (flop: its own; turn and river: flop SPR >= the root's).
  const int64_t P = root.pot(), S = std::min(root.stack[0], root.stack[1]);
  for (int t = 0; t < v1gen::kNumPotTypes && out.family.empty(); ++t) {
    const v1gen::PotType& pt = v1gen::kPotTypes[t];
    const bool admits = root.street == kFlop
                            ? (root.pot_start == pt.pot && root.stack[0] == pt.stack && root.stack[1] == pt.stack)
                            : static_cast<int64_t>(pt.stack) * P >= S * static_cast<int64_t>(pt.pot);
    if (admits && both(std::string("preflop ") + pt.name, [&](int p) { return test_pfr(w[p], valid, pt.range[p]); }))
      out.family = std::string("preflop ") + pt.name;
  }
  if (root.street == kFlop) {
    if (out.family.empty()) out.why = why.empty() ? "no pot type of v1 at this flop root" : why;
    return out;
  }
  if (out.family.empty() && both("uniform", [&](int p) { return test_uniform(w[p]); })) out.family = "uniform";
  if (!out.family.empty()) return out;
  const std::vector<int> order = v1_strength_order(root.board);
  if (both("sparse", [&](int p) { return test_top(w[p], valid, order, false); })) out.family = "sparse";
  else if (both("polarized", [&](int p) { return test_top(w[p], valid, order, true); })) out.family = "polarized";
  // Each player's weights in the strength order (the rank-independence tests of lognormal and random).
  std::array<std::vector<double>, 2> ws;
  for (int p = 0; p < 2; ++p)
    for (int h : order) ws[p].push_back(ranges[p][h]);
  if (out.family.empty() && both("lognormal", [&](int p) { return test_lognormal(w[p], ws[p]); })) out.family = "lognormal";
  if (out.family.empty() && both("random", [&](int p) { return test_random(w[p], ws[p]); })) out.family = "random";
  if (out.family.empty()) out.why = why;
  return out;
}

}  // namespace nlhe
