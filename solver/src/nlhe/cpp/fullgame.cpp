#include "fullgame.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

#include "node_policy.h"
#include "product.h"

namespace nlhe {
namespace {

double choose(int n, int k) {
  if (k < 0 || k > n) return 0;
  double r = 1;
  for (int i = 0; i < k; ++i) r = r * (n - i) / (i + 1);
  return r;
}

// Inverse standard normal CDF (Acklam's rational approximation, |error| < 1.2e-9
// after one Newton step is not needed at the quantiles used here).
double norm_quantile(double p) {
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                             6.680131188771972e+01, -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                             3.754408661907416e+00};
  const double lo = 0.02425, hi = 1 - lo;
  if (p < lo) {
    const double q = std::sqrt(-2 * std::log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > hi) return -norm_quantile(1 - p);
  const double q = p - 0.5, r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
         (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

// Upper confidence bound on the mean of i.i.d. samples x in [lo, lo + range]
// at level 1 - delta.
double ucb(const std::vector<double>& x, double range, double delta, const std::string& ineq) {
  const double k = static_cast<double>(x.size());
  double mean = 0;
  for (double v : x) mean += v;
  mean /= k;
  double var = 0;
  for (double v : x) var += (v - mean) * (v - mean);
  var = x.size() > 1 ? var / (k - 1) : 0;
  if (ineq == "hoeffding") return mean + range * std::sqrt(std::log(1 / delta) / (2 * k));
  if (ineq == "bernstein") {
    if (x.size() < 2) return mean + range;
    const double l = std::log(2 / delta);
    return mean + std::sqrt(2 * var * l / k) + 7 * range * l / (3 * (k - 1));
  }
  if (ineq == "normal") return mean + norm_quantile(1 - delta) * std::sqrt(var / k);
  throw std::runtime_error("unknown inequality " + ineq);
}

}  // namespace

std::vector<std::array<uint8_t, kNumCards>> deck_suit_permutations(uint64_t deck) {
  std::vector<int> ranks, suits;
  for (int c = 0; c < kNumCards; ++c) {
    if (!(deck >> c & 1)) continue;
    if (std::find(ranks.begin(), ranks.end(), c / 4) == ranks.end()) ranks.push_back(c / 4);
    if (std::find(suits.begin(), suits.end(), c % 4) == suits.end()) suits.push_back(c % 4);
  }
  for (int r : ranks)
    for (int s : suits)
      if (!(deck >> (4 * r + s) & 1)) throw std::runtime_error("suit isomorphism needs a deck of ranks x suits");
  std::sort(suits.begin(), suits.end());
  std::vector<std::array<uint8_t, kNumCards>> out;
  std::vector<int> perm = suits;
  do {
    std::array<uint8_t, kNumCards> m;
    for (int c = 0; c < kNumCards; ++c) m[c] = static_cast<uint8_t>(c);
    for (int r : ranks)
      for (size_t i = 0; i < suits.size(); ++i) m[4 * r + suits[i]] = static_cast<uint8_t>(4 * r + perm[i]);
    out.push_back(m);
  } while (std::next_permutation(perm.begin(), perm.end()));
  return out;
}

FlopClasses::FlopClasses(uint64_t deck, bool suit_iso) {
  std::vector<int> cards;
  for (int c = 0; c < kNumCards; ++c)
    if (deck >> c & 1) cards.push_back(c);
  const int n = static_cast<int>(cards.size());
  for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b)
      for (int c = b + 1; c < n; ++c) flops.push_back({cards[a], cards[b], cards[c]});
  std::array<uint8_t, kNumCards> id;
  for (int c = 0; c < kNumCards; ++c) id[c] = static_cast<uint8_t>(c);
  const auto perms = suit_iso ? deck_suit_permutations(deck) : std::vector<std::array<uint8_t, kNumCards>>{id};
  std::map<std::array<int, 3>, int> index;  // canonical flop -> class
  for (size_t f = 0; f < flops.size(); ++f) {
    std::array<int, 3> best{};
    int best_perm = -1;
    for (size_t k = 0; k < perms.size(); ++k) {
      std::array<int, 3> img = {perms[k][flops[f][0]], perms[k][flops[f][1]], perms[k][flops[f][2]]};
      std::sort(img.begin(), img.end());
      if (best_perm < 0 || img < best) best = img, best_perm = static_cast<int>(k);
    }
    auto it = index.find(best);
    if (it == index.end()) {
      // Flops are enumerated in lexicographic order and the identity is a
      // permutation, so a class's first flop is its canonical (smallest) image.
      if (best != flops[f]) throw std::runtime_error("FlopClasses: canonical flop not first");
      it = index.emplace(best, static_cast<int>(rep.size())).first;
      rep.push_back(static_cast<int>(f));
      orbit.push_back(0);
    }
    cls.push_back(it->second);
    orbit[it->second] += 1;
    to_rep.push_back(perms[best_perm]);
  }
}

FullGameSolver::FullGameSolver(const State& root, const Abstraction& abs, const std::array<std::vector<double>, 2>& ranges,
                               FullGameParams prm)
    : FullGameSolver(root, abs, ranges, prm, true) {}

FullGameSolver::FullGameSolver(const State& root, const Abstraction& abs, const std::array<std::vector<double>, 2>& ranges,
                               FullGameParams prm, bool build_subgames)
    : root_(root), abs_(abs), prm_(prm), flops_(prm.deck, prm.suit_iso) {
  init(ranges, build_subgames);
}

void FullGameSolver::init(const std::array<std::vector<double>, 2>& ranges, bool build_subgames) {
  if (root_.street != kPreflop || !root_.board.empty()) throw std::runtime_error("FullGameSolver needs a preflop root");
  deck_n_ = __builtin_popcountll(prm_.deck);
  if (deck_n_ < 9) throw std::runtime_error("FullGameSolver needs a deck of at least 9 cards");
  pre_ = std::make_unique<Tree>(root_, abs_, TreeOptions{kPreflop});
  const auto& H = hands();
  local_of_.assign(kNumHands, -1);
  for (int h = 0; h < kNumHands; ++h) {
    const uint64_t m = (1ull << H.cards[h][0]) | (1ull << H.cards[h][1]);
    if ((m & prm_.deck) != m) continue;
    local_of_[h] = n_++;
    hand_id_.push_back(h);
    hc_.push_back({H.cards[h][0], H.cards[h][1]});
    for (int q = 0; q < 2; ++q) range_[q].push_back(std::max(0.0, ranges[q][h]));
  }
  w_flop_ = 1.0 / choose(deck_n_ - 4, 3);
  for (int a = 0; a < n_; ++a)
    for (int b = 0; b < n_; ++b) {
      if (hc_[a][0] == hc_[b][0] || hc_[a][0] == hc_[b][1] || hc_[a][1] == hc_[b][0] || hc_[a][1] == hc_[b][1]) continue;
      z_ += range_[0][a] * range_[1][b];
    }
  if (!(z_ > 0)) throw std::runtime_error("ranges: Z = 0");

  leaf_slot_.assign(pre_->nodes().size(), -1);
  bool showdowns = false;
  for (int i = 0; i < static_cast<int>(pre_->nodes().size()); ++i) {
    const Node& nd = pre_->node(i);
    if (nd.type == NodeType::kLeaf) {
      leaf_slot_[i] = static_cast<int>(leaves_.size());
      leaves_.push_back(i);
    }
    if (nd.type == NodeType::kShowdown) showdowns = true;
    if (nd.type == NodeType::kChance) throw std::runtime_error("unexpected chance node in the preflop tree");
  }
  regret_.resize(pre_->num_decision_nodes());
  ssum_.resize(pre_->num_decision_nodes());
  for (const Node& nd : pre_->nodes())
    if (nd.type == NodeType::kDecision) {
      regret_[nd.storage].assign(static_cast<size_t>(nd.num_children) * n_, 0.0);
      ssum_[nd.storage].assign(static_cast<size_t>(nd.num_children) * n_, 0.0);
    }

  if (showdowns) {
    // Preflop all-in: equity of each hand against each disjoint hand over
    // every 5-card board of the remaining deck (all equally likely).
    std::vector<int> cards;
    for (int c = 0; c < kNumCards; ++c)
      if (prm_.deck >> c & 1) cards.push_back(c);
    if (choose(deck_n_, 5) * choose(deck_n_ - 5, 2) * choose(deck_n_ - 5, 2) > 4e9)
      throw std::runtime_error("preflop all-in equity: deck too large for exact enumeration");
    std::vector<std::vector<int>> boards;
    std::vector<int> cur;
    std::function<void(int)> rec = [&](int start) {
      if (cur.size() == 5) { boards.push_back(cur); return; }
      for (int i = start; i < deck_n_; ++i) {
        cur.push_back(cards[i]);
        rec(i + 1);
        cur.pop_back();
      }
    };
    rec(0);
    std::vector<double> acc(static_cast<size_t>(n_) * n_, 0.0);
    const int nb = static_cast<int>(boards.size());
#pragma omp parallel num_threads(prm_.threads)
    {
      std::vector<double> mine(static_cast<size_t>(n_) * n_, 0.0);
      std::vector<uint32_t> rank(n_);
      std::vector<int> live;
#pragma omp for schedule(dynamic)
      for (int b = 0; b < nb; ++b) {
        const uint64_t bm = card_mask(boards[b]);
        int seven[7];
        for (int i = 0; i < 5; ++i) seven[i] = boards[b][i];
        live.clear();
        for (int h = 0; h < n_; ++h) {
          if ((bm >> hc_[h][0] & 1) || (bm >> hc_[h][1] & 1)) continue;
          seven[5] = hc_[h][0];
          seven[6] = hc_[h][1];
          rank[h] = eval7(seven, 7);
          live.push_back(h);
        }
        for (int a : live)
          for (int o : live) {
            if (hc_[a][0] == hc_[o][0] || hc_[a][0] == hc_[o][1] || hc_[a][1] == hc_[o][0] || hc_[a][1] == hc_[o][1]) continue;
            mine[static_cast<size_t>(a) * n_ + o] += rank[a] > rank[o] ? 1.0 : rank[a] == rank[o] ? 0.5 : 0.0;
          }
      }
#pragma omp critical
      for (size_t i = 0; i < acc.size(); ++i) acc[i] += mine[i];
    }
    const double per_pair = choose(deck_n_ - 4, 5);
    equity_.resize(acc.size());
    for (size_t i = 0; i < acc.size(); ++i) equity_[i] = acc[i] / per_pair;
  }

  if (prm_.suit_iso) {
    const auto perms = deck_suit_permutations(prm_.deck);
    std::vector<int> root_of(n_);
    for (int h = 0; h < n_; ++h) {
      int best = h;
      for (const auto& m : perms) {
        const int img = local_of_[H.index[m[hc_[h][0]]][m[hc_[h][1]]]];
        for (int q = 0; q < 2; ++q)
          if (range_[q][img] != range_[q][h])
            throw std::runtime_error("suit_iso needs ranges invariant under the deck's suit permutations");
        best = std::min(best, img);
      }
      root_of[h] = best;
    }
    std::map<int, int> id;
    for (int h = 0; h < n_; ++h) {
      auto it = id.find(root_of[h]);
      if (it == id.end()) {
        it = id.emplace(root_of[h], static_cast<int>(orbits_.size())).first;
        orbits_.emplace_back();
      }
      orbits_[it->second].push_back(h);
    }
  }

  flop_hand_.resize(flops_.flops.size());
  for (size_t f = 0; f < flops_.flops.size(); ++f) {
    const auto& fl = flops_.flops[f];
    const auto& m = flops_.to_rep[f];
    const uint64_t fm = (1ull << fl[0]) | (1ull << fl[1]) | (1ull << fl[2]);
    flop_hand_[f].assign(n_, -1);
    for (int h = 0; h < n_; ++h) {
      if ((fm >> hc_[h][0] & 1) || (fm >> hc_[h][1] & 1)) continue;
      flop_hand_[f][h] = H.index[m[hc_[h][0]]][m[hc_[h][1]]];
    }
  }

  if (!build_subgames) return;
  const int C = num_classes(), L = static_cast<int>(leaves_.size());
  subs_.resize(static_cast<size_t>(L) * C);
  std::array<std::vector<double>, 2> ones = {std::vector<double>(kNumHands, 1.0), std::vector<double>(kNumHands, 1.0)};
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads)
  for (int i = 0; i < L * C; ++i) {
    const int leaf = i / C, c = i % C;
    const auto& fl = flops_.flops[flops_.rep[c]];
    Sub& s = subs_[i];
    s.tree = std::make_unique<Tree>(flop_state(leaf, {fl[0], fl[1], fl[2]}), abs_);
    SolverParams sp;
    sp.threads = 1;
    sp.deck = prm_.deck;
    sp.algo = Algo::kDCFR;
    sp.alpha = prm_.alpha;
    sp.beta = prm_.beta;
    sp.gamma = prm_.gamma;
    sp.reset_average_pow4 = prm_.reset_average_pow4;
    sp.keep_all_hands = true;
    sp.compact = false;
    s.solver = std::make_unique<Solver>(*s.tree, ones, sp);
    s.local.assign(kNumHands, -1);
    const auto& ids = s.solver->hand_ids();
    for (size_t j = 0; j < ids.size(); ++j) s.local[ids[j]] = static_cast<int>(j);
  }
}

State FullGameSolver::flop_state(int leaf, const std::vector<int>& board) const {
  const Node& nd = pre_->node(leaves_.at(leaf));
  State s;
  s.street = kFlop;
  s.board = board;
  s.pot_start = nd.pot;
  s.commit[0] = s.commit[1] = 0;
  s.stack[0] = nd.stack[0];
  s.stack[1] = nd.stack[1];
  s.to_act = 0;
  s.sb = root_.sb;
  s.bb = root_.bb;
  s.last_raise = root_.bb;
  s.num_raises = 0;
  return s;
}

size_t FullGameSolver::storage_bytes() const {
  size_t b = 0;
  for (const Sub& s : subs_) b += s.solver->storage_bytes();
  for (const auto& r : regret_) b += 2 * r.size() * sizeof(double);
  return b;
}

void FullGameSolver::symmetrize(std::vector<double>* v, int rows) const {
  if (orbits_.empty()) return;
  for (int a = 0; a < rows; ++a) {
    double* x = v->data() + static_cast<size_t>(a) * n_;
    for (const auto& orb : orbits_) {
      double s = 0;
      for (int h : orb) s += x[h];
      s /= orb.size();
      for (int h : orb) x[h] = s;
    }
  }
}

void FullGameSolver::strategy(int node, bool average, std::vector<double>* sigma) const {
  const Node& nd = pre_->node(node);
  const int A = nd.num_children;
  const std::vector<double>& src = average ? ssum_[nd.storage] : regret_[nd.storage];
  sigma->assign(static_cast<size_t>(A) * n_, 0.0);
  for (int h = 0; h < n_; ++h) {
    double tot = 0;
    for (int a = 0; a < A; ++a) tot += average ? src[static_cast<size_t>(a) * n_ + h] : std::max(0.0, src[static_cast<size_t>(a) * n_ + h]);
    for (int a = 0; a < A; ++a) {
      const double x = average ? src[static_cast<size_t>(a) * n_ + h] : std::max(0.0, src[static_cast<size_t>(a) * n_ + h]);
      (*sigma)[static_cast<size_t>(a) * n_ + h] = tot > 1e-300 ? x / tot : 1.0 / A;
    }
  }
  if (average) symmetrize(sigma, A);
}

std::vector<float> FullGameSolver::preflop_strategy(int node) const {
  const Node& nd = pre_->node(node);
  if (nd.type != NodeType::kDecision) throw std::runtime_error("preflop_strategy: not a decision node");
  std::vector<double> sigma;
  strategy(node, true, &sigma);
  std::vector<float> out(static_cast<size_t>(nd.num_children) * kNumHands, 1.0f / nd.num_children);
  for (int a = 0; a < nd.num_children; ++a)
    for (int h = 0; h < n_; ++h) out[static_cast<size_t>(a) * kNumHands + hand_id_[h]] = static_cast<float>(sigma[static_cast<size_t>(a) * n_ + h]);
  return out;
}

void FullGameSolver::set_preflop_strategy(int node, const float* probs) {
  const Node& nd = pre_->node(node);
  if (nd.type != NodeType::kDecision) throw std::runtime_error("set_preflop_strategy: not a decision node");
  for (int a = 0; a < nd.num_children; ++a)
    for (int h = 0; h < n_; ++h)
      ssum_[nd.storage][static_cast<size_t>(a) * n_ + h] = probs[static_cast<size_t>(a) * kNumHands + hand_id_[h]];
}

void FullGameSolver::forward(int node, const double* r0, const double* r1, bool average,
                             std::vector<std::array<std::vector<double>, 2>>* leaf_reach) const {
  const Node& nd = pre_->node(node);
  if (nd.type == NodeType::kLeaf) {
    auto& lr = (*leaf_reach)[leaf_slot_[node]];
    lr[0].assign(r0, r0 + n_);
    lr[1].assign(r1, r1 + n_);
    return;
  }
  if (nd.type != NodeType::kDecision) return;
  std::vector<double> sigma, r(n_);
  strategy(node, average, &sigma);
  for (int a = 0; a < nd.num_children; ++a) {
    const double* actor = nd.player == 0 ? r0 : r1;
    for (int h = 0; h < n_; ++h) r[h] = actor[h] * sigma[static_cast<size_t>(a) * n_ + h];
    if (nd.player == 0) forward(nd.first_child + a, r.data(), r1, average, leaf_reach);
    else forward(nd.first_child + a, r0, r.data(), average, leaf_reach);
  }
}

double FullGameSolver::compat(const double* ro, int h, double tot, const double* cs) const {
  return tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
}

void FullGameSolver::sub_reach(int leaf, int cls, const std::vector<std::array<std::vector<double>, 2>>& reach) const {
  const Sub& s = subs_[static_cast<size_t>(leaf) * num_classes() + cls];
  const auto& ids = s.solver->hand_ids();
  std::vector<float> r0(ids.size()), r1(ids.size());
  for (size_t j = 0; j < ids.size(); ++j) {
    const int h = local_of_[ids[j]];
    r0[j] = static_cast<float>(reach[leaf][0][h]);
    r1[j] = static_cast<float>(reach[leaf][1][h]);
  }
  s.solver->set_root_reach(r0.data(), r1.data());
}

std::vector<std::vector<double>> FullGameSolver::leaf_cfv(int q, const std::vector<const std::vector<double>*>& vals,
                                                          const std::vector<int>& flops, double scale,
                                                          bool subtract_added) const {
  std::vector<std::array<std::vector<double>, 2>> reach(leaves_.size());
  forward(0, range_[0].data(), range_[1].data(), true, &reach);
  const int C = num_classes();
  std::vector<std::vector<double>> out(leaves_.size(), std::vector<double>(n_, 0.0));
  for (size_t l = 0; l < leaves_.size(); ++l) {
    std::vector<double>& o = out[l];
    for (int f : flops) {
      const std::vector<double>& v = *vals[l * C + flops_.cls[f]];
      const std::vector<int>& map = flop_hand_[f];
      for (int h = 0; h < n_; ++h)
        if (map[h] >= 0) o[h] += v[map[h]];
    }
    for (int h = 0; h < n_; ++h) o[h] *= scale;
    if (subtract_added) {
      const double* ro = reach[l][1 - q].data();
      double tot = 0, cs[kNumCards] = {0};
      for (int h = 0; h < n_; ++h) tot += ro[h], cs[hc_[h][0]] += ro[h], cs[hc_[h][1]] += ro[h];
      const double added = pre_->node(leaves_[l]).added[q];
      for (int h = 0; h < n_; ++h) o[h] -= added * compat(ro, h, tot, cs);
    }
  }
  return out;
}

// Update (CFR, current strategies) or evaluation (average strategies) pass of
// the preflop tree for player p; leaf_cfv holds p's leaf values.
void FullGameSolver::pass(int node, int p, const double* rp, const double* ro, double* out, bool update, bool best,
                          const std::vector<std::vector<double>>& leaf_cfv) {
  const Node& nd = pre_->node(node);
  auto mass = [&](double* tot, double* cs) {
    *tot = 0;
    std::fill(cs, cs + kNumCards, 0.0);
    for (int h = 0; h < n_; ++h) *tot += ro[h], cs[hc_[h][0]] += ro[h], cs[hc_[h][1]] += ro[h];
  };
  switch (nd.type) {
    case NodeType::kFold: {
      const double u = (nd.player == p) ? -nd.added[p] : nd.pot - nd.added[p];
      double tot, cs[kNumCards];
      mass(&tot, cs);
      for (int h = 0; h < n_; ++h) out[h] = u * compat(ro, h, tot, cs);
      return;
    }
    case NodeType::kShowdown: {
      double tot, cs[kNumCards];
      mass(&tot, cs);
      for (int h = 0; h < n_; ++h) {
        const double* e = equity_.data() + static_cast<size_t>(h) * n_;
        double w = 0;
        for (int o = 0; o < n_; ++o) w += e[o] * ro[o];
        out[h] = nd.pot * w - nd.added[p] * compat(ro, h, tot, cs);
      }
      return;
    }
    case NodeType::kLeaf:
      std::copy(leaf_cfv[leaf_slot_[node]].begin(), leaf_cfv[leaf_slot_[node]].end(), out);
      return;
    case NodeType::kChance:
      throw std::runtime_error("unexpected chance node in the preflop tree");
    case NodeType::kDecision:
      break;
  }
  const int A = nd.num_children;
  std::vector<double> sigma, cv(static_cast<size_t>(A) * n_), r2(n_);
  strategy(node, !update, &sigma);
  if (nd.player == p) {
    for (int a = 0; a < A; ++a) {
      for (int h = 0; h < n_; ++h) r2[h] = rp[h] * sigma[static_cast<size_t>(a) * n_ + h];
      pass(nd.first_child + a, p, r2.data(), ro, cv.data() + static_cast<size_t>(a) * n_, update, best, leaf_cfv);
    }
    for (int h = 0; h < n_; ++h) {
      double v = best && !update ? cv[h] : 0;
      for (int a = 0; a < A; ++a) {
        const size_t i = static_cast<size_t>(a) * n_ + h;
        v = best && !update ? std::max(v, cv[i]) : v + sigma[i] * cv[i];
      }
      out[h] = v;
    }
    if (update) {
      std::vector<double>& R = regret_[nd.storage];
      std::vector<double>& S = ssum_[nd.storage];
      for (int a = 0; a < A; ++a)
        for (int h = 0; h < n_; ++h) {
          const size_t i = static_cast<size_t>(a) * n_ + h;
          R[i] = R[i] * (R[i] > 0 ? dpos_ : dneg_) + (cv[i] - out[h]);
          S[i] = S[i] * dstrat_ + sigma[i] * rp[h];
        }
      // Suit classes: one flop stands for its whole class, which is exact only
      // for suit-symmetric preflop play. Keep regrets and sums (hence the
      // current and average strategies and every reach) exactly symmetric;
      // rounding-level asymmetries would otherwise grow.
      symmetrize(&R, A);
      symmetrize(&S, A);
    }
  } else {
    std::fill(out, out + n_, 0.0);
    for (int a = 0; a < A; ++a) {
      for (int h = 0; h < n_; ++h) r2[h] = ro[h] * sigma[static_cast<size_t>(a) * n_ + h];
      pass(nd.first_child + a, p, rp, r2.data(), cv.data(), update, best, leaf_cfv);
      for (int h = 0; h < n_; ++h) out[h] += cv[h];
    }
  }
}

void FullGameSolver::run(int iterations) {
  if (subs_.empty()) throw std::runtime_error("run() needs the flop subgames (build_subgames)");
  omp_set_max_active_levels(1);
  const int C = num_classes(), L = static_cast<int>(leaves_.size());
  std::vector<std::vector<double>> vals(static_cast<size_t>(L) * C, std::vector<double>(kNumHands, 0.0));
  std::vector<const std::vector<double>*> ptr;
  for (const auto& v : vals) ptr.push_back(&v);
  std::vector<int> all(flops_.flops.size());
  std::iota(all.begin(), all.end(), 0);
  std::vector<double> out(n_);
  for (int it = 0; it < iterations; ++it) {
    ++t_;
    for (int p = 0; p < 2; ++p) {
      const double tm = k_[p];
      auto disc_pow = [&](double x) { return tm == 0 ? (x == 0 ? 1.0 : 0.0) : std::pow(tm, x); };
      const double pa = disc_pow(prm_.alpha), pb = disc_pow(prm_.beta);
      dpos_ = pa / (pa + 1);
      dneg_ = pb / (pb + 1);
      dstrat_ = std::pow(tm / (tm + 1), prm_.gamma);
      if (prm_.reset_average_pow4 && k_[p] >= 4) {
        const int kk = k_[p];
        if ((kk & (kk - 1)) == 0 && (__builtin_ctz(kk) % 2 == 0)) dstrat_ = 0.0;  // kk = 4^j (as Solver)
      }
      std::vector<std::array<std::vector<double>, 2>> reach(L);
      forward(0, range_[0].data(), range_[1].data(), false, &reach);
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads)
      for (int i = 0; i < L * C; ++i) {
        const int leaf = i / C, c = i % C;
        sub_reach(leaf, c, reach);
        Solver& s = *subs_[i].solver;
        std::vector<float> o(s.num_hands());
        s.external_update(p, o.data());
        const auto& ids = s.hand_ids();
        std::fill(vals[i].begin(), vals[i].end(), 0.0);
        for (size_t j = 0; j < ids.size(); ++j) vals[i][ids[j]] = o[j];
      }
      // Leaf values under the current reaches (leaf_cfv() uses the average ones).
      std::vector<std::vector<double>> lc(L, std::vector<double>(n_, 0.0));
      for (int l = 0; l < L; ++l) {
        for (size_t f = 0; f < flops_.flops.size(); ++f) {
          const std::vector<double>& v = vals[static_cast<size_t>(l) * C + flops_.cls[f]];
          const std::vector<int>& map = flop_hand_[f];
          for (int h = 0; h < n_; ++h)
            if (map[h] >= 0) lc[l][h] += v[map[h]];
        }
        const double* ro = reach[l][1 - p].data();
        double tot = 0, cs[kNumCards] = {0};
        for (int h = 0; h < n_; ++h) tot += ro[h], cs[hc_[h][0]] += ro[h], cs[hc_[h][1]] += ro[h];
        const double added = pre_->node(leaves_[l]).added[p];
        for (int h = 0; h < n_; ++h) lc[l][h] = lc[l][h] * w_flop_ - added * compat(ro, h, tot, cs);
      }
      pass(0, p, range_[p].data(), range_[1 - p].data(), out.data(), true, false, lc);
      ++k_[p];
    }
  }
}

std::vector<SubgameValues> FullGameSolver::subgame_values() {
  if (subs_.empty()) throw std::runtime_error("subgame_values() needs the flop subgames");
  omp_set_max_active_levels(1);
  const int C = num_classes(), L = static_cast<int>(leaves_.size());
  std::vector<std::array<std::vector<double>, 2>> reach(L);
  forward(0, range_[0].data(), range_[1].data(), true, &reach);
  std::vector<SubgameValues> out(static_cast<size_t>(L) * C);
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads)
  for (int i = 0; i < L * C; ++i) {
    sub_reach(i / C, i % C, reach);
    Solver& s = *subs_[i].solver;
    const auto& ids = s.hand_ids();
    std::vector<float> o(s.num_hands());
    for (int q = 0; q < 2; ++q)
      for (int best = 0; best < 2; ++best) {
        s.root_cfv(q, best != 0, o.data());
        std::vector<double>& dst = best ? out[i].br[q] : out[i].ev[q];
        dst.assign(kNumHands, 0.0);
        for (size_t j = 0; j < ids.size(); ++j) dst[ids[j]] = o[j];
      }
  }
  return out;
}

double FullGameSolver::preflop_value(int q, bool best, const std::vector<std::vector<double>>& leaf_cfv) const {
  // pass() only writes regrets when update = true.
  std::vector<double> out(n_);
  const_cast<FullGameSolver*>(this)->pass(0, q, range_[q].data(), range_[1 - q].data(), out.data(), false, best, leaf_cfv);
  double s = 0;
  for (int h = 0; h < n_; ++h) s += range_[q][h] * out[h];
  return s / z_;
}

EvalResult FullGameSolver::evaluate_with(const std::vector<SubgameValues>& values) const {
  std::vector<int> all(flops_.flops.size());
  std::iota(all.begin(), all.end(), 0);
  EvalResult r;
  r.pot = root_pot();
  for (int q = 0; q < 2; ++q)
    for (int best = 0; best < 2; ++best) {
      std::vector<const std::vector<double>*> ptr;
      for (const auto& v : values) ptr.push_back(best ? &v.br[q] : &v.ev[q]);
      const auto lc = leaf_cfv(q, ptr, all, w_flop_, true);
      (best ? r.br[q] : r.ev[q]) = preflop_value(q, best != 0, lc);
    }
  return r;
}

EvalResult FullGameSolver::evaluate() { return evaluate_with(subgame_values()); }

std::array<std::vector<double>, 2> FullGameSolver::leaf_ranges(int leaf, int cls) const {
  std::vector<std::array<std::vector<double>, 2>> reach(leaves_.size());
  forward(0, range_[0].data(), range_[1].data(), true, &reach);
  const auto& fl = flops_.flops[flops_.rep[cls]];
  const uint64_t fm = (1ull << fl[0]) | (1ull << fl[1]) | (1ull << fl[2]);
  std::array<std::vector<double>, 2> out = {std::vector<double>(kNumHands, 0.0), std::vector<double>(kNumHands, 0.0)};
  for (int h = 0; h < n_; ++h) {
    if ((fm >> hc_[h][0] & 1) || (fm >> hc_[h][1] & 1)) continue;
    for (int q = 0; q < 2; ++q) out[q][hand_id_[h]] = reach[leaf][q][h];
  }
  return out;
}

double FullGameSolver::leaf_flop_probability(int leaf, int cls) const {
  const auto r = leaf_ranges(leaf, cls);
  double pm = 0;
  for (int a = 0; a < n_; ++a)
    for (int b = 0; b < n_; ++b) {
      if (hc_[a][0] == hc_[b][0] || hc_[a][0] == hc_[b][1] || hc_[a][1] == hc_[b][0] || hc_[a][1] == hc_[b][1]) continue;
      pm += r[0][hand_id_[a]] * r[1][hand_id_[b]];
    }
  return pm * w_flop_ / z_;
}

std::vector<ContinuationBudget> FullGameSolver::continuation_budget() {
  if (subs_.empty()) throw std::runtime_error("continuation_budget() needs the flop subgames");
  omp_set_max_active_levels(1);
  const int C = num_classes(), L = static_cast<int>(leaves_.size());
  const double pot0 = root_pot();
  std::vector<std::array<std::vector<double>, 2>> reach(L);
  forward(0, range_[0].data(), range_[1].data(), true, &reach);
  std::vector<ContinuationBudget> out = {{kFlop, 0, 0}, {kTurn, 0, 0}, {kRiver, 0, 0}};
  for (int l = 0; l < L; ++l) {
    double pm = 0;
    for (int a = 0; a < n_; ++a)
      for (int b = 0; b < n_; ++b) {
        if (hc_[a][0] == hc_[b][0] || hc_[a][0] == hc_[b][1] || hc_[a][1] == hc_[b][0] || hc_[a][1] == hc_[b][1]) continue;
        pm += reach[l][0][a] * reach[l][1][b];
      }
    out[0].reach += pm / z_;
    out[0].pot_growth += pm / z_ * pre_->node(leaves_[l]).pot / pot0;
  }
  std::vector<std::array<double, 4>> part(static_cast<size_t>(L) * C);  // turn reach, K; river reach, K
#pragma omp parallel for schedule(dynamic) num_threads(prm_.threads)
  for (int i = 0; i < L * C; ++i) {
    part[i] = {0, 0, 0, 0};
    const double p = leaf_flop_probability(i / C, i % C) * flops_.orbit[i % C];
    if (!(p > 0)) continue;
    sub_reach(i / C, i % C, reach);
    const double pot_ratio = pre_->node(leaves_[i / C]).pot / pot0;
    for (const ContinuationBudget& cb : subs_[i].solver->continuation_budget()) {
      const int k = cb.street == kTurn ? 0 : 2;
      part[i][k] += p * cb.reach;
      part[i][k + 1] += p * pot_ratio * cb.pot_growth;
    }
  }
  for (const auto& x : part) {
    out[1].reach += x[0];
    out[1].pot_growth += x[1];
    out[2].reach += x[2];
    out[2].pot_growth += x[3];
  }
  return out;
}

std::vector<float> FullGameSolver::flop_strategy(int leaf, const std::array<int, 3>& flop, int sub_node,
                                                 const std::vector<int>& dealt) const {
  std::array<int, 3> f = flop;
  std::sort(f.begin(), f.end());
  const auto it = std::find(flops_.flops.begin(), flops_.flops.end(), f);
  if (it == flops_.flops.end()) throw std::runtime_error("flop_strategy: not a flop of the deck");
  const int fi = static_cast<int>(it - flops_.flops.begin()), c = flops_.cls[fi];
  const auto& m = flops_.to_rep[fi];
  std::vector<int> d2;
  for (int x : dealt) d2.push_back(m[x]);
  const Sub& s = subs_[static_cast<size_t>(leaf) * num_classes() + c];
  const std::vector<float> rep = s.solver->average_strategy(sub_node, d2);
  const int A = s.tree->node(sub_node).num_children;
  std::vector<float> out(static_cast<size_t>(A) * kNumHands, 1.0f / A);
  const auto& H = hands();
  for (int h = 0; h < kNumHands; ++h) {
    const int a0 = H.cards[h][0], a1 = H.cards[h][1];
    if (!(prm_.deck >> a0 & 1) || !(prm_.deck >> a1 & 1)) continue;
    const int g = H.index[m[a0]][m[a1]];
    for (int a = 0; a < A; ++a) out[static_cast<size_t>(a) * kNumHands + h] = rep[static_cast<size_t>(a) * kNumHands + g];
  }
  return out;
}

std::vector<std::vector<double>> FullGameSolver::leaf_opp_mass(int q) const {
  std::vector<std::array<std::vector<double>, 2>> reach(leaves_.size());
  forward(0, range_[0].data(), range_[1].data(), true, &reach);
  std::vector<std::vector<double>> out(leaves_.size(), std::vector<double>(n_));
  for (size_t l = 0; l < leaves_.size(); ++l) {
    const double* ro = reach[l][1 - q].data();
    double tot = 0, cs[kNumCards] = {0};
    for (int h = 0; h < n_; ++h) tot += ro[h], cs[hc_[h][0]] += ro[h], cs[hc_[h][1]] += ro[h];
    for (int h = 0; h < n_; ++h) out[l][h] = compat(ro, h, tot, cs);
  }
  return out;
}

double pair_mass(const std::array<std::vector<double>, 2>& r) {
  double tot = 0, cs[kNumCards] = {0};
  for (int h = 0; h < kNumHands; ++h) {
    tot += r[1][h];
    cs[hands().cards[h][0]] += r[1][h];
    cs[hands().cards[h][1]] += r[1][h];
  }
  double z = 0;
  for (int h = 0; h < kNumHands; ++h)
    if (r[0][h] > 0) z += r[0][h] * (tot - cs[hands().cards[h][0]] - cs[hands().cards[h][1]] + r[1][h]);
  return z;
}

namespace {

double total(const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0); }

// A solver on `tree` with ranges r (every hand kept) whose average profile is src's at every decision node and deal.
std::unique_ptr<Solver> profile_copy(const Tree& tree, const std::array<std::vector<double>, 2>& r, const Solver& src,
                                     uint64_t deck) {
  SolverParams ep;
  ep.threads = 1;
  ep.deck = deck;
  ep.keep_all_hands = true;
  auto dst = std::make_unique<Solver>(tree, r, ep);
  const uint64_t board = card_mask(tree.root().board);
  std::vector<int> dealt;
  std::function<void(int)> walk = [&](int node) {
    const Node& nd = tree.node(node);
    if (nd.type == NodeType::kDecision) {
      dst->set_average_strategy(node, dealt, src.average_strategy(node, dealt).data());
      for (int a = 0; a < nd.num_children; ++a) walk(nd.first_child + a);
    } else if (nd.type == NodeType::kChance) {
      for (int c = 0; c < kNumCards; ++c) {
        if (!(deck >> c & 1) || (board >> c & 1) || std::find(dealt.begin(), dealt.end(), c) != dealt.end()) continue;
        dealt.push_back(c);
        walk(nd.first_child);
        dealt.pop_back();
      }
    }
  };
  walk(0);
  return dst;
}

}  // namespace

ResolveRanges resolve_ranges(const FullGameSolver& g, int leaf, int cls, std::array<std::vector<double>, 2> entering) {
  ResolveRanges rr;
  rr.given = entering;
  rr.entering = std::move(entering);
  const double mass[2] = {total(rr.entering[0]), total(rr.entering[1])};
  if (!(mass[0] > 0) && !(mass[1] > 0)) return rr;  // kSkipped
  const auto& fl = g.flop_classes().flops[g.flop_classes().rep[cls]];
  const uint64_t fm = card_mask({fl[0], fl[1], fl[2]});
  for (int q = 0; q < 2; ++q) {
    if (mass[q] > kFallbackMass) continue;
    rr.fell_back[q] = true;
    for (int h : g.hand_ids()) {
      const uint64_t hm = (1ull << hands().cards[h][0]) | (1ull << hands().cards[h][1]);
      rr.given[q][h] = (hm & fm) ? 0.0 : 1.0;
    }
  }
  rr.kind = rr.fell_back[0] || rr.fell_back[1] ? ResolveKind::kFallback : ResolveKind::kTwoSided;
  if (rr.kind == ResolveKind::kTwoSided && !(pair_mass(rr.entering) > 0))
    throw std::runtime_error("resolve: leaf " + std::to_string(leaf) + ", flop class " + std::to_string(cls) +
                             ": both players reach it but no pair of their hands is compatible (no re-solve rule)");
  return rr;
}

SubgameResolve resolve_subgame(const FullGameSolver& g, int leaf, int cls, double target_pct, int max_iterations,
                               bool keep_solver) {
  SubgameResolve res;
  for (int q = 0; q < 2; ++q) {
    res.values.ev[q].assign(kNumHands, 0.0);
    res.values.br[q].assign(kNumHands, 0.0);
  }
  res.ranges = resolve_ranges(g, leaf, cls, g.leaf_ranges(leaf, cls));
  const ResolveRanges& rr = res.ranges;
  // Neither player reaches the subgame: the zeros above are its exact values, whatever profile it is given.
  if (rr.kind == ResolveKind::kSkipped) return res;
  try {
    const auto& fl = g.flop_classes().flops[g.flop_classes().rep[cls]];
    const State st = g.flop_state(leaf, {fl[0], fl[1], fl[2]});
    auto tree = std::make_unique<Tree>(st, g.abstraction());
    SolverParams sp;
    set_product_exact_params(&sp);
    sp.threads = 1;
    sp.deck = g.params().deck;
    // Hands outside both ranges keep zero reach and change nothing in the profile or its certificate; they are kept
    // so that a best response has values for every hand.
    sp.keep_all_hands = true;
    auto s = std::make_unique<Solver>(*tree, rr.given, sp);
    const auto t0 = std::chrono::steady_clock::now();
    auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const double spr = std::min(st.stack[0], st.stack[1]) / static_cast<double>(st.pot());
    const NodeSchedule sch = node_schedule(false, spr, s->num_hands(), tree->num_decision_nodes());
    res.certified_pct = certified_solve(*s, target_pct, 0, sch.first, sch.step, max_iterations, el).certified_pct;
    res.iterations = s->iteration();
    res.solve_s = el();
    // Values against the entering reach (as dl.cpp's streamed best response). q's counterfactual values are sums over
    // the opponent's reach alone (q's own reach does not enter them): where the opponent was given its entering
    // reach they are the re-solve's; where the opponent's entering reach is exactly 0 they are 0 (the zeros above);
    // where the opponent fell back from a positive mass, the re-solved profile is copied into a solver built with the
    // entering reach (a player whose entering mass is exactly 0 keeps the fallback there; values against it are not
    // read).
    std::unique_ptr<Solver> entering_copy;
    if ((rr.fell_back[0] && total(rr.entering[0]) > 0) || (rr.fell_back[1] && total(rr.entering[1]) > 0)) {
      std::array<std::vector<double>, 2> er = rr.entering;
      for (int p = 0; p < 2; ++p)
        if (!(total(er[p]) > 0)) er[p] = rr.given[p];
      entering_copy = profile_copy(*tree, er, *s, sp.deck);
    }
    for (int q = 0; q < 2; ++q) {
      if (!(total(rr.entering[1 - q]) > 0)) continue;
      Solver& src = rr.fell_back[1 - q] ? *entering_copy : *s;
      const auto& ids = src.hand_ids();
      std::vector<float> o(src.num_hands());
      for (int best = 0; best < 2; ++best) {
        src.root_cfv(q, best != 0, o.data());
        std::vector<double>& dst = best ? res.values.br[q] : res.values.ev[q];
        for (size_t j = 0; j < ids.size(); ++j) {
          if (!std::isfinite(o[j])) throw std::runtime_error("non-finite root value");
          dst[ids[j]] = o[j];
        }
      }
    }
    if (keep_solver) {
      res.tree = std::move(tree);
      res.solver = std::move(s);
    }
  } catch (const std::exception& e) {
    throw std::runtime_error("resolve: leaf " + std::to_string(leaf) + ", flop class " + std::to_string(cls) + ": " +
                             e.what());
  }
  return res;
}

SampledBound::SampledBound(const FullGameSolver& g, const std::vector<SubgameValues>& values) : g_(g) {
  const int nflops = static_cast<int>(g.flop_classes().flops.size());
  const double scale = nflops * g.weight_per_flop();
  const int n = static_cast<int>(g.hand_ids().size()), L = static_cast<int>(g.leaves().size());
  for (int q = 0; q < 2; ++q) {
    std::vector<const std::vector<double>*> ptr;
    for (const auto& v : values) ptr.push_back(&v.br[q]);
    m_[q] = g.leaf_opp_mass(q);
    y_[q].assign(nflops, std::vector<double>(static_cast<size_t>(L) * n));
    x_[q].assign(nflops, 0.0);
    for (int f = 0; f < nflops; ++f) {
      const auto lc = g.leaf_cfv(q, ptr, {f}, scale, false);
      for (int l = 0; l < L; ++l)
        for (int h = 0; h < n; ++h) y_[q][f][static_cast<size_t>(l) * n + h] = lc[l][h];
      // Clairvoyant sample value: q's best response when every flop is F.
      auto full = lc;
      for (int l = 0; l < L; ++l) {
        const double added = g.preflop_tree().node(g.leaves()[l]).added[q];
        for (int h = 0; h < n; ++h) full[l][h] -= added * m_[q][l][h];
      }
      x_[q][f] = g.preflop_value(q, true, full);
    }
  }
}

double SampledBound::bound_pct(const std::vector<int>& sample, const SampledBoundConfig& cfg) const {
  const int K = static_cast<int>(sample.size());
  if (K < 1) throw std::runtime_error("sampled bound: empty sample");
  const FullGameSolver& g = g_;
  const double scale = g.flop_classes().flops.size() * g.weight_per_flop();
  const State& root = g.preflop_tree().root();
  const double P = g.root_pot();
  const int n = static_cast<int>(g.hand_ids().size()), L = static_cast<int>(g.leaves().size());
  const double dq = cfg.delta / 2;  // per player
  auto upper = [&](const std::vector<double>& x, double range, double delta) {
    if (cfg.inequality != "none") return ucb(x, range, delta, cfg.inequality);
    double s = 0;
    for (double v : x) s += v;
    return s / x.size();
  };
  double ucb_sum = 0;
  std::vector<double> x(K);
  for (int q = 0; q < 2; ++q) {
    if (cfg.estimator == "clairvoyant") {
      // Relative to the root, a utility lies in [-stack_q, P + stack_o]; the
      // flop parts are scaled by nf * w >= 1.
      for (int k = 0; k < K; ++k) x[k] = x_[q][sample[k]];
      ucb_sum += upper(x, scale * (P + root.stack[0] + root.stack[1]), dq);
    } else if (cfg.estimator == "union") {
      int live = 0;
      for (int h = 0; h < n; ++h) live += g.range(q)[h] > 0;
      const double dpair = dq / (static_cast<double>(live) * L);  // union bound over (leaf, hand)
      std::vector<std::vector<double>> ub(L, std::vector<double>(n, 0.0));
      for (int l = 0; l < L; ++l) {
        const Node& nd = g.preflop_tree().node(g.leaves()[l]);
        for (int h = 0; h < n; ++h) {
          if (!(g.range(q)[h] > 0)) continue;  // no weight in q's value
          for (int k = 0; k < K; ++k) x[k] = y_[q][sample[k]][static_cast<size_t>(l) * n + h];
          // Subgame utility u lies in [-stack_q, pot + stack_o] at the leaf, so
          // v_F(h) = sum_o r_o(o) u lies in [m_F lo, m_F hi] with m_F <= m.
          const double range = scale * m_[q][l][h] * (nd.pot + nd.stack[0] + nd.stack[1]);
          ub[l][h] = upper(x, range, dpair) - nd.added[q] * m_[q][l][h];
        }
      }
      ucb_sum += g.preflop_value(q, true, ub);
    } else {
      throw std::runtime_error("unknown estimator " + cfg.estimator);
    }
  }
  return 100.0 * (ucb_sum - P) / 2 / P;
}

}  // namespace nlhe
