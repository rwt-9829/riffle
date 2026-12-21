#include "flop_dl.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "cards.h"
#include "config.h"

namespace nlhe {

namespace {

double wall_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Deck cards not on `board`, ascending.
std::vector<int> next_cards_of(const std::vector<int>& board, uint64_t deck) {
  std::vector<int> out;
  const uint64_t bm = card_mask(board);
  for (int c = 0; c < kNumCards; ++c)
    if ((deck >> c & 1) && !(bm >> c & 1)) out.push_back(c);
  return out;
}

const char* const kFlopKeys[] = {"net_turn",          "net_flop",          "flop_leaf",            "flop_query_budget",
                                 "flop_warm",         "flop_oracle_iterations", "flop_oracle_br_values",
                                 "flop_oracle_hands", "flop_oracle_record", "flop_oracle_replay",
                                 "flop_oracle_replay_live", "flop_oracle_parallel", "flop_int_group", "flop_inject"};

}  // namespace

long dl_leaf_calls(int iterations, int every, int phase, bool share) {
  every = std::max(1, every);
  long calls = 0;
  bool have = false;  // Solver::leaf_last_ holds values (set at the first call when every > 1)
  for (int t = 1; t <= iterations; ++t)
    for (int trav = 0; trav < (share ? 1 : 2); ++trav) {
      const bool stale = have && every > 1 && (t - 1) % every != phase;
      if (stale) continue;
      ++calls;
      have = every > 1;
    }
  return calls;
}

int flop_leaf_every(int iterations, int every, int phase, bool share, long queries_per_call, long budget) {
  if (budget < 0) throw std::runtime_error("flop_query_budget must be >= 0 (0 = off)");
  every = std::max(1, every);
  if (budget == 0) return every;
  for (int k = every; k <= std::max(every, iterations); ++k)
    if (dl_leaf_calls(iterations, k, phase, share) * queries_per_call <= budget) return k;
  throw std::runtime_error("flop_query_budget " + std::to_string(budget) + " is below one leaf call's " +
                           std::to_string(queries_per_call) + " queries");
}

// r5 slope: NetLeaf's zero_sum correction (net.cpp) as a free function, for the card-averaged turn_net leaf: both
// players' values of an item are shifted by half of (sum_q E_q[v_q] - pot) at the item's effective beliefs.
static void zero_sum_shift(const std::vector<LeafItem>& items, const std::vector<int>& ids, std::vector<float>* v0,
                           std::vector<float>* v1) {
  const auto& H = hands();
  const int n = static_cast<int>(ids.size());
  for (size_t b = 0; b < items.size(); ++b) {
    const uint64_t bm = card_mask(items[b].board);
    std::vector<double> eff[2] = {std::vector<double>(n), std::vector<double>(n)}, m[2];
    for (int q = 0; q < 2; ++q) {
      double tot = 0;
      for (int h = 0; h < n; ++h) tot += items[b].reach[q][h];
      for (int h = 0; h < n; ++h) {
        const auto& hc = H.cards[ids[h]];
        const bool ok = !((bm >> hc[0] & 1) || (bm >> hc[1] & 1));
        eff[q][h] = !ok ? 0.0 : (tot > 0 ? items[b].reach[q][h] : 1.0);
      }
      double t = 0, cs[kNumCards] = {0};
      for (int h = 0; h < n; ++h) {
        const auto& hc = H.cards[ids[h]];
        t += eff[q][h];
        cs[hc[0]] += eff[q][h];
        cs[hc[1]] += eff[q][h];
      }
      m[q].resize(n);
      for (int h = 0; h < n; ++h) {
        const auto& hc = H.cards[ids[h]];
        m[q][h] = t - cs[hc[0]] - cs[hc[1]] + eff[q][h];
      }
    }
    double z = 0, sum = 0;
    for (int h = 0; h < n; ++h) z += eff[0][h] * m[1][h];
    if (!(z > 0)) continue;
    for (int h = 0; h < n; ++h) sum += eff[0][h] * m[1][h] * v0[b][h] + eff[1][h] * m[0][h] * v1[b][h];
    const float shift = static_cast<float>((sum / z - items[b].pot) / 2);
    for (int h = 0; h < n; ++h) {
      v0[b][h] -= shift;
      v1[b][h] -= shift;
    }
  }
}

// ---- CardAvgLeaf ----

CardAvgLeaf::CardAvgLeaf(LeafBatchFn per_card, std::vector<int> ids, uint64_t deck, int threads)
    : src_(std::move(per_card)), ids_(std::move(ids)), deck_(deck), threads_(std::max(1, threads)) {}

void CardAvgLeaf::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  ++calls_;
  const int L = static_cast<int>(items.size()), n = static_cast<int>(ids_.size());
  const auto& H = hands();
  std::vector<std::vector<int>> cards(L);
  std::vector<size_t> off(L + 1, 0);
  std::vector<LeafItem> pc;
  for (int i = 0; i < L; ++i) {
    cards[i] = next_cards_of(items[i].board, deck_);
    off[i] = pc.size();
    for (int c : cards[i]) {
      LeafItem x = items[i];
      x.board.push_back(c);
      pc.push_back(std::move(x));
    }
  }
  off[L] = pc.size();
  std::vector<std::vector<float>> w[2] = {std::vector<std::vector<float>>(pc.size()),
                                          std::vector<std::vector<float>>(pc.size())};
  if (!pc.empty()) src_(pc, w[0].data(), w[1].data());
  queries_ += static_cast<long>(pc.size());
  for (int i = 0; i < L; ++i) {
    v0[i].assign(n, 0.0f);
    v1[i].assign(n, 0.0f);
  }
#pragma omp parallel for schedule(dynamic) num_threads(threads_) if (!omp_in_parallel())
  for (int task = 0; task < 2 * L; ++task) {
    const int i = task / 2, q = task % 2;
    const uint64_t bm = card_mask(items[i].board);
    std::vector<uint8_t> valid(n);
    for (int h = 0; h < n; ++h) {
      const auto& hc = H.cards[ids_[h]];
      valid[h] = !((bm >> hc[0] & 1) || (bm >> hc[1] & 1));
    }
    // The opponent's leaf reach over board-valid hands (uniform when it has none there).
    std::vector<double> ro(n, 0.0);
    double tot = 0;
    for (int h = 0; h < n; ++h)
      if (valid[h]) tot += ro[h] = items[i].reach[1 - q][h];
    if (!(tot > 0))
      for (int h = 0; h < n; ++h) ro[h] = valid[h] ? 1.0 : 0.0;
    // Inclusion-exclusion over the leaf's card sums: m_c(h) = T - CS[a] - CS[b] - CS[c] + ro(h) + ro{a,c} + ro{b,c};
    // exact zeros are detected with the same count over the hands of positive reach (RiverAvgLeaf's rule).
    double T = 0, CS[kNumCards] = {0};
    long NT = 0, NC[kNumCards] = {0};
    std::vector<double> rp(static_cast<size_t>(kNumCards) * kNumCards, 0.0);
    std::vector<uint8_t> np(static_cast<size_t>(kNumCards) * kNumCards, 0);
    for (int h = 0; h < n; ++h) {
      if (!(ro[h] > 0)) continue;
      const int a = H.cards[ids_[h]][0], b = H.cards[ids_[h]][1];
      T += ro[h];
      CS[a] += ro[h];
      CS[b] += ro[h];
      ++NT, ++NC[a], ++NC[b];
      rp[a * kNumCards + b] = rp[b * kNumCards + a] = ro[h];
      np[a * kNumCards + b] = np[b * kNumCards + a] = 1;
    }
    std::vector<float>& out = q == 0 ? v0[i] : v1[i];
    const std::vector<std::vector<float>>& wq = w[q];
    for (int h = 0; h < n; ++h) {
      if (!valid[h]) continue;
      const int a = H.cards[ids_[h]][0], b = H.cards[ids_[h]][1];
      double num = 0, den = 0;
      for (size_t k = 0; k < cards[i].size(); ++k) {
        const int c = cards[i][k];
        if (c == a || c == b) continue;
        const double m = T - CS[a] - CS[b] - CS[c] + ro[h] + rp[a * kNumCards + c] + rp[b * kNumCards + c];
        const long cnt = NT - NC[a] - NC[b] - NC[c] + (ro[h] > 0) + np[a * kNumCards + c] + np[b * kNumCards + c];
        if (cnt <= 0 || !(m > 0)) continue;
        num += m * wq[off[i] + k][h];
        den += m;
      }
      if (den > 0) out[h] = static_cast<float>(num / den);
    }
  }
}

// ---- TurnStartOracle ----

TurnStartOracle::TurnStartOracle(Abstraction abs, uint64_t deck, int iterations, bool best_response_values,
                                 std::vector<int> ids, int threads)
    : abs_(std::move(abs)),
      deck_(deck),
      iterations_(iterations),
      br_values_(best_response_values),
      ids_(std::move(ids)),
      threads_(std::max(1, threads)) {
  if (iterations < 1) throw std::runtime_error("TurnStartOracle: iterations must be >= 1");
}

void TurnStartOracle::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  ++calls_;
  const int n = static_cast<int>(ids_.size()), m = static_cast<int>(items.size());
  for (const LeafItem& it : items)
    if (it.board.size() != 4) throw std::runtime_error("TurnStartOracle: turn-start items only (4-card boards)");
  const auto& H = hands();
#pragma omp parallel for schedule(dynamic) num_threads(threads_) if (!omp_in_parallel())
  for (int i = 0; i < m; ++i) {
    const LeafItem& it = items[i];
    v0[i].assign(n, 0.0f);
    v1[i].assign(n, 0.0f);
    const uint64_t bm = card_mask(it.board);
    std::array<std::vector<double>, 2> r = {std::vector<double>(kNumHands, 0.0), std::vector<double>(kNumHands, 0.0)};
    double tot[2] = {0, 0};
    for (int q = 0; q < 2; ++q)
      for (int h = 0; h < n; ++h) {
        const auto& hc = H.cards[ids_[h]];
        if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
        r[q][ids_[h]] = it.reach[q][h];
        tot[q] += it.reach[q][h];
      }
    // A player without reach on this board: a uniform belief (OracleLeaf's fallback).
    for (int q = 0; q < 2; ++q)
      if (!(tot[q] > 0)) std::fill(r[q].begin(), r[q].end(), 1.0);
    State s;
    s.street = kTurn;
    s.board = it.board;
    s.pot_start = it.pot;
    s.stack[0] = it.stack[0];
    s.stack[1] = it.stack[1];
    Tree t(s, abs_);
    SolverParams prm;
    prm.threads = 1;
    prm.deck = deck_;
    prm.keep_all_hands = true;
    // node_hands: the caller's hands only (a uniform fallback covers every deck hand, so it keeps them all).
    if (node_hands_ && tot[0] > 0 && tot[1] > 0) prm.hand_list = ids_;
    Solver sv(t, r, prm);
    sv.run(iterations_);
    std::vector<double> vals(kNumHands);
    for (int q = 0; q < 2; ++q) {
      sv.root_values(q, br_values_, vals.data(), nullptr);
      std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
      for (int h = 0; h < n; ++h) dst[h] = static_cast<float>(vals[ids_[h]]);
    }
  }
}

// ---- ExactIntegratedOutputs ----

ExactIntegratedOutputs::ExactIntegratedOutputs(const ValueMLP& net, LeafBatchFn exact_avg, std::vector<int> ids,
                                               uint64_t deck)
    : net_(net), avg_(std::move(exact_avg)), ids_(std::move(ids)), npos_(kNumHands, -1), deck_(deck) {
  if (!net_.equity()) throw std::runtime_error("flop_exact: net_flop must be an equity net (a HandNet)");
  for (int i = 0; i < net_.m(); ++i) npos_[net_.hands()[i]] = i;
  for (int h : ids_)
    if (npos_[h] < 0) throw std::runtime_error("value net does not cover the game's hands (deck mismatch)");
}

void ExactIntegratedOutputs::operator()(const std::vector<LeafItem>& items, const float* rows, int row_dim,
                                        float* y) {
  ++calls_;
  const int B = static_cast<int>(items.size()), n = static_cast<int>(ids_.size()), m = net_.m();
  for (const LeafItem& it : items)
    if (it.board.size() != 3) throw std::runtime_error("flop_exact: flop-end leaves only (3-card boards)");
  std::vector<std::vector<float>> v[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  if (B > 0) avg_(items, v[0].data(), v[1].data());
  const auto& H = hands();
  for (int b = 0; b < B; ++b) {
    const LeafItem& it = items[b];
    const uint64_t bm = card_mask(it.board);
    // Effective beliefs in 1326 layout (build_rows' rule): raw reaches over the board's hands, uniform when a player
    // has none there.
    std::vector<float> r[2] = {std::vector<float>(kNumHands, 0.0f), std::vector<float>(kNumHands, 0.0f)};
    for (int q = 0; q < 2; ++q) {
      double tot = 0;
      for (int h = 0; h < n; ++h) {
        const auto& hc = H.cards[ids_[h]];
        if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
        tot += r[q][ids_[h]] = it.reach[q][h];
      }
      if (!(tot > 0))
        for (int h = 0; h < n; ++h) {
          const auto& hc = H.cards[ids_[h]];
          if (!((bm >> hc[0] & 1) || (bm >> hc[1] & 1))) r[q][ids_[h]] = 1.0f;
        }
    }
    std::vector<float> e[2] = {std::vector<float>(kNumHands, 0.0f), std::vector<float>(kNumHands, 0.0f)};
    checkdown_equity(it.board, deck_, r[0].data(), r[1].data(), e[0].data(), e[1].data());
    float* yb = y + static_cast<size_t>(b) * 2 * m;
    std::fill(yb, yb + 2 * static_cast<size_t>(m), 0.0f);
    for (int q = 0; q < 2; ++q)
      for (int h = 0; h < n; ++h) {
        const int hh = ids_[h];
        const auto& hc = H.cards[hh];
        if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
        yb[q * m + npos_[hh]] = static_cast<float>(static_cast<double>(v[q][b][h]) / it.pot - e[q][hh]);
      }
  }
}

// ---- InjectLeaf (flop_inject; branch probe-leaftol) ----

namespace {

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

}  // namespace

double inject_normal(uint64_t seed, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  const uint64_t h1 = splitmix64(seed ^ splitmix64(a ^ splitmix64(b ^ splitmix64(c ^ splitmix64(d)))));
  const uint64_t h2 = splitmix64(h1 ^ 0x5851F42D4C957F2Dull);
  const double u1 = (static_cast<double>(h1 >> 11) + 0.5) * 0x1.0p-53;  // (0, 1)
  const double u2 = static_cast<double>(h2 >> 11) * 0x1.0p-53;          // [0, 1)
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586476925 * u2);
}

void InjectLeaf::Sums::add(const Sums& o) {
  sw += o.sw, e2 += o.e2, d2 += o.d2, e1 += o.e1, d1 += o.d1, nw += o.nw, e2n += o.e2n, d2n += o.d2n;
}

InjectLeaf::InjectLeaf(const FlopInjectKeys& keys, LeafBatchFn oracle, LeafBatchFn net, std::vector<int> ids)
    : k_(keys), oracle_(std::move(oracle)), net_(std::move(net)), ids_(std::move(ids)) {
  if (!oracle_) throw std::runtime_error("flop_inject: no oracle");
  if (k_.alpha != 0 && !net_) throw std::runtime_error("flop_inject: alpha != 0 needs a net");
  if (k_.oracle_every > 1 && !(k_.alpha == 1 && k_.bias_rms == 0 && k_.noise_rms == 0))
    throw std::runtime_error("flop_inject: oracle_every > 1 only with alpha 1 and no bias / noise");
  const bool shadow = k_.alpha == 1 && k_.bias_rms == 0 && k_.noise_rms == 0 && net_;
  if ((!k_.oracle_at.empty() || k_.oracle_items > 0) && !shadow)
    throw std::runtime_error("flop_inject: oracle_at / oracle_items only in a shadow audit (a net, alpha 1, no bias / "
                             "noise)");
  if (!k_.oracle_at.empty() && k_.oracle_every != 1)
    throw std::runtime_error("flop_inject: oracle_at and oracle_every are exclusive");
  for (size_t i = 0; i < k_.oracle_at.size(); ++i)
    if (k_.oracle_at[i] < 1 || (i > 0 && k_.oracle_at[i] <= k_.oracle_at[i - 1]))
      throw std::runtime_error("flop_inject: oracle_at must be strictly ascending call numbers >= 1");
  if (k_.oracle_items < 0) throw std::runtime_error("flop_inject: oracle_items must be >= 0");
  if (k_.log_items && k_.log.empty()) throw std::runtime_error("flop_inject: log_items needs log");
  if (!k_.anchor_at.empty()) {  // probe-anchor (flop_dl.h, the anchor keys)
    if (!(shadow && k_.oracle_every == 1 && k_.oracle_at.empty() && k_.oracle_items == 0 && !k_.log_items))
      throw std::runtime_error("flop_inject: anchor_at needs a net, alpha 1, no bias / noise, and no oracle_every / "
                               "oracle_at / oracle_items / log_items");
    for (size_t i = 0; i < k_.anchor_at.size(); ++i)
      if (k_.anchor_at[i] < 1 || (i > 0 && k_.anchor_at[i] <= k_.anchor_at[i - 1]))
        throw std::runtime_error("flop_inject: anchor_at must be strictly ascending call numbers >= 1");
    if (k_.anchor_source != "oracle" && k_.anchor_source != "cv" && k_.anchor_source != "frozen")
      throw std::runtime_error("flop_inject: anchor_source must be oracle, cv or frozen");
  }
  if ((k_.frozen_keep != 1 || !k_.frozen_diag_at.empty()) && k_.anchor_source != "frozen")
    throw std::runtime_error("flop_inject: frozen_keep / frozen_diag_at with anchor_source frozen only");
  if (k_.frozen_keep < 1) throw std::runtime_error("flop_inject: frozen_keep must be >= 1");
  for (size_t i = 0; i < k_.frozen_diag_at.size(); ++i) {
    const long c = k_.frozen_diag_at[i];
    if ((i > 0 && c <= k_.frozen_diag_at[i - 1]) || k_.anchor_at.empty() || c <= k_.anchor_at[0] ||
        std::binary_search(k_.anchor_at.begin(), k_.anchor_at.end(), c))
      throw std::runtime_error("flop_inject: frozen_diag_at must be strictly ascending non-anchor calls after the first "
                               "anchor");
  }
  if (!k_.log.empty()) {
    log_ = std::fopen(k_.log.c_str(), "w");
    if (!log_) throw std::runtime_error("flop_inject: cannot write log " + k_.log);
  }
}

InjectLeaf::~InjectLeaf() {
  if (log_) std::fclose(log_);
}

void InjectLeaf::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  ++calls_;
  if (!k_.anchor_at.empty() && k_.anchor_source == "frozen") {  // probe-foa: its own path
    frozen_call(items, v0, v1);
    return;
  }
  if (!k_.anchor_at.empty()) {  // probe-anchor: its own path (every other mode below is unchanged)
    anchor_call(items, v0, v1);
    return;
  }
  const int B = static_cast<int>(items.size()), n = static_cast<int>(ids_.size());
  const bool noise = k_.bias_rms > 0 || k_.noise_rms > 0;
  const bool want_oracle = k_.oracle_at.empty()
                               ? (calls_ - 1) % k_.oracle_every == 0
                               : std::binary_search(k_.oracle_at.begin(), k_.oracle_at.end(), calls_);
  std::vector<std::vector<float>> o[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  std::vector<std::vector<float>> nv[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  if (net_ && B > 0) net_(items, nv[0].data(), nv[1].data());
  const auto& H = hands();
  // The rms_w weights w_q(h) (f3_eval.weights) of item i, player q, summed over its hands (oracle_items' W_i).
  auto item_weight = [&](int i, int q) {
    const float* ro = items[i].reach[1 - q];
    const float* rq = items[i].reach[q];
    double T = 0, CS[kNumCards] = {0}, W = 0;
    for (int h = 0; h < n; ++h) {
      const double r = ro[h];
      T += r;
      CS[H.cards[ids_[h]][0]] += r;
      CS[H.cards[ids_[h]][1]] += r;
    }
    for (int h = 0; h < n; ++h) {
      if (!(rq[h] > 0)) continue;
      const double m = T - CS[H.cards[ids_[h]][0]] - CS[H.cards[ids_[h]][1]] + ro[h];
      const double w = static_cast<double>(rq[h]) * (m > 0 ? m : 0.0);
      if (w > 0) W += w;
    }
    return W;
  };
  int sel_n = B;
  double cov = 1.0;
  if (want_oracle && B > 0) {
    if (k_.oracle_items > 0 && B > k_.oracle_items) {
      // oracle_items: the M items of largest W_i (ties by item order); the oracle answers those only.
      std::vector<double> W(B);
      double all = 0;
      for (int i = 0; i < B; ++i) {
        W[i] = item_weight(i, 0) + item_weight(i, 1);
        all += W[i];
      }
      std::vector<int> ord(B);
      for (int i = 0; i < B; ++i) ord[i] = i;
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return W[a] > W[b]; });
      ord.resize(k_.oracle_items);
      std::sort(ord.begin(), ord.end());
      std::vector<LeafItem> sub;
      double got = 0;
      for (int i : ord) sub.push_back(items[i]), got += W[i];
      std::vector<std::vector<float>> s0(sub.size()), s1(sub.size());
      oracle_(sub, s0.data(), s1.data());
      for (size_t j = 0; j < ord.size(); ++j) o[0][ord[j]] = std::move(s0[j]), o[1][ord[j]] = std::move(s1[j]);
      sel_n = k_.oracle_items;
      cov = all > 0 ? got / all : 0.0;
    } else {
      oracle_(items, o[0].data(), o[1].data());
    }
    ++oracle_calls_;
  }
  // The returned values: v_o or v_n bit for bit without noise at alpha 0 / 1, else the double mix rounded once.
  for (int i = 0; i < B; ++i)
    for (int q = 0; q < 2; ++q) {
      std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
      if (!noise && k_.alpha == 1) {
        dst = nv[q][i];
        continue;
      }
      if (!noise && k_.alpha == 0) {
        dst = o[q][i];
        continue;
      }
      dst.assign(n, 0.0f);
      const double pot = items[i].pot;
      const uint64_t node = static_cast<uint64_t>(items[i].node);
      for (int h = 0; h < n; ++h) {
        const double vo = o[q][i][h];
        double v = k_.alpha == 0 ? vo : vo + k_.alpha * (static_cast<double>(nv[q][i][h]) - vo);
        const uint64_t hid = static_cast<uint64_t>(ids_[h]);
        if (k_.bias_rms > 0) v += pot * k_.bias_rms * inject_normal(k_.seed, 1, node, static_cast<uint64_t>(q), hid);
        if (k_.noise_rms > 0)
          v += pot * k_.noise_rms *
               inject_normal(k_.seed, 2 + (static_cast<uint64_t>(calls_) << 8), node, static_cast<uint64_t>(q), hid);
        dst[h] = static_cast<float>(v);
      }
    }
  if (!want_oracle) {
    if (log_) std::fprintf(log_, "{\"call\": %ld, \"oracle\": false, \"items\": %d}\n", calls_, B);
    return;
  }
  // Statistics: f3_eval.weights at the items' raw reaches (own reach x the opponent's reach over disjoint hands).
  Sums s;
  std::string per;  // log_items: [leaf node, player, sum w, sum w d^2] per answered item-player with sum w > 0
  for (int i = 0; i < B; ++i)
    for (int q = 0; q < 2; ++q) {
      if (o[q][i].empty()) continue;  // oracle_items: not answered at this call
      const float* ro = items[i].reach[1 - q];
      const float* rq = items[i].reach[q];
      double T = 0, CS[kNumCards] = {0};
      for (int h = 0; h < n; ++h) {
        const double r = ro[h];
        T += r;
        CS[H.cards[ids_[h]][0]] += r;
        CS[H.cards[ids_[h]][1]] += r;
      }
      const std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
      const double pot = items[i].pot;
      Sums it;
      for (int h = 0; h < n; ++h) {
        if (!(rq[h] > 0)) continue;
        const double m = T - CS[H.cards[ids_[h]][0]] - CS[H.cards[ids_[h]][1]] + ro[h];
        const double w = static_cast<double>(rq[h]) * (m > 0 ? m : 0.0);
        if (!(w > 0)) continue;
        const double vo = o[q][i][h];
        const double e = (static_cast<double>(dst[h]) - vo) / pot;
        it.sw += w;
        it.e2 += w * e * e;
        it.e1 += w * e;
        if (net_) {
          const double d = (static_cast<double>(nv[q][i][h]) - vo) / pot;
          it.d2 += w * d * d;
          it.d1 += w * d;
        }
      }
      if (it.sw > 0) {
        it.nw = 1;
        it.e2n = it.e2 / it.sw;
        it.d2n = it.d2 / it.sw;
        if (k_.log_items) {
          char buf[160];
          std::snprintf(buf, sizeof buf, "%s[%d, %d, %.17g, %.17g]", per.empty() ? "" : ", ", items[i].node, q, it.sw,
                        it.d2);
          per += buf;
        }
      }
      s.add(it);
    }
  tot_.add(s);
  if (log_) {
    std::fprintf(log_,
                 "{\"call\": %ld, \"oracle\": true, \"items\": %d, \"sw\": %.17g, \"e2\": %.17g, \"d2\": %.17g, "
                 "\"e1\": %.17g, \"d1\": %.17g, \"nw\": %.17g, \"e2n\": %.17g, \"d2n\": %.17g",
                 calls_, B, s.sw, s.e2, s.d2, s.e1, s.d1, s.nw, s.e2n, s.d2n);
    if (k_.oracle_items > 0) std::fprintf(log_, ", \"sel\": %d, \"cov\": %.17g", sel_n, cov);
    if (k_.log_items) std::fprintf(log_, ", \"per\": [%s]", per.c_str());
    std::fprintf(log_, "}\n");
  }
}

std::string InjectLeaf::json() const {
  std::ostringstream o;
  o.precision(17);
  auto rms = [](double num, double den) { return den > 0 ? std::sqrt(num / den) : -1.0; };
  o << "{\"net\": " << (k_.net.empty() ? "null" : json_escape(k_.net))
    << ", \"kind\": " << (k_.kind.empty() ? "null" : json_escape(k_.kind)) << ", \"alpha\": " << k_.alpha
    << ", \"bias_rms\": " << k_.bias_rms << ", \"noise_rms\": " << k_.noise_rms << ", \"seed\": " << k_.seed
    << ", \"oracle_every\": " << k_.oracle_every << ", \"calls\": " << calls_ << ", \"oracle_calls\": " << oracle_calls_
    << ", \"inj_rms_w\": " << rms(tot_.e2, tot_.sw) << ", \"net_rms_w\": " << (net_ ? rms(tot_.d2, tot_.sw) : -1.0)
    << ", \"inj_rms_wn\": " << rms(tot_.e2n, tot_.nw) << ", \"net_rms_wn\": " << (net_ ? rms(tot_.d2n, tot_.nw) : -1.0)
    << ", \"sums\": {\"sw\": " << tot_.sw << ", \"e2\": " << tot_.e2 << ", \"d2\": " << tot_.d2 << ", \"e1\": "
    << tot_.e1 << ", \"d1\": " << tot_.d1 << ", \"nw\": " << tot_.nw << ", \"e2n\": " << tot_.e2n << ", \"d2n\": "
    << tot_.d2n << "}";
  if (k_.kind == "flop_net") o << ", \"int_group_in\": " << k_.int_group << ", \"zero_sum\": " << (k_.zero_sum ? "true" : "false");
  if (!k_.log.empty()) o << ", \"log\": " << json_escape(k_.log);
  if (!k_.oracle_at.empty()) {  // printed only when set (probe-onpolicy): older lines unchanged
    o << ", \"oracle_at\": [";
    for (size_t i = 0; i < k_.oracle_at.size(); ++i) o << (i ? ", " : "") << k_.oracle_at[i];
    o << "]";
  }
  if (k_.oracle_items > 0) o << ", \"oracle_items\": " << k_.oracle_items;
  if (k_.log_items) o << ", \"log_items\": true";
  if (!k_.anchor_at.empty()) {  // probe-anchor: printed only in anchor mode (older lines unchanged)
    o << ", \"anchor\": {\"anchor_at\": [";
    for (size_t i = 0; i < k_.anchor_at.size(); ++i) o << (i ? ", " : "") << k_.anchor_at[i];
    o << "], \"source\": " << json_escape(k_.anchor_source) << ", \"anchors\": " << anchors_
      << ", \"corrected_calls\": " << corrected_calls_ << ", \"uncorrected_items\": " << uncorrected_items_
      << ", \"deep_cpu_s\": " << deep_cpu_ << ", \"deep_wall_s\": " << deep_wall_
      << ", \"last_c_rms_w\": " << last_c_rms_w_ << ", \"last_resid_rms_w\": " << last_s_rms_w_;
    if (k_.anchor_source == "cv")
      o << ", \"cv_cards\": " << k_.cv_cards << ", \"cv_seed\": " << k_.cv_seed << ", \"cv_net\": " << json_escape(k_.cv_net)
        << ", \"cv_exact_queries\": " << (cv_ ? cv_->exact_queries() : 0)
        << ", \"cv_net_queries\": " << (cv_ ? cv_->net_queries() : 0);
    if (k_.anchor_source == "frozen") {  // probe-foa: printed only with the frozen source
      o << ", \"frozen\": {\"keep\": " << k_.frozen_keep << ", \"library\": " << lib_.size()
        << ", \"frozen_calls\": " << frozen_calls_ << ", \"frozen_br\": [" << frozen_br_[0] << ", " << frozen_br_[1]
        << "], \"id_i_max\": " << id_i_max_ << ", \"id_i_equal\": " << id_i_equal_ << ", \"id_i_values\": "
        << id_i_values_ << ", \"diag_at\": [";
      for (size_t i = 0; i < k_.frozen_diag_at.size(); ++i) o << (i ? ", " : "") << k_.frozen_diag_at[i];
      o << "], \"diag_calls\": " << diag_calls_ << ", \"diag_cpu_s\": " << diag_cpu_ << ", \"lin_max\": " << lin_max_
        << ", \"sumq_max\": " << sumq_max_ << ", \"gain_min\": " << gain_min_ << "}";
    }
    o << "}";
  }
  o << "}";
  return o.str();
}

// ---- anchor mode (flop_inject anchor_at; branch probe-anchor) ----

namespace {

double process_cpu_s() {
  timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

// The opponent's mass m_c(h) for one item and player, CardAvgLeaf's inclusion-exclusion (its code, factored): ro is the
// opponent's reach over the board's hands (uniform over them when it has none there).
struct CardMass {
  double T = 0, CS[kNumCards] = {0};
  long NT = 0, NC[kNumCards] = {0};
  std::vector<double> ro, rp;
  std::vector<uint8_t> valid, np;
  CardMass(const LeafItem& it, int q, const std::vector<int>& ids) {
    const int n = static_cast<int>(ids.size());
    const auto& H = hands();
    const uint64_t bm = card_mask(it.board);
    valid.assign(n, 0);
    for (int h = 0; h < n; ++h) {
      const auto& hc = H.cards[ids[h]];
      valid[h] = !((bm >> hc[0] & 1) || (bm >> hc[1] & 1));
    }
    ro.assign(n, 0.0);
    double tot = 0;
    for (int h = 0; h < n; ++h)
      if (valid[h]) tot += ro[h] = it.reach[1 - q][h];
    if (!(tot > 0))
      for (int h = 0; h < n; ++h) ro[h] = valid[h] ? 1.0 : 0.0;
    rp.assign(static_cast<size_t>(kNumCards) * kNumCards, 0.0);
    np.assign(static_cast<size_t>(kNumCards) * kNumCards, 0);
    for (int h = 0; h < n; ++h) {
      if (!(ro[h] > 0)) continue;
      const int a = H.cards[ids[h]][0], b = H.cards[ids[h]][1];
      T += ro[h];
      CS[a] += ro[h];
      CS[b] += ro[h];
      ++NT, ++NC[a], ++NC[b];
      rp[a * kNumCards + b] = rp[b * kNumCards + a] = ro[h];
      np[a * kNumCards + b] = np[b * kNumCards + a] = 1;
    }
  }
  // m_c(h) for hand h (cards a, b) and card c not in {a, b}; 0 when no opponent hand of positive reach is compatible
  double m(int h, int a, int b, int c) const {
    const double v = T - CS[a] - CS[b] - CS[c] + ro[h] + rp[a * kNumCards + c] + rp[b * kNumCards + c];
    const long cnt = NT - NC[a] - NC[b] - NC[c] + (ro[h] > 0) + np[a * kNumCards + c] + np[b * kNumCards + c];
    return (cnt <= 0 || !(v > 0)) ? 0.0 : v;
  }
};

}  // namespace

int turn_card_class(const std::vector<int>& board, int card) {
  int same_suit = 0;
  for (int b : board) {
    if (card_rank(b) == card_rank(card)) return 0;
    same_suit += card_suit(b) == card_suit(card);
  }
  return same_suit >= 2 ? 1 : 2;
}

std::vector<int> cv_allocation(const std::vector<int>& sizes, int k) {
  const int S = static_cast<int>(sizes.size());
  long N = 0;
  int nonempty = 0;
  for (int s : sizes) N += s, nonempty += s > 0;
  if (k < 1 || k > N) throw std::runtime_error("cv_cards must be in 1 .. the next street's cards");
  if (k < nonempty) throw std::runtime_error("cv_cards is below the number of non-empty card classes");
  std::vector<int> a(S);
  std::vector<double> rem(S);
  int used = 0;
  for (int s = 0; s < S; ++s) {
    const double x = static_cast<double>(k) * sizes[s] / N;
    a[s] = static_cast<int>(std::floor(x));
    rem[s] = x - a[s];
    used += a[s];
  }
  std::vector<int> ord(S);
  for (int s = 0; s < S; ++s) ord[s] = s;
  std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return rem[x] > rem[y]; });
  for (int i = 0; used < k; i = (i + 1) % S)
    if (a[ord[i]] < sizes[ord[i]]) ++a[ord[i]], ++used;
  for (int s = 0; s < S; ++s) {
    if (sizes[s] == 0 || a[s] > 0) continue;
    int best = -1;
    for (int t = 0; t < S; ++t)
      if (a[t] > 1 && (best < 0 || a[t] > a[best])) best = t;
    if (best < 0) throw std::runtime_error("cv_allocation: no class to take a unit from");
    --a[best];
    ++a[s];
  }
  return a;
}

CvSample cv_draw(const std::vector<int>& board, uint64_t deck, int k, uint64_t seed, uint64_t call) {
  const std::vector<int> next = next_cards_of(board, deck);
  std::vector<int> cls[3];
  for (int c : next) cls[turn_card_class(board, c)].push_back(c);
  CvSample s;
  std::vector<int> sizes(3);
  for (int t = 0; t < 3; ++t) sizes[t] = s.sizes[t] = static_cast<int>(cls[t].size());
  const std::vector<int> a = cv_allocation(sizes, k);
  std::vector<std::pair<int, double>> picked;
  for (int t = 0; t < 3; ++t) {
    s.alloc[t] = a[t];
    std::vector<int> v = cls[t];
    uint64_t x = splitmix64(seed ^ splitmix64(call ^ splitmix64(0xA5C0ull + static_cast<uint64_t>(t))));
    for (int i = 0; i < a[t]; ++i) {
      x = splitmix64(x);
      const int j = i + static_cast<int>(x % static_cast<uint64_t>(v.size() - i));
      std::swap(v[i], v[j]);
      picked.emplace_back(v[i], static_cast<double>(sizes[t]) / a[t]);
    }
  }
  std::sort(picked.begin(), picked.end());
  for (const auto& p : picked) s.cards.push_back(p.first), s.weight.push_back(p.second);
  return s;
}

void cv_combine(const LeafItem& item, int q, const std::vector<int>& ids, uint64_t deck, const std::vector<int>& next,
                const std::vector<const std::vector<float>*>& tq, const CvSample& smp,
                const std::vector<const std::vector<float>*>& dq, std::vector<float>* out) {
  (void)deck;
  const int n = static_cast<int>(ids.size());
  const auto& H = hands();
  if (tq.size() != next.size() || dq.size() != smp.cards.size())
    throw std::runtime_error("cv_combine: per-card values do not match the cards");
  std::vector<int> pos(kNumCards, -1);
  for (size_t j = 0; j < next.size(); ++j) pos[next[j]] = static_cast<int>(j);
  const CardMass M(item, q, ids);
  out->assign(n, 0.0f);
  for (int h = 0; h < n; ++h) {
    if (!M.valid[h]) continue;
    const int a = H.cards[ids[h]][0], b = H.cards[ids[h]][1];
    double num = 0, den = 0;
    for (size_t j = 0; j < next.size(); ++j) {
      const int c = next[j];
      if (c == a || c == b) continue;
      const double m = M.m(h, a, b, c);
      if (!(m > 0)) continue;
      num += m * (*tq[j])[h];
      den += m;
    }
    for (size_t j = 0; j < smp.cards.size(); ++j) {
      const int c = smp.cards[j];
      if (c == a || c == b) continue;
      const double m = M.m(h, a, b, c);
      if (!(m > 0)) continue;
      num += smp.weight[j] * m * (static_cast<double>((*dq[j])[h]) - (*tq[pos[c]])[h]);
    }
    if (den > 0) (*out)[h] = static_cast<float>(num / den);
  }
}

CvAnchor::CvAnchor(LeafBatchFn exact_per_card, LeafBatchFn net_per_card, std::vector<int> ids, uint64_t deck, int k,
                   uint64_t seed)
    : exact_(std::move(exact_per_card)), net_(std::move(net_per_card)), ids_(std::move(ids)), deck_(deck), k_(k),
      seed_(seed) {
  if (!exact_ || !net_) throw std::runtime_error("CvAnchor: needs an exact per-card source and a per-card net");
  if (k_ < 1) throw std::runtime_error("CvAnchor: cv_cards must be >= 1");
}

void CvAnchor::operator()(long call, const std::vector<LeafItem>& items, std::vector<float>* v0,
                          std::vector<float>* v1) {
  const int B = static_cast<int>(items.size());
  last_.assign(B, CvSample());
  std::vector<std::vector<int>> next(B);
  std::vector<LeafItem> pt, pd;
  std::vector<size_t> ot(B + 1, 0), od(B + 1, 0);
  for (int i = 0; i < B; ++i) {
    if (items[i].board.size() != 3) throw std::runtime_error("anchor_source cv: flop-end items only (3-card boards)");
    next[i] = next_cards_of(items[i].board, deck_);
    last_[i] = cv_draw(items[i].board, deck_, k_, seed_, static_cast<uint64_t>(call));
    ot[i] = pt.size();
    od[i] = pd.size();
    for (int c : next[i]) {
      LeafItem x = items[i];
      x.board.push_back(c);
      pt.push_back(std::move(x));
    }
    for (int c : last_[i].cards) {
      LeafItem x = items[i];
      x.board.push_back(c);
      pd.push_back(std::move(x));
    }
  }
  ot[B] = pt.size();
  od[B] = pd.size();
  std::vector<std::vector<float>> t[2] = {std::vector<std::vector<float>>(pt.size()),
                                          std::vector<std::vector<float>>(pt.size())};
  std::vector<std::vector<float>> d[2] = {std::vector<std::vector<float>>(pd.size()),
                                          std::vector<std::vector<float>>(pd.size())};
  if (!pt.empty()) net_(pt, t[0].data(), t[1].data());
  if (!pd.empty()) exact_(pd, d[0].data(), d[1].data());
  net_q_ += static_cast<long>(pt.size());
  exact_q_ += static_cast<long>(pd.size());
  for (int i = 0; i < B; ++i)
    for (int q = 0; q < 2; ++q) {
      std::vector<const std::vector<float>*> tq, dq;
      for (size_t j = ot[i]; j < ot[i + 1]; ++j) tq.push_back(&t[q][j]);
      for (size_t j = od[i]; j < od[i + 1]; ++j) dq.push_back(&d[q][j]);
      cv_combine(items[i], q, ids_, deck_, next[i], tq, last_[i], dq, q == 0 ? &v0[i] : &v1[i]);
    }
}

void InjectLeaf::anchor_call(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  const int B = static_cast<int>(items.size()), n = static_cast<int>(ids_.size());
  const bool anchor = std::binary_search(k_.anchor_at.begin(), k_.anchor_at.end(), calls_);
  std::vector<std::vector<float>> nv[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  if (B > 0) net_(items, nv[0].data(), nv[1].data());
  if (!anchor) {
    bool corrected = false;
    for (int i = 0; i < B; ++i) {
      const auto it = corr_.find(items[i].node);
      if (it == corr_.end()) {  // before the first anchor (C = 0), or a leaf node the last anchor did not answer
        v0[i] = nv[0][i];
        v1[i] = nv[1][i];
        if (!corr_.empty()) ++uncorrected_items_;
        continue;
      }
      corrected = true;
      for (int q = 0; q < 2; ++q) {
        std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
        dst.assign(n, 0.0f);
        const std::vector<double>& c = it->second[q];
        for (int h = 0; h < n; ++h) dst[h] = static_cast<float>(static_cast<double>(nv[q][i][h]) + c[h]);
      }
    }
    corrected_calls_ += corrected;
    if (log_)
      std::fprintf(log_, "{\"call\": %ld, \"anchor\": false, \"items\": %d, \"corrected\": %s}\n", calls_, B,
                   corrected ? "true" : "false");
    return;
  }
  // An anchor call: the deep source answers every item; its values are returned and C is refitted.
  std::vector<std::vector<float>> s[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  const double c0 = process_cpu_s(), w0 = wall_s();
  if (B > 0) {
    if (k_.anchor_source == "cv") {
      if (!cv_) throw std::runtime_error("flop_inject: anchor_source cv has no source (InjectLeaf::set_cv)");
      (*cv_)(calls_, items, s[0].data(), s[1].data());
    } else {
      oracle_(items, s[0].data(), s[1].data());
      ++oracle_calls_;
    }
  }
  const double dc = process_cpu_s() - c0, dw = wall_s() - w0;
  deep_cpu_ += dc;
  deep_wall_ += dw;
  ++anchors_;
  const auto& H = hands();
  std::map<int, std::array<std::vector<double>, 2>> nc;
  Sums st;
  for (int i = 0; i < B; ++i) {
    const auto prev = corr_.find(items[i].node);
    auto& slot = nc[items[i].node];
    const double pot = items[i].pot;
    for (int q = 0; q < 2; ++q) {
      std::vector<double>& c = slot[q];
      c.assign(n, 0.0);
      const std::vector<float>& sv = s[q][i];
      if (static_cast<int>(sv.size()) != n || static_cast<int>(nv[q][i].size()) != n)
        throw std::runtime_error("flop_inject anchor: a source returned the wrong number of values");
      for (int h = 0; h < n; ++h) c[h] = static_cast<double>(sv[h]) - nv[q][i][h];
      // statistics (f3_eval.weights, as the shadow audits): e = the previous leaf's error at these beliefs,
      // (v_n + C_prev - S) / pot; d = the net's, (v_n - S) / pot = -C / pot
      const float* ro = items[i].reach[1 - q];
      const float* rq = items[i].reach[q];
      double T = 0, CS[kNumCards] = {0};
      for (int h = 0; h < n; ++h) {
        T += ro[h];
        CS[H.cards[ids_[h]][0]] += ro[h];
        CS[H.cards[ids_[h]][1]] += ro[h];
      }
      Sums it;
      for (int h = 0; h < n; ++h) {
        if (!(rq[h] > 0)) continue;
        const double m = T - CS[H.cards[ids_[h]][0]] - CS[H.cards[ids_[h]][1]] + ro[h];
        const double w = static_cast<double>(rq[h]) * (m > 0 ? m : 0.0);
        if (!(w > 0)) continue;
        const double cp = prev == corr_.end() ? 0.0 : prev->second[q][h];
        const double e = (cp - c[h]) / pot, d = -c[h] / pot;
        it.sw += w;
        it.e2 += w * e * e;
        it.e1 += w * e;
        it.d2 += w * d * d;
        it.d1 += w * d;
      }
      if (it.sw > 0) {
        it.nw = 1;
        it.e2n = it.e2 / it.sw;
        it.d2n = it.d2 / it.sw;
      }
      st.add(it);
      (q == 0 ? v0[i] : v1[i]) = sv;  // the deep source's floats as they are
    }
  }
  corr_ = std::move(nc);
  tot_.add(st);
  last_c_rms_w_ = st.sw > 0 ? std::sqrt(st.d2 / st.sw) : -1.0;
  last_s_rms_w_ = st.sw > 0 ? std::sqrt(st.e2 / st.sw) : -1.0;
  if (log_) {
    std::fprintf(log_,
                 "{\"call\": %ld, \"anchor\": true, \"anchor_index\": %ld, \"source\": \"%s\", \"items\": %d, "
                 "\"deep_cpu_s\": %.6f, \"deep_wall_s\": %.6f, \"sw\": %.17g, \"e2\": %.17g, \"d2\": %.17g, "
                 "\"e1\": %.17g, \"d1\": %.17g, \"nw\": %.17g, \"e2n\": %.17g, \"d2n\": %.17g, \"c_rms_w\": %.17g, "
                 "\"resid_rms_w\": %.17g",
                 calls_, anchors_, k_.anchor_source.c_str(), B, dc, dw, st.sw, st.e2, st.d2, st.e1, st.d1, st.nw,
                 st.e2n, st.d2n, last_c_rms_w_, last_s_rms_w_);
    if (k_.anchor_source == "cv" && cv_ && !cv_->last().empty()) {
      const CvSample& c = cv_->last()[0];
      std::fprintf(log_, ", \"cv_sizes\": [%d, %d, %d], \"cv_alloc\": [%d, %d, %d], \"cv_cards\": [", c.sizes[0],
                   c.sizes[1], c.sizes[2], c.alloc[0], c.alloc[1], c.alloc[2]);
      for (size_t j = 0; j < c.cards.size(); ++j) std::fprintf(log_, "%s\"%s\"", j ? ", " : "", card_str(c.cards[j]).c_str());
      std::fprintf(log_, "]");
    }
    std::fprintf(log_, "}\n");
    std::fflush(log_);
  }
}

// ---- the frozen source (flop_inject anchor_source frozen; branch probe-foa) ----

namespace {

// rms_w of (a - b) / pot over the items and both players, a[q][i] / b[q][i] in the solver's hand order, with
// f3_eval.weights at the items' raw reaches (own reach x the opponent's reach over disjoint hands): the anchor mode's
// statistic. Items where a or b is empty are skipped.
struct WSum {
  double sw = 0, e2 = 0;
  double rms() const { return sw > 0 ? std::sqrt(e2 / sw) : -1.0; }
};
WSum rms_w_of(const std::vector<LeafItem>& items, const std::vector<int>& ids, const std::vector<std::vector<float>>* a,
              const std::vector<std::vector<float>>* b) {
  const auto& H = hands();
  const int n = static_cast<int>(ids.size());
  WSum s;
  for (size_t i = 0; i < items.size(); ++i)
    for (int q = 0; q < 2; ++q) {
      if (a[q][i].empty() || b[q][i].empty()) continue;
      const float* ro = items[i].reach[1 - q];
      const float* rq = items[i].reach[q];
      double T = 0, CS[kNumCards] = {0};
      for (int h = 0; h < n; ++h) {
        T += ro[h];
        CS[H.cards[ids[h]][0]] += ro[h];
        CS[H.cards[ids[h]][1]] += ro[h];
      }
      for (int h = 0; h < n; ++h) {
        if (!(rq[h] > 0)) continue;
        const double m = T - CS[H.cards[ids[h]][0]] - CS[H.cards[ids[h]][1]] + ro[h];
        const double w = static_cast<double>(rq[h]) * (m > 0 ? m : 0.0);
        if (!(w > 0)) continue;
        const double e = (static_cast<double>(a[q][i][h]) - b[q][i][h]) / items[i].pot;
        s.sw += w;
        s.e2 += w * e * e;
      }
    }
  return s;
}

// Runs f(i) for i in [0, B) on `threads` threads (none when the kept solvers run their own threads), rethrowing the
// first exception.
template <class F>
void for_items(int B, int threads, bool inner, F&& f) {
  std::exception_ptr err;
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (!inner && threads > 1 && !omp_in_parallel())
  for (int i = 0; i < B; ++i) {
    try {
      f(i);
    } catch (...) {
#pragma omp critical(foa_err)
      if (!err) err = std::current_exception();
    }
  }
  if (err) std::rethrow_exception(err);
}

std::string num17(double x) {
  char b[40];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}

}  // namespace

void InjectLeaf::frozen_call(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  if (!live_) throw std::runtime_error("flop_inject: anchor_source frozen has no live oracle (InjectLeaf::set_frozen)");
  const int B = static_cast<int>(items.size()), n = static_cast<int>(ids_.size());
  const bool anchor = std::binary_search(k_.anchor_at.begin(), k_.anchor_at.end(), calls_);
  if (!anchor) {
    if (lib_.empty()) {  // before the first anchor: the net's floats as they are
      if (B > 0) net_(items, v0, v1);
      if (log_) std::fprintf(log_, "{\"call\": %ld, \"anchor\": false, \"items\": %d, \"frozen\": false}\n", calls_, B);
      return;
    }
    std::vector<KeptLeaf>& set = lib_.back();
    std::vector<int> at(B, -1);
    int missing = 0;
    for (int i = 0; i < B; ++i) {
      const auto f = lib_node_.find(items[i].node);
      if (f == lib_node_.end()) ++missing;
      else at[i] = f->second;
    }
    if (missing > 0) {  // a leaf node the last anchor did not answer: the net's values (counted)
      std::vector<std::vector<float>> nv[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
      net_(items, nv[0].data(), nv[1].data());
      for (int i = 0; i < B; ++i)
        if (at[i] < 0) v0[i] = nv[0][i], v1[i] = nv[1][i];
    }
    const bool inner = !set.empty() && set[0].inner_threads;
    for_items(B, fz_threads_, inner, [&](int i) {
      if (at[i] >= 0) kept_leaf_values(set[at[i]], items[i], ids_, &v0[i], &v1[i]);
    });
    ++frozen_calls_;
    uncorrected_items_ += missing;
    corrected_calls_ += missing < B;
    std::string dg;
    if (std::binary_search(k_.frozen_diag_at.begin(), k_.frozen_diag_at.end(), calls_)) {
      std::vector<std::vector<float>> v[2] = {std::vector<std::vector<float>>(v0, v0 + B),
                                              std::vector<std::vector<float>>(v1, v1 + B)};
      dg = frozen_diag(items, v);
    }
    if (log_) {
      std::fprintf(log_, "{\"call\": %ld, \"anchor\": false, \"items\": %d, \"frozen\": true, \"uncorrected\": %d%s}\n",
                   calls_, B, missing, dg.c_str());
      if (!dg.empty()) std::fflush(log_);
    }
    return;
  }
  // An anchor call: the net at these beliefs (the additive twin's C), the previous kept set's values here (its error
  // against the new oracle values), the oracle's solves kept, identity (i).
  const double c0 = process_cpu_s(), w0 = wall_s();
  std::vector<std::vector<float>> nv[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  std::vector<std::vector<float>> pv[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  std::vector<std::vector<float>> s[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  if (B > 0) net_(items, nv[0].data(), nv[1].data());
  const bool have_prev = !lib_.empty();
  if (have_prev) {
    std::vector<KeptLeaf>& set = lib_.back();
    const bool inner = !set.empty() && set[0].inner_threads;
    for_items(B, fz_threads_, inner, [&](int i) {
      const auto f = lib_node_.find(items[i].node);
      if (f != lib_node_.end()) kept_leaf_values(set[f->second], items[i], ids_, &pv[0][i], &pv[1][i]);
    });
  }
  while (static_cast<int>(lib_.size()) >= k_.frozen_keep) lib_.pop_front();  // released before the new solves
  lib_node_.clear();
  if (B > 0) {
    oracle_(items, s[0].data(), s[1].data());
    ++oracle_calls_;
  }
  std::vector<KeptLeaf> kept = live_->take_kept();
  if (static_cast<int>(kept.size()) != B)
    throw std::runtime_error("flop_inject frozen: the oracle kept " + std::to_string(kept.size()) + " solves for " +
                             std::to_string(B) + " items (a replay or another leaf answered the call?)");
  const double dc = process_cpu_s() - c0, dw = wall_s() - w0;
  deep_cpu_ += dc;
  deep_wall_ += dw;
  ++anchors_;
  // identity (i): the kept pair's values at the anchor's own reaches against the oracle's returned floats
  std::vector<std::vector<float>> kv[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  const bool inner = B > 0 && kept[0].inner_threads;
  for_items(B, fz_threads_, inner, [&](int i) {
    if (kept[i].node != items[i].node) throw std::runtime_error("flop_inject frozen: a kept solve of another leaf");
    kept_leaf_values(kept[i], items[i], ids_, &kv[0][i], &kv[1][i]);
  });
  double mx = 0;
  long eq = 0, tot = 0, fb[2] = {0, 0};
  std::map<int, std::array<std::vector<double>, 2>> nc;
  for (int i = 0; i < B; ++i) {
    auto& slot = nc[items[i].node];
    for (int q = 0; q < 2; ++q) {
      const std::vector<float>& sv = s[q][i];
      if (static_cast<int>(sv.size()) != n || static_cast<int>(nv[q][i].size()) != n)
        throw std::runtime_error("flop_inject frozen: a source returned the wrong number of values");
      slot[q].assign(n, 0.0);
      for (int h = 0; h < n; ++h) {
        slot[q][h] = static_cast<double>(sv[h]) - nv[q][i][h];
        const double d = std::fabs(static_cast<double>(kv[q][i][h]) - sv[h]) / items[i].pot;
        mx = std::max(mx, d);
        eq += kv[q][i][h] == sv[h];
        ++tot;
      }
      fb[q] += kept[i].frozen[q];
    }
  }
  id_i_max_ = std::max(id_i_max_, mx);
  id_i_equal_ += eq;
  id_i_values_ += tot;
  frozen_br_[0] += fb[0];
  frozen_br_[1] += fb[1];
  corr_ = std::move(nc);  // the additive twin's C = S - v_n (the diagnostics read it)
  const double c_rms = rms_w_of(items, ids_, nv, s).rms();
  const double r_rms = have_prev ? rms_w_of(items, ids_, pv, s).rms() : -1.0;
  last_c_rms_w_ = c_rms;
  last_s_rms_w_ = r_rms;
  for (int i = 0; i < B; ++i) lib_node_[items[i].node] = i;
  lib_.push_back(std::move(kept));
  for (int i = 0; i < B; ++i) {
    v0[i] = s[0][i];  // the oracle's floats as they are
    v1[i] = s[1][i];
  }
  if (log_) {
    std::fprintf(log_,
                 "{\"call\": %ld, \"anchor\": true, \"anchor_index\": %ld, \"source\": \"frozen\", \"items\": %d, "
                 "\"deep_cpu_s\": %.6f, \"deep_wall_s\": %.6f, \"id_i_max\": %.17g, \"id_i_equal\": %ld, \"id_i_values\": "
                 "%ld, \"frozen_br\": [%ld, %ld], \"c_rms_w\": %.17g, \"prev_rms_w\": %.17g, \"library\": %zu}\n",
                 calls_, anchors_, B, dc, dw, mx, eq, tot, fb[0], fb[1], c_rms, r_rms, lib_.size());
    std::fflush(log_);
  }
}

// The diagnostics of a frozen call (frozen_diag_at): decide nothing and change no returned value. v[q][i]: the values
// this call returns. Returns the log line's extra members.
std::string InjectLeaf::frozen_diag(const std::vector<LeafItem>& items, const std::vector<std::vector<float>>* v) {
  if (!diag_) throw std::runtime_error("flop_inject frozen: frozen_diag_at without a diagnostic oracle (set_frozen)");
  const int B = static_cast<int>(items.size()), n = static_cast<int>(ids_.size());
  std::vector<KeptLeaf>& set = lib_.back();
  const double c0 = process_cpu_s();
  std::vector<std::vector<float>> o[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  std::vector<std::vector<float>> nv[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  std::vector<std::vector<float>> ad[2] = {std::vector<std::vector<float>>(B), std::vector<std::vector<float>>(B)};
  if (B > 0) {
    diag_(items, o[0].data(), o[1].data());
    net_(items, nv[0].data(), nv[1].data());
  }
  for (int i = 0; i < B; ++i) {
    const auto c = corr_.find(items[i].node);
    if (c == corr_.end()) continue;
    for (int q = 0; q < 2; ++q) {
      ad[q][i].assign(n, 0.0f);
      for (int h = 0; h < n; ++h) ad[q][i][h] = static_cast<float>(static_cast<double>(nv[q][i][h]) + c->second[q][h]);
    }
  }
  const double fz = rms_w_of(items, ids_, v, o).rms(), ne = rms_w_of(items, ids_, nv, o).rms(),
               adr = rms_w_of(items, ids_, ad, o).rms();
  // The kept pair at the call's reaches: best-response gains, the constant-sum identity, bilinearity in the
  // opponent's reach (scaled by 0.37; a 0.3 / 0.7 mix with the anchor's reaches)
  std::vector<double> g0(B, 0), g1(B, 0), pj(B, 0), sq(B, 0), ls(B, 0), lm(B, 0);
  const bool inner = !set.empty() && set[0].inner_threads;
  for_items(B, fz_threads_, inner, [&](int i) {
    const auto f = lib_node_.find(items[i].node);
    if (f == lib_node_.end()) return;
    KeptLeaf& k = set[f->second];
    const LeafItem& it = items[i];
    double tot[2] = {0, 0}, tka[2] = {0, 0};
    for (int q = 0; q < 2; ++q)
      for (int h = 0; h < n; ++h) tot[q] += it.reach[q][h], tka[q] += k.reach[q][h];
    const KeptEval e = kept_leaf_eval(k, it, ids_, true);
    g0[i] = e.gain[0];
    g1[i] = e.gain[1];
    pj[i] = it.pot * e.joint;
    if (!(tot[0] > 0 && tot[1] > 0)) return;  // a fallback belief: the identities below do not apply
    double sum = 0;
    for (int q = 0; q < 2; ++q)
      for (int h = 0; h < n; ++h) sum += static_cast<double>(it.reach[q][h]) * e.q[q][h];
    sq[i] = pj[i] > 0 ? std::fabs(sum - pj[i]) / pj[i] : 0.0;
    std::vector<float> rs[2], rx[2];
    for (int q = 0; q < 2; ++q) {
      rs[q].resize(n);
      rx[q].resize(n);
      for (int h = 0; h < n; ++h) {
        rs[q][h] = static_cast<float>(0.37 * it.reach[q][h]);
        rx[q][h] = static_cast<float>(0.3 * it.reach[q][h] + 0.7 * k.reach[q][h]);
      }
    }
    LeafItem is = it, ix = it, ia = it;
    is.reach[0] = rs[0].data(), is.reach[1] = rs[1].data();
    ix.reach[0] = rx[0].data(), ix.reach[1] = rx[1].data();
    ia.reach[0] = k.reach[0].data(), ia.reach[1] = k.reach[1].data();
    const KeptEval es = kept_leaf_eval(k, is, ids_, false);
    double ds = 0, scale = 0;
    for (int q = 0; q < 2; ++q)
      for (int h = 0; h < n; ++h) {
        // q is linear in the opponent's reach: scaling it by 0.37 (as float, the exact factor rs / r) scales q
        scale = std::max(scale, std::fabs(e.q[q][h]));
        ds = std::max(ds, std::fabs(es.q[q][h] - 0.37 * e.q[q][h]));
      }
    ls[i] = scale > 0 ? ds / (0.37 * scale) : 0.0;
    if (!(tka[0] > 0 && tka[1] > 0)) return;
    const KeptEval ex = kept_leaf_eval(k, ix, ids_, false), ea = kept_leaf_eval(k, ia, ids_, false);
    double dm = 0, sc2 = 0;
    for (int q = 0; q < 2; ++q)
      for (int h = 0; h < n; ++h) {
        const double want = 0.3 * e.q[q][h] + 0.7 * ea.q[q][h];
        sc2 = std::max(sc2, std::fabs(want));
        dm = std::max(dm, std::fabs(ex.q[q][h] - want));
      }
    lm[i] = sc2 > 0 ? dm / sc2 : 0.0;
  });
  double G[2] = {0, 0}, PJ = 0, SQ = 0, LS = 0, LM = 0;
  for (int i = 0; i < B; ++i) {
    G[0] += g0[i];
    G[1] += g1[i];
    PJ += pj[i];
    SQ = std::max(SQ, sq[i]);
    LS = std::max(LS, ls[i]);
    LM = std::max(LM, lm[i]);
  }
  const double gp0 = PJ > 0 ? 100.0 * G[0] / PJ : 0.0, gp1 = PJ > 0 ? 100.0 * G[1] / PJ : 0.0;
  const double dcpu = process_cpu_s() - c0;
  diag_cpu_ += dcpu;
  ++diag_calls_;
  sumq_max_ = std::max(sumq_max_, SQ);
  lin_max_ = std::max({lin_max_, LS, LM});
  gain_min_ = std::min({gain_min_, gp0, gp1});
  return ", \"diag\": {\"cpu_s\": " + num17(dcpu) + ", \"fz_rms_w\": " + num17(fz) + ", \"net_rms_w\": " + num17(ne) +
         ", \"add_rms_w\": " + num17(adr) + ", \"gain\": [" + num17(G[0]) + ", " + num17(G[1]) + "], \"pot_joint\": " +
         num17(PJ) + ", \"gain_pct\": [" + num17(gp0) + ", " + num17(gp1) + "], \"sumq_rel\": " + num17(SQ) +
         ", \"lin_scale\": " + num17(LS) + ", \"lin_mix\": " + num17(LM) + "}";
}

// ---- keys ----

bool has_flop_dl_keys(const Json& cfg) {
  for (const char* k : kFlopKeys)
    if (cfg.has(k)) return true;
  return false;
}

FlopDLKeys flop_dl_keys(const Json& cfg) {
  FlopDLKeys k;
  if (cfg.has("net") || cfg.has("net_river"))
    throw std::runtime_error("net / net_river are turn-query keys; a flop query takes net_turn or net_flop");
  if (cfg.has("lrebel")) throw std::runtime_error("lrebel: turn roots only");
  const bool nt = cfg.has("net_turn"), nf = cfg.has("net_flop");
  if (nt && nf) throw std::runtime_error("net_turn and net_flop are exclusive (one flop-end leaf source)");
  k.leaf = cfg.get_str("flop_leaf", nt ? "turn_net" : nf ? "flop_net" : "");
  if (k.leaf.empty()) throw std::runtime_error("a dl-mode flop query needs net_turn, net_flop or flop_leaf");
  if (k.leaf != "turn_net" && k.leaf != "flop_net" && k.leaf != "flop_exact" && k.leaf != "turn_oracle" &&
      k.leaf != "oracle" && k.leaf != "checkdown")
    throw std::runtime_error("flop_leaf must be turn_net, flop_net, flop_exact, turn_oracle, oracle or checkdown");
  if ((k.leaf == "turn_net") != nt) throw std::runtime_error("flop_leaf turn_net goes with net_turn (and only it)");
  const bool integrated = k.leaf == "flop_net" || k.leaf == "flop_exact";
  if (integrated != nf)
    throw std::runtime_error("flop_leaf flop_net / flop_exact go with net_flop (and only they: flop_exact reads its "
                             "input builder)");
  if (nt) k.net = cfg.at("net_turn").str;
  if (nf) k.net = cfg.at("net_flop").str;
  const bool oracle = k.leaf == "turn_oracle" || k.leaf == "oracle" || k.leaf == "flop_exact";
  if (!oracle && (cfg.has("flop_oracle_iterations") || cfg.has("flop_oracle_br_values")))
    throw std::runtime_error("flop_oracle_iterations / flop_oracle_br_values: flop_leaf turn_oracle, oracle or "
                             "flop_exact only");
  k.oracle_iterations = cfg.get_int("flop_oracle_iterations", k.oracle_iterations);
  if (k.oracle_iterations < 1) throw std::runtime_error("flop_oracle_iterations must be >= 1");
  k.oracle_br_values = cfg.get_bool("flop_oracle_br_values", k.oracle_br_values);
  if (k.leaf != "oracle" && k.leaf != "turn_oracle" && (cfg.has("flop_oracle_hands") || cfg.has("flop_oracle_record")))
    throw std::runtime_error("flop_oracle_hands / flop_oracle_record: flop_leaf oracle or turn_oracle only");
  k.oracle_hands = cfg.get_str("flop_oracle_hands", k.oracle_hands);
  if (k.oracle_hands != "all" && k.oracle_hands != "node")
    throw std::runtime_error("flop_oracle_hands must be all or node");
  k.oracle_record = cfg.get_str("flop_oracle_record", "");
  if (k.leaf != "oracle" && (cfg.has("flop_oracle_replay") || cfg.has("flop_oracle_replay_live")))
    throw std::runtime_error("flop_oracle_replay / flop_oracle_replay_live: flop_leaf oracle only");
  k.oracle_replay = cfg.get_str("flop_oracle_replay", "");
  k.oracle_replay_live = cfg.get_bool("flop_oracle_replay_live", false);
  if (cfg.has("flop_oracle_replay_live") && k.oracle_replay.empty())
    throw std::runtime_error("flop_oracle_replay_live needs flop_oracle_replay");
  if (!k.oracle_replay.empty() && k.oracle_replay == k.oracle_record)
    throw std::runtime_error("flop_oracle_replay and flop_oracle_record must be different files");
  if (k.leaf != "oracle" && cfg.has("flop_oracle_parallel"))
    throw std::runtime_error("flop_oracle_parallel: flop_leaf oracle only");
  k.oracle_parallel = cfg.get_str("flop_oracle_parallel", k.oracle_parallel);
  if (k.oracle_parallel != "leaves" && k.oracle_parallel != "solve")
    throw std::runtime_error("flop_oracle_parallel must be leaves or solve");
  if (cfg.has("flop_inject")) {
    if (k.leaf != "oracle" && k.leaf != "turn_oracle")
      throw std::runtime_error("flop_inject: flop_leaf oracle or turn_oracle only");
    const Json& j = cfg.at("flop_inject");
    if (j.type != Json::kObject) throw std::runtime_error("flop_inject must be an object");
    static const char* const kInjectKeys[] = {"net",  "kind", "alpha",     "bias_rms", "noise_rms", "seed",
                                              "oracle_every", "int_group", "zero_sum", "log", "oracle_at",
                                              "oracle_items", "log_items", "anchor_at", "anchor_source", "cv_cards",
                                              "cv_seed", "cv_net", "frozen_keep", "frozen_diag_at"};
    for (const auto& kv : j.obj)
      if (std::find_if(std::begin(kInjectKeys), std::end(kInjectKeys),
                       [&](const char* s) { return kv.first == s; }) == std::end(kInjectKeys))
        throw std::runtime_error("flop_inject: unknown key " + kv.first);
    FlopInjectKeys& x = k.inject;
    x.on = true;
    auto num = [&](const char* key, double dflt, double lo, double hi) {
      if (!j.has(key)) return dflt;
      const Json& v = j.at(key);
      if (v.type != Json::kNumber || !(v.num >= lo && v.num <= hi))
        throw std::runtime_error(std::string("flop_inject: ") + key + " out of range");
      return v.num;
    };
    auto integer = [&](const char* key, double dflt, double lo, double hi) {
      const double v = num(key, dflt, lo, hi);
      if (v != std::floor(v)) throw std::runtime_error(std::string("flop_inject: ") + key + " must be an integer");
      return v;
    };
    x.net = j.get_str("net", "");
    x.kind = j.get_str("kind", "");
    if (x.net.empty() != x.kind.empty()) throw std::runtime_error("flop_inject: net and kind go together");
    if (!x.kind.empty() && x.kind != "turn_net" && x.kind != "flop_net")
      throw std::runtime_error("flop_inject: kind must be turn_net or flop_net");
    x.alpha = num("alpha", 0.0, 0.0, 1.0);
    if (x.alpha != 0 && x.net.empty()) throw std::runtime_error("flop_inject: alpha != 0 needs a net");
    x.bias_rms = num("bias_rms", 0.0, 0.0, 1.0);
    x.noise_rms = num("noise_rms", 0.0, 0.0, 1.0);
    x.seed = static_cast<uint64_t>(integer("seed", 1.0, 0.0, 9.0e15));
    x.oracle_every = static_cast<int>(integer("oracle_every", 1.0, 1.0, 1.0e6));
    if (x.oracle_every > 1 && !(x.alpha == 1 && x.bias_rms == 0 && x.noise_rms == 0))
      throw std::runtime_error("flop_inject: oracle_every > 1 only with alpha 1 and no bias / noise");
    if ((j.has("int_group") || j.has("zero_sum")) && x.kind != "flop_net")
      throw std::runtime_error("flop_inject: int_group / zero_sum with kind flop_net only");
    x.int_group = static_cast<int>(integer("int_group", 64.0, 0.0, ValueMLP::kMaxGroup));
    if (j.has("zero_sum")) {
      if (j.at("zero_sum").type != Json::kBool) throw std::runtime_error("flop_inject: zero_sum must be a boolean");
      x.zero_sum = j.at("zero_sum").b;
    }
    x.log = j.get_str("log", "");
    // probe-onpolicy's harvest keys (shadow audits only; InjectLeaf checks the combinations).
    if (j.has("oracle_at")) {
      const Json& a = j.at("oracle_at");
      if (a.type != Json::kArray || a.arr.empty())
        throw std::runtime_error("flop_inject: oracle_at must be a non-empty list of call numbers");
      for (const Json& v : a.arr) {
        if (v.type != Json::kNumber || !(v.num >= 1 && v.num <= 1.0e9) || v.num != std::floor(v.num))
          throw std::runtime_error("flop_inject: oracle_at must hold integers >= 1");
        if (!x.oracle_at.empty() && static_cast<long>(v.num) <= x.oracle_at.back())
          throw std::runtime_error("flop_inject: oracle_at must be strictly ascending");
        x.oracle_at.push_back(static_cast<long>(v.num));
      }
      if (j.has("oracle_every")) throw std::runtime_error("flop_inject: oracle_at and oracle_every are exclusive");
    }
    x.oracle_items = static_cast<int>(integer("oracle_items", 0.0, 0.0, 1.0e6));
    if (j.has("log_items")) {
      if (j.at("log_items").type != Json::kBool) throw std::runtime_error("flop_inject: log_items must be a boolean");
      x.log_items = j.at("log_items").b;
    }
    if ((!x.oracle_at.empty() || x.oracle_items > 0) && !(x.alpha == 1 && x.bias_rms == 0 && x.noise_rms == 0))
      throw std::runtime_error("flop_inject: oracle_at / oracle_items only in a shadow audit (alpha 1, no bias / noise)");
    if (x.log_items && x.log.empty()) throw std::runtime_error("flop_inject: log_items needs log");
    // probe-anchor's keys (flop_dl.h, the anchor keys; InjectLeaf checks the combinations again)
    const bool any_anchor = j.has("anchor_at") || j.has("anchor_source") || j.has("cv_cards") || j.has("cv_seed") ||
                            j.has("cv_net") || j.has("frozen_keep") || j.has("frozen_diag_at");
    if (any_anchor) {
      if (!j.has("anchor_at")) throw std::runtime_error("flop_inject: anchor_source / cv_* need anchor_at");
      const Json& a = j.at("anchor_at");
      if (a.type != Json::kArray || a.arr.empty())
        throw std::runtime_error("flop_inject: anchor_at must be a non-empty list of call numbers");
      for (const Json& v : a.arr) {
        if (v.type != Json::kNumber || !(v.num >= 1 && v.num <= 1.0e9) || v.num != std::floor(v.num))
          throw std::runtime_error("flop_inject: anchor_at must hold integers >= 1");
        if (!x.anchor_at.empty() && static_cast<long>(v.num) <= x.anchor_at.back())
          throw std::runtime_error("flop_inject: anchor_at must be strictly ascending");
        x.anchor_at.push_back(static_cast<long>(v.num));
      }
      if (k.leaf != "oracle") throw std::runtime_error("flop_inject: anchor_at with flop_leaf oracle only");
      if (x.net.empty() || x.alpha != 1 || x.bias_rms != 0 || x.noise_rms != 0 || j.has("oracle_every") ||
          j.has("oracle_at") || j.has("oracle_items") || x.log_items)
        throw std::runtime_error("flop_inject: anchor_at needs a net, alpha 1, no bias / noise, and no oracle_every / "
                                 "oracle_at / oracle_items / log_items");
      x.anchor_source = j.get_str("anchor_source", "oracle");
      if (x.anchor_source != "oracle" && x.anchor_source != "cv" && x.anchor_source != "frozen")
        throw std::runtime_error("flop_inject: anchor_source must be oracle, cv or frozen");
      // probe-foa's frozen source (flop_dl.h, the frozen source; InjectLeaf checks the combinations again)
      const bool fz = x.anchor_source == "frozen";
      if (!fz && (j.has("frozen_keep") || j.has("frozen_diag_at")))
        throw std::runtime_error("flop_inject: frozen_keep / frozen_diag_at with anchor_source frozen only");
      if (fz) {
        if (!k.oracle_replay.empty())
          throw std::runtime_error("flop_inject: anchor_source frozen keeps the live oracle's solves: flop_oracle_replay "
                                   "is refused with it");
        if (k.oracle_br_values)
          throw std::runtime_error("flop_inject: anchor_source frozen needs the oracle's policy values "
                                   "(flop_oracle_br_values false)");
        x.frozen_keep = static_cast<int>(integer("frozen_keep", 1.0, 1.0, 64.0));
        if (j.has("frozen_diag_at")) {
          const Json& dg = j.at("frozen_diag_at");
          if (dg.type != Json::kArray || dg.arr.empty())
            throw std::runtime_error("flop_inject: frozen_diag_at must be a non-empty list of call numbers");
          for (const Json& v : dg.arr) {
            if (v.type != Json::kNumber || !(v.num >= 1 && v.num <= 1.0e9) || v.num != std::floor(v.num))
              throw std::runtime_error("flop_inject: frozen_diag_at must hold integers >= 1");
            const long c = static_cast<long>(v.num);
            if ((!x.frozen_diag_at.empty() && c <= x.frozen_diag_at.back()) || c <= x.anchor_at[0] ||
                std::binary_search(x.anchor_at.begin(), x.anchor_at.end(), c))
              throw std::runtime_error("flop_inject: frozen_diag_at must be strictly ascending non-anchor calls after "
                                       "the first anchor");
            x.frozen_diag_at.push_back(c);
          }
        }
      }
      const bool cv = x.anchor_source == "cv";
      if (!cv && (j.has("cv_cards") || j.has("cv_seed") || j.has("cv_net")))
        throw std::runtime_error("flop_inject: cv_cards / cv_seed / cv_net with anchor_source cv only");
      if (cv) {
        if (!j.has("cv_cards") || !j.has("cv_net")) throw std::runtime_error("flop_inject: anchor_source cv needs cv_cards and cv_net");
        x.cv_cards = static_cast<int>(integer("cv_cards", 0.0, 1.0, 52.0));
        x.cv_seed = static_cast<uint64_t>(integer("cv_seed", 1.0, 0.0, 9.0e15));
        x.cv_net = j.get_str("cv_net", "");
        if (x.cv_net.empty()) throw std::runtime_error("flop_inject: cv_net must be a HandNet path");
        if (!k.oracle_record.empty() || !k.oracle_replay.empty())
          throw std::runtime_error("flop_inject: anchor_source cv never calls the flop oracle: flop_oracle_record / "
                                   "flop_oracle_replay are refused with it");
      }
    }
  }
  if (cfg.has("flop_query_budget")) {
    const Json& b = cfg.at("flop_query_budget");
    if (b.type != Json::kNumber || !(b.num >= 0) || b.num != std::floor(b.num) || b.num > 9.0e15)
      throw std::runtime_error("flop_query_budget must be an integer >= 0 (0 = off)");
    k.query_budget = static_cast<long>(b.num);
  }
  // Refused here (before any build) and again by FlopDL: the budget counts the product refresh rule only.
  if (k.query_budget > 0 && (dl_settings(cfg).r1s() || dl_settings(cfg).mmd()))
    throw std::runtime_error("flop_query_budget assumes the product refresh rule (dl_leaf_calls): leaf_freeze_after / "
                             "dl_simultaneous / leaf_pending_traverse / search_reg mmd are refused with it");
  k.warm = cfg.get_bool("flop_warm", k.warm);
  if (cfg.has("zero_sum") && !integrated && k.leaf != "turn_net") throw std::runtime_error("zero_sum: flop_leaf flop_net or flop_exact only");
  k.zero_sum = cfg.get_bool("zero_sum", false);
  if (cfg.has("flop_int_group")) {
    if (!integrated) throw std::runtime_error("flop_int_group: flop_leaf flop_net or flop_exact only");
    const Json& g = cfg.at("flop_int_group");
    if (g.type != Json::kNumber || g.num != std::floor(g.num) || !(g.num >= 0) || g.num > ValueMLP::kMaxGroup)
      throw std::runtime_error("flop_int_group must be an integer 0..64 (0 = auto: ceil(leaf nodes / threads))");
    k.int_group = static_cast<int>(g.num);
  }
  const Json& a = cfg.at("abstraction");
  for (const char* s : {"flop", "turn", "river"})
    if (!a.has(s))
      throw std::runtime_error(std::string("a dl-mode flop query needs an abstraction entry for every street below "
                                           "the root (flop, turn and river); missing: ") + s);
  return k;
}

// ---- FlopDL ----

FlopDL::FlopDL(const FlopDLKeys& keys, const Tree& tree, Solver* solver, const Abstraction& abs, uint64_t deck,
               int threads, const DLSettings& dls)
    : k_(keys), dls_(dls) {
  const State& root = tree.root();
  if (root.street != kFlop) throw std::runtime_error("FlopDL: flop roots only");
  // The flop-end leaves (chance depth 0): a tree of A1's flop_expand also holds turn-end leaves below its expanded
  // flop-end leaves, which this source does not answer (flop_expand.h route_leaf_items); a flop-limited tree has none.
  for (const Node& nd : tree.nodes()) leaf_nodes_ += nd.type == NodeType::kLeaf && nd.chance_depth == 0;
  const std::vector<int> next = next_cards_of(root.board, deck);
  next_cards_ = static_cast<int>(next.size());
  const bool per_card = k_.leaf == "turn_net" || k_.leaf == "turn_oracle";
  if (dls.river_sample != 0 && k_.leaf != "turn_net")
    throw std::runtime_error("river_sample (at a flop root: turn cards per leaf call) applies to flop_leaf turn_net only");
  const int cards = dls.river_sample > 0 ? std::min(dls.river_sample, next_cards_) : next_cards_;
  per_call_ = static_cast<long>(leaf_nodes_) * (per_card ? cards : 1);
  every_in_ = dls.leaf_every;
  // The budget counts CFR leaf calls with dl_leaf_calls, i.e. under the product refresh rule; the R1S variants change
  // that count (a freeze stops refreshes, the others change the traversals), so they are refused with a budget
  // (without one, leaf_calls and queries below are counted, never assumed).
  if (k_.query_budget > 0 && (dls.r1s() || dls.mmd()))
    throw std::runtime_error("flop_query_budget assumes the product refresh rule (dl_leaf_calls): leaf_freeze_after / "
                             "dl_simultaneous / leaf_pending_traverse / search_reg mmd are refused with it");
  dls_.leaf_every =
      flop_leaf_every(dls.iterations, dls.leaf_every, dls.leaf_phase, dls.leaf_share, per_call_, k_.query_budget);
  const std::vector<int>& ids = solver->hand_ids();
  threads = std::max(1, threads);
  LeafBatchFn fn;
  // A tree without flop-end leaves (flop_expand with every line expanded) never queries flop_net: its net is not
  // loaded or warmed (the file must still open), and a call with items would throw.
  idle_ = leaf_nodes_ == 0 && k_.leaf == "flop_net" && !k_.inject.on && k_.oracle_record.empty() &&
          k_.oracle_replay.empty();
  if (idle_) {
    if (!std::ifstream(k_.net, std::ios::binary)) throw std::runtime_error("cannot open net_flop " + k_.net);
    int_group_ = k_.int_group > 0 ? k_.int_group : 1;
    fn = [](const std::vector<LeafItem>& it, std::vector<float>*, std::vector<float>*) {
      if (!it.empty()) throw std::runtime_error("flop_net: a flop-end item in a tree without flop-end leaves");
    };
  } else if (k_.leaf == "turn_net" || k_.leaf == "flop_net" || k_.leaf == "flop_exact") {
    const double t0 = wall_s();
    net_ = std::make_unique<ValueMLP>(k_.net);
    net_load_s_ = wall_s() - t0;
    net_->set_threads(threads);
    if (!net_->is_handnet()) throw std::runtime_error("net_turn / net_flop must be a HandNet (arch handnet)");
    const double tw = wall_s();
    if (k_.leaf == "turn_net") {
      turn_net_ = std::make_unique<RiverAvgLeaf>(*net_, ids, deck);
      turn_net_->set_sample(dls.river_sample);
      if (k_.warm) {
        // The 49 turn boards' caches (equity matrix, hand features) in parallel, one board per worker.
        const int nc = next_cards_;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int j = 0; j < nc; ++j) {
          std::vector<int> b = root.board;
          b.push_back(next[j]);
          net_->hand_board(b);
        }
      }
      const bool zs = k_.zero_sum;
      const std::vector<int> zid = ids;
      fn = [this, zs, zid](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
        (*turn_net_)(it, a, b);
        if (zs) zero_sum_shift(it, zid, a, b);  // r5 slope: NetLeaf's zero_sum correction on the card-averaged values
      };
    } else {
      // The chance-integrated leaf: one NetLeaf query per flop-end leaf on the flop board (flop_net: the net's
      // forward pass; flop_exact: the exact card averages in its place, ExactIntegratedOutputs).
      flop_net_ = std::make_unique<NetLeaf>(*net_, ids);
      flop_net_->set_zero_sum(k_.zero_sum);
      int_group_ = k_.int_group > 0 ? k_.int_group
                                    : std::max(1, std::min(ValueMLP::kMaxGroup, (leaf_nodes_ + threads - 1) / threads));
      flop_net_->set_group_cap(int_group_);
      if (k_.leaf == "flop_exact") {
        // The input row's flop equity (which NetLeaf adds back) runs over the net's own deck (ValueMLP's equity
        // matrix), the exact outputs' equity over the game's: a net of another deck (e.g. the full-deck test net on a
        // reduced deck) shifts every value by pot x (e_row - e_q), so the leaf would not be exact
        // (results/2026-10-08_flop_search, Result: its 12- and 16-card draws).
        uint64_t net_deck = 0;
        for (int c : net_->cards()) net_deck |= 1ull << c;
        if (net_deck != deck)
          throw std::runtime_error("flop_exact: net_flop's deck (its cards) must equal the game deck (deck_ranks / "
                                   "deck_suits): its input row's equity runs over the net's deck, so the values would "
                                   "not be the exact card averages");
        exact_src_ = std::make_unique<TurnStartOracle>(abs, deck, k_.oracle_iterations, k_.oracle_br_values, ids,
                                                       threads);
        TurnStartOracle* src = exact_src_.get();
        exact_avg_ = std::make_unique<CardAvgLeaf>(
            [src](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*src)(it, a, b); },
            ids, deck, threads);
        CardAvgLeaf* avg = exact_avg_.get();
        exact_out_ = std::make_unique<ExactIntegratedOutputs>(
            *net_,
            [avg](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*avg)(it, a, b); },
            ids, deck);
        ExactIntegratedOutputs* out = exact_out_.get();
        flop_net_->set_output_fn([out](const std::vector<LeafItem>& it, const float* rows, int dim, float* y) {
          (*out)(it, rows, dim, y);
        });
      }
      if (k_.warm) net_->hand_board(root.board);
      fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
        (*flop_net_)(it, a, b);
      };
    }
    warm_s_ = k_.warm ? wall_s() - tw : 0;
  } else if (k_.leaf == "turn_oracle") {
    turn_oracle_src_ = std::make_unique<TurnStartOracle>(abs, deck, k_.oracle_iterations, k_.oracle_br_values, ids,
                                                         threads);
    turn_oracle_src_->set_node_hands(k_.oracle_hands == "node");
    TurnStartOracle* src = turn_oracle_src_.get();
    // r5 slope: NLHE_PC_RECORD=PATH also records every per-turn-card item (4-card board, the flop reach, the
    // turn-start values) the exact oracle answers; opt-in, values unchanged.
    if (const char* pcp = std::getenv("NLHE_PC_RECORD")) pc_rec_ = std::make_unique<LeafRecorder>(pcp, ids, 1.0, 1);
    turn_oracle_ = std::make_unique<CardAvgLeaf>(
        [this, src, ids](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
          (*src)(it, a, b);
          if (pc_rec_)
            for (size_t i = 0; i < it.size(); ++i) pc_rec_->record(it[i], ids, a[i], b[i]);
        },
        ids, deck, threads);
    if (!k_.oracle_record.empty()) {
      // flop_oracle_record (probe-onpolicy): the card-averaged values of every item the oracle answers.
      oracle_rec_ = std::make_unique<LeafRecorder>(k_.oracle_record, ids, 1.0, 1);
      const std::vector<int> rid = ids;
      fn = [this, rid](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
        (*turn_oracle_)(it, a, b);
        for (size_t i = 0; i < it.size(); ++i) oracle_rec_->record(it[i], rid, a[i], b[i]);
      };
    } else {
      fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
        (*turn_oracle_)(it, a, b);
      };
    }
  } else if (k_.leaf == "oracle") {
    OracleOptions oo;
    oo.abs = abs;
    oo.deck = deck;
    oo.iterations = k_.oracle_iterations;
    oo.best_response_values = k_.oracle_br_values;
    oo.threads = threads;
    oo.node_hands = k_.oracle_hands == "node";
    oo.sequential_leaves = k_.oracle_parallel == "solve";
    oracle_ = std::make_unique<OracleLeaf>(oo, ids);
    if (!k_.oracle_record.empty()) {
      oracle_rec_ = std::make_unique<LeafRecorder>(k_.oracle_record, ids, 1.0, 1);
      oracle_->set_recorder(oracle_rec_.get());
    }
    fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*oracle_)(it, a, b); };
    if (!k_.oracle_replay.empty()) {
      // flop_oracle_replay: the recorded values answer the oracle's calls (checked bit for bit, dl.h LeafReplay); the
      // live oracle only after the record, and only with flop_oracle_replay_live.
      replay_ = std::make_unique<LeafReplay>(k_.oracle_replay, ids, k_.oracle_replay_live ? fn : LeafBatchFn(),
                                             oracle_rec_.get());
      fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*replay_)(it, a, b); };
    }
  } else {  // checkdown
    checkdown_ = std::make_unique<EquityLeaf>(root.board, deck, ids, threads);
    fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
      ++checkdown_calls_;
      (*checkdown_)(it, a, b);
    };
  }
  if (k_.inject.on) {
    // flop_inject (flop_leaf oracle, or turn_oracle since probe-onpolicy): the net's leaf built as flop_leaf turn_net /
    // flop_net builds it (the same objects, threads and per-board caches, so its values are those solves' bit for
    // bit), mixed with the oracle's by InjectLeaf.
    const FlopInjectKeys& x = k_.inject;
    LeafBatchFn net_fn;
    if (!x.net.empty()) {
      const double t0 = wall_s();
      net_ = std::make_unique<ValueMLP>(x.net);
      net_load_s_ = wall_s() - t0;
      net_->set_threads(threads);
      if (!net_->is_handnet()) throw std::runtime_error("flop_inject: net must be a HandNet (arch handnet)");
      const double tw = wall_s();
      if (x.kind == "turn_net") {
        turn_net_ = std::make_unique<RiverAvgLeaf>(*net_, ids, deck);
        turn_net_->set_sample(0);
        if (k_.warm) {
          const int nc = next_cards_;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
          for (int j = 0; j < nc; ++j) {
            std::vector<int> b = root.board;
            b.push_back(next[j]);
            net_->hand_board(b);
          }
        }
        net_fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
          (*turn_net_)(it, a, b);
        };
      } else {
        flop_net_ = std::make_unique<NetLeaf>(*net_, ids);
        flop_net_->set_zero_sum(x.zero_sum);
        int_group_ = x.int_group > 0
                         ? x.int_group
                         : std::max(1, std::min(ValueMLP::kMaxGroup, (leaf_nodes_ + threads - 1) / threads));
        flop_net_->set_group_cap(int_group_);
        if (k_.warm) net_->hand_board(root.board);
        net_fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
          (*flop_net_)(it, a, b);
        };
      }
      warm_s_ = k_.warm ? wall_s() - tw : 0;
    }
    inject_ = std::make_unique<InjectLeaf>(x, fn, net_fn, ids);
    if (!x.anchor_at.empty() && x.anchor_source == "frozen") {
      // probe-foa's frozen source: the live oracle keeps its leaf solves; the diagnostic calls get a second OracleLeaf
      // with the same options (no record, no keep), so the arm's record holds its anchor calls only
      if (!oracle_ || replay_) throw std::runtime_error("flop_inject: anchor_source frozen needs the live flop oracle");
      oracle_->set_keep(true);
      LeafBatchFn dfn;
      if (!x.frozen_diag_at.empty()) {
        OracleOptions oo;
        oo.abs = abs;
        oo.deck = deck;
        oo.iterations = k_.oracle_iterations;
        oo.best_response_values = k_.oracle_br_values;
        oo.threads = threads;
        oo.node_hands = k_.oracle_hands == "node";
        oo.sequential_leaves = k_.oracle_parallel == "solve";
        diag_oracle_ = std::make_unique<OracleLeaf>(oo, ids);
        OracleLeaf* d = diag_oracle_.get();
        dfn = [d](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*d)(it, a, b); };
      }
      inject_->set_frozen(oracle_.get(), dfn, threads);
    }
    if (!x.anchor_at.empty() && x.anchor_source == "cv") {
      // probe-anchor's sparse deep source: cv_net per card (NetLeaf on each 4-card board) as the control variate,
      // TurnStartOracle at the flop oracle's settings (flop_oracle_iterations, _br_values, _hands) on the sampled cards
      if (x.cv_cards > next_cards_)
        throw std::runtime_error("flop_inject: cv_cards exceeds the next street's " + std::to_string(next_cards_) +
                                 " cards");
      cv_net_ = std::make_unique<ValueMLP>(x.cv_net);
      cv_net_->set_threads(threads);
      if (!cv_net_->is_handnet()) throw std::runtime_error("flop_inject: cv_net must be a HandNet (arch handnet)");
      cv_leaf_ = std::make_unique<NetLeaf>(*cv_net_, ids);
      if (k_.warm) {
        const int nc = next_cards_;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int j = 0; j < nc; ++j) {
          std::vector<int> b = root.board;
          b.push_back(next[j]);
          cv_net_->hand_board(b);
        }
      }
      cv_exact_ = std::make_unique<TurnStartOracle>(abs, deck, k_.oracle_iterations, k_.oracle_br_values, ids, threads);
      cv_exact_->set_node_hands(k_.oracle_hands == "node");
      TurnStartOracle* ex = cv_exact_.get();
      NetLeaf* nl = cv_leaf_.get();
      cv_ = std::make_unique<CvAnchor>(
          [ex](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*ex)(it, a, b); },
          [nl](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*nl)(it, a, b); }, ids,
          deck, x.cv_cards, x.cv_seed);
      inject_->set_cv(cv_.get());
    }
    fn = [this](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
      (*inject_)(it, a, b);
    };
  }
  // Every call is counted in value-source queries (items x cards for the per-card sources, items otherwise).
  fn_ = [this, fn, per_card, cards](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
    fn(it, a, b);
    queries_ += static_cast<long>(it.size()) * (per_card ? cards : 1);
  };
  solver->set_leaf_fn(fn_);
}

FlopDL::~FlopDL() = default;

long FlopDL::leaf_calls() const {
  if (inject_) return inject_->calls();
  if (turn_net_) return turn_net_->calls();
  if (flop_net_) return flop_net_->calls();
  if (turn_oracle_) return turn_oracle_->calls();
  if (replay_) return replay_->calls();
  if (oracle_) return oracle_->calls();
  return checkdown_calls_;
}

std::string FlopDL::json() const {
  std::ostringstream o;
  o.precision(12);
  o << "{\"leaf\": " << json_escape(k_.leaf) << ", \"net\": " << (k_.net.empty() ? "null" : json_escape(k_.net))
    << ", \"leaf_nodes\": " << leaf_nodes_ << ", \"next_cards\": " << next_cards_
    << ", \"queries_per_call\": " << per_call_ << ", \"query_budget\": " << k_.query_budget
    << ", \"leaf_every_in\": " << every_in_ << ", \"leaf_every\": " << dls_.leaf_every
    << ", \"leaf_calls\": " << leaf_calls() << ", \"queries\": " << queries_;
  if (k_.leaf == "turn_oracle" || k_.leaf == "oracle" || k_.leaf == "flop_exact")
    o << ", \"oracle_iterations\": " << k_.oracle_iterations << ", \"oracle_br_values\": "
      << (k_.oracle_br_values ? "true" : "false");
  if (oracle_ && (k_.oracle_hands != "all" || oracle_rec_))  // printed only with the new keys: older lines unchanged
    o << ", \"oracle_hands\": " << json_escape(k_.oracle_hands) << ", \"oracle_solves\": " << oracle_->solves()
      << ", \"oracle_fallback_solves\": " << oracle_->fallback_solves()
      << ", \"oracle_records\": " << (oracle_rec_ ? oracle_rec_->written() : 0);
  if (turn_oracle_ && (k_.oracle_hands != "all" || oracle_rec_))  // probe-onpolicy's keys: older lines unchanged
    o << ", \"oracle_hands\": " << json_escape(k_.oracle_hands)
      << ", \"oracle_records\": " << (oracle_rec_ ? oracle_rec_->written() : 0);
  if (replay_) o << ", \"oracle_replay\": " << replay_->json();  // printed only when set: older lines unchanged
  if (oracle_ && k_.oracle_parallel != "leaves")  // printed only when set: older lines unchanged
    o << ", \"oracle_parallel\": " << json_escape(k_.oracle_parallel);
  if (k_.leaf == "flop_net" || k_.leaf == "flop_exact")
    o << ", \"zero_sum\": " << (k_.zero_sum ? "true" : "false") << ", \"int_group_in\": " << k_.int_group
      << ", \"int_group\": " << int_group_;
  if (k_.leaf == "flop_exact") o << ", \"exact_solves\": " << exact_solves();
  if (inject_) o << ", \"inject\": " << inject_->json() << ", \"inject_int_group\": " << int_group_;
  if (idle_) o << ", \"net_loaded\": false";  // printed only then: older lines unchanged
  o << ", \"warm\": " << (k_.warm ? "true" : "false") << ", \"warm_s\": " << warm_s_ << ", \"net_load_s\": "
    << net_load_s_ << ", \"dl_settings\": " << dl_settings_json(dls_) << "}";
  return o.str();
}

}  // namespace nlhe
