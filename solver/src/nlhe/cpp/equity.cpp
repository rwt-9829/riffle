#include "equity.h"

#include "simd.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "cards.h"
#include <cstring>
#include <mutex>

namespace nlhe {
namespace {

// For one complete 5-card board: add, per own hand, the opponent mass it
// beats plus half the mass it ties (num) and the compatible mass (den).
void sweep(const std::vector<std::pair<uint32_t, int>>& sorted, const float* ro, std::vector<double>& num,
           std::vector<double>& den) {
  const auto& H = hands();
  const int m = static_cast<int>(sorted.size());
  double tot = 0, cs[kNumCards] = {0};
  for (int k = 0; k < m; ++k) {
    const int h = sorted[k].second;
    tot += ro[h];
    cs[H.cards[h][0]] += ro[h];
    cs[H.cards[h][1]] += ro[h];
  }
  double lt = 0, lcs[kNumCards] = {0};
  for (int i = 0; i < m;) {
    int j = i;
    while (j < m && sorted[j].first == sorted[i].first) ++j;
    double g = 0, gcs[kNumCards] = {0};
    for (int k = i; k < j; ++k) {
      const int h = sorted[k].second;
      g += ro[h];
      gcs[H.cards[h][0]] += ro[h];
      gcs[H.cards[h][1]] += ro[h];
    }
    for (int k = i; k < j; ++k) {
      const int h = sorted[k].second;
      const int a = H.cards[h][0], b = H.cards[h][1];
      const double below = lt - lcs[a] - lcs[b];
      const double tie = g - gcs[a] - gcs[b] + ro[h];
      const double all = tot - cs[a] - cs[b] + ro[h];
      num[h] += below + 0.5 * tie;
      den[h] += all;
    }
    for (int k = i; k < j; ++k) {
      const int h = sorted[k].second;
      lt += ro[h];
      lcs[H.cards[h][0]] += ro[h];
      lcs[H.cards[h][1]] += ro[h];
    }
    i = j;
  }
}

// The runouts of a board: {-1, -1} for a river board, {c, -1} for each deck card c not on a turn board (ascending),
// {t, r} for each unordered pair t < r of deck cards not on a flop board (t ascending, then r): the order in which
// checkdown_equity and EquityTable accumulate (for 4- and 5-card boards their order before flop boards existed).
std::vector<std::array<int, 2>> runouts(const std::vector<int>& board, uint64_t deck) {
  const uint64_t bm = card_mask(board);
  std::vector<int> rest;
  for (int c = 0; c < kNumCards; ++c)
    if ((deck >> c & 1) && !(bm >> c & 1)) rest.push_back(c);
  std::vector<std::array<int, 2>> out;
  if (board.size() == 5) out.push_back({-1, -1});
  else if (board.size() == 4)
    for (int c : rest) out.push_back({c, -1});
  else
    for (size_t a = 0; a < rest.size(); ++a)
      for (size_t b = a + 1; b < rest.size(); ++b) out.push_back({rest[a], rest[b]});
  return out;
}

}  // namespace

void checkdown_equity(const std::vector<int>& board, uint64_t deck, const float* r0, const float* r1, float* out0,
                      float* out1) {
  if (board.size() < 3 || board.size() > 5)
    throw std::runtime_error("checkdown_equity needs a flop, turn or river board");
  const auto& H = hands();
  const uint64_t bm = card_mask(board);
  const std::vector<std::array<int, 2>> rivers = runouts(board, deck);
  std::array<std::vector<double>, 2> num = {std::vector<double>(kNumHands, 0.0), std::vector<double>(kNumHands, 0.0)};
  std::array<std::vector<double>, 2> den = num;
  std::vector<float> ro0(kNumHands), ro1(kNumHands);
  int seven[7];
  for (size_t i = 0; i < board.size(); ++i) seven[i] = board[i];
  for (const auto& run : rivers) {
    uint64_t m = bm;
    int nb = static_cast<int>(board.size());
    for (int c : run)
      if (c >= 0) {
        m |= 1ull << c;
        seven[nb++] = c;
      }
    std::vector<std::pair<uint32_t, int>> sorted;
    for (int h = 0; h < kNumHands; ++h) {
      const int a = H.cards[h][0], b = H.cards[h][1];
      if ((m >> a & 1) || (m >> b & 1) || !(deck >> a & 1) || !(deck >> b & 1)) continue;
      seven[5] = a;
      seven[6] = b;
      sorted.push_back({eval7(seven, 7), h});
    }
    std::sort(sorted.begin(), sorted.end());
    // Opponent reach restricted to hands valid on this board.
    for (int h = 0; h < kNumHands; ++h) ro0[h] = ro1[h] = 0;
    for (const auto& e : sorted) {
      ro0[e.second] = r0[e.second];
      ro1[e.second] = r1[e.second];
    }
    sweep(sorted, ro1.data(), num[0], den[0]);  // player 0 hands vs player 1 range
    sweep(sorted, ro0.data(), num[1], den[1]);
  }
  for (int h = 0; h < kNumHands; ++h) {
    out0[h] = den[0][h] > 0 ? static_cast<float>(num[0][h] / den[0][h]) : 0.0f;
    out1[h] = den[1][h] > 0 ? static_cast<float>(num[1][h] / den[1][h]) : 0.0f;
  }
}

EquityTable::EquityTable(const std::vector<int>& board, uint64_t deck) {
  if (board.size() < 3 || board.size() > 5) throw std::runtime_error("EquityTable needs a flop, turn or river board");
  const auto& H = hands();
  const uint64_t bm = card_mask(board);
  const std::vector<std::array<int, 2>> rivers = runouts(board, deck);
  int seven[7];
  for (size_t i = 0; i < board.size(); ++i) seven[i] = board[i];
  for (const auto& run : rivers) {
    uint64_t m = bm;
    int nb = static_cast<int>(board.size());
    for (int c : run)
      if (c >= 0) {
        m |= 1ull << c;
        seven[nb++] = c;
      }
    std::vector<std::pair<uint32_t, int>> sorted;
    for (int h = 0; h < kNumHands; ++h) {
      const int a = H.cards[h][0], b = H.cards[h][1];
      if ((m >> a & 1) || (m >> b & 1) || !(deck >> a & 1) || !(deck >> b & 1)) continue;
      seven[5] = a;
      seven[6] = b;
      sorted.push_back({eval7(seven, 7), h});
    }
    std::sort(sorted.begin(), sorted.end());
    River rv;
    for (size_t k = 0; k < sorted.size(); ++k) {
      const int h = sorted[k].second;
      rv.hand.push_back(h);
      rv.c0.push_back(static_cast<uint8_t>(H.cards[h][0]));
      rv.c1.push_back(static_cast<uint8_t>(H.cards[h][1]));
      if (k == 0 || sorted[k].first != sorted[k - 1].first) rv.group.push_back(static_cast<int>(k));
    }
    rv.group.push_back(static_cast<int>(sorted.size()));
    rivers_.push_back(std::move(rv));
  }
}

void EquityTable::compute(const float* r0, const float* r1, float* out0, float* out1) const {
  if (rivers_.size() == 1) {
    std::fill(out0, out0 + kNumHands, 0.0f);
    std::fill(out1, out1 + kNumHands, 0.0f);
    compute_river_batch(1, &r0, &r1, &out0, &out1);
    return;
  }
  std::vector<double> num[2] = {std::vector<double>(kNumHands, 0.0), std::vector<double>(kNumHands, 0.0)};
  std::vector<double> den[2] = {std::vector<double>(kNumHands, 0.0), std::vector<double>(kNumHands, 0.0)};
  const float* ro[2] = {r1, r0};  // opponent reach for player 0 / 1
  for (const River& rv : rivers_) {
    const int m = static_cast<int>(rv.hand.size());
    for (int q = 0; q < 2; ++q) {
      const float* o = ro[q];
      double tot = 0, cs[kNumCards] = {0};
      for (int k = 0; k < m; ++k) {
        const double r = o[rv.hand[k]];
        tot += r;
        cs[rv.c0[k]] += r;
        cs[rv.c1[k]] += r;
      }
      double lt = 0, lcs[kNumCards] = {0}, gcs[kNumCards] = {0};
      const int ng = static_cast<int>(rv.group.size()) - 1;
      for (int g = 0; g < ng; ++g) {
        const int b = rv.group[g], e = rv.group[g + 1];
        double gs = 0;
        for (int k = b; k < e; ++k) {
          const double r = o[rv.hand[k]];
          gs += r;
          gcs[rv.c0[k]] += r;
          gcs[rv.c1[k]] += r;
        }
        for (int k = b; k < e; ++k) {
          const int h = rv.hand[k], a = rv.c0[k], c = rv.c1[k];
          const double r = o[h];
          num[q][h] += (lt - lcs[a] - lcs[c]) + 0.5 * (gs - gcs[a] - gcs[c] + r);
          den[q][h] += tot - cs[a] - cs[c] + r;
        }
        for (int k = b; k < e; ++k) {
          const double r = o[rv.hand[k]];
          gcs[rv.c0[k]] = gcs[rv.c1[k]] = 0;
          lcs[rv.c0[k]] += r;
          lcs[rv.c1[k]] += r;
        }
        lt += gs;
      }
    }
  }
  for (int h = 0; h < kNumHands; ++h) {
    out0[h] = den[0][h] > 0 ? static_cast<float>(num[0][h] / den[0][h]) : 0.0f;
    out1[h] = den[1][h] > 0 ? static_cast<float>(num[1][h] / den[1][h]) : 0.0f;
  }
}

namespace {

// One river sweep for up to 4 NV belief pairs (lanes of NV vectors of 4
// doubles); per lane exactly the arithmetic of a scalar sweep.
template <int NV>
void river_sweep(const std::vector<int>& hand, const std::vector<uint8_t>& c0, const std::vector<uint8_t>& c1,
                 const std::vector<int>& group, int nb, const float* const* ro, float* const* out) {
  const int m = static_cast<int>(hand.size());
  constexpr int L = 4 * NV;
  thread_local std::vector<double> od;
  od.resize(static_cast<size_t>(m) * L + 4);
  double* o = od.data();
  for (int k = 0; k < m; ++k) {
    double* ok = o + static_cast<size_t>(k) * L;
    for (int l = 0; l < nb; ++l) ok[l] = ro[l][hand[k]];
    for (int l = nb; l < L; ++l) ok[l] = 0.0;
  }
  auto ld = [&](int k, int v) { return _mm256_loadu_pd(o + static_cast<size_t>(k) * L + 4 * v); };
  __m256d tot[NV], lt[NV];
  alignas(32) __m256d cs[kNumCards][NV], lcs[kNumCards][NV], gcs[kNumCards][NV];
  for (int v = 0; v < NV; ++v) tot[v] = lt[v] = _mm256_setzero_pd();
  for (int c = 0; c < kNumCards; ++c)
    for (int v = 0; v < NV; ++v) cs[c][v] = lcs[c][v] = gcs[c][v] = _mm256_setzero_pd();
  for (int k = 0; k < m; ++k)
    for (int v = 0; v < NV; ++v) {
      const __m256d r = ld(k, v);
      tot[v] = _mm256_add_pd(tot[v], r);
      cs[c0[k]][v] = _mm256_add_pd(cs[c0[k]][v], r);
      cs[c1[k]][v] = _mm256_add_pd(cs[c1[k]][v], r);
    }
  const __m256d half = _mm256_set1_pd(0.5), zero = _mm256_setzero_pd();
  const int ng = static_cast<int>(group.size()) - 1;
  for (int g = 0; g < ng; ++g) {
    const int b = group[g], e = group[g + 1];
    __m256d gs[NV];
    for (int v = 0; v < NV; ++v) gs[v] = zero;
    for (int k = b; k < e; ++k)
      for (int v = 0; v < NV; ++v) {
        const __m256d r = ld(k, v);
        gs[v] = _mm256_add_pd(gs[v], r);
        gcs[c0[k]][v] = _mm256_add_pd(gcs[c0[k]][v], r);
        gcs[c1[k]][v] = _mm256_add_pd(gcs[c1[k]][v], r);
      }
    for (int k = b; k < e; ++k) {
      const int a = c0[k], c = c1[k], h = hand[k];
      for (int v = 0; v < NV; ++v) {
        const __m256d r = ld(k, v);
        const __m256d num = _mm256_add_pd(
            _mm256_sub_pd(_mm256_sub_pd(lt[v], lcs[a][v]), lcs[c][v]),
            _mm256_mul_pd(half, _mm256_add_pd(_mm256_sub_pd(_mm256_sub_pd(gs[v], gcs[a][v]), gcs[c][v]), r)));
        const __m256d den = _mm256_add_pd(_mm256_sub_pd(_mm256_sub_pd(tot[v], cs[a][v]), cs[c][v]), r);
        const __m256d val = _mm256_and_pd(_mm256_cmp_pd(den, zero, _CMP_GT_OQ), _mm256_div_pd(num, den));
        alignas(16) float f[4];
        _mm_store_ps(f, _mm256_cvtpd_ps(val));
        for (int l = 0; l < 4 && 4 * v + l < nb; ++l) out[4 * v + l][h] = f[l];
      }
    }
    for (int k = b; k < e; ++k)
      for (int v = 0; v < NV; ++v) {
        const __m256d r = ld(k, v);
        gcs[c0[k]][v] = gcs[c1[k]][v] = zero;
        lcs[c0[k]][v] = _mm256_add_pd(lcs[c0[k]][v], r);
        lcs[c1[k]][v] = _mm256_add_pd(lcs[c1[k]][v], r);
      }
    for (int v = 0; v < NV; ++v) lt[v] = _mm256_add_pd(lt[v], gs[v]);
  }
}

}  // namespace

void EquityTable::compute_river_batch(int B, const float* const* r0, const float* const* r1, float* const* out0,
                                      float* const* out1) const {
  if (rivers_.size() != 1) throw std::runtime_error("compute_river_batch needs a river board");
  const River& rv = rivers_[0];
  for (int b0 = 0; b0 < B; b0 += 16) {
    const int nb = std::min(16, B - b0);
    for (int q = 0; q < 2; ++q) {
      const float* const* ro = (q == 0 ? r1 : r0) + b0;  // opponent beliefs of player q
      float* const* out = (q == 0 ? out0 : out1) + b0;
      switch ((nb + 3) / 4) {
        case 1: river_sweep<1>(rv.hand, rv.c0, rv.c1, rv.group, nb, ro, out); break;
        case 2: river_sweep<2>(rv.hand, rv.c0, rv.c1, rv.group, nb, ro, out); break;
        case 3: river_sweep<3>(rv.hand, rv.c0, rv.c1, rv.group, nb, ro, out); break;
        default: river_sweep<4>(rv.hand, rv.c0, rv.c1, rv.group, nb, ro, out); break;
      }
    }
  }
}

void uniform_turn_equity(const std::vector<int>& board, uint64_t deck, const std::vector<int>& ids, float* out1326) {
  uniform_turn_equity_stats(board, deck, ids, out1326, nullptr, nullptr, nullptr, nullptr);
}

void uniform_turn_equity_stats(const std::vector<int>& board, uint64_t deck, const std::vector<int>& ids,
                               float* eq1326, float* std1326, float* pnut1326, float* pstrong1326, float* pair1326) {
  if (board.size() != 4) throw std::runtime_error("uniform_turn_equity needs a turn board");
  const auto& H = hands();
  const uint64_t bm = card_mask(board);
  const int n = static_cast<int>(ids.size());
  const bool want_stats = std1326 || pnut1326 || pstrong1326 || pair1326;
  std::vector<int64_t> num2(n, 0), den(n, 0);  // twice the numerator (beats twice, ties once); the denominator
  std::vector<double> sum_eq, sum_eq2;
  std::vector<int> cnt_r, cnt_nut, cnt_strong, cnt_air;
  if (want_stats) {
    sum_eq.assign(n, 0.0);
    sum_eq2.assign(n, 0.0);
    cnt_r.assign(n, 0);
    cnt_nut.assign(n, 0);
    cnt_strong.assign(n, 0);
    cnt_air.assign(n, 0);
  }
  std::vector<uint64_t> key;
  key.reserve(n);
  int seven[7] = {board[0], board[1], board[2], board[3], 0, 0, 0};
  for (int c = 0; c < kNumCards; ++c) {
    if (!(deck >> c & 1) || (bm >> c & 1)) continue;
    seven[4] = c;
    key.clear();
    int tot = 0, cs[kNumCards] = {0};
    for (int i = 0; i < n; ++i) {
      const int a = H.cards[ids[i]][0], b = H.cards[ids[i]][1];
      if (a == c || b == c) continue;
      seven[5] = a;
      seven[6] = b;
      key.push_back(static_cast<uint64_t>(eval7(seven, 7)) << 32 | static_cast<uint32_t>(i));
      ++tot, ++cs[a], ++cs[b];
    }
    std::sort(key.begin(), key.end());
    int lt = 0, lcs[kNumCards] = {0}, gcs[kNumCards] = {0};
    const int m = static_cast<int>(key.size());
    for (int s = 0; s < m;) {
      int e = s;
      while (e < m && (key[e] >> 32) == (key[s] >> 32)) ++e;
      for (int t = s; t < e; ++t) {
        const int i = static_cast<int>(key[t] & 0xffffffffu);
        ++gcs[H.cards[ids[i]][0]], ++gcs[H.cards[ids[i]][1]];
      }
      const int g = e - s;
      for (int t = s; t < e; ++t) {
        const int i = static_cast<int>(key[t] & 0xffffffffu), a = H.cards[ids[i]][0], b = H.cards[ids[i]][1];
        const int below = lt - lcs[a] - lcs[b], tie = g - gcs[a] - gcs[b] + 1;
        const int n2 = 2 * below + tie;
        const int de = tot - cs[a] - cs[b] + 1;
        num2[i] += n2;
        den[i] += de;
        if (want_stats && de > 0) {
          const double eq_c = (0.5 * static_cast<double>(n2)) / static_cast<double>(de);
          sum_eq[i] += eq_c;
          sum_eq2[i] += eq_c * eq_c;
          ++cnt_r[i];
          if (eq_c > 0.85) ++cnt_nut[i];
          if (eq_c > 0.70) ++cnt_strong[i];
          if (eq_c < 0.20) ++cnt_air[i];
        }
      }
      for (int t = s; t < e; ++t) {
        const int i = static_cast<int>(key[t] & 0xffffffffu), a = H.cards[ids[i]][0], b = H.cards[ids[i]][1];
        gcs[a] = gcs[b] = 0;
        ++lcs[a], ++lcs[b];
      }
      lt += g;
      s = e;
    }
  }
  for (int i = 0; i < n; ++i) {
    const double nu = 0.5 * static_cast<double>(num2[i]), de = static_cast<double>(den[i]);
    if (eq1326) eq1326[ids[i]] = de > 0 ? static_cast<float>(nu / de) : 0.0f;
    if (want_stats) {
      const int cr = cnt_r[i];
      if (cr > 0) {
        const double inv = 1.0 / static_cast<double>(cr);
        const double mu = sum_eq[i] * inv;
        const double var = std::max(0.0, sum_eq2[i] * inv - mu * mu);
        if (std1326) std1326[ids[i]] = static_cast<float>(std::sqrt(var));
        if (pnut1326) pnut1326[ids[i]] = static_cast<float>(cnt_nut[i] * inv);
        if (pstrong1326) pstrong1326[ids[i]] = static_cast<float>(cnt_strong[i] * inv);
        if (pair1326) pair1326[ids[i]] = static_cast<float>(cnt_air[i] * inv);
      } else {
        if (std1326) std1326[ids[i]] = 0.0f;
        if (pnut1326) pnut1326[ids[i]] = 0.0f;
        if (pstrong1326) pstrong1326[ids[i]] = 0.0f;
        if (pair1326) pair1326[ids[i]] = 0.0f;
      }
    }
  }
}

int turn_river_ranks(const std::vector<int>& board, uint64_t deck, int* rivers, int16_t* ranks) {
  if (board.size() != 4) throw std::runtime_error("turn_river_ranks needs a turn board");
  const auto& H = hands();
  const uint64_t bm = card_mask(board);
  int seven[7] = {board[0], board[1], board[2], board[3], 0, 0, 0};
  int k = 0;
  std::vector<std::pair<uint32_t, int>> sorted;
  for (int c = 0; c < kNumCards; ++c) {
    if (!(deck >> c & 1) || (bm >> c & 1)) continue;
    const uint64_t m = bm | (1ull << c);
    seven[4] = c;
    int16_t* out = ranks + static_cast<size_t>(k) * kNumHands;
    std::fill(out, out + kNumHands, static_cast<int16_t>(-1));
    sorted.clear();
    for (int h = 0; h < kNumHands; ++h) {
      const int a = H.cards[h][0], b = H.cards[h][1];
      if ((m >> a & 1) || (m >> b & 1) || !(deck >> a & 1) || !(deck >> b & 1)) continue;
      seven[5] = a;
      seven[6] = b;
      sorted.push_back({eval7(seven, 7), h});
    }
    std::sort(sorted.begin(), sorted.end());
    int r = -1;
    for (size_t i = 0; i < sorted.size(); ++i) {
      if (i == 0 || sorted[i].first != sorted[i - 1].first) ++r;
      out[sorted[i].second] = static_cast<int16_t>(r);
    }
    rivers[k++] = c;
  }
  return k;
}

uint16_t select_rmom_rank_mask(const std::vector<int>& board, int rmom_subset) {
  if (rmom_subset <= 0) return 0x1FFFu;
  bool in_b[13] = {false};
  for (int c : board) in_b[c >> 2] = true;
  int br[4], nbr = 0;
  int non_br[13], nnon = 0;
  for (int r = 0; r < 13; ++r) {
    if (in_b[r]) br[nbr++] = r;
    else non_br[nnon++] = r;
  }
  uint16_t mask = 0;
  auto pick_spaced = [&](int k) {
    if (k <= 0 || nnon <= 0) return;
    if (k == 1) {
      mask |= static_cast<uint16_t>(1u << non_br[nnon / 2]);
      return;
    }
    for (int i = 0; i < k; ++i) {
      const int idx = (2 * i * (nnon - 1) + (k - 1)) / (2 * (k - 1));
      mask |= static_cast<uint16_t>(1u << non_br[std::min(idx, nnon - 1)]);
    }
  };
  if (rmom_subset == 1) {
    // ba_1_3: 1 median unique board rank + 3 evenly spaced non-board ranks (~15 rivers)
    if (nbr > 0) mask |= static_cast<uint16_t>(1u << br[nbr / 2]);
    pick_spaced(3);
    return mask;
  }
  if (rmom_subset == 2) {
    // ba_2_4: lowest & highest unique board ranks + 4 evenly spaced non-board ranks (~22 rivers)
    if (nbr > 0) mask |= static_cast<uint16_t>(1u << br[0]);
    if (nbr > 1) mask |= static_cast<uint16_t>(1u << br[nbr - 1]);
    pick_spaced(4);
    return mask;
  }
  return 0x1FFFu;
}

TurnRiverTable build_turn_river_table(const std::vector<int>& board, uint64_t deck, const std::vector<int>& ids,
                                      float* eq1326, float* std1326, float* pnut1326, float* pstrong1326,
                                      float* pair1326, int rmom_subset) {
  if (board.size() != 4) throw std::runtime_error("build_turn_river_table needs a turn board");
  const auto& H = hands();
  const uint64_t bm = card_mask(board);
  const int n = static_cast<int>(ids.size());
  const bool want_eq = eq1326 != nullptr;
  const bool want_stats = std1326 || pnut1326 || pstrong1326 || pair1326;
  const bool want_uni = want_eq || want_stats;
  const uint16_t rank_mask = select_rmom_rank_mask(board, rmom_subset);

  TurnRiverTable tab;
  tab.n = n;
  tab.rivers.reserve(48);

  std::vector<int64_t> num2, den;
  std::vector<double> sum_eq, sum_eq2;
  std::vector<int> cnt_r, cnt_nut, cnt_strong, cnt_air;
  if (want_uni) {
    num2.assign(n, 0);
    den.assign(n, 0);
  }
  if (want_stats) {
    sum_eq.assign(n, 0.0);
    sum_eq2.assign(n, 0.0);
    cnt_r.assign(n, 0);
    cnt_nut.assign(n, 0);
    cnt_strong.assign(n, 0);
    cnt_air.assign(n, 0);
  }

  std::vector<uint64_t> key;
  key.reserve(n);
  int seven[7] = {board[0], board[1], board[2], board[3], 0, 0, 0};
  for (int c = 0; c < kNumCards; ++c) {
    if (!(deck >> c & 1) || (bm >> c & 1)) continue;
    const bool keep_river = ((rank_mask >> (c >> 2)) & 1u) != 0;
    if (!want_uni && !keep_river) continue;
    seven[4] = c;
    key.clear();
    int tot = 0, cs[kNumCards] = {0};
    for (int i = 0; i < n; ++i) {
      const int a = H.cards[ids[i]][0], b = H.cards[ids[i]][1];
      if (a == c || b == c) continue;
      seven[5] = a;
      seven[6] = b;
      key.push_back(static_cast<uint64_t>(eval7(seven, 7)) << 32 | static_cast<uint32_t>(i));
      ++tot, ++cs[a], ++cs[b];
    }
    std::sort(key.begin(), key.end());
    const int m = static_cast<int>(key.size());
    TurnRiverTable::River rv;
    if (keep_river) {
      rv.kcc.resize(m);
      rv.group.reserve(m + 1);
    }

    int lt = 0, lcs[kNumCards] = {0}, gcs[kNumCards] = {0};
    for (int s = 0; s < m;) {
      int e = s;
      while (e < m && (key[e] >> 32) == (key[s] >> 32)) ++e;
      if (keep_river) rv.group.push_back(s);
      for (int t = s; t < e; ++t) {
        const int i = static_cast<int>(key[t] & 0xffffffffu);
        const int a = H.cards[ids[i]][0], b = H.cards[ids[i]][1];
        if (keep_river) {
          rv.kcc[t] = static_cast<uint32_t>(i) | (static_cast<uint32_t>(a) << 16) | (static_cast<uint32_t>(b) << 24);
        }
        if (want_uni) {
          ++gcs[a];
          ++gcs[b];
        }
      }
      if (want_uni) {
        const int g = e - s;
        for (int t = s; t < e; ++t) {
          const int i = static_cast<int>(key[t] & 0xffffffffu);
          const int a = H.cards[ids[i]][0], b = H.cards[ids[i]][1];
          const int below = lt - lcs[a] - lcs[b], tie = g - gcs[a] - gcs[b] + 1;
          const int n2 = 2 * below + tie;
          const int de = tot - cs[a] - cs[b] + 1;
          num2[i] += n2;
          den[i] += de;
          if (want_stats && de > 0) {
            const double eq_c = (0.5 * static_cast<double>(n2)) / static_cast<double>(de);
            sum_eq[i] += eq_c;
            sum_eq2[i] += eq_c * eq_c;
            ++cnt_r[i];
            if (eq_c > 0.85) ++cnt_nut[i];
            if (eq_c > 0.70) ++cnt_strong[i];
            if (eq_c < 0.20) ++cnt_air[i];
          }
        }
        for (int t = s; t < e; ++t) {
          const int i = static_cast<int>(key[t] & 0xffffffffu);
          const int a = H.cards[ids[i]][0], b = H.cards[ids[i]][1];
          gcs[a] = gcs[b] = 0;
          ++lcs[a];
          ++lcs[b];
        }
        lt += g;
      }
      s = e;
    }
    if (keep_river) {
      rv.group.push_back(m);
      tab.rivers.push_back(std::move(rv));
    }
  }

  if (want_uni) {
    for (int i = 0; i < n; ++i) {
      const double nu = 0.5 * static_cast<double>(num2[i]), de = static_cast<double>(den[i]);
      if (eq1326) eq1326[ids[i]] = de > 0 ? static_cast<float>(nu / de) : 0.0f;
      if (want_stats) {
        const int cr = cnt_r[i];
        if (cr > 0) {
          const double inv = 1.0 / static_cast<double>(cr);
          const double mu = sum_eq[i] * inv;
          const double var = std::max(0.0, sum_eq2[i] * inv - mu * mu);
          if (std1326) std1326[ids[i]] = static_cast<float>(std::sqrt(var));
          if (pnut1326) pnut1326[ids[i]] = static_cast<float>(cnt_nut[i] * inv);
          if (pstrong1326) pstrong1326[ids[i]] = static_cast<float>(cnt_strong[i] * inv);
          if (pair1326) pair1326[ids[i]] = static_cast<float>(cnt_air[i] * inv);
        } else {
          if (std1326) std1326[ids[i]] = 0.0f;
          if (pnut1326) pnut1326[ids[i]] = 0.0f;
          if (pstrong1326) pstrong1326[ids[i]] = 0.0f;
          if (pair1326) pair1326[ids[i]] = 0.0f;
        }
      }
    }
  }
  return tab;
}

void compute_turn_reach_river_moments(const TurnRiverTable& tab, int Q, const float* r_nv_2_Q, float* out_mom,
                                      float* out_glob, const uint8_t* want_k, int threads) {
  const int nv = tab.n;
  const int Q2 = 2 * Q;
  if (Q <= 0 || nv <= 0 || tab.rivers.empty()) return;

  // Compact active-hand rivers when want_k is provided: filters out all unwanted/zero-reach hands once per board,
  // running the exact same 100% branchless AVX2 sweep over ~3x fewer hands.
  const std::vector<TurnRiverTable::River>* rivers_ptr = &tab.rivers;
  const int* w_to_k = nullptr;
  int n_want = nv;
  if (want_k) {
    static std::mutex compact_mu;
    bool hit = (static_cast<int>(tab.compact_mask.size()) == nv &&
                std::memcmp(tab.compact_mask.data(), want_k, static_cast<size_t>(nv)) == 0);
    if (!hit) {
      std::lock_guard<std::mutex> lk(compact_mu);
      hit = (static_cast<int>(tab.compact_mask.size()) == nv &&
             std::memcmp(tab.compact_mask.data(), want_k, static_cast<size_t>(nv)) == 0);
      if (!hit) {
        std::vector<int16_t> k_to_w(nv, -1);
        std::vector<int> w2k;
        w2k.reserve(nv);
        for (int k = 0; k < nv; ++k) {
          if (want_k[k]) {
            k_to_w[k] = static_cast<int16_t>(w2k.size());
            w2k.push_back(k);
          }
        }
        std::vector<TurnRiverTable::River> cr;
        cr.reserve(tab.rivers.size());
        for (const auto& rv : tab.rivers) {
          TurnRiverTable::River dst;
          dst.kcc.reserve(w2k.size());
          dst.group.reserve(rv.group.size());
          const int ng = static_cast<int>(rv.group.size()) - 1;
          for (int g = 0; g < ng; ++g) {
            const int b = rv.group[g], e = rv.group[g + 1];
            const int dst_b = static_cast<int>(dst.kcc.size());
            for (int t = b; t < e; ++t) {
              const uint32_t v = rv.kcc[t];
              const int wi = static_cast<int>(k_to_w[v & 0xFFFFu]);
              if (wi >= 0) dst.kcc.push_back((v & 0xFFFF0000u) | static_cast<uint32_t>(wi));
            }
            if (static_cast<int>(dst.kcc.size()) > dst_b) dst.group.push_back(dst_b);
          }
          dst.group.push_back(static_cast<int>(dst.kcc.size()));
          cr.push_back(std::move(dst));
        }
        tab.compact_w2k = std::move(w2k);
        tab.compact_rivers = std::move(cr);
        tab.compact_mask.assign(want_k, want_k + nv);
      }
    }
    n_want = static_cast<int>(tab.compact_w2k.size());
    if (n_want == 0) {
      if (out_glob) std::fill(out_glob, out_glob + static_cast<size_t>(Q) * 10, 0.0f);
      return;
    }
    w_to_k = tab.compact_w2k.data();
    rivers_ptr = &tab.compact_rivers;
  }

  // Each task processes one (player q, block of up to 8 queries j0..j0+nb-1) using AVX2 __m256 (float32).
  // Fast branchless inner loop eliminates sparse-range branch mispredictions.
  const int nblk = (Q + 7) / 8;
  const int ntasks = nblk * 2;
  const bool par = threads > 1 && !omp_in_parallel() && ntasks >= 2;

  auto run_task = [&](int task) {
    const int blk = task >> 1;
    const int q = task & 1;
    const int opp = 1 - q;
    const int j0 = blk * 8;
    const int nb = std::min(8, Q - j0);

    thread_local std::vector<float> ro_buf, acc_buf;
    ro_buf.resize(static_cast<size_t>(n_want) * 8);
    // 7 accumulators x n_want x 8 floats: [sum_w, sum_num, sum_we2, sum_95, sum_85, sum_70, sum_20]
    acc_buf.assign(static_cast<size_t>(n_want) * 56, 0.0f);

    float* ro = ro_buf.data();
    float* acc = acc_buf.data();
    for (int wi = 0; wi < n_want; ++wi) {
      const int k = w_to_k ? w_to_k[wi] : wi;
      const float* src = r_nv_2_Q + static_cast<size_t>(k) * Q2 + static_cast<size_t>(opp) * Q + j0;
      float* dst = ro + static_cast<size_t>(wi) * 8;
      for (int l = 0; l < nb; ++l) dst[l] = src[l];
      for (int l = nb; l < 8; ++l) dst[l] = 0.0f;
    }

    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 eps = _mm256_set1_ps(1e-12f);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 inv_w = _mm256_set1_ps(25.0f);  // 1 / 0.04 smooth ramp width
    const __m256 t95 = _mm256_set1_ps(0.93f);
    const __m256 t85 = _mm256_set1_ps(0.83f);
    const __m256 t70 = _mm256_set1_ps(0.68f);
    const __m256 t20 = _mm256_set1_ps(0.22f);
    const __m256 zero = _mm256_setzero_ps();

    auto accum_hand = [&](int wi, __m256 compat, __m256 num) {
      const __m256 mask = _mm256_cmp_ps(compat, eps, _CMP_GT_OQ);
      const __m256 w = _mm256_and_ps(mask, compat);
      const __m256 num_m = _mm256_and_ps(mask, num);
      // 1-step Newton-Raphson reciprocal: 23-bit exact (~1e-7), 3x higher throughput than vdivps
      const __m256 rcp0 = _mm256_rcp_ps(_mm256_max_ps(compat, eps));
      const __m256 inv = _mm256_mul_ps(rcp0, _mm256_fnmadd_ps(compat, rcp0, two));
      const __m256 eq = _mm256_and_ps(mask, _mm256_mul_ps(num, inv));
      const __m256 s95 = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(eq, t95), inv_w)));
      const __m256 s85 = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(eq, t85), inv_w)));
      const __m256 s70 = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(eq, t70), inv_w)));
      const __m256 s20 = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(t20, eq), inv_w)));
      float* ak = acc + static_cast<size_t>(wi) * 56;
      _mm256_storeu_ps(ak + 0, _mm256_add_ps(_mm256_loadu_ps(ak + 0), w));
      _mm256_storeu_ps(ak + 8, _mm256_add_ps(_mm256_loadu_ps(ak + 8), num_m));
      _mm256_storeu_ps(ak + 16, _mm256_fmadd_ps(num_m, eq, _mm256_loadu_ps(ak + 16)));
      _mm256_storeu_ps(ak + 24, _mm256_fmadd_ps(s95, w, _mm256_loadu_ps(ak + 24)));
      _mm256_storeu_ps(ak + 32, _mm256_fmadd_ps(s85, w, _mm256_loadu_ps(ak + 32)));
      _mm256_storeu_ps(ak + 40, _mm256_fmadd_ps(s70, w, _mm256_loadu_ps(ak + 40)));
      _mm256_storeu_ps(ak + 48, _mm256_fmadd_ps(s20, w, _mm256_loadu_ps(ak + 48)));
    };

    for (const auto& rv : *rivers_ptr) {
      const int m = static_cast<int>(rv.kcc.size());
      const uint32_t* kcc = rv.kcc.data();

      __m256 tot = zero;
      alignas(32) __m256 cs[kNumCards], lcs[kNumCards], gcs[kNumCards];
      for (int c = 0; c < kNumCards; ++c) cs[c] = lcs[c] = gcs[c] = zero;

      for (int t = 0; t < m; ++t) {
        const uint32_t v = kcc[t];
        const int wi = static_cast<int>(v & 0xFFFFu);
        const int a = static_cast<int>((v >> 16) & 0xFFu);
        const int c = static_cast<int>(v >> 24);
        const __m256 r = _mm256_loadu_ps(ro + static_cast<size_t>(wi) * 8);
        tot = _mm256_add_ps(tot, r);
        cs[a] = _mm256_add_ps(cs[a], r);
        cs[c] = _mm256_add_ps(cs[c], r);
      }

      __m256 lt = zero;
      const int ng = static_cast<int>(rv.group.size()) - 1;
      for (int g = 0; g < ng; ++g) {
        const int b = rv.group[g], e = rv.group[g + 1];
        if (e == b + 1) {
          const uint32_t v = kcc[b];
          const int wi = static_cast<int>(v & 0xFFFFu);
          const int a = static_cast<int>((v >> 16) & 0xFFu);
          const int c = static_cast<int>(v >> 24);
          const __m256 r = _mm256_loadu_ps(ro + static_cast<size_t>(wi) * 8);
          const __m256 compat = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(tot, cs[a]), cs[c]), r);
          const __m256 num = _mm256_sub_ps(_mm256_sub_ps(lt, lcs[a]), lcs[c]);
          accum_hand(wi, compat, num);
          lcs[a] = _mm256_add_ps(lcs[a], r);
          lcs[c] = _mm256_add_ps(lcs[c], r);
          lt = _mm256_add_ps(lt, r);
          continue;
        }
        __m256 gs = zero;
        for (int t = b; t < e; ++t) {
          const uint32_t v = kcc[t];
          const int wi = static_cast<int>(v & 0xFFFFu);
          const int a = static_cast<int>((v >> 16) & 0xFFu);
          const int c = static_cast<int>(v >> 24);
          const __m256 r = _mm256_loadu_ps(ro + static_cast<size_t>(wi) * 8);
          gs = _mm256_add_ps(gs, r);
          gcs[a] = _mm256_add_ps(gcs[a], r);
          gcs[c] = _mm256_add_ps(gcs[c], r);
        }
        for (int t = b; t < e; ++t) {
          const uint32_t v = kcc[t];
          const int wi = static_cast<int>(v & 0xFFFFu);
          const int a = static_cast<int>((v >> 16) & 0xFFu);
          const int c = static_cast<int>(v >> 24);
          const __m256 r = _mm256_loadu_ps(ro + static_cast<size_t>(wi) * 8);
          const __m256 compat = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(tot, cs[a]), cs[c]), r);
          const __m256 num = _mm256_fmadd_ps(
              half, _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(gs, gcs[a]), gcs[c]), r),
              _mm256_sub_ps(_mm256_sub_ps(lt, lcs[a]), lcs[c]));
          accum_hand(wi, compat, num);
        }
        for (int t = b; t < e; ++t) {
          const uint32_t v = kcc[t];
          const int wi = static_cast<int>(v & 0xFFFFu);
          const int a = static_cast<int>((v >> 16) & 0xFFu);
          const int c = static_cast<int>(v >> 24);
          const __m256 r = _mm256_loadu_ps(ro + static_cast<size_t>(wi) * 8);
          gcs[a] = gcs[c] = zero;
          lcs[a] = _mm256_add_ps(lcs[a], r);
          lcs[c] = _mm256_add_ps(lcs[c], r);
        }
        lt = _mm256_add_ps(lt, gs);
      }
    }

    // Finalize moments for queries j0..j0+nb-1, player q (AVX2 vectorized over 8 query lanes)
    __m256 gacc[5] = {zero, zero, zero, zero, zero};
    const __m256 c_1e4 = _mm256_set1_ps(1e-4f);
    const __m256 c_1e2 = _mm256_set1_ps(1e-2f);
    alignas(32) float fm[5][8];
    for (int wi = 0; wi < n_want; ++wi) {
      const int k = w_to_k ? w_to_k[wi] : wi;
      const float* ak = acc + static_cast<size_t>(wi) * 56;
      const __m256 W = _mm256_loadu_ps(ak + 0);
      const __m256 mask = _mm256_cmp_ps(W, eps, _CMP_GT_OQ);
      const __m256 invW = _mm256_div_ps(one, _mm256_max_ps(W, eps));
      const __m256 mu = _mm256_mul_ps(_mm256_loadu_ps(ak + 8), invW);
      const __m256 var = _mm256_max_ps(zero, _mm256_fnmadd_ps(mu, mu, _mm256_mul_ps(_mm256_loadu_ps(ak + 16), invW)));
      const __m256 m0 = _mm256_and_ps(mask, _mm256_sub_ps(_mm256_sqrt_ps(_mm256_add_ps(var, c_1e4)), c_1e2));
      const __m256 m1 = _mm256_and_ps(mask, _mm256_mul_ps(_mm256_loadu_ps(ak + 24), invW));
      const __m256 m2 = _mm256_and_ps(mask, _mm256_mul_ps(_mm256_loadu_ps(ak + 32), invW));
      const __m256 m3 = _mm256_and_ps(mask, _mm256_mul_ps(_mm256_loadu_ps(ak + 40), invW));
      const __m256 m4 = _mm256_and_ps(mask, _mm256_mul_ps(_mm256_loadu_ps(ak + 48), invW));
      _mm256_store_ps(fm[0], m0);
      _mm256_store_ps(fm[1], m1);
      _mm256_store_ps(fm[2], m2);
      _mm256_store_ps(fm[3], m3);
      _mm256_store_ps(fm[4], m4);
      for (int l = 0; l < nb; ++l) {
        float* dst = out_mom + (static_cast<size_t>(j0 + l) * nv + k) * 10 + q * 5;
        dst[0] = fm[0][l];
        dst[1] = fm[1][l];
        dst[2] = fm[2][l];
        dst[3] = fm[3][l];
        dst[4] = fm[4][l];
      }
      if (out_glob) {
        const float* rself = r_nv_2_Q + static_cast<size_t>(k) * Q2 + static_cast<size_t>(q) * Q + j0;
        __m256 pv;
        if (nb == 8) {
          pv = _mm256_loadu_ps(rself);
        } else {
          alignas(32) float pb[8] = {0};
          for (int l = 0; l < nb; ++l) pb[l] = rself[l];
          pv = _mm256_load_ps(pb);
        }
        gacc[0] = _mm256_fmadd_ps(pv, m0, gacc[0]);
        gacc[1] = _mm256_fmadd_ps(pv, m1, gacc[1]);
        gacc[2] = _mm256_fmadd_ps(pv, m2, gacc[2]);
        gacc[3] = _mm256_fmadd_ps(pv, m3, gacc[3]);
        gacc[4] = _mm256_fmadd_ps(pv, m4, gacc[4]);
      }
    }
    if (out_glob) {
      alignas(32) float gb[5][8];
      for (int u = 0; u < 5; ++u) _mm256_store_ps(gb[u], gacc[u]);
      for (int l = 0; l < nb; ++l) {
        float* gd = out_glob + static_cast<size_t>(j0 + l) * 10 + q * 5;
        for (int u = 0; u < 5; ++u) gd[u] = gb[u][l];
      }
    }
  };

  if (par) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int task = 0; task < ntasks; ++task) run_task(task);
  } else {
    for (int task = 0; task < ntasks; ++task) run_task(task);
  }
}

}  // namespace nlhe
