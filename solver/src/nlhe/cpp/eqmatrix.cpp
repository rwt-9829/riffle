#include "eqmatrix.h"

#include <omp.h>
#include "simd.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <atomic>

#include "cards.h"

namespace nlhe {

EquityMatrix::EquityMatrix(const std::vector<int>& board, uint64_t deck, const std::vector<int>& ids, int threads)
    : n_(static_cast<int>(ids.size())), threads_(threads), deck_(deck), board_(board), ids_(ids) {
  if (board.size() != 3 && board.size() != 4)
    throw std::runtime_error("EquityMatrix needs a flop or turn board");
  const auto& H = hands();
  const uint64_t bm = card_mask(board);
  std::vector<int> rest;
  for (int c = 0; c < kNumCards; ++c)
    if ((deck >> c & 1) && !(bm >> c & 1)) rest.push_back(c);
  // Runouts: single river cards (turn board) or unordered turn+river pairs (flop board).
  std::vector<std::array<int, 2>> runs;
  if (board.size() == 4) {
    for (int c : rest) runs.push_back({c, -1});
    rpp_ = static_cast<int>(rest.size()) - 4;
  } else {
    for (size_t a = 0; a < rest.size(); ++a)
      for (size_t b = a + 1; b < rest.size(); ++b) runs.push_back({rest[a], rest[b]});
    const int k = static_cast<int>(rest.size()) - 4;
    rpp_ = k * (k - 1) / 2;
  }
  std::vector<uint64_t> hm(n_);
  for (int i = 0; i < n_; ++i) hm[i] = (1ull << H.cards[ids[i]][0]) | (1ull << H.cards[ids[i]][1]);
  const int R = static_cast<int>(runs.size());
  std::vector<float> w(static_cast<size_t>(n_) * n_, 0.0f);  // float32 during the build (change 4: stored below)
  const int nt = std::max(1, threads_);
  // Rank each runout once, then partition output rows. A row stays in L1
  // while its runouts are accumulated; no per-thread dense matrix or serial
  // matrix reduction is needed. All counts are exact multiples of one half.
  std::vector<uint32_t> strength(static_cast<size_t>(R) * n_);
#pragma omp parallel num_threads(nt)
  {
#pragma omp for schedule(static)
    for (int k = 0; k < R; ++k) {
      int seven[7];
      int nb = 0;
      for (int c : board) seven[nb++] = c;
      uint64_t rm = 1ull << runs[k][0];
      seven[nb++] = runs[k][0];
      if (runs[k][1] >= 0) {
        seven[nb++] = runs[k][1];
        rm |= 1ull << runs[k][1];
      }
      uint32_t* s = strength.data() + static_cast<size_t>(k) * n_;
      for (int i = 0; i < n_; ++i) {
        if (hm[i] & rm) { s[i] = 0; continue; }
        seven[5] = H.cards[ids[i]][0];
        seven[6] = H.cards[ids[i]][1];
        s[i] = eval7(seven, 7) + 1;
      }
    }
    // dl-speed D1 (2026-10-21): only the entries above the diagonal are accumulated (row i over j > i; rows taken
    // dynamically, as their lengths fall with i), and W[j][i] = rpp - W[i][j] below: for disjoint hands every runout
    // avoiding both adds exactly 1 to W[i][j] + W[j][i] (1 + 0, 0 + 1 or 1/2 + 1/2) and the others add 0, so the two
    // sum to rpp; every value is a multiple of 1/2 at most rpp (<= 990), exact in float, so this is the full
    // accumulation's matrix bit for bit. Overlapping pairs are 0 as before.
#pragma omp for schedule(dynamic, 16)
    for (int i = 0; i < n_; ++i) {
      float* row = w.data() + static_cast<size_t>(i) * n_;
      for (int k = 0; k < R; ++k) {
        const uint32_t* s = strength.data() + static_cast<size_t>(k) * n_;
        const uint32_t si = s[i];
        if (!si) continue;
        for (int j = i + 1; j < n_; ++j) {
          const uint32_t sj = s[j];
          row[j] += sj == 0 ? 0.0f : (si > sj ? 1.0f : (si == sj ? 0.5f : 0.0f));
        }
      }
    }
#pragma omp for schedule(static)
    for (int j = 0; j < n_; ++j) {
      float* row = w.data() + static_cast<size_t>(j) * n_;
      for (int i = 0; i < j; ++i)
        row[i] = (hm[i] & hm[j]) ? 0.0f : static_cast<float>(rpp_) - w[static_cast<size_t>(i) * n_ + j];
      row[j] = 0.0f;
    }
  }
  for (int i = 0; i < n_; ++i)
    for (int j = i + 1; j < n_; ++j)
      if (hm[i] & hm[j]) w[static_cast<size_t>(i) * n_ + j] = 0.0f;
  std::vector<float> wt(w.size(), 0.0f);
  constexpr int tile = 32;
  for (int i0 = 0; i0 < n_; i0 += tile)
    for (int j0 = 0; j0 < n_; j0 += tile)
      for (int i = i0; i < std::min(i0 + tile, n_); ++i)
        for (int j = j0; j < std::min(j0 + tile, n_); ++j)
          wt[static_cast<size_t>(j) * n_ + i] = w[static_cast<size_t>(i) * n_ + j];
  w_.assign(w, eq_storage());
  wt_.assign(wt, eq_storage());
}

namespace {

// The tile arithmetic (before dl-speed M1, the kernel matvec_tile<R> for blocks of R >= 4 right-hand sides, which shared
// one matrix load across R independent FMA chains): per (row, vector) eight lane sums over the 8-column chunks in
// ascending order, the scalar tail in lane zero and the ordered lane sum (the GCC OpenMP SIMD reduction's order under
// Skylake tuning, used by the scalar-batch path). matvec_rows_tile below computes exactly that per output.

// Build option NLHE_SCALAR_ALLIN (off by default): every right-hand side takes the per-vector OpenMP SIMD
// reduction, as before the tiles (7b084a5). The tiles reproduce that reduction's order as GCC compiles it for
// Skylake-class targets (the laptop), not for every -march=native target: on the Zen 3 server the two differ in
// the last bits (test_matrix_batch fails there), so a server build that must reproduce pre-tile server runs bit
// for bit defines it (M1.5, results/2026-09-25_m15/AMENDMENT.md).

// dl-speed M1 (2026-10-21): the same per-(row, vector) arithmetic as matvec_tile (eight lane sums over the 8-column
// chunks in ascending order, the tail in lane zero, the ordered lane sum), computed RR rows at a time so that each
// vector chunk loaded is used by RR rows (matvec_tile loaded one vector chunk per FMA: load-bound), and visiting only
// the chunks listed in `ch` (ascending): a chunk where every vector of the sub-block is zero is skipped. Skipping it
// leaves each lane as it was, which is what its FMAs would have produced: w * 0 is a zero and acc + 0 == acc for every
// acc reachable here (acc starts at +0 and an FMA never returns -0 from a +0 accumulator), w being a finite equity
// count. Rows `rows[0..RR)` (row pointers), vectors `idx[0..R)` (x + idx[b] * ldx), outputs out[idx[b] * ldo + oi[r]].
// engine-net change 4 (2026-11-17): row blocks of up to kRowsMaxRR = 4 rows and sub-blocks of up to kRowsMaxR = 3
// vectors (before: 2 rows and 6 vectors): each vector chunk is loaded once per 4 rows instead of 2, half the vector
// traffic from L2 per FMA, the rows staying in L1 (on the laptop 4 x 3 measured faster than 2 x 6, 6 x 2 and 3 x 4). Each (row, vector) output is the same FMA chain over the
// same chunks in the same order and the same lane sum, so the tiling does not change any output bit (and which other
// vectors share a sub-block only changes which all-zero chunks are visited: no-ops).
template <int RR, int R>
void matvec_rows_tile(const float* const* rows, int n, const float* x, size_t ldx, const int* idx, float* out,
                      size_t ldo, const int* oi, const int* ch, int nch) {
  __m256 acc[RR * R];
#pragma GCC unroll 12
  for (int t = 0; t < RR * R; ++t) acc[t] = _mm256_setzero_ps();
  const float* xs[R];
#pragma GCC unroll 8
  for (int b = 0; b < R; ++b) xs[b] = x + static_cast<size_t>(idx[b]) * ldx;
  for (int c = 0; c < nch; ++c) {
    const int j = ch[c] << 3;
    __m256 xv[R];
#pragma GCC unroll 8
    for (int b = 0; b < R; ++b) xv[b] = _mm256_loadu_ps(xs[b] + j);
#pragma GCC unroll 8
    for (int r = 0; r < RR; ++r) {
      const __m256 w = _mm256_loadu_ps(rows[r] + j);
#pragma GCC unroll 8
      for (int b = 0; b < R; ++b) acc[r * R + b] = _mm256_fmadd_ps(w, xv[b], acc[r * R + b]);
    }
  }
  const int jt = n & ~7;
#pragma GCC unroll 8
  for (int r = 0; r < RR; ++r)
#pragma GCC unroll 8
    for (int b = 0; b < R; ++b) {
      alignas(32) float lanes[8];
      _mm256_store_ps(lanes, acc[r * R + b]);
      for (int k = jt; k < n; ++k) lanes[0] = std::fma(rows[r][k], xs[b][k], lanes[0]);
      float sum = 0;
      for (int u = 0; u < 8; ++u) sum += lanes[u];
      out[static_cast<size_t>(idx[b]) * ldo + oi[r]] = sum;
    }
}
using RowsTile = void (*)(const float* const*, int, const float*, size_t, const int*, float*, size_t, const int*,
                          const int*, int);
constexpr int kRowsMaxRR = 4, kRowsMaxR = 3;
const RowsTile kRowsTiles[kRowsMaxRR + 1][kRowsMaxR + 1] = {
    {nullptr, nullptr, nullptr, nullptr},
    {nullptr, matvec_rows_tile<1, 1>, matvec_rows_tile<1, 2>, matvec_rows_tile<1, 3>},
    {nullptr, matvec_rows_tile<2, 1>, matvec_rows_tile<2, 2>, matvec_rows_tile<2, 3>},
    {nullptr, matvec_rows_tile<3, 1>, matvec_rows_tile<3, 2>, matvec_rows_tile<3, 3>},
    {nullptr, matvec_rows_tile<4, 1>, matvec_rows_tile<4, 2>, matvec_rows_tile<4, 3>}};

// engine-net change 4: a narrow row as float32: twice the value back to the value (exact: an integer below 2^16 times
// 1/2), so the converted row is the float32 table's row bit for bit.
inline void widen(const uint8_t* s, float* d, int n) {
  const __m256 half = _mm256_set1_ps(0.5f);
  int k = 0;
  for (; k + 8 <= n; k += 8) {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + k));
    _mm256_storeu_ps(d + k, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)), half));
  }
  for (; k < n; ++k) d[k] = 0.5f * s[k];
}
inline void widen(const uint16_t* s, float* d, int n) {
  const __m256 half = _mm256_set1_ps(0.5f);
  int k = 0;
  for (; k + 8 <= n; k += 8) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + k));
    _mm256_storeu_ps(d + k, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v)), half));
  }
  for (; k < n; ++k) d[k] = 0.5f * s[k];
}

// out[b][i] = sum_j m[i][j] x[b][j] for the rows i of `rows` (nullptr: every row) and every b; the other rows of out
// are not written (every row of an all-zero vector b is written 0 when rows is nullptr, as before).
// Default build: every output takes the tile arithmetic (matvec_rows_tile: sub-blocks of <= 6 vectors, pairs of rows).
// Before M1 a block of >= 4 live vectors took the same tile arithmetic and a block of <= 3 the OpenMP SIMD reduction,
// which GCC compiles to the same arithmetic under Skylake tuning (test_matrix_batch's bitwise check; the laptop and
// every -march=skylake build, our serv8 builds included). That SIMD loop's codegen depends on its context (moved into
// this function's row-pair loop, GCC compiled it differently: a dl-speed unit comparison), so it is not kept here:
// the explicit tiles are context-independent. NLHE_SCALAR_ALLIN builds keep the earlier kernel verbatim
// (matvec_batch_scalar below; rows subsets go through it row by row).
#ifdef NLHE_SCALAR_ALLIN
void matvec_batch_scalar(const float* m, int n, const float* x, float* out, int B, int threads, const int* rows,
                         int nrows) {
  std::vector<int> active;
  for (int b = 0; b < B; ++b) {
    const float* xb = x + static_cast<size_t>(b) * n;
    const bool live = std::any_of(xb, xb + n, [](float v) { return v != 0.0f; });
    if (live) active.push_back(b);
    else if (!rows) std::fill(out + static_cast<size_t>(b) * n, out + static_cast<size_t>(b + 1) * n, 0.0f);
    else
      for (int t = 0; t < nrows; ++t) out[static_cast<size_t>(b) * n + rows[t]] = 0.0f;
  }
  const int M = static_cast<int>(active.size());
  if (M == 0) return;
  const int NR = rows ? nrows : n;
#pragma omp parallel for schedule(static) num_threads(threads) if (!omp_in_parallel() && n >= 256)
  for (int t = 0; t < NR; ++t) {
    const int i = rows ? rows[t] : t;
    const float* row = m + static_cast<size_t>(i) * n;
    for (int u = 0; u < M; ++u) {
      const int b = active[u];
      const float* xb = x + static_cast<size_t>(b) * n;
      float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
      for (int j = 0; j < n; ++j) acc += row[j] * xb[j];
      out[static_cast<size_t>(b) * n + i] = acc;
    }
  }
}
#endif

// The tile product of the rows mrows[0..NR) of an ncols-column table (row t at m + mrows[t] * ldm; mrows nullptr:
// rows 0..NR) times B vectors (x + b * ldx), into out[b * ldo + orows[t]] (orows nullptr: mrows's positions). A vector
// that is zero writes 0 at those positions. par: the row blocks in parallel (never inside a parallel region). A narrow
// table (T = uint8_t / uint16_t) has each row block converted once into a float buffer that all its sub-blocks read.
template <class T>
void matvec_gen(const T* m, size_t ldm, int ncols, const float* x, size_t ldx, float* out, size_t ldo, int B,
                int threads, const int* mrows, const int* orows, int NR, bool par) {
  if (!orows) orows = mrows;
  std::vector<int> active;
  for (int b = 0; b < B; ++b) {
    const float* xb = x + static_cast<size_t>(b) * ldx;
    const bool live = std::any_of(xb, xb + ncols, [](float v) { return v != 0.0f; });
    if (live) active.push_back(b);
    else
      for (int t = 0; t < NR; ++t) out[static_cast<size_t>(b) * ldo + (orows ? orows[t] : t)] = 0.0f;
  }
  const int M = static_cast<int>(active.size());
  if (M == 0 || NR == 0) return;
  // Sub-blocks of <= kRowsMaxR vectors, each with its chunks holding a nonzero entry of one of its vectors.
  struct Sub {
    int a, R;     // active[a .. a + R)
    int c0, nch;  // chunks[c0 .. c0 + nch)
  };
  std::vector<Sub> subs;
  std::vector<int> chunks;
  const int nck = ncols >> 3, ns = (M + kRowsMaxR - 1) / kRowsMaxR, sz = (M + ns - 1) / ns;
  for (int a = 0; a < M; a += sz) {
    Sub sb{a, std::min(sz, M - a), static_cast<int>(chunks.size()), 0};
    for (int c = 0; c < nck; ++c) {
      bool nz = false;
      for (int u = 0; u < sb.R && !nz; ++u) {
        const float* xc = x + static_cast<size_t>(active[sb.a + u]) * ldx + (c << 3);
        for (int k = 0; k < 8; ++k) nz |= xc[k] != 0.0f;
      }
      if (nz) chunks.push_back(c);
    }
    sb.nch = static_cast<int>(chunks.size()) - sb.c0;
    subs.push_back(sb);
  }
  const int blocks = (NR + kRowsMaxRR - 1) / kRowsMaxRR;
#pragma omp parallel for schedule(static) num_threads(threads) if (par && !omp_in_parallel())
  for (int ib = 0; ib < blocks; ++ib) {
    int oi[kRowsMaxRR];
    const float* rp[kRowsMaxRR];
    const int RR = std::min(kRowsMaxRR, NR - kRowsMaxRR * ib);
    thread_local std::vector<float> buf;
    const size_t ldb = (static_cast<size_t>(ncols) + 15) & ~size_t(15);
    if (!std::is_same<T, float>::value && buf.size() < kRowsMaxRR * ldb) buf.resize(kRowsMaxRR * ldb);
    for (int r = 0; r < RR; ++r) {
      const int t = kRowsMaxRR * ib + r, i = mrows ? mrows[t] : t;
      if constexpr (std::is_same<T, float>::value) {
        rp[r] = m + static_cast<size_t>(i) * ldm;
      } else {
        widen(m + static_cast<size_t>(i) * ldm, buf.data() + r * ldb, ncols);
        rp[r] = buf.data() + r * ldb;
      }
      oi[r] = orows ? orows[t] : t;
    }
    for (const Sub& sb : subs)
      kRowsTiles[RR][sb.R](rp, ncols, x, ldx, active.data() + sb.a, out, ldo, oi, chunks.data() + sb.c0, sb.nch);
  }
}

// The product of a table (EqTable, any storage) as matvec_gen's.
void matvec_table(const EqTable& m, size_t ldm, int ncols, const float* x, size_t ldx, float* out, size_t ldo, int B,
                  int threads, const int* mrows, const int* orows, int NR, bool par) {
  switch (m.kind) {
    case EqTable::kU8:
      matvec_gen(m.b.data(), ldm, ncols, x, ldx, out, ldo, B, threads, mrows, orows, NR, par);
      break;
    case EqTable::kU16:
      matvec_gen(m.h.data(), ldm, ncols, x, ldx, out, ldo, B, threads, mrows, orows, NR, par);
      break;
    default:
      matvec_gen(m.f.data(), ldm, ncols, x, ldx, out, ldo, B, threads, mrows, orows, NR, par);
  }
}

void matvec_batch(const EqTable& m, int n, const float* x, float* out, int B, int threads, const int* rows = nullptr,
                  int nrows = 0) {
#ifdef NLHE_SCALAR_ALLIN
  matvec_batch_scalar(m.f.data(), n, x, out, B, threads, rows, nrows);  // (float32 tables only in these builds)
  return;
#endif
  matvec_table(m, n, n, x, n, out, n, B, threads, rows, rows, rows ? nrows : n, n >= 256);
}

std::atomic<int> g_storage{static_cast<int>(EqStorage::kNarrow)};

}  // namespace

void set_eq_storage(EqStorage st) { g_storage = static_cast<int>(st); }
EqStorage eq_storage() { return static_cast<EqStorage>(g_storage.load()); }

void EqTable::assign(const std::vector<float>& v, EqStorage st) {
  f.clear();
  h.clear();
  b.clear();
  kind = kF32;
#ifndef NLHE_SCALAR_ALLIN
  if (st == EqStorage::kNarrow) {
    float mx = 0;
    bool exact = true;
    for (float e : v) {
      mx = std::max(mx, e);
      exact = exact && e >= 0 && 2 * e == std::floor(2 * e);
    }
    if (exact && 2 * mx <= 255) {
      kind = kU8;
      b.resize(v.size());
      for (size_t i = 0; i < v.size(); ++i) b[i] = static_cast<uint8_t>(2 * v[i]);
      return;
    }
    if (exact && 2 * mx <= 65535) {
      kind = kU16;
      h.resize(v.size());
      for (size_t i = 0; i < v.size(); ++i) h[i] = static_cast<uint16_t>(2 * v[i]);
      return;
    }
  }
#endif
  f = v;
}

void EquityMatrix::apply(const float* x, float* out, int B) const { matvec_batch(w_, n_, x, out, B, threads_); }

void EquityMatrix::uniform_equity(float* out1326) const {
  const auto& H = hands();
  int cnt[kNumCards] = {0};
  for (int i = 0; i < n_; ++i) ++cnt[H.cards[ids_[i]][0]], ++cnt[H.cards[ids_[i]][1]];
  for (int i = 0; i < n_; ++i) {
    double num = 0;
    for (int j = 0; j < n_; ++j) num += w_.at(static_cast<size_t>(i) * n_ + j);
    const double den = static_cast<double>(rpp_) * (n_ - cnt[H.cards[ids_[i]][0]] - cnt[H.cards[ids_[i]][1]] + 1);
    out1326[ids_[i]] = den > 0 ? static_cast<float>(num / den) : 0.0f;
  }
}
void EquityMatrix::apply_t(const float* x, float* out, int B) const { matvec_batch(wt_, n_, x, out, B, threads_); }
void EquityMatrix::apply_rows(const float* x, float* out, int B, const int* rows, int nrows) const {
  matvec_batch(w_, n_, x, out, B, threads_, rows, nrows);
}
void EquityMatrix::apply_t_rows(const float* x, float* out, int B, const int* rows, int nrows) const {
  matvec_batch(wt_, n_, x, out, B, threads_, rows, nrows);
}

bool EquityPack::tile_products() {
#ifdef NLHE_SCALAR_ALLIN
  return false;
#else
  return true;
#endif
}

void EquityPack::layout(int n, const std::vector<int>& rows, const std::vector<int>& cols) {
  n_ = n;
  rows_ = rows;
  cols_ = cols;
  nr_ = static_cast<int>(rows.size());
  for (size_t t = 0; t < cols.size(); ++t)
    if (cols[t] < 0 || cols[t] >= n || (t > 0 && cols[t] <= cols[t - 1]))
      throw std::runtime_error("EquityPack: cols must be ascending, distinct and inside the matrix");
  for (int r : rows)
    if (r < 0 || r >= n) throw std::runtime_error("EquityPack: a row outside the matrix");
  // Per lane l, the columns j < jt with j mod 8 == l (ascending); the tail columns j >= jt after the lanes' chunks.
  const int jt = n & ~7;
  std::vector<int> lane[8], tail;
  for (int j : cols) (j < jt ? lane[j & 7] : tail).push_back(j);
  size_t L = 0;
  for (const auto& v : lane) L = std::max(L, v.size());
  np_ = static_cast<int>(8 * L + tail.size());
  col_.assign(np_, -1);
  for (int l = 0; l < 8; ++l)
    for (size_t t = 0; t < lane[l].size(); ++t) col_[8 * t + l] = lane[l][t];
  for (size_t u = 0; u < tail.size(); ++u) col_[8 * L + u] = tail[u];
}

void EquityPack::run(const EqTable& m, const float* x, float* out, int B, int threads) const {
  if (nr_ == 0 || B <= 0) return;
  thread_local std::vector<float> xp;
  xp.resize(static_cast<size_t>(B) * std::max(np_, 1));
  for (int b = 0; b < B; ++b) {
    const float* xb = x + static_cast<size_t>(b) * n_;
    float* d = xp.data() + static_cast<size_t>(b) * np_;
    for (int p = 0; p < np_; ++p) d[p] = col_[p] >= 0 ? xb[col_[p]] : 0.0f;
  }
  // The packed table has nr rows of np columns; the outputs go to the full layout's rows.
  matvec_table(m, np_, np_, xp.data(), np_, out, n_, B, threads, nullptr, rows_.data(), nr_, np_ >= 256);
}

}  // namespace nlhe

// Numerics-changing build options of this object, appended to the build revision (build_info.h): defined here,
// where the option acts, so the stamp follows how eqmatrix.o was actually compiled.
#ifdef NLHE_SCALAR_ALLIN
extern "C" const char nlhe_build_options[] = "+scalar_allin";
#else
extern "C" const char nlhe_build_options[] = "";
#endif
