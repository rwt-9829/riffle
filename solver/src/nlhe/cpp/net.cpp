#include "net.h"

#include "simd.h"
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

#include "equity.h"
#include "json.h"

namespace nlhe {

namespace {

thread_local double g_prof[8];
std::atomic<long long> g_blocker_direct{0};

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Runs body(i) for i in [0, n) on up to `threads` OpenMP threads (serially when
// threads <= 1, n <= 1 or already inside a parallel region); the first
// exception thrown by any iteration is rethrown on the calling thread.
// The serial case runs a plain loop, not an OpenMP region with an if(false) clause (dl-speed T1, 2026-10-21): such a
// region is inactive but still a nesting level, so a parallel region opened inside body (e.g. EquityMatrix::apply in
// build_rows, inside run_handnet's one-group prepare) was a nested region, which libgomp never serves from its thread
// pool: every leaf call created and destroyed the inner team's threads (2 x (threads - 1) clones per NetLeaf call).
// The arithmetic is unchanged: the same iterations in the same order on the calling thread.
template <class F>
void parallel_for(int n, int threads, F&& body) {
  const bool par = threads > 1 && n > 1 && !omp_in_parallel();
  std::exception_ptr err;
  if (!par) {
    for (int i = 0; i < n; ++i) {
      try {
        body(i);
      } catch (...) {
        if (!err) err = std::current_exception();
      }
    }
    if (err) std::rethrow_exception(err);
    return;
  }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int i = 0; i < n; ++i) {
    try {
      body(i);
    } catch (...) {
#pragma omp critical(nlhe_net_err)
      if (!err) err = std::current_exception();
    }
  }
  if (err) std::rethrow_exception(err);
}

}  // namespace

double* net_prof() { return g_prof; }
long long net_blocker_direct_count() { return g_blocker_direct.load(); }

void ValueMLP::transpose_weights(Layer& L) {
  L.wt.assign(L.w.size(), 0.0f);
  for (int o = 0; o < L.out; ++o)
    for (int i = 0; i < L.in; ++i) L.wt[static_cast<size_t>(i) * L.out + o] = L.w[static_cast<size_t>(o) * L.in + i];
  const int nb = L.out / 8;
  L.wp.assign(static_cast<size_t>(nb) * L.in * 8, 0.0f);
  for (int jb = 0; jb < nb; ++jb)
    for (int i = 0; i < L.in; ++i)
      for (int c = 0; c < 8; ++c)
        L.wp[(static_cast<size_t>(jb) * L.in + i) * 8 + c] = L.w[static_cast<size_t>(jb * 8 + c) * L.in + i];
}

std::array<float, ValueMLP::kMenuFeats> ValueMLP::encode_river_menu(const StreetAbstraction& sa) {
  std::array<float, kMenuFeats> out{};
  double bmin = 1e30, bmax = -1e30, bsum = 0.0;
  int bn = 0;
  for (int b : sa.bet_sizes) {
    if (b <= 0) continue;
    const double f = static_cast<double>(b) / 100.0;
    if (f < bmin) bmin = f;
    if (f > bmax) bmax = f;
    bsum += f;
    ++bn;
  }
  double rmin = 1e30, rmax = -1e30, rsum = 0.0;
  int rn = 0;
  for (int r : sa.raise_sizes) {
    if (r <= 0) continue;
    const double f = static_cast<double>(r) / 100.0;
    if (f < rmin) rmin = f;
    if (f > rmax) rmax = f;
    rsum += f;
    ++rn;
  }
  out[0] = bn > 0 ? 1.0f : 0.0f;
  out[1] = static_cast<float>(std::log1p(static_cast<double>(bn)));
  out[2] = bn > 0 ? static_cast<float>(std::log1p(bmin)) : 0.0f;
  out[3] = bn > 0 ? static_cast<float>(std::log1p(bmax)) : 0.0f;
  out[4] = bn > 0 ? static_cast<float>(std::log1p(bsum / bn)) : 0.0f;
  out[5] = bn > 1 ? static_cast<float>(std::log(bmax / bmin)) : 0.0f;
  out[6] = static_cast<float>(std::log1p(static_cast<double>(rn)));
  out[7] = rn > 0 ? static_cast<float>(std::log1p(rmin)) : 0.0f;
  out[8] = rn > 0 ? static_cast<float>(std::log1p(rmax)) : 0.0f;
  out[9] = rn > 0 ? static_cast<float>(std::log1p(rsum / rn)) : 0.0f;
  out[10] = sa.allin ? 1.0f : 0.0f;
  const int mr = std::min(std::max(sa.max_raises, 0), 6);
  out[11] = static_cast<float>(static_cast<double>(mr) / 6.0);
  return out;
}

ValueMLP::ValueMLP(const std::string& path) {
  {
    StreetAbstraction def_riv;
    def_riv.bet_sizes = {50, 100};
    def_riv.raise_sizes = {75};
    def_riv.allin = true;
    def_riv.max_raises = 1000;
    def_riv.allin_threshold_pct = 0;
    menu_feats_ = encode_river_menu(def_riv);
  }
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open net " + path);
  std::string line;
  std::getline(f, line);
  const Json h = Json::parse(line);
  m_ = h.at("m").as_int();
  ncards_ = h.at("ncards").as_int();
  feat_ver_ = h.get_int("feat_ver", 1);
  if (feat_ver_ < 1 || feat_ver_ > 5)
    throw std::runtime_error("unsupported feat_ver");
  rmom_subset_ = h.get_int("rmom_subset", 0);
  n_feats_ = feat_ver_ >= 4 ? (6 + kMenuFeats) : (feat_ver_ >= 2 ? 6 : 3);
  ctx_extra_ = feat_ver_ >= 5 ? kRangeShapeFeatsV5 : (feat_ver_ >= 4 ? kRangeShapeFeats : 0);
  n_scal_ = feat_ver_ >= 5 ? 18 : (feat_ver_ >= 4 ? 8 : 6);
  for (const Json& v : h.at("hands").arr) hands_.push_back(v.as_int());
  for (const Json& v : h.at("cards").arr) cards_.push_back(v.as_int());
  card_pos_.assign(kNumCards, -1);
  for (size_t i = 0; i < cards_.size(); ++i) card_pos_[cards_[i]] = static_cast<int>(i);
  for (int hh : hands_) hand_cards_.push_back(nlhe::hands().cards[hh]);
  auto read = [&](FVec& v, size_t n) {
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!f) throw std::runtime_error("truncated net file");
  };
  if (h.get_str("arch", "mlp") == "handnet") {
    handnet_ = true;
    equity_ = true;
    emb_ = h.at("emb").as_int();
    for (const Json& l : h.at("linears").arr) {
      Layer L;
      L.in = l[1].as_int();
      L.out = l[2].as_int();
      read(L.w, static_cast<size_t>(L.in) * L.out);
      read(L.b, L.out);
      const std::string name = l[0].str;
      (name == "enc" ? enc_ : name == "ctx" ? ctx_ : dec_).push_back(std::move(L));
    }
    for (int c : cards_) deck_ |= 1ull << c;
    in_dim_ = 4 * m_ + ncards_ + n_feats_;
    prepare_handnet();
    return;
  }
  for (const Json& l : h.at("layers").arr) {
    Layer L;
    L.in = l[0].as_int();
    L.out = l[1].as_int();
    read(L.w, static_cast<size_t>(L.in) * L.out);
    read(L.b, L.out);
    read(L.g, L.out);
    read(L.beta, L.out);
    layers_.push_back(std::move(L));
  }
  head_.in = h.at("head")[0].as_int();
  head_.out = h.at("head")[1].as_int();
  read(head_.w, static_cast<size_t>(head_.in) * head_.out);
  read(head_.b, head_.out);
  for (Layer& L : layers_) transpose_weights(L);
  transpose_weights(head_);
  equity_ = h.get_bool("equity", false);
  for (int c : cards_) deck_ |= 1ull << c;
  in_dim_ = (equity_ ? 4 : 2) * m_ + ncards_ + n_feats_;
  if (layers_.empty() || layers_[0].in != in_dim_ || head_.out != 2 * m_)
    throw std::runtime_error("net dimensions do not match its header");
}

void ValueMLP::prepare_handnet() {
  const int E = emb_;
  if (enc_.empty() || ctx_.empty() || dec_.size() < 2) throw std::runtime_error("handnet: missing layers");
  const int C = ctx_.back().out, D = dec_.front().out;
  if (enc_.back().out != E || ctx_.front().in != 2 * E + ncards_ + n_feats_ + ctx_extra_ ||
      dec_.front().in != 3 * E + n_scal_ + C || dec_.back().out != 2)
    throw std::runtime_error("handnet: layer dimensions do not match the header");
  E8_ = (E + 7) / 8 * 8;
  D8_ = (D + 7) / 8 * 8;
  auto make = [](int in, int out) {
    Layer L;
    L.in = in;
    L.out = out;
    L.w.assign(static_cast<size_t>(in) * out, 0.0f);
    L.b.assign(out, 0.0f);
    return L;
  };
  // Copies L (out x in) into a zero-padded P, input column i -> imap(i).
  auto embed = [](const Layer& L, Layer& P, auto imap) {
    for (int o = 0; o < L.out; ++o) {
      for (int i = 0; i < L.in; ++i)
        P.w[static_cast<size_t>(o) * P.in + imap(i)] = L.w[static_cast<size_t>(o) * L.in + i];
      P.b[o] = L.b[o];
    }
  };
  auto ident = [](int i) { return i; };
  henc_ = enc_;
  {
    const Layer& L = enc_.back();
    Layer P = make(L.in, E8_);
    embed(L, P, ident);
    henc_.back() = std::move(P);
  }
  hctx_ = ctx_;
  {
    const Layer& L = ctx_.front();
    Layer P = make(2 * E8_ + ncards_ + n_feats_ + ctx_extra_, L.out);
    const int E8 = E8_;
    embed(L, P, [E, E8](int i) { return i < E ? i : i < 2 * E ? E8 + i - E : 2 * E8 + i - 2 * E; });
    hctx_.front() = std::move(P);
  }
  // First decoder layer x = [phi, C0, C1, scal(n_scal_), g]: phi / C_q blocks are
  // applied per board (C_q is linear in phi), the rest per query.
  const Layer& L1 = dec_.front();
  hAB_ = make(E8_, 3 * D8_);  // rows: A block, B0 block, B1 block
  hG_ = make(C, D8_);
  hWs_.assign(static_cast<size_t>(n_scal_) * D8_, 0.0f);
  for (int o = 0; o < D; ++o) {
    const float* w = L1.w.data() + static_cast<size_t>(o) * L1.in;
    for (int blk = 0; blk < 3; ++blk)
      for (int e = 0; e < E; ++e) hAB_.w[(static_cast<size_t>(blk) * D8_ + o) * E8_ + e] = w[blk * E + e];
    hAB_.b[o] = L1.b[o];
    for (int k = 0; k < n_scal_; ++k) hWs_[static_cast<size_t>(k) * D8_ + o] = w[3 * E + k];
    for (int c = 0; c < C; ++c) hG_.w[static_cast<size_t>(o) * C + c] = w[3 * E + n_scal_ + c];
  }
  hdec_.clear();
  int prev = D8_, prev_real = D;
  for (size_t l = 1; l + 1 < dec_.size(); ++l) {
    const Layer& L = dec_[l];
    if (L.in != prev_real) throw std::runtime_error("handnet: decoder dimensions");
    Layer P = make(prev, (L.out + 7) / 8 * 8);
    embed(L, P, ident);
    hdec_.push_back(std::move(P));
    prev = hdec_.back().out;
    prev_real = L.out;
  }
  if (dec_.back().in != prev_real) throw std::runtime_error("handnet: decoder dimensions");
  hout_ = make(prev, 2);
  embed(dec_.back(), hout_, ident);
  for (Layer& L : enc_) transpose_weights(L);
  for (Layer& L : ctx_) transpose_weights(L);
  for (Layer& L : dec_) transpose_weights(L);
  for (Layer& L : henc_) transpose_weights(L);
  for (Layer& L : hctx_) transpose_weights(L);
  for (Layer& L : hdec_) {
    transpose_weights(L);
    if (L.out % 16 == 0) {
      L.wp16.assign(static_cast<size_t>(L.out) * L.in, 0.0f);
      for (int jb = 0; jb < L.out / 16; ++jb)
        for (int i = 0; i < L.in; ++i)
          for (int c = 0; c < 16; ++c)
            L.wp16[(static_cast<size_t>(jb) * L.in + i) * 16 + c] = L.w[static_cast<size_t>(jb * 16 + c) * L.in + i];
    }
  }
  transpose_weights(hAB_);
  transpose_weights(hG_);
  transpose_weights(hout_);
}

namespace {

// y[B x out] = x[B x in] * wt[in x out] + b. AVX2/FMA kernel: R <= 12 rows
// x 8 columns per register tile, so each weight is loaded once per 12 rows;
// x is transposed so the R broadcasts for one k share a cache line.
// (Loops over R are fully unrolled: otherwise GCC keeps acc[] in memory and
// stores every FMA result.)
template <int R>
void tile(const float* xt, int B, int in, int out, const float* wp, const float* b, float* y, int r0, int j0) {
  __m256 acc[R];
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) acc[i] = _mm256_setzero_ps();
  const float* wb = wp + static_cast<size_t>(j0 / 8) * in * 8;
  for (int k = 0; k < in; ++k) {
    const __m256 w = _mm256_loadu_ps(wb + static_cast<size_t>(k) * 8);
    const float* xk = xt + static_cast<size_t>(k) * B + r0;
#pragma GCC unroll 12
    for (int i = 0; i < R; ++i) acc[i] = _mm256_fmadd_ps(_mm256_broadcast_ss(xk + i), w, acc[i]);
  }
  const __m256 bv = _mm256_loadu_ps(b + j0);
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) _mm256_storeu_ps(y + static_cast<size_t>(r0 + i) * out + j0, _mm256_add_ps(acc[i], bv));
}

using TileFn = void (*)(const float*, int, int, int, const float*, const float*, float*, int, int);

// Row-major variant for large batches: x rows (r0..r0+R-1) read directly.
template <int R>
void tile_rm(const float* x, int in, int out, const float* wp, const float* b, float* y, int r0, int j0) {
  __m256 acc[R];
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) acc[i] = _mm256_setzero_ps();
  const float* wb = wp + static_cast<size_t>(j0 / 8) * in * 8;
  const float* xr = x + static_cast<size_t>(r0) * in;
  for (int k = 0; k < in; ++k) {
    const __m256 w = _mm256_loadu_ps(wb + static_cast<size_t>(k) * 8);
#pragma GCC unroll 12
    for (int i = 0; i < R; ++i) acc[i] = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + static_cast<size_t>(i) * in + k), w, acc[i]);
  }
  const __m256 bv = _mm256_loadu_ps(b + j0);
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) _mm256_storeu_ps(y + static_cast<size_t>(r0 + i) * out + j0, _mm256_add_ps(acc[i], bv));
}
using TileRmFn = void (*)(const float*, int, int, const float*, const float*, float*, int, int);
const TileRmFn kTilesRm[13] = {nullptr, tile_rm<1>, tile_rm<2>, tile_rm<3>, tile_rm<4>, tile_rm<5>, tile_rm<6>,
                               tile_rm<7>, tile_rm<8>, tile_rm<9>, tile_rm<10>, tile_rm<11>, tile_rm<12>};
const TileFn kTiles[13] = {nullptr, tile<1>, tile<2>, tile<3>, tile<4>, tile<5>, tile<6>,
                           tile<7>, tile<8>, tile<9>, tile<10>, tile<11>, tile<12>};

void affine(const float* x, int batch, int in, int out, const float* wt, const float* wp, const float* b, float* y,
            int threads) {
  if (batch >= 48) {
    // Large batch: threads over row blocks; weights stay cache-resident.
    const int nrb = (batch + 11) / 12, nb = out / 8;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && !omp_in_parallel())
    for (int rb = 0; rb < nrb; ++rb) {
      const int r0 = rb * 12, R = std::min(12, batch - r0);
      for (int jb = 0; jb < nb; ++jb) kTilesRm[R](x, in, out, wp, b, y, r0, jb * 8);
      for (int j = nb * 8; j < out; ++j)
        for (int r = r0; r < r0 + R; ++r) {
          float acc = b[j];
          for (int k = 0; k < in; ++k) acc += x[static_cast<size_t>(r) * in + k] * wt[static_cast<size_t>(k) * out + j];
          y[static_cast<size_t>(r) * out + j] = acc;
        }
    }
    return;
  }
  std::vector<float> xt(static_cast<size_t>(in) * batch);
  for (int r = 0; r < batch; ++r)
    for (int k = 0; k < in; ++k) xt[static_cast<size_t>(k) * batch + r] = x[static_cast<size_t>(r) * in + k];
  const int nb = (out + 7) / 8;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && !omp_in_parallel() && static_cast<long>(in) * out > 200000)
  for (int jb = 0; jb < nb; ++jb) {
    const int j0 = jb * 8;
    if (j0 + 8 <= out) {
      for (int r = 0; r < batch; r += 12) {
        const int R = std::min(12, batch - r);
        kTiles[R](xt.data(), batch, in, out, wp, b, y, r, j0);
      }
    } else {
      for (int r = 0; r < batch; ++r)
        for (int j = j0; j < out; ++j) {
          float acc = b[j];
          for (int k = 0; k < in; ++k) acc += x[static_cast<size_t>(r) * in + k] * wt[static_cast<size_t>(k) * out + j];
          y[static_cast<size_t>(r) * out + j] = acc;
        }
    }
  }
}

// y_i[0..D) (+)= sum_k x[idx_k * ldx + i] * Bm[idx_k * ldb + 0..D) for i < R
// (idx = nullptr: k = 0..K-1); D % (8 NB) == 0. Gathered-row GEMM for
// per-card and per-board sums of several queries at once; register tile of
// R queries x NB column blocks (R * NB <= 12 independent accumulators).
// bidx, when present, maps a hand index to its shared row in Bm.
template <int R, int NB>
void gtile(const float* x, int ldx, const int* idx, int K, const float* Bm, int ldb, int D, float* y, size_t ldy,
           bool accumulate, const int* bidx) {
  for (int jb = 0; jb < D; jb += 8 * NB) {
    __m256 acc[R * NB];  // flat: GCC keeps multi-dimensional vector arrays in memory
#pragma GCC unroll 12
    for (int t = 0; t < R * NB; ++t)
      acc[t] = accumulate ? _mm256_loadu_ps(y + (t / NB) * ldy + jb + 8 * (t % NB)) : _mm256_setzero_ps();
    for (int kk = 0; kk < K; ++kk) {
      const int k = idx ? idx[kk] : kk;
      const float* bk = Bm + static_cast<size_t>(bidx ? bidx[k] : k) * ldb + jb;
      __m256 w[NB];
#pragma GCC unroll 8
      for (int b = 0; b < NB; ++b) w[b] = _mm256_loadu_ps(bk + 8 * b);
      const float* xk = x + static_cast<size_t>(k) * ldx;
#pragma GCC unroll 6
      for (int i = 0; i < R; ++i) {
        const __m256 xv = _mm256_broadcast_ss(xk + i);
#pragma GCC unroll 8
        for (int b = 0; b < NB; ++b) acc[i * NB + b] = _mm256_fmadd_ps(xv, w[b], acc[i * NB + b]);
      }
    }
#pragma GCC unroll 12
    for (int t = 0; t < R * NB; ++t) _mm256_storeu_ps(y + (t / NB) * ldy + jb + 8 * (t % NB), acc[t]);
  }
}
using GTileFn = void (*)(const float*, int, const int*, int, const float*, int, int, float*, size_t, bool, const int*);
// Tiles for R = 1..6 queries: widest column block count dividing D (FMA-bound shapes).
const GTileFn kGTiles8[7] = {nullptr, gtile<1, 8>, gtile<2, 4>, gtile<3, 4>, gtile<4, 2>, gtile<5, 2>, gtile<6, 2>};
const int kGTilesNB[7] = {0, 8, 4, 4, 2, 2, 2};
const GTileFn kGTiles1[7] = {nullptr, gtile<1, 1>, gtile<2, 1>, gtile<3, 1>, gtile<4, 1>, gtile<5, 1>, gtile<6, 1>};

// All query blocks of <= 6: y + i * ldy for query i of Q (x columns 0..Q-1, row stride ldx).
void gemm_gather(const float* x, int Q, int ldx, const int* idx, int K, const float* Bm, int ldb, int D, float* y,
                 size_t ldy, bool accumulate, const int* bidx = nullptr) {
  const int nb = (Q + 5) / 6, Rb = (Q + nb - 1) / nb;  // balanced blocks (13 -> 5 + 4 + 4)
  for (int i0 = 0; i0 < Q; i0 += Rb) {
    const int R = std::min(Rb, Q - i0);
    const GTileFn f = D % (8 * kGTilesNB[R]) == 0 ? kGTiles8[R] : kGTiles1[R];
    f(x + i0, ldx, idx, K, Bm, ldb, D, y + i0 * ldy, ldy, accumulate, bidx);
  }
}

// GELU with erf from Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7).
// exp(y) for y <= 0 without libm calls:
// 2^(y log2 e) = 2^n 2^f, f in [0, 1), 2^f by its Taylor series (rel. error ~2e-7).
inline float exp_neg(float y) {
  y = std::max(y, -87.0f);
  const float a = y * 1.44269504088896341f;
  const float n = std::floor(a);
  const float l = 0.69314718055994531f * (a - n);
  const float p = 1.0f + l * (1.0f + l * (0.5f + l * (1.0f / 6 + l * (1.0f / 24 + l * (1.0f / 120 + l * (1.0f / 720 + l * (1.0f / 5040)))))));
  const int32_t bits = (static_cast<int32_t>(n) + 127) << 23;
  float s;
  std::memcpy(&s, &bits, sizeof(s));
  return p * s;
}

inline float gelu(float z) {
  const float x = z * 0.70710678118654752f;
  const float ax = std::fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  float e = 1.0f - poly * exp_neg(-ax * ax);
  e = x < 0 ? -e : e;
  return 0.5f * z * (1.0f + e);
}

// GELU on N x 8 lanes: gelu(z) = max(z, 0) - |z| R(min(|z|, 6)), R(y) = Phi(-y) = erfc(y / sqrt 2) / 2
// as 8 degree-6 polynomials on segments of width 3/4 (coefficients looked up with vpermps).
// Max abs error vs the exact erf GELU: 2.4e-7 (float rounding of the result).
alignas(32) static const float kGeluTab[7][8] = {
    {0.353830248f, 0.130294517f, 0.0303963609f, 0.00433244836f, 0.000369078509f, 1.85367244e-05f, 5.44038187e-07f,
     9.27506427e-09f},
    {-0.278891176f, -0.158907667f, -0.0515897125f, -0.00954308454f, -0.00100584049f, -6.04101951e-05f,
     -2.06773052e-06f, -4.03461051e-08f},
    {0.0392189734f, 0.0670390874f, 0.0362740718f, 0.00939400867f, 0.0012730083f, 9.34411582e-05f, 3.77917922e-06f,
     8.50488462e-08f},
    {0.0224645324f, -0.0039511919f, -0.0121667311f, -0.00527180033f, -0.000979765086f, -9.0541027e-05f,
     -4.38679444e-06f, -1.14272844e-07f},
    {-0.00525426911f, -0.00545001263f, 0.000875554571f, 0.00171353703f, 0.000500828901f, 6.13549564e-05f,
     3.66764721e-06f, 1.13275171e-07f},
    {-0.00156206242f, 0.0012055008f, 0.000778681075f, -0.000216749089f, -0.000171181309f, -3.15754951e-05f,
     -2.51332767e-06f, -9.82700783e-08f},
    {0.000453855144f, 0.000231303013f, -0.000240954658f, -5.51219091e-05f, 3.36216981e-05f, 1.12491171e-05f,
     1.20296329e-06f, 5.76501691e-08f},
};

template <int N>
inline void gelu_n(__m256* zz) {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 az[N], t[N], acc[N];
  __m256i s[N];
  for (int i = 0; i < N; ++i) az[i] = _mm256_andnot_ps(sign, zz[i]);
  for (int i = 0; i < N; ++i) {
    const __m256 u = _mm256_mul_ps(_mm256_min_ps(az[i], _mm256_set1_ps(6.0f)), _mm256_set1_ps(1.0f / 0.75f));
    s[i] = _mm256_min_epi32(_mm256_cvttps_epi32(u), _mm256_set1_epi32(7));
    t[i] = _mm256_sub_ps(_mm256_sub_ps(u, _mm256_cvtepi32_ps(s[i])), _mm256_set1_ps(0.5f));
  }
  for (int i = 0; i < N; ++i) acc[i] = _mm256_permutevar8x32_ps(_mm256_load_ps(kGeluTab[6]), s[i]);
  for (int k = 5; k >= 0; --k) {
    const __m256 tab = _mm256_load_ps(kGeluTab[k]);
    for (int i = 0; i < N; ++i) acc[i] = _mm256_fmadd_ps(acc[i], t[i], _mm256_permutevar8x32_ps(tab, s[i]));
  }
  for (int i = 0; i < N; ++i) zz[i] = _mm256_fnmadd_ps(az[i], acc[i], _mm256_max_ps(zz[i], _mm256_setzero_ps()));
}

inline void gelu_inplace(float* v, size_t n) {
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    __m256 z[4];
    for (int u = 0; u < 4; ++u) z[u] = _mm256_loadu_ps(v + i + 8 * u);
    gelu_n<4>(z);
    for (int u = 0; u < 4; ++u) _mm256_storeu_ps(v + i + 8 * u, z[u]);
  }
  for (; i + 8 <= n; i += 8) {
    __m256 z = _mm256_loadu_ps(v + i);
    gelu_n<1>(&z);
    _mm256_storeu_ps(v + i, z);
  }
  for (; i < n; ++i) v[i] = gelu(v[i]);
}

inline float hsum8(__m256 v) {
  const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 1)));
}

}  // namespace

void ValueMLP::forward(const float* x, int batch, float* out) const {
  if (handnet_) {
    // Rows grouped by board (decoded from the board one-hot).
    std::vector<HNGroup> G;
    std::unordered_map<uint64_t, int> gi;
    for (int b = 0; b < batch; ++b) {
      const float* row = x + static_cast<size_t>(b) * in_dim_;
      const float* bh = row + 4 * static_cast<size_t>(m_);
      std::vector<int> board;
      for (int k = 0; k < ncards_; ++k)
        if (bh[k] > 0.5f) board.push_back(cards_[k]);
      const uint64_t bm = card_mask(board);
      auto it = gi.find(bm);
      if (it == gi.end() || G[it->second].rows.size() >= static_cast<size_t>(kMaxGroup)) {
        gi[bm] = static_cast<int>(G.size());
        it = gi.find(bm);
        G.emplace_back();
        G.back().board = board;
      }
      G[it->second].rows.push_back(row);
      G[it->second].outs.push_back(out + static_cast<size_t>(b) * 2 * m_);
    }
    run_handnet(G);
    return;
  }
  std::vector<float> a(x, x + static_cast<size_t>(batch) * in_dim_), y;
  int dim = in_dim_;
  for (const Layer& L : layers_) {
    y.assign(static_cast<size_t>(batch) * L.out, 0.0f);
    affine(a.data(), batch, dim, L.out, L.wt.data(), L.wp.data(), L.b.data(), y.data(), threads_);
    for (int r = 0; r < batch; ++r) {
      float* yr = y.data() + static_cast<size_t>(r) * L.out;
      double mean = 0, var = 0;
      for (int o = 0; o < L.out; ++o) mean += yr[o];
      mean /= L.out;
      for (int o = 0; o < L.out; ++o) var += (yr[o] - mean) * (yr[o] - mean);
      var /= L.out;
      const float inv = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
      for (int o = 0; o < L.out; ++o) {
        const float z = (yr[o] - static_cast<float>(mean)) * inv * L.g[o] + L.beta[o];
        yr[o] = 0.5f * z * (1.0f + std::erf(z * 0.70710678118654752f));
      }
    }
    a.swap(y);
    dim = L.out;
  }
  affine(a.data(), batch, dim, head_.out, head_.wt.data(), head_.wp.data(), head_.b.data(), out, threads_);
}

std::shared_ptr<ValueMLP::BoardCache> ValueMLP::board_cache(const std::vector<int>& board) const {
  const uint64_t bm = card_mask(board);
  {
    std::lock_guard<std::mutex> lk(eq_mu_);
    auto it = eq_cache_.find(bm);
    if (it != eq_cache_.end()) return it->second;
  }
  // Built outside the lock (concurrent callers may build the same board; the first insert wins).
  auto bc = std::make_shared<BoardCache>();
  bc->board = board;
  bc->cidx.assign(kNumHands, -1);
  for (int i = 0; i < m_; ++i) {
    const auto& hc = hand_cards_[i];
    if (!((bm >> hc[0] & 1) || (bm >> hc[1] & 1))) {
      bc->cidx[hands_[i]] = static_cast<int>(bc->valid_pos.size());
      bc->valid_pos.push_back(i);
      bc->ids.push_back(hands_[i]);
    }
  }
  bc->matrix = equity_ && (board.size() == 4 || board.size() == 3);
  {
    const int rest = __builtin_popcountll(deck_ & ~bm), k = rest - 4;  // EquityMatrix's rivers_per_pair
    bc->rpp = board.size() == 4 ? k : k * (k - 1) / 2;
  }
  // engine-net change 2: a turn board's full matrix is built only when a product needs it (full_matrix).
  if (equity_ && board.size() == 3)
    bc->W = std::make_unique<EquityMatrix>(board, deck_, bc->ids, omp_in_parallel() ? 1 : threads_);
  if (equity_ && board.size() == 5) bc->T = std::make_unique<EquityTable>(board, deck_);
  std::lock_guard<std::mutex> lk(eq_mu_);
  ++eq_builds_;
  // Bounded memory (a solve with river-averaged leaves uses <= 48 river boards; E1: set_board_cache).
  if (eq_cache_.size() >= (cache_boards_ ? cache_boards_ : 64) && !eq_cache_.count(bm)) eq_cache_.clear();
  auto& slot = eq_cache_[bm];
  if (!slot) slot = bc;
  return slot;
}

std::shared_ptr<ValueMLP::NetPack> ValueMLP::net_pack(BoardCache& bc, const std::vector<int>& outk) const {
  std::lock_guard<std::mutex> lk(bc.mu);
  for (const auto& p : bc.packs)
    if (p->outk == outk) return p;
  auto p = std::make_shared<NetPack>();
  p->outk = outk;
  const int nv = static_cast<int>(bc.valid_pos.size());
  for (int k = 0, t = 0; k < nv; ++k) {
    if (t < static_cast<int>(outk.size()) && outk[t] == k) ++t;
    else p->other.push_back(k);
  }
  // engine-net change 2: the entries W[i][j] (exact half-integer counts of the board's runouts, whichever hand list a
  // matrix covers) from the full matrix when it exists, else from a shared matrix on the board holding every output
  // hand (the solver's turn all-in matrix), else from a matrix built over the output hands only (not kept).
  if (!EquityPack::tile_products()) {
    bc.packs.push_back(p);
    return p;
  }
  const EquityMatrix* src = bc.W.get();
  std::unique_ptr<EquityMatrix> own;
  std::vector<int> loc(nv, -1);  // compact index -> src's index (outk's hands)
  if (src) {
    for (int k : outk) loc[k] = k;
  } else {
    const uint64_t bm = card_mask(bc.board);
    auto it = shared_.find(bm);
    if (it != shared_.end())
      for (const EquityMatrix* M : it->second) {
        if (M->deck() != deck_) continue;
        std::vector<int> at(kNumHands, -1);
        for (int i = 0; i < M->n(); ++i) at[M->hand_ids()[i]] = i;
        bool all = true;
        for (int k : outk) all = all && (loc[k] = at[bc.ids[k]]) >= 0;
        if (all) {
          src = M;
          break;
        }
      }
    if (!src) {
      std::vector<int> sub;
      for (size_t t = 0; t < outk.size(); ++t) sub.push_back(bc.ids[outk[t]]), loc[outk[t]] = static_cast<int>(t);
      own = std::make_unique<EquityMatrix>(bc.board, deck_, sub, omp_in_parallel() ? 1 : threads_);
      src = own.get();
    }
  }
  if (EquityPack::tile_products())
    p->pack = std::make_unique<EquityPack>(nv, outk, outk, [src, &loc](int i, int j) { return src->entry(loc[i], loc[j]); });
  bc.packs.push_back(p);
  return p;
}

const EquityMatrix& ValueMLP::full_matrix(BoardCache& bc) const {
  if (!bc.W) bc.W = std::make_unique<EquityMatrix>(bc.board, deck_, bc.ids, omp_in_parallel() ? 1 : threads_);
  return *bc.W;
}

const std::vector<float>* ValueMLP::uniform_products(BoardCache& bc, NetPack& pk) const {
  std::lock_guard<std::mutex> lk(bc.mu);
  if (!pk.has_uni) {
    // The fallback's vector is 1 on every valid hand at every call, so its products are one pair of vectors per
    // board: W 1 and W^T 1 by apply_rows / apply_t_rows (a vector's outputs do not depend on its batch). A turn
    // board's full matrix is built for them and not kept (unless it already exists).
    const int nv = static_cast<int>(bc.valid_pos.size()), nk = static_cast<int>(pk.outk.size());
    std::unique_ptr<EquityMatrix> tmp;
    const EquityMatrix* W = bc.W.get();
    if (!W) {
      tmp = std::make_unique<EquityMatrix>(bc.board, deck_, bc.ids, omp_in_parallel() ? 1 : threads_);
      W = tmp.get();
    }
    const std::vector<float> ones(nv, 1.0f);
    pk.uni[0].assign(nv, 0.0f);
    pk.uni[1].assign(nv, 0.0f);
    W->apply_rows(ones.data(), pk.uni[0].data(), 1, pk.outk.data(), nk);
    W->apply_t_rows(ones.data(), pk.uni[1].data(), 1, pk.outk.data(), nk);
    pk.has_uni = true;
  }
  return pk.uni;
}

void ValueMLP::share_matrices(const std::vector<const EquityMatrix*>& mats) {
  for (const EquityMatrix* M : mats)
    if (M) shared_[card_mask(M->board())].push_back(M);
}

void ValueMLP::build_rows(const std::vector<int>& board, int B, const int* pots, const int (*stacks)[2],
                          const float* const* r0s, const float* const* r1s, float* const* rows,
                          const std::vector<int>* outpos) const {
  build_rows_impl(board, B, pots, stacks, r0s, r1s, nullptr, 0, rows, outpos);
}

void ValueMLP::build_rows_local(const std::vector<int>& board, int B, const int* pots, const int (*stacks)[2],
                                const float* const* r0s, const float* const* r1s, const int* ids, int n,
                                float* const* rows, const std::vector<int>* outpos, bool* compact_only) const {
  if (!ids) throw std::runtime_error("build_rows_local needs the hands' 1326 indices");
  build_rows_impl(board, B, pots, stacks, r0s, r1s, ids, n, rows, outpos, compact_only);
}

void ValueMLP::build_rows_impl(const std::vector<int>& board, int B, const int* pots, const int (*stacks)[2],
                               const float* const* r0s, const float* const* r1s, const int* ids, int n,
                               float* const* rows, const std::vector<int>* outpos, bool* compact_only) const {
  const auto bc = board_cache(board);
  if (ids && bc->T) throw std::runtime_error("build_rows_local: river boards read 1326-layout reaches");
  const std::vector<int>& vp = bc->valid_pos;
  const int nv = static_cast<int>(vp.size());
  // dl-speed L1: the compact indices (= the equity matrix's rows) of outpos's hands valid on this board.
  thread_local std::vector<int> outk;
  outk.clear();
  if (outpos) {
    size_t t = 0;
    for (int k = 0; k < nv; ++k) {
      while (t < outpos->size() && (*outpos)[t] < vp[k]) ++t;
      if (t < outpos->size() && (*outpos)[t] == vp[k]) outk.push_back(k);
    }
  }
  const size_t m = m_;
  // Effective beliefs over valid hands (zero-reach players: uniform fallback,
  // matching OracleLeaf and valuenet.prepare).
  thread_local std::vector<float> eff[2];
  thread_local std::vector<uint8_t> fallback;
  eff[0].resize(static_cast<size_t>(B) * nv);
  eff[1].resize(static_cast<size_t>(B) * nv);
  fallback.assign(2 * static_cast<size_t>(B), 0);
  // engine-wp3: the compact positions the local scatter writes (the given hands valid on the board), ascending. Every
  // other entry of a local belief is the fill's +0 until a uniform fallback: the sums below skip those entries, which
  // add +0 to accumulators that start at +0 and only grow (no change, bit for bit), and the rows' scatter skips them,
  // as +0 times the finite positive scale is the +0 the row's fill already holds.
  thread_local std::vector<int> cand;
  cand.clear();
  if (ids) {
    for (int h = 0; h < n; ++h)
      if (bc->cidx[ids[h]] >= 0) cand.push_back(bc->cidx[ids[h]]);
    if (!std::is_sorted(cand.begin(), cand.end())) std::sort(cand.begin(), cand.end());
  }
  const int nv4 = nv & ~3;
  bool any_fallback = false;
  for (int b = 0; b < B; ++b) {
    const float* rs[2] = {r0s[b], r1s[b]};
    for (int q = 0; q < 2; ++q) {
      float* e = eff[q].data() + static_cast<size_t>(b) * nv;
      double t4[4] = {0, 0, 0, 0};
      int k = 0;
      if (ids) {
        // engine-net change 3: the local reaches straight to the board's compact index, every other entry 0 (the
        // values the 1326 layout gives), then the same four partial sums in the same order (engine-wp3: over the
        // written entries only; entry k goes to partial sum k mod 4 below nv rounded down to a multiple of 4, else to
        // the first, in ascending k as before).
        std::fill(e, e + nv, 0.0f);
        for (int h = 0; h < n; ++h) {
          const int c = bc->cidx[ids[h]];
          if (c >= 0) e[c] = rs[q][h];
        }
        for (const int c : cand) t4[c < nv4 ? (c & 3) : 0] += e[c];
      } else {
        for (; k + 4 <= nv; k += 4)
          for (int u = 0; u < 4; ++u) t4[u] += e[k + u] = rs[q][hands_[vp[k + u]]];
        for (; k < nv; ++k) t4[0] += e[k] = rs[q][hands_[vp[k]]];
      }
      const double tot = (t4[0] + t4[1]) + (t4[2] + t4[3]);
      const bool fb = !(tot > 0);
      fallback[2 * b + q] = fb;
      any_fallback |= fb;
      if (fb) std::fill(e, e + nv, 1.0f);
      const double scale = static_cast<double>(nv) / (tot > 0 ? tot : nv);
      float* dst = rows[b] + q * m;
      if (ids && !fb && compact_only) {
        for (const int c : cand) dst[vp[c]] = static_cast<float>(e[c] * scale);
      } else {
        std::fill(dst, dst + m, 0.0f);
        if (ids && tot > 0)
          for (const int c : cand) dst[vp[c]] = static_cast<float>(e[c] * scale);
        else
          for (k = 0; k < nv; ++k) dst[vp[k]] = static_cast<float>(e[k] * scale);
      }
    }
  }
  if (compact_only) *compact_only = (ids != nullptr && outpos != nullptr && !any_fallback);
  if (equity_) {
    if (!(ids && outpos && compact_only && !any_fallback)) {
      for (int b = 0; b < B; ++b) std::fill(rows[b] + 2 * m, rows[b] + 4 * m, 0.0f);
    }
    if (bc->matrix) {
      // E0 = W r1 / (rpp * compat1), E1 = 1 - (W^T r0) / (rpp * compat0).
      thread_local std::vector<float> w0, w1;
      w0.resize(static_cast<size_t>(B) * nv);
      w1.resize(static_cast<size_t>(B) * nv);
      const bool use_outpos = outpos && !(feat_ver_ >= 4 && any_fallback);
      if (use_outpos) {
        // engine-net change 1: the packed products (EquityPack: outk's rows and columns, bit for bit apply_rows's) for
        // every vector that is zero outside outk; a vector with a nonzero input elsewhere (a uniform fallback) takes
        // the full matrix's product. A vector's outputs do not depend on the other vectors of its batch. Builds whose
        // products are not the tile arithmetic (NLHE_SCALAR_ALLIN) keep the full matrix's apply_rows for every vector.
        const auto pk = net_pack(*bc, outk);
        const int nk = static_cast<int>(outk.size());
        const int thr = omp_in_parallel() ? 1 : threads_;
        thread_local std::vector<int> pv, fv;
        for (int q = 0; q < 2; ++q) {
          const float* x = eff[1 - q].data();
          float* w = (q == 0 ? w0 : w1).data();
          pv.clear();
          fv.clear();
          for (int b = 0; b < B; ++b) {
            if (fallback[2 * b + 1 - q]) {
              // engine-net change 2: the uniform fallback's products (one pair per board, computed once)
              const float* u = uniform_products(*bc, *pk)[q].data();
              for (int k : outk) w[static_cast<size_t>(b) * nv + k] = u[k];
              continue;
            }
            if (ids && pk->pack) {
              pv.push_back(b);
              continue;
            }
            const float* xb = x + static_cast<size_t>(b) * nv;
            bool off = false;
            for (int k : pk->other) off |= xb[k] != 0.0f;
            (off || !pk->pack ? fv : pv).push_back(b);
          }
          auto product = [&](const std::vector<int>& vs, bool packed) {
            if (vs.empty()) return;
            const int nb = static_cast<int>(vs.size());
            const bool all = nb == B;
            thread_local std::vector<float> tx, tw;
            if (!all) {
              tx.resize(static_cast<size_t>(nb) * nv);
              tw.resize(static_cast<size_t>(nb) * nv);
              for (int u = 0; u < nb; ++u)
                std::copy(x + static_cast<size_t>(vs[u]) * nv, x + static_cast<size_t>(vs[u] + 1) * nv,
                          tx.data() + static_cast<size_t>(u) * nv);
            }
            const float* xi = all ? x : tx.data();
            float* wo = all ? w : tw.data();
            if (packed) {
              if (q == 0) pk->pack->apply_rows(xi, wo, nb, thr);
              else pk->pack->apply_t_rows(xi, wo, nb, thr);
            } else {
              const EquityMatrix* W;
              {
                std::lock_guard<std::mutex> lk(bc->mu);
                W = &full_matrix(*bc);
              }
              if (q == 0) W->apply_rows(xi, wo, nb, outk.data(), nk);
              else W->apply_t_rows(xi, wo, nb, outk.data(), nk);
            }
            if (!all)
              for (int u = 0; u < nb; ++u)
                for (int k : outk)
                  w[static_cast<size_t>(vs[u]) * nv + k] = tw[static_cast<size_t>(u) * nv + k];
          };
          product(pv, true);
          product(fv, false);
        }
      } else {
        const EquityMatrix* W;
        {
          std::lock_guard<std::mutex> lk(bc->mu);
          W = &full_matrix(*bc);
        }
        W->apply(eff[1].data(), w0.data(), B);
        W->apply_t(eff[0].data(), w1.data(), B);
      }
      const double rpp = bc->rpp;
      const int nk = use_outpos ? static_cast<int>(outk.size()) : nv;
      for (int b = 0; b < B; ++b)
        for (int q = 0; q < 2; ++q) {
          const float* o = eff[1 - q].data() + static_cast<size_t>(b) * nv;
          double tot = 0, cs[kNumCards] = {0};
          if (ids && !fallback[2 * b + 1 - q]) {
            // engine-wp3: the written entries only (the others are +0: no-ops on these sums), in ascending k as before;
            // a run of hands sharing their first card c adds to cs[c] in a register (no hand of the run holds c as its
            // second card), stored at the run's end: every accumulator gets the same terms in the same order.
            const size_t nc = cand.size();
            size_t i = 0;
            while (i < nc) {
              const int c0 = hand_cards_[vp[cand[i]]][0];
              double a = cs[c0];
              do {
                const int k = cand[i];
                const double x = o[k];
                tot += x;
                a += x;
                cs[hand_cards_[vp[k]][1]] += x;
                ++i;
              } while (i < nc && hand_cards_[vp[cand[i]]][0] == c0);
              cs[c0] = a;
            }
          } else {
            for (int k = 0; k < nv; ++k) {
              const auto& hc = hand_cards_[vp[k]];
              tot += o[k];
              cs[hc[0]] += o[k];
              cs[hc[1]] += o[k];
            }
          }
          float* dst = rows[b] + (2 + q) * m;
          const float* wv = (q == 0 ? w0 : w1).data() + static_cast<size_t>(b) * nv;
          for (int t = 0; t < nk; ++t) {
            const int k = use_outpos ? outk[t] : t;
            const auto& hc = hand_cards_[vp[k]];
            const double compat = tot - cs[hc[0]] - cs[hc[1]] + o[k];
            dst[vp[k]] = compat > 0 ? static_cast<float>(q == 0 ? wv[k] / (rpp * compat) : 1.0 - wv[k] / (rpp * compat)) : 0.0f;
          }
        }
    } else if (bc->T) {
      // River boards: showdown sweep over the cached strength order. The
      // table reads only board-valid hands, so the raw reaches (or the
      // uniform fallback) are the effective beliefs.
      static const std::vector<float> ones(kNumHands, 1.0f);
      thread_local std::vector<float> o;
      o.resize(2 * static_cast<size_t>(B) * kNumHands);
      std::vector<const float*> a(B), c(B);
      std::vector<float*> o0(B), o1(B);
      for (int b = 0; b < B; ++b) {
        a[b] = fallback[2 * b] ? ones.data() : r0s[b];
        c[b] = fallback[2 * b + 1] ? ones.data() : r1s[b];
        o0[b] = o.data() + 2 * static_cast<size_t>(b) * kNumHands;
        o1[b] = o0[b] + kNumHands;
      }
      bc->T->compute_river_batch(B, a.data(), c.data(), o0.data(), o1.data());
      for (int b = 0; b < B; ++b) {
        float* dst = rows[b] + 2 * m;
        for (int k = 0; k < nv; ++k) {
          const int p = vp[k], hh = hands_[p];
          dst[p] = o0[b][hh];
          dst[m + p] = o1[b][hh];
        }
      }
    } else {
      throw std::runtime_error("equity inputs need a flop, turn or river board");
    }
  }
  const size_t off = (equity_ ? 4 : 2) * m;
  for (int b = 0; b < B; ++b) {
    float* bh = rows[b] + off;
    std::fill(bh, bh + ncards_, 0.0f);
    for (int c : board)
      if (card_pos_[c] >= 0) bh[card_pos_[c]] = 1.0f;
    const double spr = static_cast<double>(std::min(stacks[b][0], stacks[b][1])) / pots[b];
    const double lp = std::log1p(spr);
    float* ft = bh + ncards_;
    ft[0] = static_cast<float>(spr);
    ft[1] = static_cast<float>(1.0 / (1.0 + spr));
    ft[2] = static_cast<float>(lp);
    if (feat_ver_ >= 2) {
      ft[3] = static_cast<float>(std::log(std::max(spr, 1e-4)));
      ft[4] = static_cast<float>(spr / (1.0 + spr));
      ft[5] = static_cast<float>(lp / (1.0 + lp));
    }
    if (feat_ver_ >= 4) {
      for (int k = 0; k < kMenuFeats; ++k) ft[6 + k] = menu_feats_[k];
    }
  }
}

void ValueMLP::build_inputs(const std::vector<int>& board, const int* pots, const int (*stacks)[2],
                            const std::vector<const float*>& r0s, const std::vector<const float*>& r1s, float* rows,
                            std::vector<uint8_t>* valid, std::vector<std::vector<float>>* eqs) const {
  const int B = static_cast<int>(r0s.size());
  std::vector<float*> rp(B);
  for (int b = 0; b < B; ++b) rp[b] = rows + static_cast<size_t>(b) * in_dim_;
  build_rows(board, B, pots, stacks, r0s.data(), r1s.data(), rp.data());
  const uint64_t bm = card_mask(board);
  valid->assign(m_, 0);
  for (int i = 0; i < m_; ++i) (*valid)[i] = !((bm >> hand_cards_[i][0] & 1) || (bm >> hand_cards_[i][1] & 1));
  if (equity_ && eqs) {
    eqs->resize(B);
    for (int b = 0; b < B; ++b) (*eqs)[b].assign(rp[b] + 2 * static_cast<size_t>(m_), rp[b] + 4 * static_cast<size_t>(m_));
  }
}

void ValueMLP::build_input(const std::vector<int>& board, int pot, const int stack[2], const float* r0,
                           const float* r1, float* row, std::vector<uint8_t>* valid, std::vector<float>* eq) const {
  const int st[1][2] = {{stack[0], stack[1]}};
  std::vector<std::vector<float>> eqs;
  build_inputs(board, &pot, st, {r0}, {r1}, row, valid, &eqs);
  if (eq && equity_) *eq = eqs[0];
}

FVec ValueMLP::run_linears(const std::vector<Layer>& Ls, FVec a, int rows, bool gelu_last, size_t first,
                           int threads) const {
  for (size_t k = first; k < Ls.size(); ++k) {
    const Layer& L = Ls[k];
    FVec y(static_cast<size_t>(rows) * L.out);
    affine(a.data(), rows, L.in, L.out, L.wt.data(), L.wp.data(), L.b.data(), y.data(), threads);
    if (k + 1 < Ls.size() || gelu_last) gelu_inplace(y.data(), y.size());
    a.swap(y);
  }
  return a;
}

std::shared_ptr<const ValueMLP::HandBoard> ValueMLP::hand_board(const std::vector<int>& board) const {
  const uint64_t bm = card_mask(board);
  {
    std::lock_guard<std::mutex> lk(eq_mu_);
    auto it = hb_cache_.find(bm);
    if (it != hb_cache_.end()) return it->second;
  }
  const int thr = omp_in_parallel() ? 1 : threads_;
  const auto bc = board_cache(board);
  // Static per-hand features (must match valuenet.HandFeatures).
  std::vector<float> uni(kNumHands, 0.0f), e0(kNumHands, 0.0f), e1(kNumHands, 0.0f);
  std::vector<float> rstd(kNumHands, 0.0f), rnut(kNumHands, 0.0f), rstr(kNumHands, 0.0f), rair(kNumHands, 0.0f);
  std::vector<uint8_t> valid(m_);
  for (int i = 0; i < m_; ++i) {
    const auto& hc = hand_cards_[i];
    valid[i] = !((bm >> hc[0] & 1) || (bm >> hc[1] & 1));
    if (valid[i]) uni[hands_[i]] = 1.0f;
  }
  TurnRiverTable turn_rivers;
  if (bc->T) {
    bc->T->compute(uni.data(), uni.data(), e0.data(), e1.data());
    if (feat_ver_ >= 4) {
      for (int i = 0; i < m_; ++i) {
        if (!valid[i]) continue;
        const int hh = hands_[i];
        const float ev = e0[hh];
        rstd[hh] = 0.0f;
        rnut[hh] = ev > 0.85f ? 1.0f : 0.0f;
        rstr[hh] = ev > 0.70f ? 1.0f : 0.0f;
        rair[hh] = ev < 0.20f ? 1.0f : 0.0f;
      }
    }
  } else if (board.size() == 3 && bc->W) {
    bc->W->uniform_equity(e0.data());
    if (feat_ver_ >= 4) {
      for (int i = 0; i < m_; ++i) {
        if (!valid[i]) continue;
        const int hh = hands_[i];
        const float ev = e0[hh];
        rstd[hh] = 0.0f;
        rnut[hh] = ev > 0.85f ? 1.0f : 0.0f;
        rstr[hh] = ev > 0.70f ? 1.0f : 0.0f;
        rair[hh] = ev < 0.20f ? 1.0f : 0.0f;
      }
    }
  } else if (board.size() == 4) {
    if (feat_ver_ >= 5)
      turn_rivers =
          build_turn_river_table(board, deck_, bc->ids, e0.data(), rstd.data(), rnut.data(), rstr.data(), rair.data(), rmom_subset_);
    else if (feat_ver_ >= 4)
      uniform_turn_equity_stats(board, deck_, bc->ids, e0.data(), rstd.data(), rnut.data(), rstr.data(), rair.data());
    else
      uniform_turn_equity(board, deck_, bc->ids, e0.data());
  } else {
    checkdown_equity(board, deck_, uni.data(), uni.data(), e0.data(), e1.data());
  }
  std::vector<float> eq(m_), srt(m_);
  for (int i = 0; i < m_; ++i) eq[i] = valid[i] ? e0[hands_[i]] : 0.0f;
  srt = eq;
  std::sort(srt.begin(), srt.end());
  int bs[4] = {0, 0, 0, 0}, br[13] = {0};
  for (int c : board) ++bs[c & 3], ++br[c >> 2];
  auto hb = std::make_shared<HandBoard>();
  hb->rivers = std::move(turn_rivers);
  for (int i = 0; i < m_; ++i)
    if (valid[i]) hb->pos.push_back(i);
  const int nv = hb->nv = static_cast<int>(hb->pos.size());
  const int F = enc_.front().in;
  FVec feat(static_cast<size_t>(nv) * F, 0.0f);
  for (int k = 0; k < nv; ++k) {
    const int i = hb->pos[k];
    float* f = feat.data() + static_cast<size_t>(k) * F;
    const int c0 = hand_cards_[i][0], c1 = hand_cards_[i][1];
    const int r0 = c0 >> 2, r1 = c1 >> 2, s0 = c0 & 3, s1 = c1 & 3;
    f[std::max(r0, r1)] = 1;
    f[13 + std::min(r0, r1)] = 1;
    f[26] = s0 == s1;
    f[27] = r0 == r1;
    int o = 28;
    int ns[2] = {std::min(bs[s0], 4), std::min(bs[s1], 4)};
    if (feat_ver_ >= 3 && r0 == r1 && ns[0] > ns[1]) std::swap(ns[0], ns[1]);
    const int nr[2] = {std::min(br[r0], 3), std::min(br[r1], 3)};
    for (int j = 0; j < 2; ++j) {
      f[o + ns[j]] = 1;
      o += 5;
      f[o + nr[j]] = 1;
      o += 4;
    }
    const float e = eq[i];
    const long less = std::lower_bound(srt.begin(), srt.end(), e) - srt.begin();
    const long equal = (std::upper_bound(srt.begin(), srt.end(), e) - srt.begin()) - less;
    f[o] = e;
    f[o + 1] = static_cast<float>((less + 0.5 * (equal - 1)) / std::max(1, m_ - 1));
    if (feat_ver_ >= 4) {
      const int hh = hands_[i];
      f[o + 2] = rstd[hh];
      f[o + 3] = rnut[hh];
      f[o + 4] = rstr[hh];
      f[o + 5] = rair[hh];
      if (o + 6 != F) throw std::runtime_error("handnet feature width mismatch");
    } else {
      if (o + 2 != F) throw std::runtime_error("handnet feature width mismatch");
    }
    hb->c0.push_back(static_cast<uint8_t>(c0));
    hb->c1.push_back(static_cast<uint8_t>(c1));
  }
  hb->phi = run_linears(henc_, std::move(feat), nv, false, 0, thr);
  hb->AB.resize(static_cast<size_t>(nv) * 3 * D8_);
  affine(hb->phi.data(), nv, E8_, 3 * D8_, hAB_.wt.data(), hAB_.wp.data(), hAB_.b.data(), hb->AB.data(), thr);
  // Identical encoder/projection rows occur for physically different hands.
  // Share them by their exact float bits; no rounding or suit assumptions.
  std::unordered_map<std::string, int> unique;
  FVec phi, AB;
  hb->row.reserve(nv);
  for (int k = 0; k < nv; ++k) {
    const float* p = hb->phi.data() + static_cast<size_t>(k) * E8_;
    const float* a = hb->AB.data() + static_cast<size_t>(k) * 3 * D8_;
    std::string key(reinterpret_cast<const char*>(p), E8_ * sizeof(float));
    key.append(reinterpret_cast<const char*>(a), 3 * D8_ * sizeof(float));
    auto inserted = unique.emplace(std::move(key), static_cast<int>(unique.size()));
    hb->row.push_back(inserted.first->second);
    if (inserted.second) {
      phi.insert(phi.end(), p, p + E8_);
      AB.insert(AB.end(), a, a + 3 * D8_);
    }
  }
  hb->phi.swap(phi);
  hb->AB.swap(AB);
  // Valid hands holding each card (ascending compact index).
  hb->cstart.assign(kNumCards + 1, 0);
  for (int k = 0; k < nv; ++k) ++hb->cstart[hb->c0[k] + 1], ++hb->cstart[hb->c1[k] + 1];
  for (int c = 0; c < kNumCards; ++c) hb->cstart[c + 1] += hb->cstart[c];
  hb->clist.resize(2 * static_cast<size_t>(nv));
  std::vector<int> fill(hb->cstart.begin(), hb->cstart.end() - 1);
  for (int k = 0; k < nv; ++k) hb->clist[fill[hb->c0[k]]++] = k, hb->clist[fill[hb->c1[k]]++] = k;
  // Per-card sums visit first-card runs, then second-card indices. Both read
  // the shared projections; no second copy of the projection table is needed.
  hb->runs = true;
  for (int k = 1; k < nv; ++k)
    if (hb->c0[k] < hb->c0[k - 1]) hb->runs = false;
  if (hb->runs) {
    hb->fstart.assign(kNumCards + 1, 0);
    hb->sstart.assign(kNumCards + 1, 0);
    for (int k = 0; k < nv; ++k) ++hb->fstart[hb->c0[k] + 1], ++hb->sstart[hb->c1[k] + 1];
    for (int c = 0; c < kNumCards; ++c) hb->fstart[c + 1] += hb->fstart[c], hb->sstart[c + 1] += hb->sstart[c];
    hb->slist.resize(nv);
    std::vector<int> sf(hb->sstart.begin(), hb->sstart.end() - 1);
    for (int k = 0; k < nv; ++k) hb->slist[sf[hb->c1[k]]++] = k;
  }
  if (feat_ver_ >= 3) {
    hb->canon_bh.assign(ncards_, 0.0f);
    int cnt[4] = {0, 0, 0, 0}, rmask[4] = {0, 0, 0, 0};
    for (int c : board) {
      ++cnt[c & 3];
      rmask[c & 3] |= 1 << (c >> 2);
    }
    int key[4];
    for (int s = 0; s < 4; ++s) key[s] = cnt[s] * 8192 + rmask[s];
    int ord[4] = {0, 1, 2, 3};
    std::sort(ord, ord + 4, [&](int a, int b) { return key[a] > key[b]; });
    for (int k = 0; k < 4; ++k) {
      int msk = rmask[ord[k]];
      while (msk) {
        const int r = __builtin_ctz(msk);
        msk &= msk - 1;
        const int cc = (r << 2) | k;
        if (card_pos_[cc] >= 0) hb->canon_bh[card_pos_[cc]] = 1.0f;
      }
    }
  }
  std::lock_guard<std::mutex> lk(eq_mu_);
  ++hb_builds_;
  // Bounded: a turn board has at most 48 river boards (E1: set_board_cache).
  if (hb_cache_.size() >= (cache_boards_ ? cache_boards_ : 52) && !hb_cache_.count(bm)) hb_cache_.clear();
  auto& slot = hb_cache_[bm];
  if (!slot) slot = hb;
  return slot;
}

ValueMLP::CacheStats ValueMLP::cache_stats() const {
  auto vb = [](const auto& v) { return v.size() * sizeof(v[0]); };
  std::lock_guard<std::mutex> lk(eq_mu_);
  CacheStats s;
  s.hand_boards = hb_cache_.size();
  s.board_caches = eq_cache_.size();
  s.hand_board_builds = hb_builds_;
  s.board_cache_builds = eq_builds_;
  for (const auto& kv : hb_cache_) {
    const HandBoard& h = *kv.second;
    s.bytes += vb(h.pos) + vb(h.c0) + vb(h.c1) + vb(h.cstart) + vb(h.clist) + vb(h.fstart) + vb(h.sstart) +
               vb(h.slist) + vb(h.row) + vb(h.phi) + vb(h.AB);
  }
  for (const auto& kv : eq_cache_) {
    const BoardCache& b = *kv.second;
    std::lock_guard<std::mutex> pl(b.mu);
    s.bytes += vb(b.valid_pos) + vb(b.ids) + vb(b.cidx) + vb(b.board) + (b.W ? b.W->bytes() : 0) + (b.T ? b.T->bytes() : 0);
    for (const auto& p : b.packs)
      s.bytes += vb(p->outk) + vb(p->other) + (p->pack ? p->pack->bytes() : 0) + vb(p->uni[0]) + vb(p->uni[1]);
  }
  return s;
}

// Per-query summaries of one board group: normalized beliefs, card masses,
// the projected blocker-conditioned range sums and the context vector.
void ValueMLP::hn_summaries(HNGroup& g) const {
  const HandBoard& hb = *g.hb;
  const int Q = static_cast<int>(g.rows.size()), Q2 = 2 * Q, nv = hb.nv, D8 = D8_, E8 = E8_;
  const size_t m = m_;
  g.r.resize(static_cast<size_t>(nv) * Q2);
  g.cm.resize(static_cast<size_t>(Q) * 2 * kNumCards);
  g.pc.resize(static_cast<size_t>(Q) * 2 * kNumCards * D8);
  g.zw.resize(static_cast<size_t>(Q) * 7 * D8);
  g.cm64.resize(static_cast<size_t>(Q) * 2 * kNumCards);
  g.tot.resize(static_cast<size_t>(Q) * 2);
  g.flag.resize(static_cast<size_t>(Q) * 2);
  g.sup.resize(static_cast<size_t>(Q) * 2);
  const int CI = 2 * E8 + ncards_ + n_feats_ + ctx_extra_;
  FVec ctx_in(static_cast<size_t>(Q) * CI, 0.0f);
  std::vector<std::array<float, 2>> mean_eq(Q), std_eq(Q);
  const bool compact = g.compact_only && g.outpos != nullptr;
  const int n_ok = static_cast<int>(g.outk.size());
  // Beliefs as probabilities, r[k][q][j] (row k: both players' columns).
  for (int j = 0; j < Q; ++j) {
    const float* row = g.rows[j];
    if (!g.outpos) std::fill(g.outs[j], g.outs[j] + 2 * m, 0.0f);
    for (int q = 0; q < 2; ++q) {
      const float* rn = row + q * m;
      double t4[4] = {0, 0, 0, 0};
      if (compact) {
        const int nv4 = nv & ~3;
        for (int t = 0; t < n_ok; ++t) {
          const int k = g.outk[t];
          t4[k < nv4 ? (k & 3) : 0] += rn[hb.pos[k]];
        }
      } else {
        int k = 0;
        for (; k + 4 <= nv; k += 4)
          for (int u = 0; u < 4; ++u) t4[u] += rn[hb.pos[k + u]];
        for (; k < nv; ++k) t4[0] += rn[hb.pos[k]];
      }
      const double tot = (t4[0] + t4[1]) + (t4[2] + t4[3]);
      const float inv = static_cast<float>(1.0 / std::max(tot, 1e-9));
      g.tot[static_cast<size_t>(j) * 2 + q] = std::max(tot, 1e-9);
      float* r = g.r.data() + static_cast<size_t>(q) * Q + j;
      if (compact) {
        for (int t = 0; t < n_ok; ++t) {
          const int k = g.outk[t];
          r[static_cast<size_t>(k) * Q2] = rn[hb.pos[k]] * inv;
        }
      } else {
        for (int k = 0; k < nv; ++k) r[static_cast<size_t>(k) * Q2] = rn[hb.pos[k]] * inv;
      }
    }
    const float* bh = row + 4 * m;
    if (feat_ver_ >= 3) {
      std::copy(hb.canon_bh.begin(), hb.canon_bh.end(), ctx_in.begin() + static_cast<size_t>(j) * CI + 2 * E8);
      std::copy(bh + ncards_, bh + ncards_ + n_feats_,
                ctx_in.begin() + static_cast<size_t>(j) * CI + 2 * E8 + ncards_);
    } else {
      std::copy(bh, bh + ncards_ + n_feats_, ctx_in.begin() + static_cast<size_t>(j) * CI + 2 * E8);
    }
    if (feat_ver_ >= 4) {
      float* rs = ctx_in.data() + static_cast<size_t>(j) * CI + 2 * E8 + ncards_ + n_feats_;
      const int n_loop = compact ? n_ok : nv;
      for (int q = 0; q < 2; ++q) {
        const float* r = g.r.data() + static_cast<size_t>(q) * Q + j;
        const float* eqq = row + (2 + q) * m;
        double mu = 0.0, e2 = 0.0, p2 = 0.0, nut = 0.0, str = 0.0, mid = 0.0, air = 0.0;
        for (int idx = 0; idx < n_loop; ++idx) {
          const int k = compact ? g.outk[idx] : idx;
          const double p = static_cast<double>(r[static_cast<size_t>(k) * Q2]);
          if (p == 0.0) continue;
          const double ev = static_cast<double>(eqq[hb.pos[k]]);
          mu += p * ev;
          e2 += p * ev * ev;
          p2 += p * p;
          if (ev > 0.80) nut += p;
          if (ev > 0.65) str += p;
          if (ev >= 0.35 && ev <= 0.65) mid += p;
          if (ev < 0.25) air += p;
        }
        const double sd = std::sqrt(std::max(0.0, e2 - mu * mu));
        const double eff_supp = std::log(1.0 / std::max(p2, 1e-9)) / 7.0;
        mean_eq[j][q] = static_cast<float>(mu);
        std_eq[j][q] = static_cast<float>(sd);
        rs[q * 7 + 0] = static_cast<float>(mu);
        rs[q * 7 + 1] = static_cast<float>(sd);
        rs[q * 7 + 2] = static_cast<float>(nut);
        rs[q * 7 + 3] = static_cast<float>(str);
        rs[q * 7 + 4] = static_cast<float>(mid);
        rs[q * 7 + 5] = static_cast<float>(air);
        rs[q * 7 + 6] = static_cast<float>(eff_supp);
      }
    }
  }
  const float* r = g.r.data();
  // dl-speed L1 (2026-10-21): the hands with a nonzero belief of player q in some query of the group (sup[q]) or of
  // either player (sup[2]). Every sum below runs over hands in ascending order with one FMA or add per hand; a hand
  // whose beliefs are all zero adds w * 0, a zero, to an accumulator that is never -0 (it starts at +0 and the beliefs
  // are >= 0), which leaves it unchanged, so skipping those hands gives the same sums bit for bit.
  std::vector<uint8_t> sup[3];  // read by every thread of the parallel sums below (not thread-local)
  for (auto& v : sup) v.assign(nv, 0);
  if (compact) {
    for (int t = 0; t < n_ok; ++t) {
      const int k = g.outk[t];
      const float* rk = r + static_cast<size_t>(k) * Q2;
      for (int q = 0; q < 2; ++q) {
        bool nz = false;
        for (int j = 0; j < Q; ++j) nz |= rk[q * Q + j] != 0.0f;
        sup[q][k] = nz;
      }
      sup[2][k] = sup[0][k] | sup[1][k];
    }
  } else {
    for (int k = 0; k < nv; ++k) {
      const float* rk = r + static_cast<size_t>(k) * Q2;
      for (int q = 0; q < 2; ++q) {
        bool nz = false;
        for (int j = 0; j < Q; ++j) nz |= rk[q * Q + j] != 0.0f;
        sup[q][k] = nz;
      }
      sup[2][k] = sup[0][k] | sup[1][k];
    }
  }
  if (feat_ver_ >= 5) {
    g.rmom.resize(static_cast<size_t>(Q) * nv * 10);
    std::vector<float> glob_mom(static_cast<size_t>(Q) * 10, 0.0f);
    if (!hb.rivers.rivers.empty()) {
      const bool use_cache = (static_cast<int>(g.rmom_reuse.size()) == Q);
      std::vector<int> fresh_j;
      if (use_cache) {
        fresh_j.reserve(Q);
        for (int j = 0; j < Q; ++j) {
          if (g.rmom_reuse[j]) {
            const auto& e = *g.rmom_reuse[j];
            std::copy(e.glob, e.glob + 10, glob_mom.data() + static_cast<size_t>(j) * 10);
            float* dst_j = g.rmom.data() + static_cast<size_t>(j) * nv * 10;
            if (g.outpos) {
              const size_t n_ok = g.outk.size();
              for (size_t i = 0; i < n_ok; ++i) {
                std::copy(e.hand.data() + i * 10, e.hand.data() + i * 10 + 10,
                          dst_j + static_cast<size_t>(g.outk[i]) * 10);
              }
            } else {
              std::copy(e.hand.begin(), e.hand.end(), dst_j);
            }
          } else {
            fresh_j.push_back(j);
          }
        }
      }
      if (!use_cache || static_cast<int>(fresh_j.size()) == Q) {
        std::vector<uint8_t> want_k;
        const uint8_t* want_ptr = nullptr;
        if (g.outpos) {
          want_k.assign(nv, 0);
          for (int k : g.outk) want_k[k] = 1;
          for (int k = 0; k < nv; ++k)
            if (sup[2][k]) want_k[k] = 1;
          want_ptr = want_k.data();
        }
        const int thr = omp_in_parallel() ? 1 : threads_;
        compute_turn_reach_river_moments(hb.rivers, Q, g.r.data(), g.rmom.data(), glob_mom.data(), want_ptr, thr);
        if (use_cache && static_cast<int>(g.rmom_store.size()) == Q) {
          for (int j = 0; j < Q; ++j) {
            if (!g.rmom_store[j]) continue;
            auto& e = *g.rmom_store[j];
            std::copy(glob_mom.data() + static_cast<size_t>(j) * 10,
                      glob_mom.data() + static_cast<size_t>(j) * 10 + 10, e.glob);
            const float* src_j = g.rmom.data() + static_cast<size_t>(j) * nv * 10;
            if (g.outpos) {
              const size_t n_ok = g.outk.size();
              e.hand.resize(n_ok * 10);
              for (size_t i = 0; i < n_ok; ++i) {
                std::copy(src_j + static_cast<size_t>(g.outk[i]) * 10,
                          src_j + static_cast<size_t>(g.outk[i]) * 10 + 10,
                          e.hand.data() + i * 10);
              }
            } else {
              e.hand.assign(src_j, src_j + static_cast<size_t>(nv) * 10);
            }
          }
        }
      } else if (!fresh_j.empty()) {
        const int Qf = static_cast<int>(fresh_j.size());
        std::vector<float> r_f(static_cast<size_t>(nv) * 2 * Qf);
        for (int k = 0; k < nv; ++k) {
          const float* src = g.r.data() + static_cast<size_t>(k) * Q2;
          float* dst = r_f.data() + static_cast<size_t>(k) * 2 * Qf;
          for (int i = 0; i < Qf; ++i) {
            const int j = fresh_j[i];
            dst[i] = src[j];
            dst[Qf + i] = src[Q + j];
          }
        }
        std::vector<float> rmom_f(static_cast<size_t>(Qf) * nv * 10);
        std::vector<float> glob_f(static_cast<size_t>(Qf) * 10, 0.0f);
        std::vector<uint8_t> want_k;
        const uint8_t* want_ptr = nullptr;
        if (g.outpos) {
          want_k.assign(nv, 0);
          for (int k : g.outk) want_k[k] = 1;
          for (int k = 0; k < nv; ++k)
            if (sup[2][k]) want_k[k] = 1;
          want_ptr = want_k.data();
        }
        const int thr = omp_in_parallel() ? 1 : threads_;
        compute_turn_reach_river_moments(hb.rivers, Qf, r_f.data(), rmom_f.data(), glob_f.data(), want_ptr, thr);
        for (int i = 0; i < Qf; ++i) {
          const int j = fresh_j[i];
          const float* src_g = glob_f.data() + static_cast<size_t>(i) * 10;
          std::copy(src_g, src_g + 10, glob_mom.data() + static_cast<size_t>(j) * 10);
          const float* src_m = rmom_f.data() + static_cast<size_t>(i) * nv * 10;
          float* dst_m = g.rmom.data() + static_cast<size_t>(j) * nv * 10;
          if (g.outpos) {
            for (int k : g.outk) {
              std::copy(src_m + static_cast<size_t>(k) * 10, src_m + static_cast<size_t>(k) * 10 + 10,
                        dst_m + static_cast<size_t>(k) * 10);
            }
          } else {
            std::copy(src_m, src_m + static_cast<size_t>(nv) * 10, dst_m);
          }
          if (static_cast<int>(g.rmom_store.size()) == Q && g.rmom_store[j]) {
            auto& e = *g.rmom_store[j];
            std::copy(src_g, src_g + 10, e.glob);
            if (g.outpos) {
              const size_t n_ok = g.outk.size();
              e.hand.resize(n_ok * 10);
              for (size_t oi = 0; oi < n_ok; ++oi) {
                std::copy(src_m + static_cast<size_t>(g.outk[oi]) * 10,
                          src_m + static_cast<size_t>(g.outk[oi]) * 10 + 10,
                          e.hand.data() + oi * 10);
              }
            } else {
              e.hand.assign(src_m, src_m + static_cast<size_t>(nv) * 10);
            }
          }
        }
      }
    } else {
      for (int j = 0; j < Q; ++j) {
        const float* row = g.rows[j];
        for (int q = 0; q < 2; ++q) {
          const float* eqq = row + (2 + q) * m;
          const float* rq = g.r.data() + static_cast<size_t>(q) * Q + j;
          double g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0;
          for (int k = 0; k < nv; ++k) {
            const float ev = eqq[hb.pos[k]];
            float* dst = g.rmom.data() + (static_cast<size_t>(j) * nv + k) * 10 + q * 5;
            dst[0] = 0.0f;
            dst[1] = ev > 0.95f ? 1.0f : 0.0f;
            dst[2] = ev > 0.85f ? 1.0f : 0.0f;
            dst[3] = ev > 0.70f ? 1.0f : 0.0f;
            dst[4] = ev < 0.20f ? 1.0f : 0.0f;
            const double p = static_cast<double>(rq[static_cast<size_t>(k) * Q2]);
            if (p != 0.0) {
              g1 += p * dst[1];
              g2 += p * dst[2];
              g3 += p * dst[3];
              g4 += p * dst[4];
            }
          }
          float* gd = glob_mom.data() + static_cast<size_t>(j) * 10 + q * 5;
          gd[0] = static_cast<float>(g0);
          gd[1] = static_cast<float>(g1);
          gd[2] = static_cast<float>(g2);
          gd[3] = static_cast<float>(g3);
          gd[4] = static_cast<float>(g4);
        }
      }
    }
    for (int j = 0; j < Q; ++j) {
      float* rs5 = ctx_in.data() + static_cast<size_t>(j) * CI + 2 * E8 + ncards_ + n_feats_ + kRangeShapeFeats;
      const float* gd = glob_mom.data() + static_cast<size_t>(j) * 10;
      std::copy(gd, gd + 10, rs5);
    }
  }
  float acc[2 * kMaxGroup];
  if (Q > kMaxGroup) throw std::runtime_error("handnet: too many queries in one board group");
  for (int c = 0; c < kNumCards; ++c) {
    std::fill(acc, acc + Q2, 0.0f);
    for (int kk = hb.cstart[c]; kk < hb.cstart[c + 1]; ++kk) {
      if (!sup[2][hb.clist[kk]]) continue;
      const float* rk = r + static_cast<size_t>(hb.clist[kk]) * Q2;
      for (int i = 0; i < Q2; ++i) acc[i] += rk[i];
    }
    for (int q = 0; q < 2; ++q)
      for (int j = 0; j < Q; ++j)
        g.cm[(static_cast<size_t>(j) * 2 + q) * kNumCards + c] = acc[q * Q + j];
  }
  // Fast-reject float64 cm64 using float32 cm when 1 - m1 - m2 >= blocker_tau_ + 1e-3 (99.9% of queries);
  // otherwise compute exact float64 cm64 for that (j, q) so blocker_direct triggers bit-identically.
  for (int j = 0; j < Q; ++j)
    for (int q = 0; q < 2; ++q) {
      const size_t jq = static_cast<size_t>(j) * 2 + q;
      const float* c32 = g.cm.data() + jq * kNumCards;
      float m1f = 0, m2f = 0;
      for (int c = 0; c < kNumCards; ++c) {
        const float x = c32[c];
        if (x > m1f) m2f = m1f, m1f = x;
        else if (x > m2f) m2f = x;
      }
      bool any = false;
      if (1.0 - static_cast<double>(m1f) - static_cast<double>(m2f) < blocker_tau_ + 1e-3) {
        double* c64 = g.cm64.data() + jq * kNumCards;
        const float* rq = r + static_cast<size_t>(q) * Q + j;
        double m1 = 0, m2 = 0;
        for (int c = 0; c < kNumCards; ++c) {
          double s = 0;
          for (int kk = hb.cstart[c]; kk < hb.cstart[c + 1]; ++kk) {
            const int k = hb.clist[kk];
            if (sup[q][k]) s += rq[static_cast<size_t>(k) * Q2];
          }
          c64[c] = s;
          if (s > m1) m2 = m1, m1 = s;
          else if (s > m2) m2 = s;
        }
        if (1.0 - m1 - m2 < blocker_tau_ + 1e-9) {
          for (int k = 0; k < nv && !any; ++k) {
            const double rqk = sup[q][k] ? static_cast<double>(rq[static_cast<size_t>(k) * Q2]) : 0.0;
            any = 1.0 - c64[hb.c0[k]] - c64[hb.c1[k]] + rqk < blocker_tau_;
          }
        }
      }
      g.flag[jq] = any;
      std::vector<int>& sp = g.sup[jq];
      sp.clear();
      if (any) {
        const float* rn = g.rows[j] + static_cast<size_t>(q) * m;
        if (compact) {
          for (int t = 0; t < n_ok; ++t) {
            const int k = g.outk[t];
            if (rn[hb.pos[k]] > 0.0f) sp.push_back(k);
          }
        } else {
          for (int k = 0; k < nv; ++k)
            if (rn[hb.pos[k]] > 0.0f) sp.push_back(k);
        }
      }
    }
  // The supported hands of a compact range [k0, k1) or of a list, ascending (per-worker thread-local scratch).
  auto filter_range = [&](int q, int k0, int k1) -> const std::vector<int>& {
    thread_local std::vector<int> L;
    L.clear();
    for (int k = k0; k < k1; ++k)
      if (sup[q][k]) L.push_back(k);
    return L;
  };
  auto filter_list = [&](int q, const int* idx, int K) -> const std::vector<int>& {
    thread_local std::vector<int> L;
    L.clear();
    for (int t = 0; t < K; ++t)
      if (sup[q][idx[t]]) L.push_back(idx[t]);
    return L;
  };
  // dl-speed L3 (2026-10-21): the belief-weighted sums are independent outputs: S_0, S_1 and PC_q[c] for 52 cards x 2
  // players. They run as one parallel loop over those 2 + 104 outputs (outside a parallel region and when the group is
  // large enough; serial otherwise). Each output's terms are added in the same order as the serial code's (for PC_q[c]
  // in the runs layout: c's first-card run, then c's second-card list, as the two serial passes did for that output),
  // so every sum is the serial one bit for bit.
  const size_t ldp = 2 * static_cast<size_t>(kNumCards) * D8;
  auto sum_task = [&](int t) {
    if (t < 2) {  // S_q = sum_h r_q(h) phi(h) into the context input
      const int q = t;
      const std::vector<int>& L = filter_range(q, 0, nv);
      gemm_gather(r + q * Q, Q, Q2, L.data(), static_cast<int>(L.size()), hb.phi.data(), E8, E8, ctx_in.data() + q * E8,
                  CI, false, hb.row.data());
      return;
    }
    // PC_q[c] = sum_{h holding c} r_q(h) B_q(h).
    const int q = (t - 2) % 2, c = (t - 2) / 2;
    float* y = g.pc.data() + (static_cast<size_t>(q) * kNumCards + c) * D8;
    if (hb.runs) {
      // Preserve the first-card / second-card accumulation order, including
      // when different hands share the same encoded row.
      const std::vector<int>& L = filter_range(q, hb.fstart[c], hb.fstart[c + 1]);
      if (L.empty()) {
        for (int j = 0; j < Q; ++j) std::fill(y + j * ldp, y + j * ldp + D8, 0.0f);
      } else {
        gemm_gather(r + q * Q, Q, Q2, L.data(), static_cast<int>(L.size()), hb.AB.data() + (1 + q) * D8, 3 * D8, D8,
                    y, ldp, false, hb.row.data());
      }
      const int k0 = hb.sstart[c], K = hb.sstart[c + 1] - k0;
      if (K == 0) return;
      const std::vector<int>& L2 = filter_list(q, hb.slist.data() + k0, K);
      if (L2.empty()) return;
      gemm_gather(r + q * Q, Q, Q2, L2.data(), static_cast<int>(L2.size()), hb.AB.data() + (1 + q) * D8, 3 * D8, D8,
                  y, ldp, true, hb.row.data());
      return;
    }
    const int K = hb.cstart[c + 1] - hb.cstart[c];
    const std::vector<int>& L = filter_list(q, hb.clist.data() + hb.cstart[c], K);
    if (L.empty()) {
      for (int j = 0; j < Q; ++j) std::fill(y + j * ldp, y + j * ldp + D8, 0.0f);
      return;
    }
    gemm_gather(r + q * Q, Q, Q2, L.data(), static_cast<int>(L.size()), hb.AB.data() + (1 + q) * D8, 3 * D8, D8, y,
                ldp, false, hb.row.data());
  };
  const int ntask = 2 + 2 * kNumCards;
  long nsup = 0;  // the hands with a belief in the group: the sums' size
  for (int k = 0; k < nv; ++k) nsup += sup[2][k];
  const bool par = threads_ > 1 && !omp_in_parallel() && static_cast<long>(Q) * nsup >= 4096;
  if (par) {
#pragma omp parallel for schedule(dynamic, 2) num_threads(threads_)
    for (int t = 0; t < ntask; ++t) sum_task(t);
  } else {
    for (int t = 0; t < ntask; ++t) sum_task(t);
  }
  // PS = sum_h r B = (sum_c PC[c]) / 2; store PC[c] - PS / 2, so that
  // PS - PC[a] - PC[b] = -(PC'[a] + PC'[b]).
  float ps[1024];
  if (D8 > 1024) throw std::runtime_error("handnet: decoder too wide");
  for (int j = 0; j < Q; ++j)
    for (int q = 0; q < 2; ++q) {
      float* P = g.pc.data() + (static_cast<size_t>(j) * 2 + q) * kNumCards * D8;
      std::fill(ps, ps + D8, 0.0f);
      for (int c = 0; c < kNumCards; ++c)
        for (int o = 0; o < D8; ++o) ps[o] += P[static_cast<size_t>(c) * D8 + o];
      for (int o = 0; o < D8; ++o) ps[o] *= 0.25f;  // PS / 2
      for (int c = 0; c < kNumCards; ++c)
        for (int o = 0; o < D8; ++o) P[static_cast<size_t>(c) * D8 + o] -= ps[o];
    }
  const FVec gv = run_linears(hctx_, std::move(ctx_in), Q, true, 0, 1);
  FVec zg(static_cast<size_t>(Q) * D8);
  affine(gv.data(), Q, hG_.in, D8, hG_.wt.data(), hG_.wp.data(), hG_.b.data(), zg.data(), 1);
  for (int j = 0; j < Q; ++j) {
    float* zw = g.zw.data() + static_cast<size_t>(j) * 7 * D8;
    std::copy(zg.begin() + static_cast<size_t>(j) * D8, zg.begin() + static_cast<size_t>(j + 1) * D8, zw);
    std::copy(hWs_.begin(), hWs_.begin() + 6 * static_cast<size_t>(D8), zw + D8);
    if (feat_ver_ >= 4) {
      const float a0 = 1.0f / (std_eq[j][0] + 0.05f);
      const float b0 = -mean_eq[j][0] * a0;
      const float a1 = 1.0f / (std_eq[j][1] + 0.05f);
      const float b1 = -mean_eq[j][1] * a1;
      const float* w6 = hWs_.data() + 6 * static_cast<size_t>(D8);
      const float* w7 = hWs_.data() + 7 * static_cast<size_t>(D8);
      for (int o = 0; o < D8; ++o) {
        zw[o] += b0 * w6[o] + b1 * w7[o];
        zw[3 * D8 + o] += a0 * w6[o];
        zw[4 * D8 + o] += a1 * w7[o];
      }
    }
  }
}

namespace {

// First decoder layer pre-activations for ns hands (compact s0..s0+ns-1) of
// one query: z = A + zg + sum_q -im_q (PC'_q[a] + PC'_q[b]) + r_q im_q B_q
// + sum_k s_k Ws_k. AB rows: [A | B0 | B1]; zw: [zg | Ws_0..5]; pc0: the
// query's PC'_0 (PC'_1 follows after 52 rows). DT: compile-time width (0: D).
template <int DT>
void l1_tile(int Drt, int ns, const float* AB, const int* kk, const int* rows, const uint8_t* c0, const uint8_t* c1,
             const float* pc0, const float* zw, const float (*sc)[10], float* zs) {
  const int D = DT ? DT : Drt;
  const size_t P1 = static_cast<size_t>(kNumCards) * D;
  for (int i = 0; i < ns; ++i) {
    const int k = kk[i];
    const float* s = sc[i];
    const __m256 n0 = _mm256_broadcast_ss(s), n1 = _mm256_broadcast_ss(s + 1);
    const __m256 w0 = _mm256_broadcast_ss(s + 2), w1 = _mm256_broadcast_ss(s + 3);
    const __m256 s4 = _mm256_broadcast_ss(s + 4), s5 = _mm256_broadcast_ss(s + 5), s6 = _mm256_broadcast_ss(s + 6),
                 s7 = _mm256_broadcast_ss(s + 7), s8 = _mm256_broadcast_ss(s + 8), s9 = _mm256_broadcast_ss(s + 9);
    const float* h = AB + static_cast<size_t>(rows[k]) * 3 * D;
    const float* pa = pc0 + static_cast<size_t>(c0[k]) * D;
    const float* pb = pc0 + static_cast<size_t>(c1[k]) * D;
    float* z = zs + static_cast<size_t>(i) * D;
#pragma GCC unroll 16
    for (int c = 0; c < D; c += 8) {
      __m256 a = _mm256_add_ps(_mm256_load_ps(h + c), _mm256_load_ps(zw + c));
      __m256 u = _mm256_mul_ps(w0, _mm256_load_ps(h + D + c));
      a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + c), _mm256_load_ps(pb + c)), a);
      u = _mm256_fmadd_ps(w1, _mm256_load_ps(h + 2 * D + c), u);
      a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + c), _mm256_load_ps(pb + P1 + c)), a);
      u = _mm256_fmadd_ps(s4, _mm256_load_ps(zw + D + c), u);
      a = _mm256_fmadd_ps(s5, _mm256_load_ps(zw + 2 * D + c), a);
      u = _mm256_fmadd_ps(s6, _mm256_load_ps(zw + 3 * D + c), u);
      a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + c), a);
      u = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + c), u);
      a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + c), a);
      _mm256_store_ps(z + c, _mm256_add_ps(a, u));
    }
  }
}

// GELU and the 2-output head (weights W2: 2 rows of D) for ns rows of zs.
template <int DT>
void head_tile(int Drt, int ns, const float* zs, const float* W2, float b0, float b1, float* y0, float* y1) {
  const int D = DT ? DT : Drt;
  for (int i = 0; i < ns; ++i) {
    const float* z = zs + static_cast<size_t>(i) * D;
    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
    int c = 0;
    for (; c + 32 <= D; c += 32) {
      __m256 hv[4];
      for (int u = 0; u < 4; ++u) hv[u] = _mm256_load_ps(z + c + 8 * u);
      gelu_n<4>(hv);
      for (int u = 0; u < 4; ++u) {
        o0 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + c + 8 * u), o0);
        o1 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + D + c + 8 * u), o1);
      }
    }
    for (; c < D; c += 8) {
      __m256 hv = _mm256_load_ps(z + c);
      gelu_n<1>(&hv);
      o0 = _mm256_fmadd_ps(hv, _mm256_load_ps(W2 + c), o0);
      o1 = _mm256_fmadd_ps(hv, _mm256_load_ps(W2 + D + c), o1);
    }
    y0[i] = hsum8(o0) + b0;
    y1[i] = hsum8(o1) + b1;
  }
}

}  // namespace

namespace {

// GELU(x W^T + b) for R <= 6 rows of x (row stride ldx), 16 outputs per
// step: 6 x 2 register tile, FMA-bound. wp16: [out/16][in][16].
template <int R>
void dense16_gelu(const float* x, int ldx, int in, int out, const float* wp16, const float* b, float* y, int ldy) {
  for (int jb = 0; jb < out; jb += 16) {
    const float* wb = wp16 + static_cast<size_t>(jb) * in;
    // 1-D accumulator arrays (GCC keeps a 2-D array of vectors in memory).
    __m256 a0[R], a1[R];
    const __m256 b0 = _mm256_load_ps(b + jb), b1 = _mm256_load_ps(b + jb + 8);
    for (int i = 0; i < R; ++i) a0[i] = b0, a1[i] = b1;
    for (int k = 0; k < in; ++k) {
      const __m256 w0 = _mm256_load_ps(wb + static_cast<size_t>(k) * 16);
      const __m256 w1 = _mm256_load_ps(wb + static_cast<size_t>(k) * 16 + 8);
#pragma GCC unroll 6
      for (int i = 0; i < R; ++i) {
        const __m256 xv = _mm256_broadcast_ss(x + static_cast<size_t>(i) * ldx + k);
        a0[i] = _mm256_fmadd_ps(xv, w0, a0[i]);
        a1[i] = _mm256_fmadd_ps(xv, w1, a1[i]);
      }
    }
#pragma GCC unroll 6
    for (int i = 0; i < R; ++i) {
      __m256 v[2] = {a0[i], a1[i]};
      gelu_n<2>(v);
      _mm256_store_ps(y + static_cast<size_t>(i) * ldy + jb, v[0]);
      _mm256_store_ps(y + static_cast<size_t>(i) * ldy + jb + 8, v[1]);
    }
  }
}
// Fused AVX2/FMA first-decoder-layer + GELU + 2-output head in YMM registers (zero zs store/load traffic).
// Bit-for-bit identical arithmetic to l1_tile<DT> followed by head_tile<DT>.
template <int DT>
static void l1_head_fused(int D8, int ns, const float* AB, const int* kk, const int* row, const uint8_t* c0,
                          const uint8_t* c1, const float* pc0, const float* zw, const float sc[][10],
                          const float* W2, float b20, float b21, float* y0, float* y1) {
  const int D = DT ? DT : D8, P1 = kNumCards * D;
  for (int i = 0; i < ns; ++i) {
    const int k = kk[i];
    const float* h = AB + static_cast<size_t>(row[k]) * 3 * D;
    const float* pa = pc0 + static_cast<size_t>(c0[k]) * D;
    const float* pb = pc0 + static_cast<size_t>(c1[k]) * D;
    const __m256 n0 = _mm256_set1_ps(sc[i][0]), n1 = _mm256_set1_ps(sc[i][1]);
    const __m256 s6 = _mm256_set1_ps(sc[i][6]), s7 = _mm256_set1_ps(sc[i][7]);
    const __m256 s8 = _mm256_set1_ps(sc[i][8]), s9 = _mm256_set1_ps(sc[i][9]);
    const bool z01 = (sc[i][2] == 0.0f && sc[i][3] == 0.0f && sc[i][4] == 0.0f && sc[i][5] == 0.0f);
    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
    int c = 0;
    if (z01) {
      for (; c + 32 <= D; c += 32) {
        __m256 hv[4];
        for (int u = 0; u < 4; ++u) {
          const int off = c + 8 * u;
          __m256 a = _mm256_add_ps(_mm256_load_ps(h + off), _mm256_load_ps(zw + off));
          a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + off), _mm256_load_ps(pb + off)), a);
          a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + off), _mm256_load_ps(pb + P1 + off)), a);
          __m256 b = _mm256_mul_ps(s6, _mm256_load_ps(zw + 3 * D + off));
          a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + off), a);
          b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + off), b);
          a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + off), a);
          hv[u] = _mm256_add_ps(a, b);
        }
        gelu_n<4>(hv);
        for (int u = 0; u < 4; ++u) {
          o0 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + c + 8 * u), o0);
          o1 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + D + c + 8 * u), o1);
        }
      }
      for (; c < D; c += 8) {
        __m256 a = _mm256_add_ps(_mm256_load_ps(h + c), _mm256_load_ps(zw + c));
        a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + c), _mm256_load_ps(pb + c)), a);
        a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + c), _mm256_load_ps(pb + P1 + c)), a);
        __m256 b = _mm256_mul_ps(s6, _mm256_load_ps(zw + 3 * D + c));
        a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + c), a);
        b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + c), b);
        a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + c), a);
        __m256 hv[1] = {_mm256_add_ps(a, b)};
        gelu_n<1>(hv);
        o0 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + c), o0);
        o1 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + D + c), o1);
      }
    } else {
      const __m256 w0 = _mm256_set1_ps(sc[i][2]), w1 = _mm256_set1_ps(sc[i][3]);
      const __m256 s4 = _mm256_set1_ps(sc[i][4]), s5 = _mm256_set1_ps(sc[i][5]);
      for (; c + 32 <= D; c += 32) {
        __m256 hv[4];
        for (int u = 0; u < 4; ++u) {
          const int off = c + 8 * u;
          __m256 a = _mm256_add_ps(_mm256_load_ps(h + off), _mm256_load_ps(zw + off));
          __m256 b = _mm256_mul_ps(w0, _mm256_load_ps(h + D + off));
          a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + off), _mm256_load_ps(pb + off)), a);
          b = _mm256_fmadd_ps(w1, _mm256_load_ps(h + 2 * D + off), b);
          a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + off), _mm256_load_ps(pb + P1 + off)), a);
          b = _mm256_fmadd_ps(s4, _mm256_load_ps(zw + D + off), b);
          a = _mm256_fmadd_ps(s5, _mm256_load_ps(zw + 2 * D + off), a);
          b = _mm256_fmadd_ps(s6, _mm256_load_ps(zw + 3 * D + off), b);
          a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + off), a);
          b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + off), b);
          a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + off), a);
          hv[u] = _mm256_add_ps(a, b);
        }
        gelu_n<4>(hv);
        for (int u = 0; u < 4; ++u) {
          o0 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + c + 8 * u), o0);
          o1 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + D + c + 8 * u), o1);
        }
      }
      for (; c < D; c += 8) {
        __m256 a = _mm256_add_ps(_mm256_load_ps(h + c), _mm256_load_ps(zw + c));
        __m256 b = _mm256_mul_ps(w0, _mm256_load_ps(h + D + c));
        a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + c), _mm256_load_ps(pb + c)), a);
        b = _mm256_fmadd_ps(w1, _mm256_load_ps(h + 2 * D + c), b);
        a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + c), _mm256_load_ps(pb + P1 + c)), a);
        b = _mm256_fmadd_ps(s4, _mm256_load_ps(zw + D + c), b);
        a = _mm256_fmadd_ps(s5, _mm256_load_ps(zw + 2 * D + c), a);
        b = _mm256_fmadd_ps(s6, _mm256_load_ps(zw + 3 * D + c), b);
        a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + c), a);
        b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + c), b);
        a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + c), a);
        __m256 hv[1] = {_mm256_add_ps(a, b)};
        gelu_n<1>(hv);
        o0 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + c), o0);
        o1 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + D + c), o1);
      }
    }
    y0[i] = hsum8(o0) + b20;
    y1[i] = hsum8(o1) + b21;
  }
}

// Fused AVX2/FMA first-decoder-layer + feat_ver>=5 10-moment scalars + GELU + 2-output head in YMM registers.
template <int DT>
static void l1_head_fused_v5(int D8, int ns, const float* AB, const int* kk, const int* row, const uint8_t* c0,
                             const uint8_t* c1, const float* pc0, const float* zw, const float sc[][10],
                             const float* rm_j, const float* w_rm, const float* W2, float b20, float b21, float* y0,
                             float* y1) {
  const int D = DT ? DT : D8, P1 = kNumCards * D;
  for (int i = 0; i < ns; ++i) {
    const int k = kk[i];
    const float* h = AB + static_cast<size_t>(row[k]) * 3 * D;
    const float* pa = pc0 + static_cast<size_t>(c0[k]) * D;
    const float* pb = pc0 + static_cast<size_t>(c1[k]) * D;
    const float* rm = rm_j + static_cast<size_t>(k) * 10;
    const __m256 n0 = _mm256_set1_ps(sc[i][0]), n1 = _mm256_set1_ps(sc[i][1]);
    const __m256 s6 = _mm256_set1_ps(sc[i][6]), s7 = _mm256_set1_ps(sc[i][7]);
    const __m256 s8 = _mm256_set1_ps(sc[i][8]), s9 = _mm256_set1_ps(sc[i][9]);
    const bool z01 = (sc[i][2] == 0.0f && sc[i][3] == 0.0f && sc[i][4] == 0.0f && sc[i][5] == 0.0f);
    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
    int c = 0;
    if (z01) {
      for (; c + 32 <= D; c += 32) {
        __m256 hv[4];
        for (int u = 0; u < 4; ++u) {
          const int off = c + 8 * u;
          __m256 a = _mm256_add_ps(_mm256_load_ps(h + off), _mm256_load_ps(zw + off));
          a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + off), _mm256_load_ps(pb + off)), a);
          a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + off), _mm256_load_ps(pb + P1 + off)), a);
          __m256 b = _mm256_mul_ps(s6, _mm256_load_ps(zw + 3 * D + off));
          a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + off), a);
          b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + off), b);
          a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + off), a);
          hv[u] = _mm256_add_ps(a, b);
        }
#pragma GCC unroll 10
        for (int m = 0; m < 10; ++m) {
          const __m256 rk = _mm256_broadcast_ss(rm + m);
          const float* wr = w_rm + m * D + c;
          hv[0] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 0), hv[0]);
          hv[1] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 8), hv[1]);
          hv[2] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 16), hv[2]);
          hv[3] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 24), hv[3]);
        }
        gelu_n<4>(hv);
        for (int u = 0; u < 4; ++u) {
          o0 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + c + 8 * u), o0);
          o1 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + D + c + 8 * u), o1);
        }
      }
      for (; c < D; c += 8) {
        __m256 a = _mm256_add_ps(_mm256_load_ps(h + c), _mm256_load_ps(zw + c));
        a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + c), _mm256_load_ps(pb + c)), a);
        a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + c), _mm256_load_ps(pb + P1 + c)), a);
        __m256 b = _mm256_mul_ps(s6, _mm256_load_ps(zw + 3 * D + c));
        a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + c), a);
        b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + c), b);
        a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + c), a);
        __m256 hv[1] = {_mm256_add_ps(a, b)};
#pragma GCC unroll 10
        for (int m = 0; m < 10; ++m)
          hv[0] = _mm256_fmadd_ps(_mm256_broadcast_ss(rm + m), _mm256_load_ps(w_rm + m * D + c), hv[0]);
        gelu_n<1>(hv);
        o0 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + c), o0);
        o1 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + D + c), o1);
      }
    } else {
      const __m256 w0 = _mm256_set1_ps(sc[i][2]), w1 = _mm256_set1_ps(sc[i][3]);
      const __m256 s4 = _mm256_set1_ps(sc[i][4]), s5 = _mm256_set1_ps(sc[i][5]);
      for (; c + 32 <= D; c += 32) {
        __m256 hv[4];
        for (int u = 0; u < 4; ++u) {
          const int off = c + 8 * u;
          __m256 a = _mm256_add_ps(_mm256_load_ps(h + off), _mm256_load_ps(zw + off));
          __m256 b = _mm256_mul_ps(w0, _mm256_load_ps(h + D + off));
          a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + off), _mm256_load_ps(pb + off)), a);
          b = _mm256_fmadd_ps(w1, _mm256_load_ps(h + 2 * D + off), b);
          a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + off), _mm256_load_ps(pb + P1 + off)), a);
          b = _mm256_fmadd_ps(s4, _mm256_load_ps(zw + D + off), b);
          a = _mm256_fmadd_ps(s5, _mm256_load_ps(zw + 2 * D + off), a);
          b = _mm256_fmadd_ps(s6, _mm256_load_ps(zw + 3 * D + off), b);
          a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + off), a);
          b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + off), b);
          a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + off), a);
          hv[u] = _mm256_add_ps(a, b);
        }
#pragma GCC unroll 10
        for (int m = 0; m < 10; ++m) {
          const __m256 rk = _mm256_broadcast_ss(rm + m);
          const float* wr = w_rm + m * D + c;
          hv[0] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 0), hv[0]);
          hv[1] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 8), hv[1]);
          hv[2] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 16), hv[2]);
          hv[3] = _mm256_fmadd_ps(rk, _mm256_load_ps(wr + 24), hv[3]);
        }
        gelu_n<4>(hv);
        for (int u = 0; u < 4; ++u) {
          o0 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + c + 8 * u), o0);
          o1 = _mm256_fmadd_ps(hv[u], _mm256_load_ps(W2 + D + c + 8 * u), o1);
        }
      }
      for (; c < D; c += 8) {
        __m256 a = _mm256_add_ps(_mm256_load_ps(h + c), _mm256_load_ps(zw + c));
        __m256 b = _mm256_mul_ps(w0, _mm256_load_ps(h + D + c));
        a = _mm256_fmadd_ps(n0, _mm256_add_ps(_mm256_load_ps(pa + c), _mm256_load_ps(pb + c)), a);
        b = _mm256_fmadd_ps(w1, _mm256_load_ps(h + 2 * D + c), b);
        a = _mm256_fmadd_ps(n1, _mm256_add_ps(_mm256_load_ps(pa + P1 + c), _mm256_load_ps(pb + P1 + c)), a);
        b = _mm256_fmadd_ps(s4, _mm256_load_ps(zw + D + c), b);
        a = _mm256_fmadd_ps(s5, _mm256_load_ps(zw + 2 * D + c), a);
        b = _mm256_fmadd_ps(s6, _mm256_load_ps(zw + 3 * D + c), b);
        a = _mm256_fmadd_ps(s7, _mm256_load_ps(zw + 4 * D + c), a);
        b = _mm256_fmadd_ps(s8, _mm256_load_ps(zw + 5 * D + c), b);
        a = _mm256_fmadd_ps(s9, _mm256_load_ps(zw + 6 * D + c), a);
        __m256 hv[1] = {_mm256_add_ps(a, b)};
#pragma GCC unroll 10
        for (int m = 0; m < 10; ++m)
          hv[0] = _mm256_fmadd_ps(_mm256_broadcast_ss(rm + m), _mm256_load_ps(w_rm + m * D + c), hv[0]);
        gelu_n<1>(hv);
        o0 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + c), o0);
        o1 = _mm256_fmadd_ps(hv[0], _mm256_load_ps(W2 + D + c), o1);
      }
    }
    y0[i] = hsum8(o0) + b20;
    y1[i] = hsum8(o1) + b21;
  }
}

using Dense16Fn = void (*)(const float*, int, int, int, const float*, const float*, float*, int);
const Dense16Fn kDense16[7] = {nullptr, dense16_gelu<1>, dense16_gelu<2>, dense16_gelu<3>,
                               dense16_gelu<4>, dense16_gelu<5>, dense16_gelu<6>};

}  // namespace

// Decoder for compact hands [k0, k1) of a board group, all its queries, in
// tiles of 12 hands: per-hand scalars, the first layer's pre-activations
// (independent 8-lane blocks, so the FMA chains overlap), then GELU, the
// hidden layers and the 2-output head.
void ValueMLP::hn_chunk(const HNGroup& g, int t0, int t1) const {
  const HandBoard& hb = *g.hb;
  const int* ok = g.outpos ? g.outk.data() : nullptr;  // dl-speed L1: output hands only (positions t in outk)
  const int Q = static_cast<int>(g.rows.size()), D8 = D8_;
  const size_t m = m_;
  constexpr int HS = 12, NS = 10;
  const bool fused = hdec_.empty();
  int maxw = D8;
  for (const Layer& L : hdec_) maxw = std::max(maxw, L.out);
  thread_local FVec zs_tl, ys_tl;
  zs_tl.resize(static_cast<size_t>(HS) * maxw);
  ys_tl.resize(static_cast<size_t>(HS) * maxw);
  float* const zs = zs_tl.data();
  float* const ys = ys_tl.data();
  alignas(32) float sc[HS][NS];
  float y0[HS], y1[HS];
  const float* W2 = hout_.w.data();
  const int W2in = hout_.in;
  const float b20 = hout_.b[0], b21 = hout_.b[1];
  const float* AB = hb.AB.data();
  // The exact definition below kBlockerDirectTau (net.h): the flagged hands' summaries, added after l1_tile.
  thread_local FVec cx_tl;
  thread_local FVecD nx_tl;
  cx_tl.resize(static_cast<size_t>(HS) * 2 * D8);
  nx_tl.resize(D8);
  int fl[HS];  // per tile row: bit q set when player q's summary is the direct one
  for (int j = 0; j < Q; ++j) {
    const float* row = g.rows[j];
    const float *rn0 = row, *rn1 = row + m, *eq0 = row + 2 * m, *eq1 = row + 3 * m;
    const float* cm0 = g.cm.data() + static_cast<size_t>(j) * 2 * kNumCards;
    const float* cm1 = cm0 + kNumCards;
    const float* pc0 = g.pc.data() + static_cast<size_t>(j) * 2 * kNumCards * D8;
    const float* zw = g.zw.data() + static_cast<size_t>(j) * 7 * D8;
    const float* r0v = g.r.data() + j;
    const float* r1v = g.r.data() + Q + j;
    const double* c640 = g.cm64.data() + static_cast<size_t>(j) * 2 * kNumCards;
    const double tot[2] = {g.tot[static_cast<size_t>(j) * 2], g.tot[static_cast<size_t>(j) * 2 + 1]};
    const bool qflag[2] = {g.flag[static_cast<size_t>(j) * 2] != 0, g.flag[static_cast<size_t>(j) * 2 + 1] != 0};
    const bool jflag = qflag[0] || qflag[1];
    float* out = g.outs[j];
    for (int s0 = t0; s0 < t1; s0 += HS) {
      const int ns = std::min(HS, t1 - s0);
      int kk[HS];  // the tile's compact hand indices
      for (int i = 0; i < ns; ++i) kk[i] = ok ? ok[s0 + i] : s0 + i;
      bool tile_flag = false;
      for (int i = 0; i < ns; ++i) {
        const int k = kk[i], p = hb.pos[k], a = hb.c0[k], b = hb.c1[k];
        const float r0 = r0v[static_cast<size_t>(k) * 2 * Q], r1 = r1v[static_cast<size_t>(k) * 2 * Q];
        const float m0 = std::max(1.0f - cm0[a] - cm0[b] + r0, 1e-9f);
        const float m1 = std::max(1.0f - cm1[a] - cm1[b] + r1, 1e-9f);
        const float im0 = 1.0f / m0, im1 = 1.0f / m1;
        float* s = sc[i];
        s[0] = -im0, s[1] = -im1, s[2] = r0 * im0, s[3] = r1 * im1;
        s[4] = rn0[p], s[5] = rn1[p], s[6] = eq0[p], s[7] = eq1[p], s[8] = m1, s[9] = m0;
        fl[i] = 0;
        if (!jflag) continue;
        for (int q = 0; q < 2; ++q) {
          if (!qflag[q]) continue;
          const double* c64 = c640 + q * kNumCards;
          const float* rq = q ? rn1 : rn0;
          const double M64 = 1.0 - c64[a] - c64[b] + static_cast<double>(q ? r1 : r0);
          if (!(M64 < blocker_tau_)) continue;
          // Direct float64 sums over the hands of q's range disjoint from h: M = sum r, N = sum r B_q.
          double M = 0;
          double* nx = nx_tl.data();
          std::fill(nx, nx + D8, 0.0);
          for (const int kk : g.sup[static_cast<size_t>(j) * 2 + q]) {
            const int a2 = hb.c0[kk], b2 = hb.c1[kk];
            if (a2 == a || a2 == b || b2 == a || b2 == b) continue;
            const float x = rq[hb.pos[kk]];
            const double w = x / tot[q];
            M += w;
            const float* Bq = AB + static_cast<size_t>(hb.row[kk]) * 3 * D8 + (1 + q) * D8;
            for (int o = 0; o < D8; ++o) nx[o] += w * Bq[o];
          }
          const double Mc = std::max(M, 1e-9);
          float* cx = cx_tl.data() + (static_cast<size_t>(i) * 2 + q) * D8;
          for (int o = 0; o < D8; ++o) cx[o] = static_cast<float>(nx[o] / Mc);
          s[q] = 0.0f, s[2 + q] = 0.0f;  // no inclusion-exclusion term for q at h
          s[9 - q] = static_cast<float>(Mc);
          fl[i] |= 1 << q;
          tile_flag = true;
          g_blocker_direct.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if (fused && !tile_flag && feat_ver_ < 5) {
        if (D8 == 64) l1_head_fused<64>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, W2, b20, b21, y0, y1);
        else if (D8 == 96) l1_head_fused<96>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, W2, b20, b21, y0, y1);
        else if (D8 == 128) l1_head_fused<128>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, W2, b20, b21, y0, y1);
        else if (D8 == 160) l1_head_fused<160>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, W2, b20, b21, y0, y1);
        else l1_head_fused<0>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, W2, b20, b21, y0, y1);
      } else if (fused && !tile_flag && feat_ver_ >= 5) {
        const float* rm_j = g.rmom.data() + static_cast<size_t>(j) * hb.nv * 10;
        const float* w_rm = hWs_.data() + 8 * static_cast<size_t>(D8);
        if (D8 == 64) l1_head_fused_v5<64>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, rm_j, w_rm, W2, b20, b21, y0, y1);
        else if (D8 == 96) l1_head_fused_v5<96>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, rm_j, w_rm, W2, b20, b21, y0, y1);
        else if (D8 == 128) l1_head_fused_v5<128>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, rm_j, w_rm, W2, b20, b21, y0, y1);
        else if (D8 == 160) l1_head_fused_v5<160>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, rm_j, w_rm, W2, b20, b21, y0, y1);
        else l1_head_fused_v5<0>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, rm_j, w_rm, W2, b20, b21, y0, y1);
      } else {
        if (D8 == 64) l1_tile<64>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, zs);
        else if (D8 == 96) l1_tile<96>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, zs);
        else if (D8 == 128) l1_tile<128>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, zs);
        else if (D8 == 160) l1_tile<160>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, zs);
        else l1_tile<0>(D8, ns, AB, kk, hb.row.data(), hb.c0.data(), hb.c1.data(), pc0, zw, sc, zs);
        if (feat_ver_ >= 5) {
          const float* rm_j = g.rmom.data() + static_cast<size_t>(j) * hb.nv * 10;
          const float* w_rm = hWs_.data() + 8 * static_cast<size_t>(D8);
          for (int i = 0; i < ns; ++i) {
            const float* rm = rm_j + static_cast<size_t>(kk[i]) * 10;
            float* z = zs + static_cast<size_t>(i) * D8;
            const __m256 r0 = _mm256_broadcast_ss(rm + 0), r1 = _mm256_broadcast_ss(rm + 1);
            const __m256 r2 = _mm256_broadcast_ss(rm + 2), r3 = _mm256_broadcast_ss(rm + 3);
            const __m256 r4 = _mm256_broadcast_ss(rm + 4), r5 = _mm256_broadcast_ss(rm + 5);
            const __m256 r6 = _mm256_broadcast_ss(rm + 6), r7 = _mm256_broadcast_ss(rm + 7);
            const __m256 r8 = _mm256_broadcast_ss(rm + 8), r9 = _mm256_broadcast_ss(rm + 9);
            for (int c = 0; c < D8; c += 8) {
              __m256 a = _mm256_load_ps(z + c);
              __m256 b = _mm256_mul_ps(r0, _mm256_load_ps(w_rm + 0 * D8 + c));
              a = _mm256_fmadd_ps(r1, _mm256_load_ps(w_rm + 1 * D8 + c), a);
              b = _mm256_fmadd_ps(r2, _mm256_load_ps(w_rm + 2 * D8 + c), b);
              a = _mm256_fmadd_ps(r3, _mm256_load_ps(w_rm + 3 * D8 + c), a);
              b = _mm256_fmadd_ps(r4, _mm256_load_ps(w_rm + 4 * D8 + c), b);
              a = _mm256_fmadd_ps(r5, _mm256_load_ps(w_rm + 5 * D8 + c), a);
              b = _mm256_fmadd_ps(r6, _mm256_load_ps(w_rm + 6 * D8 + c), b);
              a = _mm256_fmadd_ps(r7, _mm256_load_ps(w_rm + 7 * D8 + c), a);
              b = _mm256_fmadd_ps(r8, _mm256_load_ps(w_rm + 8 * D8 + c), b);
              a = _mm256_fmadd_ps(r9, _mm256_load_ps(w_rm + 9 * D8 + c), a);
              _mm256_store_ps(z + c, _mm256_add_ps(a, b));
            }
          }
        }
        if (tile_flag)
          for (int i = 0; i < ns; ++i)
            for (int q = 0; q < 2; ++q) {
              if (!(fl[i] >> q & 1)) continue;
              const float* cx = cx_tl.data() + (static_cast<size_t>(i) * 2 + q) * D8;
              float* z = zs + static_cast<size_t>(i) * D8;
              for (int o = 0; o < D8; ++o) z[o] += cx[o];
            }
        if (fused) {
          if (D8 == 64) head_tile<64>(D8, ns, zs, W2, b20, b21, y0, y1);
          else if (D8 == 96) head_tile<96>(D8, ns, zs, W2, b20, b21, y0, y1);
          else if (D8 == 128) head_tile<128>(D8, ns, zs, W2, b20, b21, y0, y1);
          else if (D8 == 160) head_tile<160>(D8, ns, zs, W2, b20, b21, y0, y1);
          else head_tile<0>(D8, ns, zs, W2, b20, b21, y0, y1);
        } else {
          gelu_inplace(zs, static_cast<size_t>(ns) * D8);
          float* xa = zs;
          float* ya = ys;
          for (const Layer& L : hdec_) {
            if (!L.wp16.empty()) {
              for (int r0 = 0; r0 < ns; r0 += 6) {
                const int R = std::min(6, ns - r0);
                kDense16[R](xa + static_cast<size_t>(r0) * L.in, L.in, L.in, L.out, L.wp16.data(), L.b.data(),
                            ya + static_cast<size_t>(r0) * L.out, L.out);
              }
            } else {
              for (int jb = 0; jb < L.out; jb += 8) kTilesRm[ns](xa, L.in, L.out, L.wp.data(), L.b.data(), ya, 0, jb);
              gelu_inplace(ya, static_cast<size_t>(ns) * L.out);
            }
            std::swap(xa, ya);
          }
          for (int i = 0; i < ns; ++i) {
            const float* x = xa + static_cast<size_t>(i) * W2in;
            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
            for (int c = 0; c < W2in; c += 8) {
              const __m256 v = _mm256_load_ps(x + c);
              o0 = _mm256_fmadd_ps(v, _mm256_load_ps(W2 + c), o0);
              o1 = _mm256_fmadd_ps(v, _mm256_load_ps(W2 + W2in + c), o1);
            }
            y0[i] = hsum8(o0) + b20;
            y1[i] = hsum8(o1) + b21;
          }
        }
      }
      for (int i = 0; i < ns; ++i) {
        const int p = hb.pos[kk[i]];
        out[p] = y0[i];
        out[m + p] = y1[i];
      }
    }
  }
}

void ValueMLP::run_handnet(std::vector<HNGroup>& G, const std::function<void(int)>& prep,
                           const std::function<void(int)>& post, bool per_group) const {
  if (!handnet_) throw std::runtime_error("run_handnet needs a handnet");
  const int ng = static_cast<int>(G.size());
  int T = omp_in_parallel() ? 1 : threads_;
  // With core places, the shallow decoder/pooling path saturates a core's
  // load ports and cache without a second hardware thread. Keep one worker
  // per place for many-board jobs. Respect other placement schemes and
  // caller thread limits; deeper decoders keep their existing parallelism.
  // "Core places" is recognised as every place holding at most two processors
  // (OMP_PLACES=cores on 2-way SMT, as nlhe_node sets it); a custom placement
  // with such places also matches.
  const int places = omp_get_num_places();
  if ((per_group || ng >= 2 * T) && hdec_.empty() && D8_ <= 64 && places > 0 && places < T) {
    bool cores = true;
    for (int p = 0; p < places; ++p) cores &= omp_get_place_num_procs(p) <= 2;
    if (cores) T = places;
  }
  // Decoder chunks of <= 96 hands: their [A | B0 | B1] rows stay in L2 while
  // all of the group's queries pass over them.
  constexpr int kChunk = 96;
  std::vector<std::array<double, 4>> phase(ng);
  auto prepare = [&](int g) {
    const double t0 = now_s();
    if (prep) prep(g);
    const double t1 = now_s();
    phase[g][0] = t1 - t0;
    if (G[g].rows.empty()) return;
    G[g].hb = hand_board(G[g].board);
    G[g].outk.clear();
    if (G[g].outpos) {  // dl-speed L1: the compact indices of the output hands valid on the board (ascending)
      const std::vector<int>& op = *G[g].outpos;
      const std::vector<int>& pos = G[g].hb->pos;
      size_t t = 0;
      for (int k = 0; k < G[g].hb->nv; ++k) {
        while (t < op.size() && op[t] < pos[k]) ++t;
        if (t < op.size() && op[t] == pos[k]) G[g].outk.push_back(k);
      }
    }
    hn_summaries(G[g]);
    phase[g][1] = now_s() - t1;
  };
  // The decoder's hands of group g: its output hands (outpos), else every valid hand.
  auto nout = [&](int g) { return G[g].outpos ? static_cast<int>(G[g].outk.size()) : G[g].hb->nv; };
  auto collect = [&] {
    for (const auto& p : phase) {
      for (int k = 0; k < 3; ++k) g_prof[k] += p[k];
      g_prof[5] += p[3];
    }
  };
  if (per_group || ng >= 2 * T) {
    // Many boards (river averaging): one task per board, so the board's data
    // is reused from cache between its summaries and its decoder.
    parallel_for(ng, T, [&](int g) {
      thread_local HNGroup scratch;
      // Summaries die after post: keep their allocation/cache footprint per
      // worker, not per river. Restore even if prep or post throws.
      struct Buffers {
        HNGroup& group;
        HNGroup& scratch;
        void swap() {
          group.r.swap(scratch.r);
          group.cm.swap(scratch.cm);
          group.pc.swap(scratch.pc);
          group.zw.swap(scratch.zw);
          group.cm64.swap(scratch.cm64);
          group.tot.swap(scratch.tot);
          group.flag.swap(scratch.flag);
          group.sup.swap(scratch.sup);
          group.rmom.swap(scratch.rmom);
        }
        Buffers(HNGroup& g, HNGroup& s) : group(g), scratch(s) { swap(); }
        ~Buffers() { swap(); }
      } buffers(G[g], scratch);
      prepare(g);
      const double t0 = now_s();
      if (!G[g].rows.empty())
        for (int k0 = 0, K = nout(g); k0 < K; k0 += kChunk) hn_chunk(G[g], k0, std::min(K, k0 + kChunk));
      const double t1 = now_s();
      if (post) post(g);
      phase[g][2] = t1 - t0;
      phase[g][3] = now_s() - t1;
    });
    collect();
    return;
  }
  // Few boards: summaries per board, then the decoder over (board, hand chunk) tasks.
  parallel_for(ng, T, prepare);
  long hands_total = 0;
  for (int g = 0; g < ng; ++g)
    if (!G[g].rows.empty()) hands_total += nout(g);
  long ch = (hands_total + 6L * T - 1) / (6L * T);
  ch = std::min<long>(kChunk, std::max(24L, (ch + 11) / 12 * 12));
  std::vector<std::array<int, 3>> tasks;
  for (int g = 0; g < ng; ++g) {
    if (G[g].rows.empty()) continue;
    const int K = nout(g);
    for (int k0 = 0; k0 < K; k0 += static_cast<int>(ch))
      tasks.push_back({g, k0, static_cast<int>(std::min<long>(K, k0 + ch))});
  }
  std::vector<double> chunk_times(tasks.size());
  parallel_for(static_cast<int>(tasks.size()), T, [&](int t) {
    const double t0 = now_s();
    hn_chunk(G[tasks[t][0]], tasks[t][1], tasks[t][2]);
    chunk_times[t] = now_s() - t0;
  });
  for (double t : chunk_times) g_prof[2] += t;
  if (post) parallel_for(ng, T, [&](int g) {
    const double t0 = now_s();
    post(g);
    phase[g][3] = now_s() - t0;
  });
  collect();
}

NetLeaf::NetLeaf(const ValueMLP& net, std::vector<int> ids) : net_(net), ids_(std::move(ids)), npos_(kNumHands, -1) {
  for (int i = 0; i < net_.m(); ++i) npos_[net_.hands()[i]] = i;
  for (int h : ids_) {
    if (npos_[h] < 0) throw std::runtime_error("value net does not cover the game's hands (deck mismatch)");
    outpos_.push_back(npos_[h]);
  }
  std::sort(outpos_.begin(), outpos_.end());
  outpos_.erase(std::unique(outpos_.begin(), outpos_.end()), outpos_.end());
  if (const char* e = std::getenv("NLHE_RMOM_REFRESH")) {
    const int v = std::atoi(e);
    rmom_refresh_ = v > 1 ? v : 1;
  }
}

void NetLeaf::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  ++calls_;
  const double t0 = now_s();
  const int B = static_cast<int>(items.size()), m = net_.m(), D = net_.input_dim();
  const int n = static_cast<int>(ids_.size()), T = net_.threads();
  x_.resize(static_cast<size_t>(B) * D);
  y_.resize(static_cast<size_t>(B) * 2 * m);
  // engine-net change 3: flop and turn boards' rows are built from the solver-local reaches (build_rows_local, the
  // same rows bit for bit); only river boards' items (equity tables in 1326 layout) are scattered.
  bool any_river = false;
  for (int b = 0; b < B; ++b)
    if (items[b].board.size() == 5) {
      any_river = true;
      break;
    }
  if (any_river) {
    r1326_.resize(static_cast<size_t>(B) * 2 * kNumHands);
    for (int b = 0; b < B; ++b) {  // (cheap: serial, no thread wake-up)
      if (items[b].board.size() != 5) continue;
      float* r = r1326_.data() + static_cast<size_t>(b) * 2 * kNumHands;
      std::fill(r, r + 2 * kNumHands, 0.0f);
      for (int h = 0; h < n; ++h) {
        r[ids_[h]] = items[b].reach[0][h];
        r[kNumHands + ids_[h]] = items[b].reach[1][h];
      }
    }
  }
  // Items grouped by board mask (O(1) comparison; cached per-turn-board valid_h table).
  if (tb_cache_.size() >= 128) tb_cache_.clear();
  std::vector<std::vector<int>> members;
  std::vector<uint64_t> g_bm;
  std::vector<const TurnBoardEntry*> g_tbe;
  std::vector<ValueMLP::HNGroup> G;
  const auto& H = hands();
  for (int b = 0; b < B; ++b) {
    const uint64_t bm = card_mask(items[b].board);
    size_t g = 0;
    while (g < G.size() && (g_bm[g] != bm || members[g].size() >= static_cast<size_t>(group_cap_))) ++g;
    if (g == G.size()) {
      G.emplace_back();
      G.back().board = items[b].board;
      g_bm.push_back(bm);
      auto it = tb_cache_.find(bm);
      if (it == tb_cache_.end()) {
        TurnBoardEntry e;
        e.valid_h.reserve(n);
        for (int h = 0; h < n; ++h) {
          const auto& hc = H.cards[ids_[h]];
          if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
          e.valid_h.push_back({h, npos_[ids_[h]], static_cast<uint8_t>(hc[0]), static_cast<uint8_t>(hc[1])});
        }
        it = tb_cache_.emplace(bm, std::move(e)).first;
      }
      g_tbe.push_back(&it->second);
      members.emplace_back();
    }
    members[g].push_back(b);
    G[g].rows.push_back(x_.data() + static_cast<size_t>(b) * D);
    G[g].outs.push_back(y_.data() + static_cast<size_t>(b) * 2 * m);
  }
  // dl-speed L1: the HandNet runs on the solver's hands only (the values below read no other hand). The forward-pass
  // nets (non-HandNet) and the set_output_fn path keep every hand.
  const bool sub = net_.is_handnet() && !out_fn_;
  for (auto& grp : G) grp.outpos = sub ? &outpos_ : nullptr;
  // Optional outer-iteration reach-moment caching per (turn_board, node) for feat_ver >= 5.
  if (rmom_refresh_ > 1 && net_.feat_ver() >= 5 && sub) {
    if (rmom_cache_.size() >= 32768) rmom_cache_.clear();
    for (size_t g = 0; g < G.size(); ++g) {
      if (G[g].board.size() != 4) continue;
      const int Q = static_cast<int>(members[g].size());
      G[g].rmom_reuse.assign(Q, nullptr);
      G[g].rmom_store.assign(Q, nullptr);
      for (int j = 0; j < Q; ++j) {
        const LeafItem& it = items[members[g][j]];
        const RmomKey key{g_bm[g], it.node};
        auto& entry = rmom_cache_[key];
        if (entry.last_call == calls_) continue;  // duplicate (bm, node) in same call: compute fresh, don't race
        entry.last_call = calls_;
        if (!entry.hand.empty() && entry.age < rmom_refresh_) {
          G[g].rmom_reuse[j] = &entry;
          ++entry.age;
        } else {
          G[g].rmom_store[j] = &entry;
          entry.age = 1;
        }
      }
    }
  }
  auto prep = [&](int g) {
    const std::vector<int>& mb = members[g];
    const int Q = static_cast<int>(mb.size());
    std::vector<int> pots(Q);
    std::vector<std::array<int, 2>> st(Q);
    std::vector<const float*> a(Q), c(Q);
    std::vector<float*> rows(Q);
    const bool local = G[g].board.size() != 5;
    for (int j = 0; j < Q; ++j) {
      const LeafItem& it = items[mb[j]];
      pots[j] = it.pot;
      st[j] = {it.stack[0], it.stack[1]};
      if (local) {
        a[j] = it.reach[0];
        c[j] = it.reach[1];
      } else {
        a[j] = r1326_.data() + static_cast<size_t>(mb[j]) * 2 * kNumHands;
        c[j] = a[j] + kNumHands;
      }
      rows[j] = x_.data() + static_cast<size_t>(mb[j]) * D;
    }
    if (local)
      net_.build_rows_local(G[g].board, Q, pots.data(), reinterpret_cast<const int(*)[2]>(st.data()), a.data(),
                            c.data(), ids_.data(), n, rows.data(), sub ? &outpos_ : nullptr,
                            sub ? &G[g].compact_only : nullptr);
    else
      net_.build_rows(G[g].board, Q, pots.data(), reinterpret_cast<const int(*)[2]>(st.data()), a.data(), c.data(),
                      rows.data(), sub ? &outpos_ : nullptr);
  };
  const bool eqn = net_.equity();
  const int zs_mode = []() {
    const char* e = std::getenv("NLHE_ZS_MODE");
    return e ? std::atoi(e) : 0;
  }();
  auto post_item = [&](int b, const std::vector<ValidHand>& vh) {
    v0[b].assign(n, 0.0f);
    v1[b].assign(n, 0.0f);
    float* vo0 = v0[b].data();
    float* vo1 = v1[b].data();
    const float* yb = y_.data() + static_cast<size_t>(b) * 2 * m;
    const float* xb = x_.data() + static_cast<size_t>(b) * D;
    const float pot_f = static_cast<float>(items[b].pot);
    const int nv_h = static_cast<int>(vh.size());
    for (int i = 0; i < nv_h; ++i) {
      const auto& vh_i = vh[i];
      const int p = vh_i.p;
      const float a = eqn ? xb[2 * m + p] : 0.0f, c = eqn ? xb[3 * m + p] : 0.0f;
      vo0[vh_i.h] = (yb[p] + a) * pot_f;
      vo1[vh_i.h] = (yb[m + p] + c) * pot_f;
    }
    const int mode = (zs_mode > 0 && items[b].board.size() == 4) ? zs_mode : (zero_sum_ ? 1 : 0);
    if (mode == 2) {
      for (int i = 0; i < nv_h; ++i) {
        const int h = vh[i].h;
        if (vo0[h] < 0.0f) vo0[h] = 0.0f;
        if (vo1[h] < 0.0f) vo1[h] = 0.0f;
      }
    } else if (mode > 0) {
      thread_local std::vector<double> eff0, eff1;
      if (static_cast<int>(eff0.size()) < nv_h) {
        eff0.resize(nv_h);
        eff1.resize(nv_h);
      }
      const float* r0_in = items[b].reach[0];
      const float* r1_in = items[b].reach[1];
      double raw_tot0 = 0, raw_tot1 = 0;
      for (int h = 0; h < n; ++h) {
        raw_tot0 += r0_in[h];
        raw_tot1 += r1_in[h];
      }
      double tot0 = 0, tot1 = 0;
      double cs0[kNumCards] = {0}, cs1[kNumCards] = {0};
      const bool fb0 = !(raw_tot0 > 0), fb1 = !(raw_tot1 > 0);
      for (int i = 0; i < nv_h; ++i) {
        const auto& vh_i = vh[i];
        const double e0 = fb0 ? 1.0 : static_cast<double>(r0_in[vh_i.h]);
        const double e1 = fb1 ? 1.0 : static_cast<double>(r1_in[vh_i.h]);
        eff0[i] = e0;
        eff1[i] = e1;
        tot0 += e0;
        tot1 += e1;
        cs0[vh_i.c0] += e0;
        cs0[vh_i.c1] += e0;
        cs1[vh_i.c0] += e1;
        cs1[vh_i.c1] += e1;
      }
      if (mode == 3) {
        double z = 0, sum = 0;
        for (int i = 0; i < nv_h; ++i) {
          const auto& vh_i = vh[i];
          const int h = vh_i.h;
          const double e0 = eff0[i], e1 = eff1[i];
          const double m1 = tot1 - cs1[vh_i.c0] - cs1[vh_i.c1] + e1;
          const double m0 = tot0 - cs0[vh_i.c0] - cs0[vh_i.c1] + e0;
          z += e0 * m1;
          float u0 = vo0[h];
          float u1 = vo1[h];
          if (u0 < 0.0f) { u0 = 0.0f; vo0[h] = 0.0f; }
          if (u1 < 0.0f) { u1 = 0.0f; vo1[h] = 0.0f; }
          sum += e0 * m1 * u0 + e1 * m0 * u1;
        }
        if (z > 0) {
          const double P = static_cast<double>(items[b].pot);
          const double mean_s = sum / z;
          if (mean_s > 1e-9) {
            const float sc = static_cast<float>(P / mean_s);
            for (int i = 0; i < nv_h; ++i) {
              const int h = vh[i].h;
              vo0[h] *= sc;
              vo1[h] *= sc;
            }
          }
        }
      } else {
        double z = 0;
        for (int i = 0; i < nv_h; ++i) {
          const auto& vh_i = vh[i];
          const double m1 = tot1 - cs1[vh_i.c0] - cs1[vh_i.c1] + eff1[i];
          z += eff0[i] * m1;
        }
        if (z > 0) {
          const double P = static_cast<double>(items[b].pot);
          if (mode == 1) {
            double sum = 0;
            for (int i = 0; i < nv_h; ++i) {
              const auto& vh_i = vh[i];
              const double m1 = tot1 - cs1[vh_i.c0] - cs1[vh_i.c1] + eff1[i];
              const double m0 = tot0 - cs0[vh_i.c0] - cs0[vh_i.c1] + eff0[i];
              sum += eff0[i] * m1 * vo0[vh_i.h] + eff1[i] * m0 * vo1[vh_i.h];
            }
            const float shift = static_cast<float>((sum / z - P) / 2.0);
            for (int h = 0; h < n; ++h) {
              vo0[h] -= shift;
              vo1[h] -= shift;
            }
          } else if (mode == 4) {
            double s0 = 0, s1 = 0, w0sq = 0, w1sq = 0;
            const double invz = 1.0 / z;
            for (int i = 0; i < nv_h; ++i) {
              const auto& vh_i = vh[i];
              const int h = vh_i.h;
              if (vo0[h] < 0.0f) vo0[h] = 0.0f;
              if (vo1[h] < 0.0f) vo1[h] = 0.0f;
              const double m1 = tot1 - cs1[vh_i.c0] - cs1[vh_i.c1] + eff1[i];
              const double m0 = tot0 - cs0[vh_i.c0] - cs0[vh_i.c1] + eff0[i];
              const double w0 = eff0[i] * m1 * invz;
              const double w1 = eff1[i] * m0 * invz;
              s0 += w0 * vo0[h];
              s1 += w1 * vo1[h];
              w0sq += w0 * w0;
              w1sq += w1 * w1;
            }
            const double n0 = 1.0 / std::max(w0sq, 1e-12);
            const double n1 = 1.0 / std::max(w1sq, 1e-12);
            const double a0 = n0 / (n0 + n1);
            const double err = (s0 + s1) - P;
            const float sc0 = s0 > 1e-9 ? static_cast<float>(std::max(0.0, (s0 - a0 * err) / s0)) : 1.0f;
            const float sc1 = s1 > 1e-9 ? static_cast<float>(std::max(0.0, (s1 - (1.0 - a0) * err) / s1)) : 1.0f;
            for (int i = 0; i < nv_h; ++i) {
              const int h = vh[i].h;
              vo0[h] *= sc0;
              vo1[h] *= sc1;
            }
          } else if (mode == 5) {
            double lo = 1e30, hi = -1e30;
            for (int i = 0; i < nv_h; ++i) {
              const int h = vh[i].h;
              lo = std::min(lo, static_cast<double>(std::min(vo0[h], vo1[h])));
              hi = std::max(hi, static_cast<double>(std::max(vo0[h], vo1[h])));
            }
            lo -= 2.0 * P;
            const double invz = 1.0 / z;
            for (int it = 0; it < 28; ++it) {
              const double mid = 0.5 * (lo + hi);
              double s = 0;
              for (int i = 0; i < nv_h; ++i) {
                const auto& vh_i = vh[i];
                const double d0 = vo0[vh_i.h] - mid, d1 = vo1[vh_i.h] - mid;
                if (d0 > 0) s += eff0[i] * (tot1 - cs1[vh_i.c0] - cs1[vh_i.c1] + eff1[i]) * d0;
                if (d1 > 0) s += eff1[i] * (tot0 - cs0[vh_i.c0] - cs0[vh_i.c1] + eff0[i]) * d1;
              }
              if (s * invz > P) lo = mid;
              else hi = mid;
            }
            const float lam = static_cast<float>(0.5 * (lo + hi));
            for (int i = 0; i < nv_h; ++i) {
              const int h = vh[i].h;
              vo0[h] = std::max(0.0f, vo0[h] - lam);
              vo1[h] = std::max(0.0f, vo1[h] - lam);
            }
          } else if (mode == 6) {
            double sum = 0;
            for (int i = 0; i < nv_h; ++i) {
              const auto& vh_i = vh[i];
              const int h = vh_i.h;
              if (vo0[h] < 0.0f) vo0[h] = 0.0f;
              if (vo1[h] < 0.0f) vo1[h] = 0.0f;
              const double m1 = tot1 - cs1[vh_i.c0] - cs1[vh_i.c1] + eff1[i];
              const double m0 = tot0 - cs0[vh_i.c0] - cs0[vh_i.c1] + eff0[i];
              sum += eff0[i] * m1 * vo0[h] + eff1[i] * m0 * vo1[h];
            }
            const double mean_s = sum / z;
            if (mean_s > 1e-9) {
              const float sc = static_cast<float>(0.5 + 0.5 * (P / mean_s));
              for (int i = 0; i < nv_h; ++i) {
                const int h = vh[i].h;
                vo0[h] *= sc;
                vo1[h] *= sc;
              }
            }
          }
        }
      }
    }
  };
  auto post_group = [&](int g) {
    const auto& mb = members[g];
    const auto& vh = g_tbe[g]->valid_h;
    for (int b : mb) post_item(b, vh);
  };
  const double t1 = now_s();
  if (out_fn_) {  // tests and toys (set_output_fn): the rows as the net would see them, the outputs from out_fn_
    parallel_for(static_cast<int>(G.size()), T, prep);
    out_fn_(items, x_.data(), D, y_.data());
    parallel_for(static_cast<int>(G.size()), T, post_group);
  } else if (net_.is_handnet()) {
    net_.run_handnet(G, prep, post_group);
  } else {
    parallel_for(static_cast<int>(G.size()), T, prep);
    net_.forward(x_.data(), B, y_.data());
    parallel_for(static_cast<int>(G.size()), T, post_group);
  }
  // r4 stability trace (research only; off unless NLHE_LEAF_TRACE is set: the values are not changed): one JSON line
  // per leaf item per call: the reach masses, the zero-sum residual (sum_q E_q[v_q] - pot) / pot at the item's
  // beliefs, each player's belief-weighted mean value / pot and the largest |v| / pot.
  if (const char* tp = std::getenv("NLHE_LEAF_TRACE")) {
    FILE* tf = std::fopen(tp, "a");
    if (tf) {
      const auto& H = hands();
      for (int b = 0; b < B; ++b) {
        const uint64_t bm = card_mask(items[b].board);
        double tot[2] = {0, 0}, cs[2][kNumCards] = {{0}, {0}};
        for (int q = 0; q < 2; ++q)
          for (int h = 0; h < n; ++h) {
            const auto& hc = H.cards[ids_[h]];
            if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
            const double r = items[b].reach[q][h];
            tot[q] += r;
            cs[q][hc[0]] += r;
            cs[q][hc[1]] += r;
          }
        double z = 0, s0 = 0, s1 = 0, mx = 0;
        for (int h = 0; h < n; ++h) {
          const auto& hc = H.cards[ids_[h]];
          if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
          const double r0 = items[b].reach[0][h], r1 = items[b].reach[1][h];
          const double c1 = tot[1] - cs[1][hc[0]] - cs[1][hc[1]] + r1, c0 = tot[0] - cs[0][hc[0]] - cs[0][hc[1]] + r0;
          z += r0 * c1;
          s0 += r0 * c1 * v0[b][h];
          s1 += r1 * c0 * v1[b][h];
          mx = std::max(mx, std::max(std::fabs(static_cast<double>(v0[b][h])), std::fabs(static_cast<double>(v1[b][h]))));
        }
        const double P = items[b].pot;
        std::fprintf(tf, "{\"call\": %lld, \"node\": %d, \"pot\": %d, \"r0\": %.6g, \"r1\": %.6g, \"zs\": %.6g, \"m0\": %.6g, \"m1\": %.6g, \"max\": %.6g}\n",
                     static_cast<long long>(calls_), items[b].node, items[b].pot, tot[0], tot[1],
                     z > 0 ? ((s0 + s1) / z - P) / P : 0.0, z > 0 ? s0 / z / P : 0.0, z > 0 ? s1 / z / P : 0.0, mx / P);
      }
      std::fclose(tf);
    }
  }
  g_prof[3] += now_s() - t1;
  g_prof[4] += now_s() - t0;
}

RiverAvgLeaf::RiverAvgLeaf(const ValueMLP& river_net, std::vector<int> ids, uint64_t deck)
    : net_(river_net), ids_(std::move(ids)), npos_(kNumHands, -1), deck_(deck) {
  for (int i = 0; i < net_.m(); ++i) npos_[net_.hands()[i]] = i;
  for (int h : ids_) {
    if (npos_[h] < 0) throw std::runtime_error("value net does not cover the game's hands (deck mismatch)");
    pos_.push_back(npos_[h]);
  }
  outpos_ = pos_;
  std::sort(outpos_.begin(), outpos_.end());
  outpos_.erase(std::unique(outpos_.begin(), outpos_.end()), outpos_.end());
}

void RiverAvgLeaf::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  ++calls_;
  const double t0 = now_s();
  const int L = static_cast<int>(items.size()), n = static_cast<int>(ids_.size());
  const int m = net_.m(), D = net_.input_dim(), T = net_.threads();
  const auto& H = hands();
  // Leaf reaches in the 1326 layout (shared by all river cards: the net's
  // inputs ignore hands that conflict with the river board).
  r1326_.resize(static_cast<size_t>(L) * 2 * kNumHands);
  for (int i = 0; i < L; ++i) {  // (cheap: serial, no thread wake-up)
    float* r = r1326_.data() + static_cast<size_t>(i) * 2 * kNumHands;
    std::fill(r, r + 2 * kNumHands, 0.0f);
    for (int h = 0; h < n; ++h) {
      r[ids_[h]] = items[i].reach[0][h];
      r[kNumHands + ids_[h]] = items[i].reach[1][h];
    }
  }
  // Leaves grouped by board; one net group per (leaf group, river card).
  std::vector<std::vector<int>> lgroups;
  std::vector<int> lg_of(L), jj_of(L);
  for (int i = 0; i < L; ++i) {
    size_t g = 0;
    while (g < lgroups.size() &&
           (items[lgroups[g][0]].board != items[i].board || lgroups[g].size() >= ValueMLP::kMaxGroup))
      ++g;
    if (g == lgroups.size()) lgroups.emplace_back();
    jj_of[i] = static_cast<int>(lgroups[g].size());
    lgroups[g].push_back(i);
    lg_of[i] = static_cast<int>(g);
  }
  std::vector<int> g_lg, g_card, g_q0;                       // per net group
  std::vector<std::vector<int>> lg_groups(lgroups.size());  // net groups of each leaf group
  int nq = 0;
  for (size_t lg = 0; lg < lgroups.size(); ++lg) {
    const uint64_t bm = card_mask(items[lgroups[lg][0]].board);
    std::vector<int> cand;
    for (int c = 0; c < kNumCards; ++c)
      if ((deck_ >> c & 1) && !(bm >> c & 1)) cand.push_back(c);
    if (sample_k_ > 0 && sample_k_ < static_cast<int>(cand.size())) {
      std::mt19937_64 prng(sample_seed_ ^ (bm * 0x9E3779B97F4A7C15ull));
      std::shuffle(cand.begin(), cand.end(), prng);
      const int nc = static_cast<int>(cand.size());
      const int start = static_cast<int>(((calls_ - 1) * sample_k_) % nc);
      std::vector<int> pick;
      for (int k = 0; k < sample_k_; ++k) pick.push_back(cand[(start + k) % nc]);
      std::sort(pick.begin(), pick.end());
      cand.swap(pick);
    }
    for (int c : cand) {
      lg_groups[lg].push_back(static_cast<int>(g_lg.size()));
      g_lg.push_back(static_cast<int>(lg));
      g_card.push_back(c);
      g_q0.push_back(nq);
      nq += static_cast<int>(lgroups[lg].size());
    }
  }
  const int ng = static_cast<int>(g_lg.size());
  // Per (river query, player): the solver hands' values (chips), valid hands only.
  vals_.resize(static_cast<size_t>(nq) * 2 * n);
  groups_.resize(ng);
  for (int g = 0; g < ng; ++g) {
    groups_[g].board = items[lgroups[g_lg[g]][0]].board;
    groups_[g].board.push_back(g_card[g]);
    // dl-speed L2: the HandNet runs on the solver's hands only (post reads no other hand; dl-speed L1's mechanism).
    groups_[g].outpos = net_.is_handnet() ? &outpos_ : nullptr;
  }
  const bool handnet = net_.is_handnet();
  if (!handnet) {
    // Batched forward pass over all river queries (rows kept for the whole call).
    x_.resize(static_cast<size_t>(nq) * D);
    y_.resize(static_cast<size_t>(nq) * 2 * m);
  }
  auto prep = [&](int g) {
    const std::vector<int>& mb = lgroups[g_lg[g]];
    const int Q = static_cast<int>(mb.size());
    ValueMLP::HNGroup& G = groups_[g];
    G.rows.resize(Q);
    G.outs.resize(Q);
    std::vector<float*> rows(Q);
    if (handnet) {
      // Task-local rows and outputs (consumed by post in the same task).
      thread_local FVec rbuf, obuf;
      rbuf.resize(static_cast<size_t>(Q) * D);
      obuf.resize(static_cast<size_t>(Q) * 2 * m);
      for (int j = 0; j < Q; ++j) {
        rows[j] = rbuf.data() + static_cast<size_t>(j) * D;
        G.outs[j] = obuf.data() + static_cast<size_t>(j) * 2 * m;
      }
    } else {
      for (int j = 0; j < Q; ++j) {
        rows[j] = x_.data() + static_cast<size_t>(g_q0[g] + j) * D;
        G.outs[j] = y_.data() + static_cast<size_t>(g_q0[g] + j) * 2 * m;
      }
    }
    std::vector<int> pots(Q);
    std::vector<std::array<int, 2>> st(Q);
    std::vector<const float*> a(Q), c(Q);
    for (int j = 0; j < Q; ++j) {
      G.rows[j] = rows[j];
      pots[j] = items[mb[j]].pot;
      st[j] = {items[mb[j]].stack[0], items[mb[j]].stack[1]};
      a[j] = r1326_.data() + static_cast<size_t>(mb[j]) * 2 * kNumHands;
      c[j] = a[j] + kNumHands;
    }
    net_.build_rows(G.board, Q, pots.data(), reinterpret_cast<const int(*)[2]>(st.data()), a.data(), c.data(),
                    rows.data(), handnet ? &outpos_ : nullptr);
  };
  const bool eqn = net_.equity();
  auto post = [&](int g) {
    // v = (net output + check-down equity) * pot, in the solver's hand order
    // (hands holding the river card are masked in the averaging).
    const ValueMLP::HNGroup& G = groups_[g];
    const std::vector<int>& mb = lgroups[g_lg[g]];
    const int* pos = pos_.data();
    for (size_t j = 0; j < mb.size(); ++j) {
      const float pot = static_cast<float>(items[mb[j]].pot);
      for (int q = 0; q < 2; ++q) {
        const float* y = G.outs[j] + static_cast<size_t>(q) * m;
        const float* e = G.rows[j] + static_cast<size_t>(2 + q) * m;
        float* v = vals_.data() + (static_cast<size_t>(g_q0[g] + j) * 2 + q) * n;
        if (eqn)
          for (int h = 0; h < n; ++h) v[h] = (y[pos[h]] + e[pos[h]]) * pot;
        else
          for (int h = 0; h < n; ++h) v[h] = y[pos[h]] * pot;
      }
    }
  };
  if (handnet) {
    net_.run_handnet(groups_, prep, post, true);
  } else {
    parallel_for(ng, T, prep);
    net_.forward(x_.data(), nq, y_.data());
    parallel_for(ng, T, post);
  }
  const double t1 = now_s();
  // Card-removal-weighted average per leaf, player and hand range.
  for (int i = 0; i < L; ++i) {
    v0[i].assign(n, 0.0f);
    v1[i].assign(n, 0.0f);
  }
  constexpr int kParts = 4;
  parallel_for(2 * L * kParts, T, [&](int task) {
    const int part = task % kParts, i = task / kParts / 2, q = task / kParts % 2;
    const int h0 = n * part / kParts, h1 = n * (part + 1) / kParts;
    const uint64_t bm = card_mask(items[i].board);
    const int lg = lg_of[i], jj = jj_of[i];
    // Opponent reach over board-valid hands (uniform fallback when empty).
    std::vector<double> ro(n, 0.0);
    double tot = 0;
    for (int h = 0; h < n; ++h) {
      const auto& hc = H.cards[ids_[h]];
      if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
      ro[h] = items[i].reach[1 - q][h];
      tot += ro[h];
    }
    if (tot <= 0)
      for (int h = 0; h < n; ++h) {
        const auto& hc = H.cards[ids_[h]];
        ro[h] = ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) ? 0.0 : 1.0;
      }
    // Compatible opponent mass for (h, river c) by inclusion-exclusion over the
    // leaf's card sums: tsum - CS[c] - CS[a] + ro{a,c} - CS[b] + ro{b,c} + ro[h];
    // exact zeros are detected with the same count of positive-reach hands.
    double tsum = 0, CS[kNumCards] = {0};
    int NT = 0, NC[kNumCards] = {0};
    std::vector<double> rp(kNumCards * kNumCards, 0.0);
    std::vector<uint8_t> np(kNumCards * kNumCards, 0);
    for (int h = 0; h < n; ++h) {
      if (!(ro[h] > 0)) continue;
      const int a = H.cards[ids_[h]][0], b = H.cards[ids_[h]][1];
      tsum += ro[h];
      CS[a] += ro[h];
      CS[b] += ro[h];
      ++NT, ++NC[a], ++NC[b];
      rp[a * kNumCards + b] = rp[b * kNumCards + a] = ro[h];
      np[a * kNumCards + b] = np[b * kNumCards + a] = 1;
    }
    // Vectorized over river slots r (4 per step): per slot the card-pair terms
    // are rows rps[x][r] = ro{x, c_r}; padded slots get a negative weight.
    const std::vector<int>& gl = lg_groups[lg];
    const int R = static_cast<int>(gl.size()), R4 = (R + 3) / 4 * 4;
    thread_local FVecD tcr, ncr, crv, rps, nps;
    thread_local FVec vt;
    tcr.assign(R4, -1.0);
    ncr.assign(R4, 0.0);
    crv.assign(R4, -1.0);
    rps.assign(static_cast<size_t>(kNumCards) * R4, 0.0);
    nps.assign(static_cast<size_t>(kNumCards) * R4, 0.0);
    for (int r = 0; r < R; ++r) {
      const int c = g_card[gl[r]];
      tcr[r] = tsum - CS[c];
      ncr[r] = NT - NC[c];
      crv[r] = c;
      for (int x = 0; x < kNumCards; ++x) {
        rps[static_cast<size_t>(x) * R4 + r] = rp[x * kNumCards + c];
        nps[static_cast<size_t>(x) * R4 + r] = np[x * kNumCards + c];
      }
    }
    // Values transposed to [hand][slot].
    const int nh = h1 - h0;
    vt.assign(static_cast<size_t>(nh) * R4, 0.0f);
    for (int r = 0; r < R; ++r) {
      const float* v = vals_.data() + (static_cast<size_t>(g_q0[gl[r]] + jj) * 2 + q) * n + h0;
      for (int u = 0; u < nh; ++u) vt[static_cast<size_t>(u) * R4 + r] = v[u];
    }
    std::vector<float>& out = q == 0 ? v0[i] : v1[i];
    const __m256d zero = _mm256_setzero_pd(), half = _mm256_set1_pd(0.5);
    for (int u = 0; u < nh; ++u) {
      const int h = h0 + u;
      const auto& hc = H.cards[ids_[h]];
      if ((bm >> hc[0] & 1) || (bm >> hc[1] & 1)) continue;
      const int a = hc[0], b = hc[1];
      const __m256d w0 = _mm256_set1_pd(ro[h] - CS[a] - CS[b]);
      const __m256d n0 = _mm256_set1_pd((ro[h] > 0) - NC[a] - NC[b]);
      const __m256d av = _mm256_set1_pd(a), bv = _mm256_set1_pd(b);
      const double *ra = rps.data() + static_cast<size_t>(a) * R4, *rb = rps.data() + static_cast<size_t>(b) * R4;
      const double *na = nps.data() + static_cast<size_t>(a) * R4, *nb = nps.data() + static_cast<size_t>(b) * R4;
      const float* vu = vt.data() + static_cast<size_t>(u) * R4;
      __m256d sn = zero, sd = zero;
      for (int r = 0; r < R4; r += 4) {
        const __m256d w = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_load_pd(tcr.data() + r), w0),
                                                      _mm256_load_pd(ra + r)),
                                        _mm256_load_pd(rb + r));
        const __m256d cn = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_load_pd(ncr.data() + r), n0),
                                                       _mm256_load_pd(na + r)),
                                         _mm256_load_pd(nb + r));
        const __m256d cr = _mm256_load_pd(crv.data() + r);
        const __m256d use = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(cr, av, _CMP_NEQ_OQ), _mm256_cmp_pd(cr, bv, _CMP_NEQ_OQ)),
            _mm256_and_pd(_mm256_cmp_pd(cn, half, _CMP_GT_OQ), _mm256_cmp_pd(w, zero, _CMP_GT_OQ)));
        const __m256d wu = _mm256_and_pd(use, w);
        sn = _mm256_fmadd_pd(wu, _mm256_cvtps_pd(_mm_load_ps(vu + r)), sn);
        sd = _mm256_add_pd(sd, wu);
      }
      alignas(32) double tn[4], td[4];
      _mm256_store_pd(tn, sn);
      _mm256_store_pd(td, sd);
      const double num = (tn[0] + tn[1]) + (tn[2] + tn[3]), den = (td[0] + td[1]) + (td[2] + td[3]);
      if (den > 0) out[h] = static_cast<float>(num / den);
    }
  });
  g_prof[3] += now_s() - t1;
  g_prof[4] += now_s() - t0;
}

}  // namespace nlhe
