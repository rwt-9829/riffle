#include "bucket_river_leaf.h"

#include <omp.h>
#if defined(__AVX2__) || defined(__aarch64__) || defined(__arm64__)
#include "simd.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace nlhe {
namespace {

inline int env_int(const char* name, int def) {
  if (const char* s = std::getenv(name); s && *s) return std::atoi(s);
  return def;
}

inline float env_float(const char* name, float def) {
  if (const char* s = std::getenv(name); s && *s) return static_cast<float>(std::atof(s));
  return def;
}

inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Dot product of 56 floats (52 cards + 4 zero-padded lanes) with AVX2 FMA.
inline float dot56(const float* __restrict a, const float* __restrict b) {
#if defined(__AVX2__) || defined(__aarch64__) || defined(__arm64__)
  __m256 s0 = _mm256_mul_ps(_mm256_load_ps(a + 0), _mm256_load_ps(b + 0));
  __m256 s1 = _mm256_mul_ps(_mm256_load_ps(a + 8), _mm256_load_ps(b + 8));
  s0 = _mm256_fmadd_ps(_mm256_load_ps(a + 16), _mm256_load_ps(b + 16), s0);
  s1 = _mm256_fmadd_ps(_mm256_load_ps(a + 24), _mm256_load_ps(b + 24), s1);
  s0 = _mm256_fmadd_ps(_mm256_load_ps(a + 32), _mm256_load_ps(b + 32), s0);
  s1 = _mm256_fmadd_ps(_mm256_load_ps(a + 40), _mm256_load_ps(b + 40), s1);
  s0 = _mm256_fmadd_ps(_mm256_load_ps(a + 48), _mm256_load_ps(b + 48), s0);
  s0 = _mm256_add_ps(s0, s1);
  __m128 lo = _mm256_castps256_ps128(s0);
  __m128 hi = _mm256_extractf128_ps(s0, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(lo);
  lo = _mm_add_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, lo);
  return _mm_cvtss_f32(_mm_add_ss(lo, shuf));
#else
  float s = 0.0f;
  for (int c = 0; c < kNumCards; ++c) s += a[c] * b[c];
  return s;
#endif
}

#if defined(__AVX2__) || defined(__aarch64__) || defined(__arm64__)
template <int K>
inline bool all_zero_avx2(const float* __restrict x) {
  const __m256 veps = _mm256_set1_ps(1e-18f);
  __m256 mx = _mm256_load_ps(x);
  for (int k = 1; k < K; ++k) mx = _mm256_max_ps(mx, _mm256_load_ps(x + 8 * k));
  return _mm256_movemask_ps(_mm256_cmp_ps(mx, veps, _CMP_GT_OQ)) == 0;
}

template <int K>
inline void matvec_scaled_avx2(const float* __restrict M_col, const float* __restrict x,
                               float* __restrict out, int Bopp, float scale) {
  constexpr int S = 8 * K;
  __m256 m[K];
  for (int k = 0; k < K; ++k) m[k] = _mm256_setzero_ps();
  for (int j = 0; j < Bopp; ++j) {
    const __m256 vx = _mm256_set1_ps(x[j]);
    const float* mc = M_col + j * S;
    for (int k = 0; k < K; ++k) m[k] = _mm256_fmadd_ps(vx, _mm256_load_ps(mc + 8 * k), m[k]);
  }
  const __m256 vsc = _mm256_set1_ps(scale);
  for (int k = 0; k < K; ++k) _mm256_store_ps(out + 8 * k, _mm256_mul_ps(vsc, m[k]));
}

template <int K>
inline void matvec_showdown_avx2(const float* __restrict W_col, const float* __restrict M_col,
                                 const float* __restrict x, float* __restrict out,
                                 int Bopp, float pot, float added) {
  constexpr int S = 8 * K;
  const __m256 vpot = _mm256_set1_ps(pot);
  const __m256 vadd = _mm256_set1_ps(added);
  if constexpr (K <= 4) {
    __m256 w[K], m[K];
    for (int k = 0; k < K; ++k) {
      w[k] = _mm256_setzero_ps();
      m[k] = _mm256_setzero_ps();
    }
    for (int j = 0; j < Bopp; ++j) {
      const __m256 vx = _mm256_set1_ps(x[j]);
      const float* wc = W_col + j * S;
      const float* mc = M_col + j * S;
      for (int k = 0; k < K; ++k) {
        w[k] = _mm256_fmadd_ps(vx, _mm256_load_ps(wc + 8 * k), w[k]);
        m[k] = _mm256_fmadd_ps(vx, _mm256_load_ps(mc + 8 * k), m[k]);
      }
    }
    for (int k = 0; k < K; ++k) {
      _mm256_store_ps(out + 8 * k, _mm256_fnmadd_ps(vadd, m[k], _mm256_mul_ps(vpot, w[k])));
    }
  } else {
    // Two 4-register passes (<= 9 YMM live) to avoid register spills for K=5..8 (B=33..64).
    constexpr int K0 = 4;
    constexpr int K1 = K - 4;
    {
      __m256 w[K0], m[K0];
      for (int k = 0; k < K0; ++k) {
        w[k] = _mm256_setzero_ps();
        m[k] = _mm256_setzero_ps();
      }
      for (int j = 0; j < Bopp; ++j) {
        const __m256 vx = _mm256_set1_ps(x[j]);
        const float* wc = W_col + j * S;
        const float* mc = M_col + j * S;
        for (int k = 0; k < K0; ++k) {
          w[k] = _mm256_fmadd_ps(vx, _mm256_load_ps(wc + 8 * k), w[k]);
          m[k] = _mm256_fmadd_ps(vx, _mm256_load_ps(mc + 8 * k), m[k]);
        }
      }
      for (int k = 0; k < K0; ++k) {
        _mm256_store_ps(out + 8 * k, _mm256_fnmadd_ps(vadd, m[k], _mm256_mul_ps(vpot, w[k])));
      }
    }
    {
      __m256 w[K1], m[K1];
      for (int k = 0; k < K1; ++k) {
        w[k] = _mm256_setzero_ps();
        m[k] = _mm256_setzero_ps();
      }
      for (int j = 0; j < Bopp; ++j) {
        const __m256 vx = _mm256_set1_ps(x[j]);
        const float* wc = W_col + j * S + 32;
        const float* mc = M_col + j * S + 32;
        for (int k = 0; k < K1; ++k) {
          w[k] = _mm256_fmadd_ps(vx, _mm256_load_ps(wc + 8 * k), w[k]);
          m[k] = _mm256_fmadd_ps(vx, _mm256_load_ps(mc + 8 * k), m[k]);
        }
      }
      for (int k = 0; k < K1; ++k) {
        _mm256_store_ps(out + 32 + 8 * k, _mm256_fnmadd_ps(vadd, m[k], _mm256_mul_ps(vpot, w[k])));
      }
    }
  }
}

template <int K, bool UsePCFR>
inline void compute_strat_avx2(const float* __restrict reg, const float* __restrict lr,
                               int slot_off, int na, float* __restrict strat) {
  constexpr int S = 8 * K;
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 veps = _mm256_set1_ps(1e-18f);
  const __m256 vone = _mm256_set1_ps(1.0f);
  const __m256 vinv_na = _mm256_set1_ps(1.0f / static_cast<float>(na));
  __m256 sum[K];
  for (int k = 0; k < K; ++k) sum[k] = vzero;
  for (int a = 0; a < na; ++a) {
    const size_t off = static_cast<size_t>(slot_off + a) * S;
    float* dst = strat + a * S;
    for (int k = 0; k < K; ++k) {
      __m256 v = _mm256_loadu_ps(reg + off + 8 * k);
      if constexpr (UsePCFR) v = _mm256_add_ps(v, _mm256_loadu_ps(lr + off + 8 * k));
      v = _mm256_max_ps(v, vzero);
      _mm256_store_ps(dst + 8 * k, v);
      sum[k] = _mm256_add_ps(sum[k], v);
    }
  }
  __m256 inv[K], mask[K];
  for (int k = 0; k < K; ++k) {
    mask[k] = _mm256_cmp_ps(sum[k], veps, _CMP_GT_OQ);
    inv[k] = _mm256_div_ps(vone, _mm256_blendv_ps(vone, sum[k], mask[k]));
  }
  for (int a = 0; a < na; ++a) {
    float* dst = strat + a * S;
    for (int k = 0; k < K; ++k) {
      __m256 v = _mm256_mul_ps(_mm256_load_ps(dst + 8 * k), inv[k]);
      _mm256_store_ps(dst + 8 * k, _mm256_blendv_ps(vinv_na, v, mask[k]));
    }
  }
}
#endif

// Row-major matrix-vector multiply: out[i] = scale * sum_j mat[i*cols + j] * x[j]
inline void matvec_scaled(const float* __restrict mat, const float* __restrict x, float* __restrict out,
                          int rows, int cols, float scale) {
  for (int i = 0; i < rows; ++i) {
    const float* row = mat + i * cols;
    float s = 0.0f;
    for (int j = 0; j < cols; ++j) s += row[j] * x[j];
    out[i] = scale * s;
  }
}

// Showdown matvec: out[i] = pot * (W_mat @ x)[i] - added * (M_mat @ x)[i]
inline void matvec_showdown(const float* __restrict W_mat, const float* __restrict M_mat,
                            const float* __restrict x, float* __restrict out,
                            int rows, int cols, float pot, float added) {
  for (int i = 0; i < rows; ++i) {
    const float* wr = W_mat + i * cols;
    const float* mr = M_mat + i * cols;
    float sw = 0.0f, sm = 0.0f;
    for (int j = 0; j < cols; ++j) {
      const float xj = x[j];
      sw += wr[j] * xj;
      sm += mr[j] * xj;
    }
    out[i] = pot * sw - added * sm;
  }
}

inline bool all_zero(const float* x, int n) {
  for (int i = 0; i < n; ++i)
    if (x[i] > 1e-18f) return false;
  return true;
}

}  // namespace

BucketRiverConfig BucketRiverConfig::from_env(int default_threads) {
  BucketRiverConfig c;
  c.buckets = std::clamp(env_int("NLHE_RIVER_BUCKETS", 24), 4, 64);
  c.kr = std::clamp(env_int("NLHE_RIVER_KR", 4), 1, 48);
  c.iters = std::max(1, env_int("NLHE_RIVER_ITERS", 32));
  c.warm_cache = env_int("NLHE_RIVER_WARM_CACHE", 0);
  c.warm_share = std::clamp(env_int("NLHE_RIVER_WARM_SHARE", 0), 0, 3);
  c.warm_iters = std::max(0, env_int("NLHE_RIVER_WARM_ITERS", 0));
  if (c.warm_iters > 0) c.warm_cache = 1;
  c.warm_decay = std::clamp(env_float("NLHE_RIVER_WARM_DECAY", 0.85f), 0.0f, 1.0f);
  c.warm_mb = std::max(1, env_int("NLHE_RIVER_WARM_MB", 192));
  c.warm_t_cap = std::max(1, env_int("NLHE_RIVER_WARM_T_CAP", 256));
  c.rr_cursor = env_int("NLHE_RIVER_RR_CURSOR", 0);
  c.exact_active = env_int("NLHE_RIVER_EXACT_ACTIVE", 1);
  c.zr_unif = std::clamp(env_float("NLHE_RIVER_ZR_UNIF", 0.0f), 0.0f, 0.9f);
  c.b_spr_slope = std::max(0.0f, env_float("NLHE_RIVER_B_SPR_SLOPE", 0.0f));
  c.b_max = std::clamp(env_int("NLHE_RIVER_B_MAX", 24), 4, 64);
  c.t_spr_slope = std::max(0.0f, env_float("NLHE_RIVER_T_SPR_SLOPE", 0.0f));
  c.t_max = std::max(1, env_int("NLHE_RIVER_T_MAX", 128));
  c.top_reach_k = std::max(0, env_int("NLHE_RIVER_TOP_REACH_K", 0));
  c.top_b = std::clamp(env_int("NLHE_RIVER_TOP_B", 24), 4, 64);
  c.top_tr = std::max(1, env_int("NLHE_RIVER_TOP_TR", 64));
  c.max_raises = env_int("NLHE_RIVER_MAX_RAISES", 3);
  c.bucket_mode = env_int("NLHE_RIVER_BUCKET_MODE", 1);
  c.eq_residual = std::clamp(env_float("NLHE_RIVER_EQ_RES", 1.0f), 0.0f, 1.5f);
  c.algo = env_int("NLHE_RIVER_ALGO", 1);
  c.zs_post = env_int("NLHE_RIVER_ZS_POST", 1);
  c.cv_eq = env_int("NLHE_RIVER_CV", 1);
  c.ring_cv = env_int("NLHE_RIVER_RING", 0);
  c.menu_mode = env_int("NLHE_RIVER_MENU", 0);
  c.profile = env_int("NLHE_BUCKET_PROFILE", 0);
  c.force_scalar = env_int("NLHE_BUCKET_SCALAR", 0);
  c.threads = default_threads;
  return c;
}

BucketRiverLeaf::BucketRiverLeaf(std::vector<int> hand_ids, uint64_t deck, StreetAbstraction river_menu,
                                 BucketRiverConfig cfg)
    : hand_ids_(std::move(hand_ids)),
      n_(static_cast<int>(hand_ids_.size())),
      deck_(deck),
      river_menu_(std::move(river_menu)),
      cfg_(cfg) {
  hc_.resize(n_);
  for (int h = 0; h < n_; ++h) hc_[h] = hands().cards[hand_ids_[h]];

  if (cfg_.menu_mode == 1) {
    river_menu_.bet_sizes = {75};
    river_menu_.raise_sizes = {75};
    river_menu_.allin = true;
    river_menu_.max_raises = 1;
    river_menu_.allin_threshold_pct = 0;
  } else if (cfg_.menu_mode == 2) {
    river_menu_.bet_sizes = {50, 100};
    river_menu_.raise_sizes = {75};
    river_menu_.allin = true;
    river_menu_.max_raises = 2;
    river_menu_.allin_threshold_pct = 0;
  }
  if (cfg_.max_raises > 0) {
    river_menu_.max_raises = std::min(river_menu_.max_raises, cfg_.max_raises);
  }
}

BucketRiverLeaf::~BucketRiverLeaf() {
  if (cfg_.profile && items_seen_ > 0) {
    const double s_re = prof_ranks_eq_ns_.load() * 1e-9;
    const double s_bm = prof_buckets_mw_ns_.load() * 1e-9;
    const double s_cf = prof_cfr_ns_.load() * 1e-9;
    const double s_rg = prof_ring_ns_.load() * 1e-9;
    const double s_cv = prof_cv_ns_.load() * 1e-9;
    const double s_zs = prof_zs_ns_.load() * 1e-9;
    const double tot = s_re + s_bm + s_cf + s_rg + s_cv + s_zs + 1e-12;
    std::fprintf(stderr,
                 "[BucketRiverLeaf profile] calls=%ld items=%ld rivers=%ld wall=%.3fs | "
                 "thread-sum=%.3fs: ranks_eq=%.3fs(%.1f%%) buckets_mw=%.3fs(%.1f%%) "
                 "cfr=%.3fs(%.1f%%) ring=%.3fs(%.1f%%) cv=%.3fs(%.1f%%) zs=%.3fs(%.1f%%) | "
                 "warm hits=%llu misses=%llu mem=%.2fMB\n",
                 calls_, items_seen_, river_solves_, total_wall_s_, tot,
                 s_re, 100.0 * s_re / tot, s_bm, 100.0 * s_bm / tot,
                 s_cf, 100.0 * s_cf / tot, s_rg, 100.0 * s_rg / tot,
                 s_cv, 100.0 * s_cv / tot, s_zs, 100.0 * s_zs / tot,
                 static_cast<unsigned long long>(warm_hits_.load()),
                 static_cast<unsigned long long>(warm_misses_.load()),
                 static_cast<double>(warm_bytes_.load()) / (1024.0 * 1024.0));
  }
}

void BucketRiverLeaf::share_matrices(const std::vector<const EquityMatrix*>& mats) {
  std::unique_lock<std::shared_mutex> lk(eq_mu_);
  for (const EquityMatrix* m : mats) {
    if (!m || m->board().size() != 4) continue;
    const uint64_t bm4 = card_mask(m->board());
    auto entry = std::make_unique<TurnEqEntry>();
    entry->mat = m;
    for (int h = 0; h < n_; ++h) {
      if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
      entry->loc.push_back(h);
    }
    if (static_cast<int>(entry->loc.size()) == m->n()) {
      eq_cache_[bm4] = std::move(entry);
    }
  }
}

const BucketRiverLeaf::TurnEqEntry& BucketRiverLeaf::get_turn_eq(const std::vector<int>& board4) {
  const uint64_t bm4 = card_mask(board4);
  {
    std::shared_lock<std::shared_mutex> lk(eq_mu_);
    auto it = eq_cache_.find(bm4);
    if (it != eq_cache_.end()) return *it->second;
  }
  auto entry = std::make_unique<TurnEqEntry>();
  std::vector<int> ids;
  ids.reserve(n_);
  for (int h = 0; h < n_; ++h) {
    if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
    entry->loc.push_back(h);
    ids.push_back(hand_ids_[h]);
  }
  entry->owned = std::make_unique<EquityMatrix>(board4, deck_, ids, 1);
  entry->mat = entry->owned.get();
  std::unique_lock<std::shared_mutex> lk(eq_mu_);
  auto& slot = eq_cache_[bm4];
  if (!slot) slot = std::move(entry);
  return *slot;
}

BucketRiverLeaf::RingBank* BucketRiverLeaf::find_ring_bank(uint64_t key) {
  std::shared_lock<std::shared_mutex> lk(ring_mu_);
  auto it = ring_cache_.find(key);
  return (it != ring_cache_.end()) ? it->second.get() : nullptr;
}

BucketRiverLeaf::RingBank& BucketRiverLeaf::get_ring_bank(uint64_t key, int n_rem, float root_pot) {
  {
    std::shared_lock<std::shared_mutex> lk(ring_mu_);
    auto it = ring_cache_.find(key);
    if (it != ring_cache_.end()) return *it->second;
  }
  auto bank = std::make_unique<RingBank>();
  bank->n_rem = n_rem;
  bank->pop_mask = 0;
  bank->scale = std::max(1.0f, root_pot) / 4096.0f;
  bank->d0.assign(static_cast<size_t>(n_rem) * n_, 0);
  bank->d1.assign(static_cast<size_t>(n_rem) * n_, 0);
  bank->sum0.assign(n_, 0.0f);
  bank->sum1.assign(n_, 0.0f);
  bank->cnt0.assign(n_, 0);
  bank->cnt1.assign(n_, 0);
  std::unique_lock<std::shared_mutex> lk(ring_mu_);
  auto& slot = ring_cache_[key];
  if (!slot) slot = std::move(bank);
  return *slot;
}

const BucketRiverLeaf::RiverBoardRanks& BucketRiverLeaf::get_board_ranks(const std::vector<int>& board4, int rc) {
  const uint64_t bm5 = card_mask(board4) | (1ull << rc);
  {
    std::shared_lock<std::shared_mutex> lk(rank_mu_);
    auto it = rank_cache_.find(bm5);
    if (it != rank_cache_.end()) return *it->second;
  }

  auto built = std::make_unique<RiverBoardRanks>();
  int b5[7];
  for (int i = 0; i < 4; ++i) b5[i] = board4[i];
  b5[4] = rc;

  struct Pair {
    uint32_t rank;
    uint16_t h;
  };
  std::vector<Pair> tmp;
  tmp.reserve(n_);
  for (int h = 0; h < n_; ++h) {
    const int c0 = hc_[h][0], c1 = hc_[h][1];
    if ((bm5 >> c0 & 1) || (bm5 >> c1 & 1)) continue;
    b5[5] = c0;
    b5[6] = c1;
    tmp.push_back({eval7(b5, 7), static_cast<uint16_t>(h)});
  }
  std::sort(tmp.begin(), tmp.end(), [](const Pair& a, const Pair& b) {
    return a.rank < b.rank || (a.rank == b.rank && a.h < b.h);
  });

  const size_t L = tmp.size();
  built->sorted_h.resize(L);
  built->sorted_rank.resize(L);
  built->c0.resize(L);
  built->c1.resize(L);
  for (size_t k = 0; k < L; ++k) {
    built->sorted_h[k] = tmp[k].h;
    built->sorted_rank[k] = tmp[k].rank;
    built->c0[k] = static_cast<uint8_t>(hc_[tmp[k].h][0]);
    built->c1[k] = static_cast<uint8_t>(hc_[tmp[k].h][1]);
  }

  std::unique_lock<std::shared_mutex> lk(rank_mu_);
  auto& slot = rank_cache_[bm5];
  if (!slot) slot = std::move(built);
  return *slot;
}

const BucketRiverLeaf::CompactRiverTree& BucketRiverLeaf::get_river_tree(int pot, int eff_stack) {
  const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(pot)) << 32) |
                       static_cast<uint32_t>(eff_stack);
  {
    std::shared_lock<std::shared_mutex> lk(tree_mu_);
    auto it = tree_cache_.find(key);
    if (it != tree_cache_.end()) return *it->second;
  }

  State s;
  s.street = kRiver;
  s.board = {0, 1, 2, 3, 4};  // dummy 5 cards (betting tree is board-independent)
  s.pot_start = pot;
  s.commit[0] = s.commit[1] = 0;
  s.stack[0] = s.stack[1] = eff_stack;
  s.to_act = 0;
  s.bb = std::max(1, pot / 20);  // scale-aware min bet if pot is small
  if (pot >= 200) s.bb = 100;
  s.last_raise = s.bb;
  s.num_raises = 0;

  Abstraction abs;
  abs.street[kRiver] = river_menu_;
  Tree full(s, abs, TreeOptions{kRiver, false});

  auto ct = std::make_unique<CompactRiverTree>();
  const auto& nodes = full.nodes();
  ct->nodes.resize(nodes.size());
  const float inv_pot = 1.0f / static_cast<float>(std::max(1, pot));
  int slot_off = 0;
  int num_dec = 0;
  for (size_t i = 0; i < nodes.size(); ++i) {
    const Node& src = nodes[i];
    FlatNode& dst = ct->nodes[i];
    if (src.type == NodeType::kDecision) {
      dst.type = 0;
      dst.player = static_cast<uint8_t>(src.player);
      dst.n_children = static_cast<uint8_t>(src.num_children);
      dst.first_child = static_cast<uint16_t>(src.first_child);
      dst.slot_off = static_cast<uint16_t>(slot_off);
      slot_off += src.num_children;
      ++num_dec;
    } else if (src.type == NodeType::kFold) {
      dst.type = 1;
      dst.player = static_cast<uint8_t>(src.player);
      dst.pot = static_cast<float>(src.pot) * inv_pot;
      dst.added[0] = static_cast<float>(src.added[0]) * inv_pot;
      dst.added[1] = static_cast<float>(src.added[1]) * inv_pot;
    } else {
      dst.type = 2;  // showdown
      dst.pot = static_cast<float>(src.pot) * inv_pot;
      dst.added[0] = static_cast<float>(src.added[0]) * inv_pot;
      dst.added[1] = static_cast<float>(src.added[1]) * inv_pot;
    }
  }
  ct->total_slots = slot_off;
  ct->num_decisions = num_dec;

  std::unique_lock<std::shared_mutex> lk(tree_mu_);
  auto& slot = tree_cache_[key];
  if (!slot) slot = std::move(ct);
  return *slot;
}

void BucketRiverLeaf::solve_item(const LeafItem& it, uint64_t iter_call,
                                 std::vector<float>& out0, std::vector<float>& out1,
                                 const float* pre_eq0, const float* pre_eq1,
                                 bool do_update, float* out_coverage,
                                 int b_override, int tr_override) {
  if (out_coverage) *out_coverage = 1.0f;
  const uint64_t bm4 = card_mask(it.board);
  const int tc = it.board.size() >= 4 ? it.board[3] : 0;
  const int eff_stack = std::min(it.stack[0], it.stack[1]);
  const CompactRiverTree& tree = get_river_tree(it.pot, eff_stack);
  const bool no_betting = (eff_stack <= 0 || tree.num_decisions == 0);

  if (!do_update && !no_betting && cfg_.ring_cv != 0) {
    const uint64_t rkey = (static_cast<uint64_t>(it.node) << 6) | static_cast<uint64_t>(tc);
    RingBank* rb = find_ring_bank(rkey);
    if (!rb || rb->pop_mask == 0) {
      if (out_coverage) *out_coverage = 0.0f;
      return;
    }
  }

  out0.assign(n_, 0.0f);
  out1.assign(n_, 0.0f);

  const float root_pot = static_cast<float>(it.pot);

  // Build effective reach vectors (handle uniform fallback if a player has 0 reach)
  std::vector<float> r0(n_, 0.0f), r1(n_, 0.0f);
  double tot0_all = 0.0, tot1_all = 0.0;
  for (int h = 0; h < n_; ++h) {
    if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
    const float a = std::max(0.0f, it.reach[0][h]);
    const float b = std::max(0.0f, it.reach[1][h]);
    r0[h] = a;
    r1[h] = b;
    tot0_all += a;
    tot1_all += b;
  }
  if (tot0_all <= 0.0) {
    for (int h = 0; h < n_; ++h)
      if (!((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1))) r0[h] = 1.0f;
  }
  if (tot1_all <= 0.0) {
    for (int h = 0; h < n_; ++h)
      if (!((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1))) r1[h] = 1.0f;
  }

  // Remaining river cards
  int rem_cards[kNumCards];
  int n_rem = 0;
  const uint64_t rem_mask = deck_ & ~bm4;
  for (int c = 0; c < kNumCards; ++c)
    if (rem_mask >> c & 1) rem_cards[n_rem++] = c;

  if (n_rem == 0) {
    std::fill(out0.begin(), out0.end(), 0.5f * root_pot);
    std::fill(out1.begin(), out1.end(), 0.5f * root_pot);
    return;
  }

  // Pick K_r river cards (stratified without replacement across iterations)
  int kr = std::min(cfg_.kr, n_rem);
  int chosen[kNumCards];
  int chosen_slot[kNumCards];
  if (kr >= n_rem) {
    for (int i = 0; i < n_rem; ++i) {
      chosen[i] = rem_cards[i];
      chosen_slot[i] = i;
    }
    kr = n_rem;
  } else {
    uint64_t rng = cfg_.seed ^ (static_cast<uint64_t>(it.node + 1) * 0x9e3779b97f4a7c15ULL) ^
                   (static_cast<uint64_t>(tc + 1) * 0xbf58476d1ce4e5b9ULL);
    for (int i = n_rem - 1; i > 0; --i) {
      int j = static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(i + 1));
      std::swap(rem_cards[i], rem_cards[j]);
    }
    const int offset = static_cast<int>((iter_call * static_cast<uint64_t>(kr)) % static_cast<uint64_t>(n_rem));
    for (int i = 0; i < kr; ++i) {
      const int idx = (offset + i) % n_rem;
      chosen[i] = rem_cards[idx];
      chosen_slot[i] = idx;
    }
  }

  const bool use_cv = (cfg_.cv_eq != 0 && kr < n_rem && !no_betting);
  const bool use_ring = (cfg_.ring_cv != 0 && use_cv);

  // Continuous SPR-adaptive B(SPR) and Tr(SPR) (100% pot-type agnostic)
  const float item_spr = static_cast<float>(eff_stack) / std::max(1.0f, root_pot);
  const float log_spr_above4 = (item_spr > 4.0f) ? std::log2(item_spr / 4.0f) : 0.0f;
  int B_max = cfg_.buckets;
  if (cfg_.b_spr_slope > 0.0f && log_spr_above4 > 0.0f) {
    B_max = std::clamp(static_cast<int>(std::lround(cfg_.buckets + cfg_.b_spr_slope * log_spr_above4)),
                       cfg_.buckets, cfg_.b_max);
  }
  if (b_override > 0) B_max = std::clamp(b_override, 4, 64);

  int T_base = cfg_.iters;
  if (cfg_.t_spr_slope > 0.0f && log_spr_above4 > 0.0f) {
    T_base = std::clamp(static_cast<int>(std::lround(cfg_.iters * (1.0f + cfg_.t_spr_slope * log_spr_above4))),
                        cfg_.iters, cfg_.t_max);
  }
  if (tr_override > 0) T_base = std::max(1, tr_override);

  RingBank* ring_bank = nullptr;
  if (use_ring) {
    const uint64_t rkey = (static_cast<uint64_t>(it.node) << 6) | static_cast<uint64_t>(tc);
    ring_bank = do_update ? &get_ring_bank(rkey, n_rem, root_pot) : find_ring_bank(rkey);
    if (!do_update) {
      kr = 0;
    } else if (cfg_.rr_cursor != 0 && ring_bank && kr < n_rem) {
      // Exact per-(node, tc) round-robin river selection for 100% uniform 48-river coverage
      uint32_t cur = 0;
      {
        std::lock_guard<std::mutex> lk(ring_bank->mu);
        cur = ring_bank->rr_cursor;
        ring_bank->rr_cursor = (cur + static_cast<uint32_t>(kr)) % static_cast<uint32_t>(n_rem);
      }
      for (int i = 0; i < kr; ++i) {
        const int idx = static_cast<int>((cur + static_cast<uint32_t>(i)) % static_cast<uint32_t>(n_rem));
        chosen[i] = rem_cards[idx];
        chosen_slot[i] = idx;
      }
    }
  }

  std::vector<double> num0(n_, 0.0), den0(n_, 0.0);
  std::vector<double> num1(n_, 0.0), den1(n_, 0.0);

  // Reusable scratch buffers across the K_r rivers
  std::vector<float> eq0, eq1, w0_arr, w1_arr;
  std::vector<uint8_t> bk0, bk1;
  std::vector<float> reg0, reg1, last_r0, last_r1, avg0, avg1;

  const bool prof = (cfg_.profile != 0);
  auto now_ns = []() -> uint64_t {
    return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  };
  uint64_t loc_re = 0, loc_bm = 0, loc_cf = 0, loc_rg = 0, loc_cv = 0, loc_zs = 0;

  for (int ri = 0; ri < kr; ++ri) {
    const uint64_t t_a = prof ? now_ns() : 0;
    const int rc = chosen[ri];
    const RiverBoardRanks& br = get_board_ranks(it.board, rc);
    const int L = static_cast<int>(br.sorted_h.size());
    if (L == 0) continue;

    // 1) Total mass and card-removal sums on this river card
    double tot0 = 0.0, tot1 = 0.0;
    float tot0_c[kNumCards] = {0.0f};
    float tot1_c[kNumCards] = {0.0f};
    for (int k = 0; k < L; ++k) {
      const int h = br.sorted_h[k];
      const int c0 = br.c0[k], c1 = br.c1[k];
      const float a = r0[h], b = r1[h];
      if (a > 0.0f) {
        tot0 += a;
        tot0_c[c0] += a;
        tot0_c[c1] += a;
      }
      if (b > 0.0f) {
        tot1 += b;
        tot1_c[c0] += b;
        tot1_c[c1] += b;
      }
    }
    if (tot0 <= 1e-12 || tot1 <= 1e-12) continue;

    // 2) Single O(L) tied-rank-grouped sweep for exact showdown equities & compatible weights
    eq0.resize(L);
    eq1.resize(L);
    w0_arr.resize(L);
    w1_arr.resize(L);

    float cum0 = 0.0f, cum1 = 0.0f;
    float cum0_c[kNumCards] = {0.0f}, cum1_c[kNumCards] = {0.0f};
    int k = 0;
    while (k < L) {
      const uint32_t rk = br.sorted_rank[k];
      int g1 = k + 1;
      while (g1 < L && br.sorted_rank[g1] == rk) ++g1;

      float grp0 = 0.0f, grp1 = 0.0f;
      // Fast path for singleton rank group (most common) vs tied group
      if (g1 == k + 1) {
        const int h = br.sorted_h[k];
        const int c0 = br.c0[k], c1 = br.c1[k];
        const float a = r0[h], b = r1[h];
        const float w0 = std::max(0.0f, static_cast<float>(tot1) - tot1_c[c0] - tot1_c[c1] + b);
        const float w1 = std::max(0.0f, static_cast<float>(tot0) - tot0_c[c0] - tot0_c[c1] + a);
        const float win0 = std::max(0.0f, cum1 - cum1_c[c0] - cum1_c[c1]);
        const float win1 = std::max(0.0f, cum0 - cum0_c[c0] - cum0_c[c1]);
        w0_arr[k] = w0;
        w1_arr[k] = w1;
        eq0[k] = w0 > 1e-12f ? std::clamp(win0 / w0, 0.0f, 1.0f) : 0.5f;
        eq1[k] = w1 > 1e-12f ? std::clamp(win1 / w1, 0.0f, 1.0f) : 0.5f;
        if (a > 0.0f) {
          cum0 += a;
          cum0_c[c0] += a;
          cum0_c[c1] += a;
        }
        if (b > 0.0f) {
          cum1 += b;
          cum1_c[c0] += b;
          cum1_c[c1] += b;
        }
      } else {
        float grp0_c[kNumCards] = {0.0f}, grp1_c[kNumCards] = {0.0f};
        for (int j = k; j < g1; ++j) {
          const int h = br.sorted_h[j];
          const int c0 = br.c0[j], c1 = br.c1[j];
          const float a = r0[h], b = r1[h];
          if (a > 0.0f) {
            grp0 += a;
            grp0_c[c0] += a;
            grp0_c[c1] += a;
          }
          if (b > 0.0f) {
            grp1 += b;
            grp1_c[c0] += b;
            grp1_c[c1] += b;
          }
        }
        for (int j = k; j < g1; ++j) {
          const int h = br.sorted_h[j];
          const int c0 = br.c0[j], c1 = br.c1[j];
          const float a = r0[h], b = r1[h];
          const float w0 = std::max(0.0f, static_cast<float>(tot1) - tot1_c[c0] - tot1_c[c1] + b);
          const float w1 = std::max(0.0f, static_cast<float>(tot0) - tot0_c[c0] - tot0_c[c1] + a);
          const float win0 = std::max(0.0f, cum1 - cum1_c[c0] - cum1_c[c1]);
          const float tie0 = std::max(0.0f, grp1 - grp1_c[c0] - grp1_c[c1] + b);
          const float win1 = std::max(0.0f, cum0 - cum0_c[c0] - cum0_c[c1]);
          const float tie1 = std::max(0.0f, grp0 - grp0_c[c0] - grp0_c[c1] + a);
          w0_arr[j] = w0;
          w1_arr[j] = w1;
          eq0[j] = w0 > 1e-12f ? std::clamp((win0 + 0.5f * tie0) / w0, 0.0f, 1.0f) : 0.5f;
          eq1[j] = w1 > 1e-12f ? std::clamp((win1 + 0.5f * tie1) / w1, 0.0f, 1.0f) : 0.5f;
        }
        cum0 += grp0;
        cum1 += grp1;
        for (int j = k; j < g1; ++j) {
          const int h = br.sorted_h[j];
          const int c0 = br.c0[j], c1 = br.c1[j];
          const float a = r0[h], b = r1[h];
          if (a > 0.0f) {
            cum0_c[c0] += a;
            cum0_c[c1] += a;
          }
          if (b > 0.0f) {
            cum1_c[c0] += b;
            cum1_c[c1] += b;
          }
        }
      }
      k = g1;
    }

    // If no betting is possible on river, exact showdown equity IS exact river Nash EV!
    if (no_betting) {
      if (!use_cv) {
        for (int j = 0; j < L; ++j) {
          const int h = br.sorted_h[j];
          if (w0_arr[j] > 0.0f) {
            num0[h] += static_cast<double>(w0_arr[j]) * (static_cast<double>(eq0[j]) * root_pot);
            den0[h] += static_cast<double>(w0_arr[j]);
          }
          if (w1_arr[j] > 0.0f) {
            num1[h] += static_cast<double>(w1_arr[j]) * (static_cast<double>(eq1[j]) * root_pot);
            den1[h] += static_cast<double>(w1_arr[j]);
          }
        }
      }
      continue;
    }

    // 3) Partition hands into B0 (P0) and B1 (P1) contiguous rank-quantile buckets
    const uint64_t t_b = prof ? now_ns() : 0;
    if (prof) loc_re += t_b - t_a;
    int B0 = 0, B1 = 0;
    int start0[64], end0[64], start1[64], end1[64];
    uint32_t min_rk0[64], max_rk0[64], min_rk1[64], max_rk1[64];
    float mass0[64], mass1[64];
    bk0.resize(L);
    bk1.resize(L);

    const float zr_u = cfg_.zr_unif;
    const float eps0 = (zr_u > 0.0f) ? static_cast<float>(1e-6 * tot0 / std::max(1, L)) : 0.0f;
    const float eps1 = (zr_u > 0.0f) ? static_cast<float>(1e-6 * tot1 / std::max(1, L)) : 0.0f;
    auto eff_r0 = [&](int h) -> float {
      const float a = r0[h];
      return (a > 0.0f) ? a : eps0;
    };
    auto eff_r1 = [&](int h) -> float {
      const float b = r1[h];
      return (b > 0.0f) ? b : eps1;
    };

    auto build_buckets = [&](int mode, const std::vector<float>& rq, double totq, float epsq,
                             const std::vector<float>& ropp, double totopp,
                             int* b_start, int* b_end, uint32_t* b_min_rk, uint32_t* b_max_rk,
                             float* b_mass, uint8_t* bk_out) -> int {
      // Exact active-hand mode: when n_active <= B_max, every active hand gets its own 1-to-1 bucket
      // (zero active quantization error). When zr_u > 0, spare slots (B_max - n_active) are allocated
      // to zero-reach gaps proportionally so zero-reach hands also keep fine rank-localized buckets.
      if (mode == 1 && cfg_.exact_active != 0) {
        int act_idx[64];
        int n_active = 0;
        for (int j = 0; j < L; ++j) {
          if (rq[br.sorted_h[j]] > 0.0f) {
            if (n_active < B_max) act_idx[n_active] = j;
            ++n_active;
            if (n_active > B_max) break;
          }
        }
        if (n_active > 0 && n_active <= B_max) {
          if (zr_u <= 0.0f) {
            int nb = 0;
            int cur_start = 0;
            for (int k = 0; k < n_active; ++k) {
              const int j = act_idx[k];
              b_start[nb] = cur_start;
              b_end[nb] = j + 1;
              b_min_rk[nb] = br.sorted_rank[j];
              b_max_rk[nb] = br.sorted_rank[j];
              b_mass[nb] = rq[br.sorted_h[j]];
              for (int u = cur_start; u <= j; ++u) bk_out[u] = static_cast<uint8_t>(nb);
              ++nb;
              cur_start = j + 1;
            }
            if (cur_start < L && nb > 0) {
              b_end[nb - 1] = L;
              for (int u = cur_start; u < L; ++u) bk_out[u] = static_cast<uint8_t>(nb - 1);
            }
            return nb;
          }
          // zr_u > 0.0f: require >= 4 spare buckets for pure-ZR gaps so zero-reach RMS stays low;
          // cap pure-ZR buckets at 6 when n_active is tiny so nb stays compact and fast.
          if (n_active <= std::max(1, B_max - 4)) {
          const int n_gaps = n_active + 1;
          int gap_lo[65], gap_hi[65], gap_len[65], gap_slots[65];
          for (int k = 0; k < n_gaps; ++k) {
            gap_lo[k] = (k == 0) ? 0 : (act_idx[k - 1] + 1);
            gap_hi[k] = (k == n_active) ? L : act_idx[k];
            gap_len[k] = gap_hi[k] - gap_lo[k];
            gap_slots[k] = 0;
          }
          const int b_zr = B_max - n_active;
          for (int s = 0; s < b_zr; ++s) {
            int best_k = -1;
            float best_score = 0.0f;
            for (int k = 0; k < n_gaps; ++k) {
              if (gap_slots[k] < gap_len[k]) {
                const float sc = static_cast<float>(gap_len[k]) / static_cast<float>(gap_slots[k] + 1);
                if (sc > best_score) {
                  best_score = sc;
                  best_k = k;
                }
              }
            }
            if (best_k < 0) break;
            ++gap_slots[best_k];
          }
          int a_lo[64], a_hi[64];
          for (int i = 0; i < n_active; ++i) {
            a_lo[i] = act_idx[i];
            a_hi[i] = act_idx[i] + 1;
          }
          for (int k = 0; k < n_gaps; ++k) {
            if (gap_len[k] > 0 && gap_slots[k] == 0) {
              if (k == 0) {
                a_lo[0] = 0;
              } else if (k == n_active) {
                a_hi[n_active - 1] = L;
              } else {
                const int mid = (gap_lo[k] + gap_hi[k]) / 2;
                a_hi[k - 1] = mid;
                a_lo[k] = mid;
              }
            }
          }
          int nb = 0;
          for (int k = 0; k < n_gaps; ++k) {
            const int c = gap_slots[k];
            if (c > 0) {
              const int glo = gap_lo[k], glen = gap_len[k];
              for (int s = 0; s < c; ++s) {
                const int u0 = glo + (s * glen) / c;
                const int u1 = glo + ((s + 1) * glen) / c;
                if (u1 <= u0) continue;
                b_start[nb] = u0;
                b_end[nb] = u1;
                b_min_rk[nb] = br.sorted_rank[u0];
                b_max_rk[nb] = br.sorted_rank[u1 - 1];
                b_mass[nb] = epsq * static_cast<float>(u1 - u0);
                for (int u = u0; u < u1; ++u) bk_out[u] = static_cast<uint8_t>(nb);
                ++nb;
              }
            }
            if (k < n_active) {
              const int u0 = a_lo[k], u1 = a_hi[k];
              b_start[nb] = u0;
              b_end[nb] = u1;
              b_min_rk[nb] = br.sorted_rank[u0];
              b_max_rk[nb] = br.sorted_rank[u1 - 1];
              b_mass[nb] = rq[br.sorted_h[act_idx[k]]] + epsq * static_cast<float>((u1 - u0) - 1);
              for (int u = u0; u < u1; ++u) bk_out[u] = static_cast<uint8_t>(nb);
              ++nb;
            }
          }
          return nb;
          }
        }
      }
      int nb = 0;
      const double target_total = (mode == 0) ? 2.0 : ((zr_u > 0.0f) ? 1.0 : totq);
      const double inv_tq = 1.0 / std::max(1e-12, totq);
      const double inv_to = 1.0 / std::max(1e-12, totopp);
      const double inv_L = 1.0 / std::max(1, L);

      double rem_mass = target_total;
      int cur_start = 0;
      double cur_w = 0.0;
      float cur_real_m = 0.0f;
      int idx = 0;
      while (idx < L) {
        const uint32_t rk = br.sorted_rank[idx];
        int g1 = idx + 1;
        while (g1 < L && br.sorted_rank[g1] == rk) ++g1;

        double gw = 0.0;
        float gm = 0.0f;
        for (int j = idx; j < g1; ++j) {
          const int h = br.sorted_h[j];
          const float a_raw = rq[h];
          const float a = (a_raw > 0.0f) ? a_raw : epsq;
          gm += a;
          if (mode == 0) gw += a_raw * inv_tq + ropp[h] * inv_to;
          else if (zr_u > 0.0f) gw += (1.0 - zr_u) * (a_raw * inv_tq) + zr_u * inv_L;
          else gw += a_raw;
        }
        cur_w += gw;
        cur_real_m += gm;
        idx = g1;

        const int buckets_left = B_max - nb;
        const double threshold = buckets_left > 1 ? (rem_mass / buckets_left) : 1e30;
        if ((cur_w >= threshold && cur_real_m > 0.0f && nb < B_max - 1) || idx == L) {
          if (cur_real_m > 0.0f) {
            b_start[nb] = cur_start;
            b_end[nb] = idx;
            b_min_rk[nb] = br.sorted_rank[cur_start];
            b_max_rk[nb] = br.sorted_rank[idx - 1];
            b_mass[nb] = cur_real_m;
            for (int j = cur_start; j < idx; ++j) bk_out[j] = static_cast<uint8_t>(nb);
            ++nb;
            rem_mass = std::max(0.0, rem_mass - cur_w);
            cur_start = idx;
            cur_w = 0.0;
            cur_real_m = 0.0f;
          } else if (idx == L && nb > 0) {
            // Trailing zero-mass hands attach to last bucket
            b_end[nb - 1] = idx;
            b_max_rk[nb - 1] = br.sorted_rank[idx - 1];
            for (int j = cur_start; j < idx; ++j) bk_out[j] = static_cast<uint8_t>(nb - 1);
          }
        }
      }
      return nb;
    };

    if (cfg_.bucket_mode == 0) {
      // Shared buckets: build on combined normalized mass, ensure both players have positive mass
      // Fallback to per-player if any shared bucket has 0 mass for one player
      B0 = build_buckets(0, r0, tot0, eps0, r1, tot1, start0, end0, min_rk0, max_rk0, mass0, bk0.data());
      B1 = B0;
      bool shared_ok = (B0 > 0);
      for (int b = 0; b < B0; ++b) {
        start1[b] = start0[b];
        end1[b] = end0[b];
        min_rk1[b] = min_rk0[b];
        max_rk1[b] = max_rk0[b];
        float m1 = 0.0f;
        for (int j = start1[b]; j < end1[b]; ++j) m1 += eff_r1(br.sorted_h[j]);
        mass1[b] = m1;
        if (m1 <= 0.0f) shared_ok = false;
      }
      if (shared_ok) {
        std::memcpy(bk1.data(), bk0.data(), L);
      } else {
        B0 = build_buckets(1, r0, tot0, eps0, r1, tot1, start0, end0, min_rk0, max_rk0, mass0, bk0.data());
        B1 = build_buckets(1, r1, tot1, eps1, r0, tot0, start1, end1, min_rk1, max_rk1, mass1, bk1.data());
      }
    } else {
      B0 = build_buckets(1, r0, tot0, eps0, r1, tot1, start0, end0, min_rk0, max_rk0, mass0, bk0.data());
      B1 = build_buckets(1, r1, tot1, eps1, r0, tot0, start1, end1, min_rk1, max_rk1, mass1, bk1.data());
    }
    if (B0 == 0 || B1 == 0) continue;

    // 4) Compute exact blocker-corrected B0 x B1 compatibility matrix M and win matrix W
    alignas(32) float cm0[64][56];
    alignas(32) float cm1[64][56];
    std::memset(cm0, 0, sizeof(float) * B0 * 56);
    std::memset(cm1, 0, sizeof(float) * B1 * 56);

    for (int b = 0; b < B0; ++b) {
      for (int j = start0[b]; j < end0[b]; ++j) {
        const float a = eff_r0(br.sorted_h[j]);
        if (a > 0.0f) {
          cm0[b][br.c0[j]] += a;
          cm0[b][br.c1[j]] += a;
        }
      }
    }
    for (int b = 0; b < B1; ++b) {
      for (int j = start1[b]; j < end1[b]; ++j) {
        const float a = eff_r1(br.sorted_h[j]);
        if (a > 0.0f) {
          cm1[b][br.c0[j]] += a;
          cm1[b][br.c1[j]] += a;
        }
      }
    }

    alignas(32) float M[64 * 64];
    alignas(32) float W[64 * 64];
    for (int b0 = 0; b0 < B0; ++b0) {
      for (int b1 = 0; b1 < B1; ++b1) {
        M[b0 * B1 + b1] = mass0[b0] * mass1[b1] - dot56(cm0[b0], cm1[b1]);
      }
    }
    // Add back self-hand overlap r0[h] * r1[h]
    for (int j = 0; j < L; ++j) {
      const int h = br.sorted_h[j];
      const float prod = eff_r0(h) * eff_r1(h);
      if (prod > 0.0f) M[bk0[j] * B1 + bk1[j]] += prod;
    }

    float Z_rc = 0.0f;
    for (int i = 0; i < B0 * B1; ++i) {
      if (M[i] < 0.0f) M[i] = 0.0f;
      Z_rc += M[i];
    }
    if (Z_rc <= 1e-12f) continue;

    // Exact win+0.5*tie mass W[b0][b1]
    for (int b0 = 0; b0 < B0; ++b0) {
      for (int b1 = 0; b1 < B1; ++b1) {
        if (max_rk0[b0] < min_rk1[b1]) {
          W[b0 * B1 + b1] = 0.0f;
        } else if (min_rk0[b0] > max_rk1[b1]) {
          W[b0 * B1 + b1] = M[b0 * B1 + b1];
        } else {
          // Overlapping rank range (at most B0 + B1 pairs): exact tied-rank sweep
          const int lo = std::min(start0[b0], start1[b1]);
          const int hi = std::max(end0[b0], end1[b1]);
          float sc1 = 0.0f;
          float sc1_c[kNumCards] = {0.0f};
          float win_acc = 0.0f;
          int j = lo;
          while (j < hi) {
            const uint32_t rk = br.sorted_rank[j];
            int g1 = j + 1;
            while (g1 < hi && br.sorted_rank[g1] == rk) ++g1;

            float g_m1 = 0.0f;
            float g_c1[kNumCards] = {0.0f};
            for (int u = j; u < g1; ++u) {
              if (u >= start1[b1] && u < end1[b1]) {
                const float b = eff_r1(br.sorted_h[u]);
                if (b > 0.0f) {
                  g_m1 += b;
                  g_c1[br.c0[u]] += b;
                  g_c1[br.c1[u]] += b;
                }
              }
            }
            for (int u = j; u < g1; ++u) {
              if (u >= start0[b0] && u < end0[b0]) {
                const int h = br.sorted_h[u];
                const float a = eff_r0(h);
                if (a > 0.0f) {
                  const int c0 = br.c0[u], c1 = br.c1[u];
                  const float self_b = (u >= start1[b1] && u < end1[b1]) ? eff_r1(h) : 0.0f;
                  const float win_u = std::max(0.0f, sc1 - sc1_c[c0] - sc1_c[c1]);
                  const float tie_u = std::max(0.0f, g_m1 - g_c1[c0] - g_c1[c1] + self_b);
                  win_acc += a * (win_u + 0.5f * tie_u);
                }
              }
            }
            sc1 += g_m1;
            for (int u = j; u < g1; ++u) {
              if (u >= start1[b1] && u < end1[b1]) {
                const float b = eff_r1(br.sorted_h[u]);
                if (b > 0.0f) {
                  sc1_c[br.c0[u]] += b;
                  sc1_c[br.c1[u]] += b;
                }
              }
            }
            j = g1;
          }
          W[b0 * B1 + b1] = std::clamp(win_acc, 0.0f, M[b0 * B1 + b1]);
        }
      }
    }

    // Build normalized matrices (and transposes for contiguous P1 dot products)
    alignas(32) float M_norm[64 * 64];
    alignas(32) float W_norm[64 * 64];
    alignas(32) float M_norm_T[64 * 64];
    alignas(32) float L_norm_T[64 * 64];
    float W_bar0[64] = {0.0f}, W_bar1[64] = {0.0f};

    for (int b0 = 0; b0 < B0; ++b0) {
      const float inv_m0 = 1.0f / mass0[b0];
      float row_sum = 0.0f;
      for (int b1 = 0; b1 < B1; ++b1) {
        const float inv_m1 = 1.0f / mass1[b1];
        const float mval = M[b0 * B1 + b1];
        const float wval = W[b0 * B1 + b1];
        row_sum += mval;
        const float mn = mval * inv_m0 * inv_m1;
        const float wn = wval * inv_m0 * inv_m1;
        M_norm[b0 * B1 + b1] = mn;
        W_norm[b0 * B1 + b1] = wn;
        M_norm_T[b1 * B0 + b0] = mn;
        L_norm_T[b1 * B0 + b0] = mn - wn;
      }
      W_bar0[b0] = row_sum * inv_m0;
    }
    for (int b1 = 0; b1 < B1; ++b1) {
      float col_sum = 0.0f;
      for (int b0 = 0; b0 < B0; ++b0) col_sum += M[b0 * B1 + b1];
      W_bar1[b1] = col_sum / mass1[b1];
    }

    // 5) Solve B0 x B1 river game with PCFR+ / DCFR
    const uint64_t t_c = prof ? now_ns() : 0;
    if (prof) loc_bm += t_c - t_b;
    const int slots = tree.total_slots;
    int T_run = T_base;
    int t_offset = 0;
    const FlatNode* nds = tree.nodes.data();
    const bool use_pcfr = (cfg_.algo == 1);
    const bool use_warm = (cfg_.warm_cache != 0 && it.node >= 0 && slots > 0 && tree.num_decisions > 0);
    uint64_t wkey = 0ULL;
    if (use_warm) {
      if (cfg_.warm_share == 2) {
        wkey = static_cast<uint64_t>(it.node);
      } else if (cfg_.warm_share == 1) {
        wkey = (static_cast<uint64_t>(it.node) << 6) | static_cast<uint64_t>(tc & 63);
      } else if (cfg_.warm_share == 3) {
        // 4-slot river-texture-aware warm sharing: (node, tc, pairs_board, completes_flush)
        const int r_rk = card_rank(rc);
        const int r_su = card_suit(rc);
        int pairs_b = 0;
        int suit_cnt = 0;
        for (int bc : it.board) {
          if (card_rank(bc) == r_rk) pairs_b = 1;
          if (card_suit(bc) == r_su) ++suit_cnt;
        }
        const uint64_t tex = static_cast<uint64_t>(pairs_b | ((suit_cnt >= 2 ? 1 : 0) << 1));
        wkey = (static_cast<uint64_t>(it.node) << 8) | (static_cast<uint64_t>(tc & 63) << 2) | tex;
      } else {
        wkey = (static_cast<uint64_t>(it.node) << 12) |
               (static_cast<uint64_t>(tc & 63) << 6) |
               static_cast<uint64_t>(rc & 63);
      }
    }
    const int wshard = static_cast<int>((wkey ^ (wkey >> 11) ^ (wkey >> 23)) & (kWarmShards - 1));
    const size_t max_warm_bytes = static_cast<size_t>(cfg_.warm_mb) * 1024ULL * 1024ULL;

    auto load_warm = [&](int st0, int st1, float* r0_p, float* r1_p) {
      if (!use_warm) return;
      std::lock_guard<std::mutex> lk(warm_sh_mu_[wshard]);
      auto itw = warm_shards_[wshard].find(wkey);
      if (itw != warm_shards_[wshard].end()) {
        const WarmState* ws = itw->second.get();
        if (ws && ws->total_slots == slots && ws->b0 > 0 && ws->b1 > 0 &&
            static_cast<int>(ws->scale.size()) == tree.num_decisions && !ws->qreg.empty()) {
          const int wst = ws->stride;
          int dec_idx = 0;
          for (const FlatNode& nd : tree.nodes) {
            if (nd.type != 0) continue;
            const float sc = ws->scale[dec_idx++] * cfg_.warm_decay;
            if (sc <= 0.0f) continue;
            const int na = nd.n_children;
            const int Bq = (nd.player == 0) ? B0 : B1;
            const int Bsrc = (nd.player == 0) ? static_cast<int>(ws->b0) : static_cast<int>(ws->b1);
            const int st = (nd.player == 0) ? st0 : st1;
            float* dst_base = (nd.player == 0) ? r0_p : r1_p;
            if (Bsrc == Bq) {
              for (int a = 0; a < na; ++a) {
                const int16_t* src = ws->qreg.data() + static_cast<size_t>(nd.slot_off + a) * wst;
                float* dst = dst_base + static_cast<size_t>(nd.slot_off + a) * st;
                for (int b = 0; b < Bq; ++b) dst[b] = static_cast<float>(src[b]) * sc;
              }
            } else if (Bsrc >= 2 && Bq >= 2) {
              const float ratio = static_cast<float>(Bsrc - 1) / static_cast<float>(Bq - 1);
              for (int a = 0; a < na; ++a) {
                const int16_t* src = ws->qreg.data() + static_cast<size_t>(nd.slot_off + a) * wst;
                float* dst = dst_base + static_cast<size_t>(nd.slot_off + a) * st;
                for (int b = 0; b < Bq; ++b) {
                  const float pos = static_cast<float>(b) * ratio;
                  const int i0 = static_cast<int>(pos);
                  const int i1 = std::min(Bsrc - 1, i0 + 1);
                  const float frac = pos - static_cast<float>(i0);
                  const float v = static_cast<float>(src[i0]) * (1.0f - frac) + static_cast<float>(src[i1]) * frac;
                  dst[b] = v * sc;
                }
              }
            } else {
              for (int a = 0; a < na; ++a) {
                const int16_t* src = ws->qreg.data() + static_cast<size_t>(nd.slot_off + a) * wst;
                float* dst = dst_base + static_cast<size_t>(nd.slot_off + a) * st;
                const float v = static_cast<float>(src[0]) * sc;
                for (int b = 0; b < Bq; ++b) dst[b] = v;
              }
            }
          }
          t_offset = std::min<int>(ws->t_eff, cfg_.warm_t_cap);
          if (cfg_.warm_iters > 0) T_run = cfg_.warm_iters;
          warm_hits_.fetch_add(1, std::memory_order_relaxed);
          return;
        }
      }
      warm_misses_.fetch_add(1, std::memory_order_relaxed);
    };

    auto save_warm = [&](int st0, int st1, const float* r0_p, const float* r1_p) {
      if (!use_warm) return;
      const uint8_t wst = static_cast<uint8_t>(std::max(B0, B1));
      const size_t qlen = static_cast<size_t>(slots) * wst;
      const size_t est_bytes = qlen * sizeof(int16_t) + static_cast<size_t>(tree.num_decisions) * sizeof(float) + 96;
      // Fast check if over budget and likely new entry
      bool over_cap = (warm_bytes_.load(std::memory_order_relaxed) + est_bytes > max_warm_bytes);
      if (over_cap) {
        std::lock_guard<std::mutex> lk(warm_sh_mu_[wshard]);
        if (warm_shards_[wshard].find(wkey) == warm_shards_[wshard].end()) return;
      }
      std::vector<float> sc_vec(tree.num_decisions, 0.0f);
      std::vector<int16_t> q_vec(qlen, 0);
      int dec_idx = 0;
      for (const FlatNode& nd : tree.nodes) {
        if (nd.type != 0) continue;
        const int na = nd.n_children;
        const int Bq = (nd.player == 0) ? B0 : B1;
        const int st = (nd.player == 0) ? st0 : st1;
        const float* src_base = (nd.player == 0) ? r0_p : r1_p;
        float mx = 0.0f;
        for (int a = 0; a < na; ++a) {
          const float* src = src_base + static_cast<size_t>(nd.slot_off + a) * st;
          for (int b = 0; b < Bq; ++b) {
            const float av = std::fabs(src[b]);
            if (av > mx) mx = av;
          }
        }
        const float sc = mx / 32000.0f;
        sc_vec[dec_idx++] = sc;
        if (sc > 1e-18f) {
          const float inv_sc = 1.0f / sc;
          for (int a = 0; a < na; ++a) {
            const float* src = src_base + static_cast<size_t>(nd.slot_off + a) * st;
            int16_t* dst = q_vec.data() + static_cast<size_t>(nd.slot_off + a) * wst;
            for (int b = 0; b < Bq; ++b) {
              const float qf = std::clamp(src[b] * inv_sc, -32000.0f, 32000.0f);
              dst[b] = static_cast<int16_t>(std::lround(qf));
            }
          }
        }
      }
      const uint16_t new_teff = static_cast<uint16_t>(std::min<int>(60000, t_offset + T_run));
      std::lock_guard<std::mutex> lk(warm_sh_mu_[wshard]);
      auto& ptr = warm_shards_[wshard][wkey];
      if (!ptr) {
        if (warm_bytes_.load(std::memory_order_relaxed) + est_bytes > max_warm_bytes) {
          warm_shards_[wshard].erase(wkey);
          return;
        }
        ptr = std::make_unique<WarmState>();
        warm_bytes_.fetch_add(est_bytes, std::memory_order_relaxed);
      } else {
        const size_t old_bytes = ptr->qreg.size() * sizeof(int16_t) + ptr->scale.size() * sizeof(float) + 96;
        if (est_bytes > old_bytes) warm_bytes_.fetch_add(est_bytes - old_bytes, std::memory_order_relaxed);
        else if (old_bytes > est_bytes) warm_bytes_.fetch_sub(old_bytes - est_bytes, std::memory_order_relaxed);
      }
      ptr->total_slots = static_cast<uint16_t>(slots);
      ptr->t_eff = new_teff;
      ptr->b0 = static_cast<uint8_t>(B0);
      ptr->b1 = static_cast<uint8_t>(B1);
      ptr->stride = wst;
      ptr->scale = std::move(sc_vec);
      ptr->qreg = std::move(q_vec);
    };

    float cfv0_avg[64], cfv1_avg[64];

#if defined(__AVX2__) || defined(__aarch64__) || defined(__arm64__)
    const int B_hi = std::max(B0, B1);
    const bool use_avx2 = (!cfg_.force_scalar && B_hi <= 64);
    if (use_avx2) {
      auto run_avx2 = [&](auto k_tag, auto pcfr_tag) {
        constexpr int K = decltype(k_tag)::value;
        constexpr bool UsePCFR = decltype(pcfr_tag)::value;
        constexpr int S = 8 * K;

        // Column-major padded matrices: M_col0[j*S + i] = M_norm[i*B1 + j], etc.
        alignas(32) float M_col0[S * S];
        alignas(32) float W_col0[S * S];
        alignas(32) float M_col1[S * S];
        alignas(32) float L_col1[S * S];
        std::memset(M_col0, 0, sizeof(float) * B1 * S);
        std::memset(W_col0, 0, sizeof(float) * B1 * S);
        std::memset(M_col1, 0, sizeof(float) * B0 * S);
        std::memset(L_col1, 0, sizeof(float) * B0 * S);
        for (int b0 = 0; b0 < B0; ++b0) {
          for (int b1 = 0; b1 < B1; ++b1) {
            const float mn = M_norm[b0 * B1 + b1];
            const float wn = W_norm[b0 * B1 + b1];
            M_col0[b1 * S + b0] = mn;
            W_col0[b1 * S + b0] = wn;
            M_col1[b0 * S + b1] = mn;
            L_col1[b0 * S + b1] = mn - wn;
          }
        }
        alignas(32) float m0_pad[S] = {0.0f};
        alignas(32) float m1_pad[S] = {0.0f};
        for (int b = 0; b < B0; ++b) m0_pad[b] = mass0[b];
        for (int b = 0; b < B1; ++b) m1_pad[b] = mass1[b];

        reg0.assign(static_cast<size_t>(slots) * S, 0.0f);
        reg1.assign(static_cast<size_t>(slots) * S, 0.0f);
        avg0.assign(static_cast<size_t>(slots) * S, 0.0f);
        avg1.assign(static_cast<size_t>(slots) * S, 0.0f);
        if constexpr (UsePCFR) {
          last_r0.assign(static_cast<size_t>(slots) * S, 0.0f);
          last_r1.assign(static_cast<size_t>(slots) * S, 0.0f);
        }

        float* r0_ptr = reg0.data();
        float* r1_ptr = reg1.data();
        float* lr0_ptr = UsePCFR ? last_r0.data() : nullptr;
        float* lr1_ptr = UsePCFR ? last_r1.data() : nullptr;
        float* a0_ptr = avg0.data();
        float* a1_ptr = avg1.data();

        load_warm(S, S, r0_ptr, r1_ptr);

        auto cfr_avx2 = [&](auto& self, int p, int nid, const float* __restrict my_r,
                            const float* __restrict opp_r, float weight, float dcfr_pos,
                            float* __restrict out_ev) -> void {
          const FlatNode& nd = nds[nid];
          const int Bopp = (p == 0) ? B1 : B0;
          if (nd.type == 1) {
            if (all_zero_avx2<K>(opp_r)) {
              for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, _mm256_setzero_ps());
              return;
            }
            const float scale = (nd.player != p) ? (nd.pot - nd.added[p]) : (-nd.added[p]);
            matvec_scaled_avx2<K>((p == 0) ? M_col0 : M_col1, opp_r, out_ev, Bopp, scale);
            return;
          }
          if (nd.type == 2) {
            if (all_zero_avx2<K>(opp_r)) {
              for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, _mm256_setzero_ps());
              return;
            }
            matvec_showdown_avx2<K>((p == 0) ? W_col0 : L_col1, (p == 0) ? M_col0 : M_col1,
                                    opp_r, out_ev, Bopp, nd.pot, nd.added[p]);
            return;
          }

          const int na = nd.n_children;
          if (nd.player == p) {
            float* reg = (p == 0) ? r0_ptr : r1_ptr;
            float* lr = (p == 0) ? lr0_ptr : lr1_ptr;
            float* avg = (p == 0) ? a0_ptr : a1_ptr;
            alignas(32) float strat[16 * S];
            alignas(32) float child_ev[16 * S];
            alignas(32) float next_my[S];
            compute_strat_avx2<K, UsePCFR>(reg, lr, nd.slot_off, na, strat);

            __m256 oev[K];
            for (int k = 0; k < K; ++k) oev[k] = _mm256_setzero_ps();
            const __m256 vw = _mm256_set1_ps(weight);
            for (int a = 0; a < na; ++a) {
              const float* sa = strat + a * S;
              float* avga = avg + static_cast<size_t>(nd.slot_off + a) * S;
              for (int k = 0; k < K; ++k) {
                __m256 vs = _mm256_load_ps(sa + 8 * k);
                __m256 mr = _mm256_mul_ps(_mm256_load_ps(my_r + 8 * k), vs);
                _mm256_store_ps(next_my + 8 * k, mr);
                __m256 av = _mm256_fmadd_ps(vw, mr, _mm256_loadu_ps(avga + 8 * k));
                _mm256_storeu_ps(avga + 8 * k, av);
              }
              float* cev = child_ev + a * S;
              self(self, p, nd.first_child + a, next_my, opp_r, weight, dcfr_pos, cev);
              for (int k = 0; k < K; ++k) {
                oev[k] = _mm256_fmadd_ps(_mm256_load_ps(sa + 8 * k), _mm256_load_ps(cev + 8 * k), oev[k]);
              }
            }
            for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, oev[k]);

            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vdp = _mm256_set1_ps(dcfr_pos);
            for (int a = 0; a < na; ++a) {
              const float* cev = child_ev + a * S;
              float* ra = reg + static_cast<size_t>(nd.slot_off + a) * S;
              if constexpr (UsePCFR) {
                float* lra = lr + static_cast<size_t>(nd.slot_off + a) * S;
                for (int k = 0; k < K; ++k) {
                  __m256 inst = _mm256_sub_ps(_mm256_load_ps(cev + 8 * k), oev[k]);
                  __m256 nr = _mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(ra + 8 * k), inst), vzero);
                  _mm256_storeu_ps(ra + 8 * k, nr);
                  _mm256_storeu_ps(lra + 8 * k, inst);
                }
              } else {
                for (int k = 0; k < K; ++k) {
                  __m256 inst = _mm256_sub_ps(_mm256_load_ps(cev + 8 * k), oev[k]);
                  __m256 rp = _mm256_max_ps(_mm256_loadu_ps(ra + 8 * k), vzero);
                  __m256 nr = _mm256_fmadd_ps(rp, vdp, inst);
                  _mm256_storeu_ps(ra + 8 * k, nr);
                }
              }
            }
          } else {
            const float* reg = (p == 0) ? r1_ptr : r0_ptr;
            const float* lr = (p == 0) ? lr1_ptr : lr0_ptr;
            alignas(32) float strat[16 * S];
            alignas(32) float next_opp[S];
            alignas(32) float child_ev[S];
            compute_strat_avx2<K, UsePCFR>(reg, lr, nd.slot_off, na, strat);

            __m256 oev[K];
            for (int k = 0; k < K; ++k) oev[k] = _mm256_setzero_ps();
            const __m256 veps = _mm256_set1_ps(1e-18f);
            for (int a = 0; a < na; ++a) {
              const float* sa = strat + a * S;
              __m256 mx = _mm256_setzero_ps();
              for (int k = 0; k < K; ++k) {
                __m256 v = _mm256_mul_ps(_mm256_load_ps(opp_r + 8 * k), _mm256_load_ps(sa + 8 * k));
                _mm256_store_ps(next_opp + 8 * k, v);
                mx = _mm256_max_ps(mx, v);
              }
              if (_mm256_movemask_ps(_mm256_cmp_ps(mx, veps, _CMP_GT_OQ)) == 0) continue;
              self(self, p, nd.first_child + a, my_r, next_opp, weight, dcfr_pos, child_ev);
              for (int k = 0; k < K; ++k) oev[k] = _mm256_add_ps(oev[k], _mm256_load_ps(child_ev + 8 * k));
            }
            for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, oev[k]);
          }
        };

        alignas(32) float tmp_ev[S];
        for (int t = 0; t < T_run; ++t) {
          const float tf_w = static_cast<float>(t + 1);
          const float w_t = tf_w * tf_w;
          const float tf_d = static_cast<float>(t_offset + t + 1);
          const float t15 = tf_d * std::sqrt(tf_d);
          const float dcfr_pos = t15 / (t15 + 1.0f);
          cfr_avx2(cfr_avx2, 0, 0, m0_pad, m1_pad, w_t, dcfr_pos, tmp_ev);
          cfr_avx2(cfr_avx2, 1, 0, m1_pad, m0_pad, w_t, dcfr_pos, tmp_ev);
        }
        save_warm(S, S, r0_ptr, r1_ptr);

        // Normalize avg strategies (contiguous AVX2)
        auto norm_avx2 = [&](int q, float* avg_ptr) {
          const __m256 veps = _mm256_set1_ps(1e-18f);
          const __m256 vone = _mm256_set1_ps(1.0f);
          for (const FlatNode& nd : tree.nodes) {
            if (nd.type != 0 || nd.player != q) continue;
            const int na = nd.n_children;
            const __m256 vinv_na = _mm256_set1_ps(1.0f / static_cast<float>(na));
            __m256 sum[K];
            for (int k = 0; k < K; ++k) sum[k] = _mm256_setzero_ps();
            for (int a = 0; a < na; ++a) {
              const float* p = avg_ptr + static_cast<size_t>(nd.slot_off + a) * S;
              for (int k = 0; k < K; ++k) sum[k] = _mm256_add_ps(sum[k], _mm256_loadu_ps(p + 8 * k));
            }
            __m256 inv[K], mask[K];
            for (int k = 0; k < K; ++k) {
              mask[k] = _mm256_cmp_ps(sum[k], veps, _CMP_GT_OQ);
              inv[k] = _mm256_div_ps(vone, _mm256_blendv_ps(vone, sum[k], mask[k]));
            }
            for (int a = 0; a < na; ++a) {
              float* p = avg_ptr + static_cast<size_t>(nd.slot_off + a) * S;
              for (int k = 0; k < K; ++k) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(p + 8 * k), inv[k]);
                _mm256_storeu_ps(p + 8 * k, _mm256_blendv_ps(vinv_na, v, mask[k]));
              }
            }
          }
        };
        norm_avx2(0, a0_ptr);
        norm_avx2(1, a1_ptr);

        auto eval_avx2 = [&](auto& self, int p, int nid, const float* __restrict opp_r,
                             float* __restrict out_ev) -> void {
          const FlatNode& nd = nds[nid];
          const int Bopp = (p == 0) ? B1 : B0;
          if (nd.type == 1) {
            if (all_zero_avx2<K>(opp_r)) {
              for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, _mm256_setzero_ps());
              return;
            }
            const float scale = (nd.player != p) ? (nd.pot - nd.added[p]) : (-nd.added[p]);
            matvec_scaled_avx2<K>((p == 0) ? M_col0 : M_col1, opp_r, out_ev, Bopp, scale);
            return;
          }
          if (nd.type == 2) {
            if (all_zero_avx2<K>(opp_r)) {
              for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, _mm256_setzero_ps());
              return;
            }
            matvec_showdown_avx2<K>((p == 0) ? W_col0 : L_col1, (p == 0) ? M_col0 : M_col1,
                                    opp_r, out_ev, Bopp, nd.pot, nd.added[p]);
            return;
          }
          const int na = nd.n_children;
          if (nd.player == p) {
            const float* avg = (p == 0) ? a0_ptr : a1_ptr;
            alignas(32) float child_ev[S];
            __m256 oev[K];
            for (int k = 0; k < K; ++k) oev[k] = _mm256_setzero_ps();
            for (int a = 0; a < na; ++a) {
              self(self, p, nd.first_child + a, opp_r, child_ev);
              const float* sa = avg + static_cast<size_t>(nd.slot_off + a) * S;
              for (int k = 0; k < K; ++k)
                oev[k] = _mm256_fmadd_ps(_mm256_loadu_ps(sa + 8 * k), _mm256_load_ps(child_ev + 8 * k), oev[k]);
            }
            for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, oev[k]);
          } else {
            const float* avg = (p == 0) ? a1_ptr : a0_ptr;
            alignas(32) float next_opp[S];
            alignas(32) float child_ev[S];
            __m256 oev[K];
            for (int k = 0; k < K; ++k) oev[k] = _mm256_setzero_ps();
            const __m256 veps = _mm256_set1_ps(1e-18f);
            for (int a = 0; a < na; ++a) {
              const float* sa = avg + static_cast<size_t>(nd.slot_off + a) * S;
              __m256 mx = _mm256_setzero_ps();
              for (int k = 0; k < K; ++k) {
                __m256 v = _mm256_mul_ps(_mm256_load_ps(opp_r + 8 * k), _mm256_loadu_ps(sa + 8 * k));
                _mm256_store_ps(next_opp + 8 * k, v);
                mx = _mm256_max_ps(mx, v);
              }
              if (_mm256_movemask_ps(_mm256_cmp_ps(mx, veps, _CMP_GT_OQ)) == 0) continue;
              self(self, p, nd.first_child + a, next_opp, child_ev);
              for (int k = 0; k < K; ++k) oev[k] = _mm256_add_ps(oev[k], _mm256_load_ps(child_ev + 8 * k));
            }
            for (int k = 0; k < K; ++k) _mm256_store_ps(out_ev + 8 * k, oev[k]);
          }
        };

        alignas(32) float c0[S], c1[S];
        eval_avx2(eval_avx2, 0, 0, m1_pad, c0);
        eval_avx2(eval_avx2, 1, 0, m0_pad, c1);
        for (int b = 0; b < B0; ++b) cfv0_avg[b] = c0[b];
        for (int b = 0; b < B1; ++b) cfv1_avg[b] = c1[b];
      };

      auto dispatch_pcfr = [&](auto k_tag) {
        if (use_pcfr) run_avx2(k_tag, std::true_type{});
        else run_avx2(k_tag, std::false_type{});
      };
      if (B_hi <= 8) dispatch_pcfr(std::integral_constant<int, 1>{});
      else if (B_hi <= 16) dispatch_pcfr(std::integral_constant<int, 2>{});
      else if (B_hi <= 24) dispatch_pcfr(std::integral_constant<int, 3>{});
      else if (B_hi <= 32) dispatch_pcfr(std::integral_constant<int, 4>{});
      else if (B_hi <= 40) dispatch_pcfr(std::integral_constant<int, 5>{});
      else if (B_hi <= 48) dispatch_pcfr(std::integral_constant<int, 6>{});
      else if (B_hi <= 56) dispatch_pcfr(std::integral_constant<int, 7>{});
      else dispatch_pcfr(std::integral_constant<int, 8>{});
    } else
#endif
    {
    reg0.assign(static_cast<size_t>(slots) * B0, 0.0f);
    reg1.assign(static_cast<size_t>(slots) * B1, 0.0f);
    last_r0.assign(static_cast<size_t>(slots) * B0, 0.0f);
    last_r1.assign(static_cast<size_t>(slots) * B1, 0.0f);
    avg0.assign(static_cast<size_t>(slots) * B0, 0.0f);
    avg1.assign(static_cast<size_t>(slots) * B1, 0.0f);

    load_warm(B0, B1, reg0.data(), reg1.data());

    // Compute strategy at a decision node for player q into strat[a * Bq + b]
    auto compute_strat = [&](int q, int slot_off, int na, float* strat) {
      const int Bq = (q == 0) ? B0 : B1;
      const float* reg = (q == 0) ? reg0.data() : reg1.data();
      const float* lr = (q == 0) ? last_r0.data() : last_r1.data();
      const float inv_na = 1.0f / static_cast<float>(na);
      for (int b = 0; b < Bq; ++b) {
        float sum = 0.0f;
        for (int a = 0; a < na; ++a) {
          const size_t idx = static_cast<size_t>(slot_off + a) * Bq + b;
          float v = reg[idx] + (use_pcfr ? lr[idx] : 0.0f);
          if (v < 0.0f) v = 0.0f;
          strat[a * Bq + b] = v;
          sum += v;
        }
        if (sum > 1e-18f) {
          const float inv = 1.0f / sum;
          for (int a = 0; a < na; ++a) strat[a * Bq + b] *= inv;
        } else {
          for (int a = 0; a < na; ++a) strat[a * Bq + b] = inv_na;
        }
      }
    };

    // Recursive CFR traversal for player p
    auto cfr_traverse = [&](auto& self, int p, int nid, const float* my_r, const float* opp_r,
                            float weight, float dcfr_pos, float* out_ev) -> void {
      const FlatNode& nd = nds[nid];
      const int Bmy = (p == 0) ? B0 : B1;
      const int Bopp = (p == 0) ? B1 : B0;

      if (nd.type == 1) {  // fold
        if (all_zero(opp_r, Bopp)) {
          std::memset(out_ev, 0, sizeof(float) * Bmy);
          return;
        }
        const float scale = (nd.player != p) ? (nd.pot - nd.added[p]) : (-nd.added[p]);
        const float* Mmat = (p == 0) ? M_norm : M_norm_T;
        matvec_scaled(Mmat, opp_r, out_ev, Bmy, Bopp, scale);
        return;
      }
      if (nd.type == 2) {  // showdown
        if (all_zero(opp_r, Bopp)) {
          std::memset(out_ev, 0, sizeof(float) * Bmy);
          return;
        }
        const float* Wmat = (p == 0) ? W_norm : L_norm_T;
        const float* Mmat = (p == 0) ? M_norm : M_norm_T;
        matvec_showdown(Wmat, Mmat, opp_r, out_ev, Bmy, Bopp, nd.pot, nd.added[p]);
        return;
      }

      const int na = nd.n_children;
      if (nd.player == p) {
        float strat[16 * 64];
        compute_strat(p, nd.slot_off, na, strat);

        float* avg = (p == 0) ? avg0.data() : avg1.data();
        float* reg = (p == 0) ? reg0.data() : reg1.data();
        float* lr = (p == 0) ? last_r0.data() : last_r1.data();

        float child_ev[16 * 64];
        float next_my[64];
        std::memset(out_ev, 0, sizeof(float) * Bmy);

        for (int a = 0; a < na; ++a) {
          const float* sa = strat + a * Bmy;
          float* avga = avg + static_cast<size_t>(nd.slot_off + a) * Bmy;
          for (int b = 0; b < Bmy; ++b) {
            const float mr = my_r[b] * sa[b];
            next_my[b] = mr;
            avga[b] += weight * mr;
          }
          self(self, p, nd.first_child + a, next_my, opp_r, weight, dcfr_pos, child_ev + a * Bmy);
          const float* cev = child_ev + a * Bmy;
          for (int b = 0; b < Bmy; ++b) out_ev[b] += sa[b] * cev[b];
        }

        for (int a = 0; a < na; ++a) {
          const float* cev = child_ev + a * Bmy;
          float* ra = reg + static_cast<size_t>(nd.slot_off + a) * Bmy;
          float* lra = lr + static_cast<size_t>(nd.slot_off + a) * Bmy;
          if (use_pcfr) {
            for (int b = 0; b < Bmy; ++b) {
              const float inst = cev[b] - out_ev[b];
              float nr = ra[b] + inst;
              ra[b] = nr > 0.0f ? nr : 0.0f;
              lra[b] = inst;
            }
          } else {
            for (int b = 0; b < Bmy; ++b) {
              const float inst = cev[b] - out_ev[b];
              float r_prev = ra[b];
              ra[b] = (r_prev > 0.0f ? r_prev * dcfr_pos : 0.0f) + inst;
            }
          }
        }
      } else {
        float strat[16 * 64];
        compute_strat(1 - p, nd.slot_off, na, strat);
        float next_opp[64];
        float child_ev[64];
        std::memset(out_ev, 0, sizeof(float) * Bmy);
        for (int a = 0; a < na; ++a) {
          const float* sa = strat + a * Bopp;
          bool any = false;
          for (int b = 0; b < Bopp; ++b) {
            const float v = opp_r[b] * sa[b];
            next_opp[b] = v;
            if (v > 1e-18f) any = true;
          }
          if (!any) continue;
          self(self, p, nd.first_child + a, my_r, next_opp, weight, dcfr_pos, child_ev);
          for (int b = 0; b < Bmy; ++b) out_ev[b] += child_ev[b];
        }
      }
    };

    float tmp_ev[64];
    for (int t = 0; t < T_run; ++t) {
      const float w_t = static_cast<float>((t + 1) * (t + 1));
      const float tf_d = static_cast<float>(t_offset + t + 1);
      const float t15 = tf_d * std::sqrt(tf_d);
      const float dcfr_pos = t15 / (t15 + 1.0f);
      cfr_traverse(cfr_traverse, 0, 0, mass0, mass1, w_t, dcfr_pos, tmp_ev);
      cfr_traverse(cfr_traverse, 1, 0, mass1, mass0, w_t, dcfr_pos, tmp_ev);
    }

    save_warm(B0, B1, reg0.data(), reg1.data());

    // 6) Normalize average strategies and run ONE exact profile evaluation (guaranteed zero-sum!)
    auto normalize_avg = [&](int q, std::vector<float>& avg_s) {
      const int Bq = (q == 0) ? B0 : B1;
      for (const FlatNode& nd : tree.nodes) {
        if (nd.type != 0 || nd.player != q) continue;
        const int na = nd.n_children;
        const float inv_na = 1.0f / static_cast<float>(na);
        for (int b = 0; b < Bq; ++b) {
          float sum = 0.0f;
          for (int a = 0; a < na; ++a) sum += avg_s[static_cast<size_t>(nd.slot_off + a) * Bq + b];
          if (sum > 1e-18f) {
            const float inv = 1.0f / sum;
            for (int a = 0; a < na; ++a) avg_s[static_cast<size_t>(nd.slot_off + a) * Bq + b] *= inv;
          } else {
            for (int a = 0; a < na; ++a) avg_s[static_cast<size_t>(nd.slot_off + a) * Bq + b] = inv_na;
          }
        }
      }
    };
    normalize_avg(0, avg0);
    normalize_avg(1, avg1);

    auto eval_profile = [&](auto& self, int p, int nid, const float* opp_r, float* out_ev) -> void {
      const FlatNode& nd = nds[nid];
      const int Bmy = (p == 0) ? B0 : B1;
      const int Bopp = (p == 0) ? B1 : B0;
      if (nd.type == 1) {
        if (all_zero(opp_r, Bopp)) {
          std::memset(out_ev, 0, sizeof(float) * Bmy);
          return;
        }
        const float scale = (nd.player != p) ? (nd.pot - nd.added[p]) : (-nd.added[p]);
        const float* Mmat = (p == 0) ? M_norm : M_norm_T;
        matvec_scaled(Mmat, opp_r, out_ev, Bmy, Bopp, scale);
        return;
      }
      if (nd.type == 2) {
        if (all_zero(opp_r, Bopp)) {
          std::memset(out_ev, 0, sizeof(float) * Bmy);
          return;
        }
        const float* Wmat = (p == 0) ? W_norm : L_norm_T;
        const float* Mmat = (p == 0) ? M_norm : M_norm_T;
        matvec_showdown(Wmat, Mmat, opp_r, out_ev, Bmy, Bopp, nd.pot, nd.added[p]);
        return;
      }
      const int na = nd.n_children;
      if (nd.player == p) {
        const float* avg = (p == 0) ? avg0.data() : avg1.data();
        float child_ev[64];
        std::memset(out_ev, 0, sizeof(float) * Bmy);
        for (int a = 0; a < na; ++a) {
          self(self, p, nd.first_child + a, opp_r, child_ev);
          const float* sa = avg + static_cast<size_t>(nd.slot_off + a) * Bmy;
          for (int b = 0; b < Bmy; ++b) out_ev[b] += sa[b] * child_ev[b];
        }
      } else {
        const float* avg = (p == 0) ? avg1.data() : avg0.data();
        float next_opp[64];
        float child_ev[64];
        std::memset(out_ev, 0, sizeof(float) * Bmy);
        for (int a = 0; a < na; ++a) {
          const float* sa = avg + static_cast<size_t>(nd.slot_off + a) * Bopp;
          bool any = false;
          for (int b = 0; b < Bopp; ++b) {
            const float v = opp_r[b] * sa[b];
            next_opp[b] = v;
            if (v > 1e-18f) any = true;
          }
          if (!any) continue;
          self(self, p, nd.first_child + a, next_opp, child_ev);
          for (int b = 0; b < Bmy; ++b) out_ev[b] += child_ev[b];
        }
      }
    };

    eval_profile(eval_profile, 0, 0, mass1, cfv0_avg);
    eval_profile(eval_profile, 1, 0, mass0, cfv1_avg);
    }

    float EV0[64], EV1[64];
    for (int b = 0; b < B0; ++b)
      EV0[b] = (W_bar0[b] > 1e-12f ? cfv0_avg[b] / W_bar0[b] : 0.5f) * root_pot;
    for (int b = 0; b < B1; ++b)
      EV1[b] = (W_bar1[b] > 1e-12f ? cfv1_avg[b] / W_bar1[b] : 0.5f) * root_pot;

    // 7) Optional intra-bucket showdown-equity residual (zero-sum preserving!)
    const uint64_t t_d = prof ? now_ns() : 0;
    if (prof) loc_cf += t_d - t_c;
    float eq_bar0[64] = {0.0f}, eq_bar1[64] = {0.0f};
    const float alpha_res = cfg_.eq_residual;
    if (alpha_res > 0.0f) {
      float eq_num0[64] = {0.0f}, eq_den0[64] = {0.0f};
      float eq_num1[64] = {0.0f}, eq_den1[64] = {0.0f};
      for (int j = 0; j < L; ++j) {
        const int h = br.sorted_h[j];
        const float rw0 = eff_r0(h) * w0_arr[j];
        if (rw0 > 0.0f) {
          eq_num0[bk0[j]] += rw0 * eq0[j];
          eq_den0[bk0[j]] += rw0;
        }
        const float rw1 = eff_r1(h) * w1_arr[j];
        if (rw1 > 0.0f) {
          eq_num1[bk1[j]] += rw1 * eq1[j];
          eq_den1[bk1[j]] += rw1;
        }
      }
      for (int b = 0; b < B0; ++b) eq_bar0[b] = eq_den0[b] > 1e-12f ? eq_num0[b] / eq_den0[b] : 0.5f;
      for (int b = 0; b < B1; ++b) eq_bar1[b] = eq_den1[b] > 1e-12f ? eq_num1[b] / eq_den1[b] : 0.5f;
    }

    const float lo_ev = -static_cast<float>(eff_stack);
    const float hi_ev = root_pot + static_cast<float>(eff_stack);

    if (use_ring && ring_bank) {
      std::lock_guard<std::mutex> lk(ring_bank->mu);
      const int rslot = chosen_slot[ri];
      const bool was_pop = ((ring_bank->pop_mask >> rslot) & 1ull) != 0;
      const float inv_scale = 1.0f / ring_bank->scale;
      int16_t* slot0 = ring_bank->d0.data() + static_cast<size_t>(rslot) * n_;
      int16_t* slot1 = ring_bank->d1.data() + static_cast<size_t>(rslot) * n_;
      for (int j = 0; j < L; ++j) {
        const int h = br.sorted_h[j];
        const int b0 = bk0[j], b1 = bk1[j];
        if (w0_arr[j] > 0.0f) {
          float v = EV0[b0];
          if (alpha_res > 0.0f) v = std::clamp(v + alpha_res * root_pot * (eq0[j] - eq_bar0[b0]), lo_ev, hi_ev);
          const float delta = v - eq0[j] * root_pot;
          const int16_t q = static_cast<int16_t>(std::clamp(std::lround(delta * inv_scale), -32767l, 32767l));
          if (was_pop) {
            ring_bank->sum0[h] += static_cast<float>(q - slot0[h]);
          } else {
            ring_bank->sum0[h] += static_cast<float>(q);
            ring_bank->cnt0[h] += 1;
          }
          slot0[h] = q;
        }
        if (w1_arr[j] > 0.0f) {
          float v = EV1[b1];
          if (alpha_res > 0.0f) v = std::clamp(v + alpha_res * root_pot * (eq1[j] - eq_bar1[b1]), lo_ev, hi_ev);
          const float delta = v - eq1[j] * root_pot;
          const int16_t q = static_cast<int16_t>(std::clamp(std::lround(delta * inv_scale), -32767l, 32767l));
          if (was_pop) {
            ring_bank->sum1[h] += static_cast<float>(q - slot1[h]);
          } else {
            ring_bank->sum1[h] += static_cast<float>(q);
            ring_bank->cnt1[h] += 1;
          }
          slot1[h] = q;
        }
      }
      ring_bank->pop_mask |= (1ull << rslot);
    } else {
      for (int j = 0; j < L; ++j) {
        const int h = br.sorted_h[j];
        const int b0 = bk0[j], b1 = bk1[j];
        if (w0_arr[j] > 0.0f) {
          float v = EV0[b0];
          if (alpha_res > 0.0f) v = std::clamp(v + alpha_res * root_pot * (eq0[j] - eq_bar0[b0]), lo_ev, hi_ev);
          const double val = use_cv ? (static_cast<double>(v) - static_cast<double>(eq0[j]) * root_pot)
                                    : static_cast<double>(v);
          num0[h] += static_cast<double>(w0_arr[j]) * val;
          den0[h] += static_cast<double>(w0_arr[j]);
        }
        if (w1_arr[j] > 0.0f) {
          float v = EV1[b1];
          if (alpha_res > 0.0f) v = std::clamp(v + alpha_res * root_pot * (eq1[j] - eq_bar1[b1]), lo_ev, hi_ev);
          const double val = use_cv ? (static_cast<double>(v) - static_cast<double>(eq1[j]) * root_pot)
                                    : static_cast<double>(v);
          num1[h] += static_cast<double>(w1_arr[j]) * val;
          den1[h] += static_cast<double>(w1_arr[j]);
        }
      }
    }
    if (prof) loc_rg += now_ns() - t_d;
  }

  const uint64_t t_e = prof ? now_ns() : 0;
  if (use_cv) {
    if (pre_eq0 && pre_eq1) {
      if (use_ring && ring_bank) {
        std::lock_guard<std::mutex> lk(ring_bank->mu);
        const double sc = static_cast<double>(ring_bank->scale);
        for (int h = 0; h < n_; ++h) {
          if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
          const double d0 = ring_bank->cnt0[h] > 0 ? (ring_bank->sum0[h] / ring_bank->cnt0[h]) * sc : 0.0;
          const double d1 = ring_bank->cnt1[h] > 0 ? (ring_bank->sum1[h] / ring_bank->cnt1[h]) * sc : 0.0;
          out0[h] = static_cast<float>(static_cast<double>(pre_eq0[h]) + d0);
          out1[h] = static_cast<float>(static_cast<double>(pre_eq1[h]) + d1);
        }
      } else {
        for (int h = 0; h < n_; ++h) {
          if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
          const double d0 = den0[h] > 1e-12 ? (num0[h] / den0[h]) : 0.0;
          const double d1 = den1[h] > 1e-12 ? (num1[h] / den1[h]) : 0.0;
          out0[h] = static_cast<float>(static_cast<double>(pre_eq0[h]) + d0);
          out1[h] = static_cast<float>(static_cast<double>(pre_eq1[h]) + d1);
        }
      }
    } else {
      // Exact 48-river showdown equity baseline + sampled betting surplus delta
      const TurnEqEntry& te = get_turn_eq(it.board);
      const EquityMatrix& Wmat = *te.mat;
      const int nk = Wmat.n();
      const double kk = static_cast<double>(root_pot) / Wmat.rivers_per_pair();
      std::vector<float> x0(nk), x1(nk), wr0(nk), wr1(nk);
      double t0 = 0.0, t1 = 0.0;
      double cs0[kNumCards] = {0.0}, cs1[kNumCards] = {0.0};
      for (int t = 0; t < nk; ++t) {
        const int h = te.loc[t];
        x0[t] = r0[h];
        x1[t] = r1[h];
        t0 += r0[h]; cs0[hc_[h][0]] += r0[h]; cs0[hc_[h][1]] += r0[h];
        t1 += r1[h]; cs1[hc_[h][0]] += r1[h]; cs1[hc_[h][1]] += r1[h];
      }
      Wmat.apply(x1.data(), wr0.data(), 1);
      Wmat.apply_t(x0.data(), wr1.data(), 1);
      if (use_ring && ring_bank) {
        std::lock_guard<std::mutex> lk(ring_bank->mu);
        const double sc = static_cast<double>(ring_bank->scale);
        for (int t = 0; t < nk; ++t) {
          const int h = te.loc[t];
          const double c1 = t1 - cs1[hc_[h][0]] - cs1[hc_[h][1]] + r1[h];
          const double c0 = t0 - cs0[hc_[h][0]] - cs0[hc_[h][1]] + r0[h];
          const double eq_ev0 = c1 > 1e-12 ? (kk * wr0[t] / c1) : (0.5 * root_pot);
          const double eq_ev1 = c0 > 1e-12 ? (root_pot - kk * wr1[t] / c0) : (0.5 * root_pot);
          const double d0 = ring_bank->cnt0[h] > 0 ? (ring_bank->sum0[h] / ring_bank->cnt0[h]) * sc : 0.0;
          const double d1 = ring_bank->cnt1[h] > 0 ? (ring_bank->sum1[h] / ring_bank->cnt1[h]) * sc : 0.0;
          out0[h] = static_cast<float>(eq_ev0 + d0);
          out1[h] = static_cast<float>(eq_ev1 + d1);
        }
      } else {
        for (int t = 0; t < nk; ++t) {
          const int h = te.loc[t];
          const double c1 = t1 - cs1[hc_[h][0]] - cs1[hc_[h][1]] + r1[h];
          const double c0 = t0 - cs0[hc_[h][0]] - cs0[hc_[h][1]] + r0[h];
          const double eq_ev0 = c1 > 1e-12 ? (kk * wr0[t] / c1) : (0.5 * root_pot);
          const double eq_ev1 = c0 > 1e-12 ? (root_pot - kk * wr1[t] / c0) : (0.5 * root_pot);
          const double d0 = den0[h] > 1e-12 ? (num0[h] / den0[h]) : 0.0;
          const double d1 = den1[h] > 1e-12 ? (num1[h] / den1[h]) : 0.0;
          out0[h] = static_cast<float>(eq_ev0 + d0);
          out1[h] = static_cast<float>(eq_ev1 + d1);
        }
      }
    }
  } else {
    for (int h = 0; h < n_; ++h) {
      if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
      out0[h] = den0[h] > 1e-12 ? static_cast<float>(num0[h] / den0[h]) : 0.5f * root_pot;
      out1[h] = den1[h] > 1e-12 ? static_cast<float>(num1[h] / den1[h]) : 0.5f * root_pot;
    }
  }

  // Optional exact turn-end zero-sum post-shift (removes tiny O(1/sqrt(Kr)) sampling residual)
  const uint64_t t_f = prof ? now_ns() : 0;
  if (prof) loc_cv += t_f - t_e;
  if (cfg_.zs_post && kr < n_rem) {
    double t0 = 0.0, t1 = 0.0;
    double c0_sum[kNumCards] = {0.0}, c1_sum[kNumCards] = {0.0};
    for (int h = 0; h < n_; ++h) {
      if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
      t0 += r0[h];
      c0_sum[hc_[h][0]] += r0[h];
      c0_sum[hc_[h][1]] += r0[h];
      t1 += r1[h];
      c1_sum[hc_[h][0]] += r1[h];
      c1_sum[hc_[h][1]] += r1[h];
    }
    double s0 = 0.0, s1 = 0.0, z = 0.0;
    for (int h = 0; h < n_; ++h) {
      if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
      const double w0 = std::max(0.0, t1 - c1_sum[hc_[h][0]] - c1_sum[hc_[h][1]] + r1[h]);
      const double w1 = std::max(0.0, t0 - c0_sum[hc_[h][0]] - c0_sum[hc_[h][1]] + r0[h]);
      const double j0 = r0[h] * w0;
      const double j1 = r1[h] * w1;
      s0 += j0 * out0[h];
      s1 += j1 * out1[h];
      z += j0;
    }
    if (z > 1e-12) {
      const float shift = static_cast<float>(0.5 * ((s0 + s1) / z - static_cast<double>(root_pot)));
      for (int h = 0; h < n_; ++h) {
        if ((bm4 >> hc_[h][0] & 1) || (bm4 >> hc_[h][1] & 1)) continue;
        out0[h] -= shift;
        out1[h] -= shift;
      }
    }
  }
  if (out_coverage) {
    if (no_betting || !use_ring || !ring_bank) {
      *out_coverage = 1.0f;
    } else {
      const int n_pop = __builtin_popcountll(ring_bank->pop_mask);
      *out_coverage = std::min(1.0f, static_cast<float>(n_pop) / static_cast<float>(std::max(1, n_rem)));
    }
  }
  if (prof) {
    loc_zs += now_ns() - t_f;
    prof_ranks_eq_ns_.fetch_add(loc_re, std::memory_order_relaxed);
    prof_buckets_mw_ns_.fetch_add(loc_bm, std::memory_order_relaxed);
    prof_cfr_ns_.fetch_add(loc_cf, std::memory_order_relaxed);
    prof_ring_ns_.fetch_add(loc_rg, std::memory_order_relaxed);
    prof_cv_ns_.fetch_add(loc_cv, std::memory_order_relaxed);
    prof_zs_ns_.fetch_add(loc_zs, std::memory_order_relaxed);
  }
}

void BucketRiverLeaf::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  static const std::vector<uint8_t> empty_mask;
  eval_with_coverage(items, empty_mask, v0, v1, nullptr);
}

void BucketRiverLeaf::eval_with_coverage(const std::vector<LeafItem>& items, const std::vector<uint8_t>& update_mask,
                                         std::vector<float>* v0, std::vector<float>* v1, std::vector<float>* coverage) {
  const auto t0 = std::chrono::steady_clock::now();
  const int m = static_cast<int>(items.size());
  const uint64_t iter_call = static_cast<uint64_t>(calls_);
  ++calls_;
  items_seen_ += m;
  if (coverage) coverage->assign(m, 0.0f);

  const bool has_mask = (static_cast<int>(update_mask.size()) == m);
  std::vector<uint8_t> need_eval(m, 1);
  long active_updates = 0;
  for (int i = 0; i < m; ++i) {
    const bool upd = !has_mask || (update_mask[i] != 0);
    if (upd) {
      ++active_updates;
    } else if (cfg_.ring_cv != 0) {
      const int eff_stack = std::min(items[i].stack[0], items[i].stack[1]);
      if (eff_stack > 0) {
        const int tc = items[i].board.size() >= 4 ? items[i].board[3] : 0;
        const uint64_t rkey = (static_cast<uint64_t>(items[i].node) << 6) | static_cast<uint64_t>(tc);
        RingBank* rb = find_ring_bank(rkey);
        if (!rb || rb->pop_mask == 0) need_eval[i] = 0;
      }
    }
  }
  river_solves_ += active_updates * cfg_.kr;

  // Batch exact 48-river showdown equity by turn card when CV is enabled (amortizes EquityMatrix loads)
  std::vector<float> pre_eq0_buf, pre_eq1_buf;
  const bool batch_cv = (cfg_.cv_eq != 0 && cfg_.kr < 48 && m > 1);
  if (batch_cv) {
    const auto t_cv0 = cfg_.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    pre_eq0_buf.assign(static_cast<size_t>(m) * n_, 0.0f);
    pre_eq1_buf.assign(static_cast<size_t>(m) * n_, 0.0f);
    std::array<std::vector<int>, kNumCards> groups;
    std::vector<int> active_tc;
    for (int i = 0; i < m; ++i) {
      if (!need_eval[i] || items[i].board.size() < 4) continue;
      const int tc = items[i].board[3];
      if (groups[tc].empty()) active_tc.push_back(tc);
      groups[tc].push_back(i);
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(cfg_.threads) if (cfg_.threads > 1 && active_tc.size() > 1)
    for (int g = 0; g < static_cast<int>(active_tc.size()); ++g) {
      const int tc = active_tc[g];
      const auto& idxs = groups[tc];
      const int B = static_cast<int>(idxs.size());
      const TurnEqEntry& te = get_turn_eq(items[idxs[0]].board);
      const EquityMatrix& Wmat = *te.mat;
      const int nk = Wmat.n();
      const double rpp = Wmat.rivers_per_pair();
      std::vector<float> x0(static_cast<size_t>(B) * nk), x1(static_cast<size_t>(B) * nk);
      std::vector<float> wr0(static_cast<size_t>(B) * nk), wr1(static_cast<size_t>(B) * nk);
      for (int j = 0; j < B; ++j) {
        const LeafItem& item = items[idxs[j]];
        float* d0 = x0.data() + static_cast<size_t>(j) * nk;
        float* d1 = x1.data() + static_cast<size_t>(j) * nk;
        double s0 = 0.0, s1 = 0.0;
        for (int t = 0; t < nk; ++t) {
          const int h = te.loc[t];
          const float a = std::max(0.0f, item.reach[0][h]);
          const float b = std::max(0.0f, item.reach[1][h]);
          d0[t] = a;
          d1[t] = b;
          s0 += a;
          s1 += b;
        }
        if (s0 <= 0.0) std::fill(d0, d0 + nk, 1.0f);
        if (s1 <= 0.0) std::fill(d1, d1 + nk, 1.0f);
      }
      Wmat.apply(x1.data(), wr0.data(), B);
      Wmat.apply_t(x0.data(), wr1.data(), B);
      for (int j = 0; j < B; ++j) {
        const int idx = idxs[j];
        const LeafItem& item = items[idx];
        const double root_pot = static_cast<double>(item.pot);
        const double kk = root_pot / rpp;
        const float* d0 = x0.data() + static_cast<size_t>(j) * nk;
        const float* d1 = x1.data() + static_cast<size_t>(j) * nk;
        const float* w0 = wr0.data() + static_cast<size_t>(j) * nk;
        const float* w1 = wr1.data() + static_cast<size_t>(j) * nk;
        double t0_s = 0.0, t1_s = 0.0;
        double cs0[kNumCards] = {0.0}, cs1[kNumCards] = {0.0};
        for (int t = 0; t < nk; ++t) {
          const int h = te.loc[t];
          t0_s += d0[t]; cs0[hc_[h][0]] += d0[t]; cs0[hc_[h][1]] += d0[t];
          t1_s += d1[t]; cs1[hc_[h][0]] += d1[t]; cs1[hc_[h][1]] += d1[t];
        }
        float* pe0 = pre_eq0_buf.data() + static_cast<size_t>(idx) * n_;
        float* pe1 = pre_eq1_buf.data() + static_cast<size_t>(idx) * n_;
        for (int t = 0; t < nk; ++t) {
          const int h = te.loc[t];
          const double c1 = t1_s - cs1[hc_[h][0]] - cs1[hc_[h][1]] + d1[t];
          const double c0 = t0_s - cs0[hc_[h][0]] - cs0[hc_[h][1]] + d0[t];
          pe0[h] = static_cast<float>(c1 > 1e-12 ? (kk * w0[t] / c1) : (0.5 * root_pot));
          pe1[h] = static_cast<float>(c0 > 1e-12 ? (root_pot - kk * w1[t] / c0) : (0.5 * root_pot));
        }
      }
    }
    if (cfg_.profile) {
      const uint64_t dt_ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_cv0).count());
      prof_cv_ns_.fetch_add(dt_ns * static_cast<uint64_t>(cfg_.threads), std::memory_order_relaxed);
    }
  }

  std::vector<uint8_t> boost_mask;
  if (cfg_.top_reach_k > 0 && m > 0) {
    boost_mask.assign(m, 0);
    // Aggregate pot * reach0 * reach1 per turn-end node so all turn cards of a top node get consistent B
    std::unordered_map<int, double> node_w;
    node_w.reserve(64);
    for (int i = 0; i < m; ++i) {
      if (!need_eval[i]) continue;
      double s0 = 0.0, s1 = 0.0;
      const float* r0p = items[i].reach[0];
      const float* r1p = items[i].reach[1];
      for (int h = 0; h < n_; ++h) {
        if (r0p[h] > 0.0f) s0 += r0p[h];
        if (r1p[h] > 0.0f) s1 += r1p[h];
      }
      node_w[items[i].node] += static_cast<double>(items[i].pot) * s0 * s1;
    }
    std::vector<std::pair<double, int>> nw;
    nw.reserve(node_w.size());
    for (const auto& kv : node_w) nw.push_back({kv.second, kv.first});
    const int k_keep = std::min<int>(cfg_.top_reach_k, static_cast<int>(nw.size()));
    std::partial_sort(nw.begin(), nw.begin() + k_keep, nw.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::unordered_map<int, uint8_t> top_set;
    for (int k = 0; k < k_keep; ++k) top_set[nw[k].second] = 1;
    for (int i = 0; i < m; ++i) {
      if (top_set.find(items[i].node) != top_set.end()) boost_mask[i] = 1;
    }
  }

#pragma omp parallel for schedule(dynamic, 1) num_threads(cfg_.threads) if (cfg_.threads > 1 && m > 1)
  for (int i = 0; i < m; ++i) {
    if (!need_eval[i]) {
      if (coverage) (*coverage)[i] = 0.0f;
      continue;
    }
    const bool upd = !has_mask || (update_mask[i] != 0);
    const float* pe0 = batch_cv ? (pre_eq0_buf.data() + static_cast<size_t>(i) * n_) : nullptr;
    const float* pe1 = batch_cv ? (pre_eq1_buf.data() + static_cast<size_t>(i) * n_) : nullptr;
    float* cov_p = coverage ? &(*coverage)[i] : nullptr;
    const int b_ov = (!boost_mask.empty() && boost_mask[i]) ? cfg_.top_b : 0;
    const int tr_ov = (!boost_mask.empty() && boost_mask[i]) ? cfg_.top_tr : 0;
    solve_item(items[i], iter_call, v0[i], v1[i], pe0, pe1, upd, cov_p, b_ov, tr_ov);
  }

  total_wall_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace nlhe
