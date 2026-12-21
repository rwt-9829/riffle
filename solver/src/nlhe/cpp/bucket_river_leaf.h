// Online hand-abstracted (equity/rank-bucketed) exact river solver leaf.
// Plugs into the same turn-end LeafBatchFn interface as NetLeaf / RiverAvgLeaf.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "cards.h"
#include "eqmatrix.h"
#include "solver.h"
#include "tree.h"

namespace nlhe {

struct BucketRiverConfig {
  int buckets = 24;          // NLHE_RIVER_BUCKETS (4..64)
  int kr = 4;                // NLHE_RIVER_KR (1..48; >=48 => exact all rivers)
  int iters = 32;            // NLHE_RIVER_ITERS (cold iterations)
  int warm_cache = 0;        // NLHE_RIVER_WARM_CACHE (1=compact int16 AVX2 persistent river regret cache)
  int warm_share = 0;        // NLHE_RIVER_WARM_SHARE (0=(node,tc,rc), 1=(node,tc), 2=(node), 3=(node,tc,tex4))
  int warm_iters = 0;        // NLHE_RIVER_WARM_ITERS (0 => use iters when warm_cache=1; >0 => warm iters)
  float warm_decay = 0.85f;  // NLHE_RIVER_WARM_DECAY (regret decay on warm-start)
  int warm_mb = 192;         // NLHE_RIVER_WARM_MB (memory cap in MB for warm regret cache)
  int warm_t_cap = 256;      // NLHE_RIVER_WARM_T_CAP (max accumulated DCFR t_eff)
  int rr_cursor = 0;         // NLHE_RIVER_RR_CURSOR (1=per-(node,tc) round-robin river cursor)
  int exact_active = 1;      // NLHE_RIVER_EXACT_ACTIVE (1=exact 1-hand/bucket when n_active <= B_max)
  float zr_unif = 0.0f;      // NLHE_RIVER_ZR_UNIF (0=active-only; >0 mixes uniform bucket weight + 1e-6 virtual mass for zero-reach hands)
  float b_spr_slope = 0.0f;  // NLHE_RIVER_B_SPR_SLOPE (continuous B(SPR) ramp above SPR 4)
  int b_max = 24;            // NLHE_RIVER_B_MAX (upper cap for continuous B(SPR))
  float t_spr_slope = 0.0f;  // NLHE_RIVER_T_SPR_SLOPE (continuous Tr(SPR) ramp above SPR 4)
  int t_max = 128;           // NLHE_RIVER_T_MAX (upper cap for continuous Tr(SPR))
  int top_reach_k = 0;       // NLHE_RIVER_TOP_REACH_K (>0 => boost B/Tr on top-K pot*reach items/batch)
  int top_b = 24;            // NLHE_RIVER_TOP_B
  int top_tr = 64;           // NLHE_RIVER_TOP_TR
  int max_raises = 3;        // NLHE_RIVER_MAX_RAISES (<=0 => use query menu's max_raises)
  int bucket_mode = 1;       // NLHE_RIVER_BUCKET_MODE (0=shared, 1=per-player equal mass)
  float eq_residual = 1.0f;  // NLHE_RIVER_EQ_RES (intra-bucket showdown equity residual weight)
  int algo = 1;              // NLHE_RIVER_ALGO (0=DCFR(1.5,0,2), 1=PCFR+(gamma=2))
  int zs_post = 1;           // NLHE_RIVER_ZS_POST (1=exact turn-end zero-sum shift when kr<48)
  int cv_eq = 1;             // NLHE_RIVER_CV (1=exact 48-river showdown-equity control variate when kr<48)
  int ring_cv = 0;           // NLHE_RIVER_RING (1=48-river incremental delta ring buffer per (node,board4))
  int menu_mode = 0;         // NLHE_RIVER_MENU (0=query, 1=z1_allin, 2=[50,100]+allin mr=2)
  int profile = 0;           // NLHE_BUCKET_PROFILE (1=print phase timing breakdown on destruction)
  int force_scalar = 0;      // NLHE_BUCKET_SCALAR (1=force scalar CFR path for parity verification)
  int threads = 4;
  uint64_t seed = 1337;

  static BucketRiverConfig from_env(int default_threads = 4);
};

class BucketRiverLeaf {
 public:
  BucketRiverLeaf(std::vector<int> hand_ids, uint64_t deck, StreetAbstraction river_menu,
                  BucketRiverConfig cfg = {});
  ~BucketRiverLeaf();

  // Optional: share prebuilt turn-board EquityMatrices from Solver::allin_turn_matrices().
  void share_matrices(const std::vector<const EquityMatrix*>& mats);

  void operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1);

  // Hybrid ring-buffer evaluation: updates ring slots only where update_mask[i]!=0 (or all if empty),
  // skips unpopulated non-updated items (coverage[i]=0), and writes ring coverage in [0,1].
  void eval_with_coverage(const std::vector<LeafItem>& items, const std::vector<uint8_t>& update_mask,
                          std::vector<float>* v0, std::vector<float>* v1, std::vector<float>* coverage);

  const BucketRiverConfig& config() const { return cfg_; }
  long total_calls() const { return calls_; }
  long total_items() const { return items_seen_; }
  long total_river_solves() const { return river_solves_; }
  double total_wall_s() const { return total_wall_s_; }

 private:
  struct RiverBoardRanks {
    std::vector<uint16_t> sorted_h;     // local hand indices sorted by eval7 ascending
    std::vector<uint32_t> sorted_rank;  // eval7 rank corresponding to sorted_h
    std::vector<uint8_t> c0;            // card 0 of sorted_h[k]
    std::vector<uint8_t> c1;            // card 1 of sorted_h[k]
  };

  struct FlatNode {
    uint8_t type = 0;        // 0=decision, 1=fold, 2=showdown
    uint8_t player = 0;      // actor (decision) or folder (fold)
    uint8_t n_children = 0;
    uint16_t first_child = 0;
    uint16_t slot_off = 0;   // offset into regret/avg arrays
    float pot = 0.0f;        // normalized by root_pot
    float added[2] = {0.0f, 0.0f};
  };

  struct CompactRiverTree {
    std::vector<FlatNode> nodes;
    int total_slots = 0;
    int num_decisions = 0;
  };

  struct WarmState {
    uint16_t total_slots = 0;
    uint16_t t_eff = 0;
    uint8_t b0 = 0;
    uint8_t b1 = 0;
    uint8_t stride = 0;
    std::vector<float> scale;    // [num_decisions] per-decision-node max(|reg|) / 32000
    std::vector<int16_t> qreg;   // [total_slots * stride] quantized regrets (P0 slots -> reg0, P1 slots -> reg1)
  };

  struct TurnEqEntry {
    const EquityMatrix* mat = nullptr;
    std::unique_ptr<EquityMatrix> owned;
    std::vector<int> loc;  // local hand indices matching mat's hand order
  };

  struct RingBank {
    std::mutex mu;
    int n_rem = 0;
    uint32_t rr_cursor = 0;     // round-robin river slot cursor
    uint64_t pop_mask = 0;      // bit ri set iff river slot ri has been populated
    float scale = 1.0f;         // quantization unit: root_pot / 4096.0f
    std::vector<int16_t> d0;    // [n_rem * n_] quantized delta for P0
    std::vector<int16_t> d1;    // [n_rem * n_] quantized delta for P1
    std::vector<float> sum0;    // [n_] running sum of quantized d0 across populated unblocked rivers
    std::vector<float> sum1;    // [n_] running sum of quantized d1 across populated unblocked rivers
    std::vector<uint8_t> cnt0;  // [n_] count of populated unblocked rivers for P0
    std::vector<uint8_t> cnt1;  // [n_] count of populated unblocked rivers for P1
  };

  const RiverBoardRanks& get_board_ranks(const std::vector<int>& board4, int rc);
  const CompactRiverTree& get_river_tree(int pot, int eff_stack);
  const TurnEqEntry& get_turn_eq(const std::vector<int>& board4);
  RingBank& get_ring_bank(uint64_t key, int n_rem, float root_pot);
  RingBank* find_ring_bank(uint64_t key);

  void solve_item(const LeafItem& it, uint64_t iter_call, std::vector<float>& out0, std::vector<float>& out1,
                  const float* pre_eq0 = nullptr, const float* pre_eq1 = nullptr,
                  bool do_update = true, float* out_coverage = nullptr,
                  int b_override = 0, int tr_override = 0);

  std::vector<int> hand_ids_;
  std::vector<std::array<int, 2>> hc_;
  int n_ = 0;
  uint64_t deck_ = 0;
  StreetAbstraction river_menu_;
  BucketRiverConfig cfg_;

  // Caches
  std::shared_mutex rank_mu_;
  std::unordered_map<uint64_t, std::unique_ptr<RiverBoardRanks>> rank_cache_;

  std::shared_mutex tree_mu_;
  std::unordered_map<uint64_t, std::unique_ptr<CompactRiverTree>> tree_cache_;

  std::shared_mutex eq_mu_;
  std::unordered_map<uint64_t, std::unique_ptr<TurnEqEntry>> eq_cache_;

  // Sharded compact int16 warm-start state keyed by (node << 12) | (tc << 6) | rc
  static constexpr int kWarmShards = 64;
  std::array<std::mutex, kWarmShards> warm_sh_mu_;
  std::array<std::unordered_map<uint64_t, std::unique_ptr<WarmState>>, kWarmShards> warm_shards_;
  std::atomic<size_t> warm_bytes_{0};
  std::atomic<uint64_t> warm_hits_{0};
  std::atomic<uint64_t> warm_misses_{0};

  // Optional 48-river delta ring buffer keyed by (node << 6) | tc
  std::shared_mutex ring_mu_;
  std::unordered_map<uint64_t, std::unique_ptr<RingBank>> ring_cache_;

  long calls_ = 0;
  long items_seen_ = 0;
  long river_solves_ = 0;
  double total_wall_s_ = 0.0;

  std::atomic<uint64_t> prof_ranks_eq_ns_{0};
  std::atomic<uint64_t> prof_buckets_mw_ns_{0};
  std::atomic<uint64_t> prof_cfr_ns_{0};
  std::atomic<uint64_t> prof_ring_ns_{0};
  std::atomic<uint64_t> prof_cv_ns_{0};
  std::atomic<uint64_t> prof_zs_ns_{0};
};

}  // namespace nlhe
