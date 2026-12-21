// Pairwise check-down equity on a flop or turn board: W[i][j] = sum over the
// runouts (river cards, or unordered turn+river pairs) that avoid both hands
// of (1 if hand i beats hand j, 1/2 on a tie). Every disjoint pair has the
// same number `rivers_per_pair` of valid runouts; overlapping pairs have
// W = 0. Used for batched equity features and all-in runout values.
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nlhe {

// engine-net change 4 (2026-11-17): how equity tables are stored. Every entry of an equity matrix is an exact multiple
// of 1/2 (a count of runouts, at most rivers_per_pair: 44 on a turn board of the full deck, 990 on a flop board), so
// twice the value as uint8 (when every entry is <= 127.5) or uint16 (<= 32767.5) holds it exactly; the products convert
// each row block once into a float buffer that the block's sub-blocks share, and every product is the float32
// table's bit for bit (the converted row is the float32 row). kFloat32 keeps the float32 tables (tests compare the
// two; NLHE_SCALAR_ALLIN builds always use it). The default (kNarrow) applies to tables built after a change.
enum class EqStorage { kFloat32, kNarrow };
void set_eq_storage(EqStorage s);
EqStorage eq_storage();

// A row-major table of exact half-integer counts (float32, or twice the value as uint16 / uint8).
struct EqTable {
  enum Kind { kF32, kU16, kU8 };
  Kind kind = kF32;
  std::vector<float> f;
  std::vector<uint16_t> h;
  std::vector<uint8_t> b;
  // v: the float32 entries (exact multiples of 1/2, >= 0); stored narrow when s is kNarrow and every entry fits.
  void assign(const std::vector<float>& v, EqStorage s);
  float at(size_t i) const { return kind == kF32 ? f[i] : kind == kU16 ? 0.5f * h[i] : 0.5f * b[i]; }
  size_t size() const { return kind == kF32 ? f.size() : kind == kU16 ? h.size() : b.size(); }
  size_t bytes() const { return f.size() * sizeof(float) + h.size() * sizeof(uint16_t) + b.size(); }
};

class EquityMatrix {
 public:
  // hand_ids: 1326 indices (must not conflict with the board).
  EquityMatrix(const std::vector<int>& board, uint64_t deck, const std::vector<int>& hand_ids, int threads = 4);
  int n() const { return n_; }
  int rivers_per_pair() const { return rpp_; }
  const std::vector<int>& hand_ids() const { return ids_; }
  const std::vector<int>& board() const { return board_; }
  uint64_t deck() const { return deck_; }
  // W[i][j] (indices into hand_ids).
  float entry(int i, int j) const { return w_.at(static_cast<size_t>(i) * n_ + j); }
  EqTable::Kind storage() const { return w_.kind; }
  // The float32 table (bench_allin's blocked-kernel arm). Throws under narrow storage: build the matrix after
  // set_eq_storage(EqStorage::kFloat32).
  const float* f32_data() const {
    if (w_.kind != EqTable::kF32) throw std::runtime_error("EquityMatrix::f32_data: the table is stored narrow");
    return w_.f.data();
  }
  // out[i] = sum_j W[i][j] x[j] for a batch of B vectors (x: B x n, out: B x n).
  void apply(const float* x, float* out, int B) const;
  // out[j] = sum_i W[i][j] x[i] (transpose).
  void apply_t(const float* x, float* out, int B) const;
  // apply / apply_t for the listed output rows only (rows: indices into this matrix's hand order, any order; the other
  // entries of out are not written): each listed entry is apply's / apply_t's bit for bit (dl-speed L1, 2026-10-21).
  void apply_rows(const float* x, float* out, int B, const int* rows, int nrows) const;
  void apply_t_rows(const float* x, float* out, int B, const int* rows, int nrows) const;
  // Check-down equity of each of this matrix's hands against the uniform range over its hands, in 1326 layout
  // (out1326[hand_ids[i]]; other entries untouched; 0 for a hand with no disjoint hand): sum_j W[i][j] /
  // (rivers_per_pair x the hands disjoint from i). Every count is a multiple of 1/2, so the sums are exact doubles and
  // the result is checkdown_equity's with uniform reaches over these hands, bit for bit (2026-10-08: the HandNet's
  // static features on flop boards, net.cpp hand_board, in one pass over W instead of ~1,176 runout sorts).
  void uniform_equity(float* out1326) const;
  // The tables' bytes (W, its transpose and the hand list).
  size_t bytes() const { return w_.bytes() + wt_.bytes() + ids_.size() * sizeof(int); }

 private:
  int n_ = 0, rpp_ = 0, threads_ = 4;
  uint64_t deck_ = 0;
  std::vector<int> board_;
  std::vector<int> ids_;   // the hand_ids given (1326 indices)
  EqTable w_;   // n x n
  EqTable wt_;  // transpose
};

// Lane-preserving column packing (branch engine-net, change 1, 2026-11-17): apply_rows / apply_t_rows of an n-hand
// equity matrix for output rows `rows` and inputs that are zero outside the columns `cols`, bit for bit, with the
// matrix restricted to those rows and columns. The product's tile arithmetic adds column j into SIMD lane j mod 8 (j
// below n rounded down to a multiple of 8; the < 8 tail columns into lane zero after the lanes' chunks) in ascending
// order, and an input entry of zero adds an exact zero (a no-op on every accumulator reachable here; eqmatrix.cpp
// matvec_rows_tile). The packed layout keeps, per lane, that lane's columns of `cols` in ascending order, padded with
// zero columns to the longest lane, and the tail columns of `cols` after them: every output is the same chain of FMAs
// with the zero-input ones left out, so it is the full product's value bit for bit, at |cols| / n of the FMAs (plus
// the padding). The entries are given by a function of (row, column) in the full matrix's hand order, so a pack can
// be filled from any table with the same entries (the full matrix, or a matrix over other hand lists on the board).
class EquityPack {
 public:
  // n: the full matrix's order; rows: output rows (any order); cols: the input columns (ascending, distinct); entry(i,
  // j) = W[i][j] of the full matrix. tables: which restrictions are stored (kBoth; engine-wp3: kW for apply_rows only,
  // kWt for apply_t_rows only; the product of a table not stored throws).
  enum Tables { kW = 1, kWt = 2, kBoth = 3 };
  template <class Entry>
  EquityPack(int n, const std::vector<int>& rows, const std::vector<int>& cols, Entry entry, Tables tables = kBoth) {
    layout(n, rows, cols);
    for (int t = 0; t < 2; ++t) {
      if (!(tables >> t & 1)) continue;
      std::vector<float> w(static_cast<size_t>(nr_) * np_, 0.0f);
      for (int r = 0; r < nr_; ++r)
        for (int p = 0; p < np_; ++p)
          if (col_[p] >= 0) w[static_cast<size_t>(r) * np_ + p] = t == 0 ? entry(rows_[r], col_[p]) : entry(col_[p], rows_[r]);
      (t == 0 ? w_ : wt_).assign(w, eq_storage());
    }
    has_[0] = tables & kW;
    has_[1] = tables & kWt;
  }
  // False in NLHE_SCALAR_ALLIN builds, whose products are the per-vector OpenMP SIMD reduction, not the tile
  // arithmetic the packing preserves: callers then use the full matrix.
  static bool tile_products();
  int n() const { return n_; }
  int packed_width() const { return np_; }
  const std::vector<int>& rows() const { return rows_; }
  const std::vector<int>& cols() const { return cols_; }
  // For B vectors x (B x n, zero outside cols): out[b * n + rows[r]] = W.apply_rows's / W.apply_t_rows's entry, bit
  // for bit; the other entries of out are not written. threads: as EquityMatrix's (serial inside a parallel region).
  void apply_rows(const float* x, float* out, int B, int threads) const {
    if (!has_[0]) throw std::runtime_error("EquityPack: W's restriction is not stored");
    run(w_, x, out, B, threads);
  }
  void apply_t_rows(const float* x, float* out, int B, int threads) const {
    if (!has_[1]) throw std::runtime_error("EquityPack: W^T's restriction is not stored");
    run(wt_, x, out, B, threads);
  }
  size_t bytes() const { return w_.bytes() + wt_.bytes() + (rows_.size() + cols_.size() + col_.size()) * sizeof(int); }

 private:
  int n_ = 0, nr_ = 0, np_ = 0;
  bool has_[2] = {false, false};
  std::vector<int> rows_, cols_;
  std::vector<int> col_;  // packed column -> full column (-1: zero padding)
  EqTable w_, wt_;  // nr x np
  void layout(int n, const std::vector<int>& rows, const std::vector<int>& cols);
  void run(const EqTable& m, const float* x, float* out, int B, int threads) const;
};

}  // namespace nlhe
