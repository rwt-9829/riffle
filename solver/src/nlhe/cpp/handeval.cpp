#include "cards.h"

namespace nlhe {
namespace {

// Highest straight in a 13-bit rank mask, returned as the top rank (3..12), or -1.
// The wheel (A2345) has top rank 3.
int straight_top(uint32_t m) {
  for (int top = 12; top >= 4; --top) {
    uint32_t w = 0x1Fu << (top - 4);
    if ((m & w) == w) return top;
  }
  if ((m & 0x100Fu) == 0x100Fu) return 3;
  return -1;
}

uint32_t pack(int category, const int* ranks, int k) {
  uint32_t v = static_cast<uint32_t>(category) << 20;
  for (int i = 0; i < 5; ++i) v |= static_cast<uint32_t>(i < k ? ranks[i] : 0) << (16 - 4 * i);
  return v;
}

// Top k ranks set in mask, descending.
int top_ranks(uint32_t m, int* out, int k) {
  int n = 0;
  for (int r = 12; r >= 0 && n < k; --r)
    if (m >> r & 1) out[n++] = r;
  return n;
}

}  // namespace

uint32_t eval7(const int* cards, int n) {
  uint32_t suit_mask[4] = {0, 0, 0, 0};
  int count[13] = {0};
  for (int i = 0; i < n; ++i) {
    int r = cards[i] >> 2, s = cards[i] & 3;
    suit_mask[s] |= 1u << r;
    ++count[r];
  }
  int ranks[5];
  for (int s = 0; s < 4; ++s) {
    if (__builtin_popcount(suit_mask[s]) >= 5) {
      int st = straight_top(suit_mask[s]);
      if (st >= 0) {
        ranks[0] = st;
        return pack(8, ranks, 1);
      }
      top_ranks(suit_mask[s], ranks, 5);
      return pack(5, ranks, 5);
    }
  }
  uint32_t all = suit_mask[0] | suit_mask[1] | suit_mask[2] | suit_mask[3];
  int quad = -1, trips[2] = {-1, -1}, pairs[3] = {-1, -1, -1};
  int nt = 0, np = 0;
  for (int r = 12; r >= 0; --r) {
    if (count[r] == 4) quad = r;
    else if (count[r] == 3) { if (nt < 2) trips[nt++] = r; }
    else if (count[r] == 2) { if (np < 3) pairs[np++] = r; }
  }
  if (quad >= 0) {
    ranks[0] = quad;
    top_ranks(all & ~(1u << quad), ranks + 1, 1);
    return pack(7, ranks, 2);
  }
  if (nt >= 1 && (nt >= 2 || np >= 1)) {
    ranks[0] = trips[0];
    ranks[1] = nt >= 2 ? (np >= 1 && pairs[0] > trips[1] ? pairs[0] : trips[1]) : pairs[0];
    return pack(6, ranks, 2);
  }
  int st = straight_top(all);
  if (st >= 0) {
    ranks[0] = st;
    return pack(4, ranks, 1);
  }
  if (nt == 1) {
    ranks[0] = trips[0];
    top_ranks(all & ~(1u << trips[0]), ranks + 1, 2);
    return pack(3, ranks, 3);
  }
  if (np >= 2) {
    ranks[0] = pairs[0];
    ranks[1] = pairs[1];
    top_ranks(all & ~(1u << pairs[0]) & ~(1u << pairs[1]), ranks + 2, 1);
    return pack(2, ranks, 3);
  }
  if (np == 1) {
    ranks[0] = pairs[0];
    top_ranks(all & ~(1u << pairs[0]), ranks + 1, 3);
    return pack(1, ranks, 4);
  }
  top_ranks(all, ranks, 5);
  return pack(0, ranks, 5);
}

}  // namespace nlhe
