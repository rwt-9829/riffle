static constexpr int widths[2][13] = {{4, 3, 3, 3, 3, 3, 2, 2, 3, 2, 4, 2, 3},
                                      {4, 3, 3, 3, 3, 2, 4, 2, 3, 3, 3, 2, 2}};
// Inputs use the native rank-major deck. No board identity or suit identity enters the model.
static constexpr int D = 18;
using X = std::array<float, D>;
inline X traits(const float* x, int a, int b, int c, int h, int k) {
  int sm[4]{}, rm[13]{}, seen = 0;
  for (int z : {a, b, c, h, k}) {
    ++sm[z % 4];
    ++rm[z / 4];
    seen |= 2 << (z / 4);
  }
  if (rm[12]) seen |= 1;
  int straight = 0;
  for (int i = 0; i < 10; ++i) straight = std::max(straight, __builtin_popcount((seen >> i) & 31));
  int lo = std::min(h, k) / 4, hi = std::max(h, k) / 4;
  int top = std::max({a, b, c}) / 4;
  int flush = std::max(sm[h % 4], sm[k % 4]);
  int fhigh = std::max(sm[h % 4] == flush ? h / 4 : -1, sm[k % 4] == flush ? k / 4 : -1);
  return {x[0],
          x[1],
          x[2],
          x[3],
          x[4],
          x[5],
          x[6],
          x[0] - x[2],
          x[4] - x[5],
          float(lo),
          float(hi),
          float((lo > top) + (hi > top)),
          float(rm[lo] + rm[hi]),
          float(lo == hi),
          float(straight),
          float(flush),
          float(fhigh),
          float(h % 4 == k % 4)};
}
