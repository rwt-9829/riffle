// Check-down equity of both ranges on a 3, 4 or 5 card board.
// stdin: 2 x 1326 float32 reaches. stdout: 2 x 1326 float32 equities in [0, 1].
#include <cstdio>
#include <vector>

#include "binary_io.h"
#include "cards.h"
#include "equity.h"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::vector<int> board = nlhe::parse_cards(argv[1]);
  std::vector<float> in(2 * nlhe::kNumHands), out(2 * nlhe::kNumHands, 0.f);
  if (std::fread(in.data(), sizeof(float), in.size(), stdin) != in.size()) return 3;
  nlhe::checkdown_equity(board, (1ull << 52) - 1, in.data(), in.data() + nlhe::kNumHands, out.data(),
                         out.data() + nlhe::kNumHands);
  return std::fwrite(out.data(), sizeof(float), out.size(), stdout) == out.size() ? 0 : 4;
}
