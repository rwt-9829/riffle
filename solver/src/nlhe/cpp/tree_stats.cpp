// tree_stats: size of a public betting tree, without a solver. Usage: tree_stats config.json
// Config: root (state object, config.h), abstraction (config.h), depth_limit ("river" default: full depth;
// "preflop" / "flop" / "turn": street ends before a later street become depth-limit leaves), deck_ranks /
// deck_suits (default: full deck), hands (default: the deck hands that avoid the board; the storage estimate's hand
// count).
// Output, one JSON line: node counts by type; decision nodes per street; the depth-limit leaves (history, pot, stacks,
// SPR = smaller stack / pot); action_rows per chance depth (sum of actions over decision nodes); and inmemory_bytes,
// the storage of a default (non-compact DCFR) Solver on this tree: 3 float tables x hands x (rows_0 + K rows_1 +
// K^2 rows_2), K = deck cards not on the board (as Solver::storage_bytes for such a solver). Postflop roots only for
// the estimate (the solver has no preflop chance); preflop trees are counted, with inmemory_bytes 0.
#include <algorithm>
#include <cstdio>
#include <string>

#include "cli.h"
#include "config.h"
#include "tree.h"

using namespace nlhe;

namespace {

int run(const char* path) {
  const Json cfg = load_json_file(path);
  const State root = state_from_json(cfg.at("root"));
  const Abstraction abs = abstraction_from_json(cfg.at("abstraction"));
  TreeOptions to;
  to.depth_limit_street = street_from_name(cfg.get_str("depth_limit", "river"));
  const Tree t(root, abs, to);
  const uint64_t deck = deck_from_config(cfg);
  const uint64_t bm = card_mask(root.board);
  int deck_hands = 0;
  for (int h = 0; h < kNumHands; ++h) {
    const auto& hc = hands().cards[h];
    deck_hands += (deck >> hc[0] & 1) && (deck >> hc[1] & 1) && !(bm >> hc[0] & 1) && !(bm >> hc[1] & 1);
  }
  const long n = cfg.get_int("hands", deck_hands);
  const long K = __builtin_popcountll(deck & ~bm);

  long by_type[5] = {0, 0, 0, 0, 0}, by_street[4] = {0, 0, 0, 0}, rows[3] = {0, 0, 0};
  std::string leaves;
  int nleaves = 0;
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i) {
    const Node& nd = t.node(i);
    ++by_type[static_cast<int>(nd.type)];
    if (nd.type == NodeType::kDecision) {
      ++by_street[nd.street];
      if (nd.chance_depth < 3) rows[nd.chance_depth] += nd.num_children;
    }
    if (nd.type != NodeType::kLeaf) continue;
    char buf[256];
    std::snprintf(buf, sizeof buf, "%s{\"history\": %s, \"pot\": %d, \"stack\": [%d, %d], \"spr\": %.6f}",
                  nleaves ? ", " : "", json_escape(t.history(i, {})).c_str(), nd.pot, nd.stack[0], nd.stack[1],
                  double(std::min(nd.stack[0], nd.stack[1])) / nd.pot);
    leaves += buf;
    ++nleaves;
  }
  const double bytes = root.street == kPreflop ? 0.0 : 3.0 * 4.0 * n * (rows[0] + K * rows[1] + K * K * rows[2]);
  std::printf(
      "{\"nodes\": %zu, \"decision\": %ld, \"chance\": %ld, \"fold\": %ld, \"showdown\": %ld, \"leaf\": %ld, "
      "\"decision_by_street\": [%ld, %ld, %ld, %ld], \"action_rows\": [%ld, %ld, %ld], \"cards_left\": %ld, "
      "\"hands\": %ld, \"inmemory_bytes\": %.0f, \"leaves\": [%s]}\n",
      t.nodes().size(), by_type[0], by_type[1], by_type[2], by_type[3], by_type[4], by_street[0], by_street[1],
      by_street[2], by_street[3], rows[0], rows[1], rows[2], K, n, bytes, leaves.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  return run_tool(argc, argv, 1, "tree_stats config.json", [&] { return run(argv[1]); });
}
