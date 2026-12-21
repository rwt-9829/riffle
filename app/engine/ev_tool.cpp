// Per-hand value of every action on the first street of a delivered strategy, when that strategy
// covers the rest of the hand (river queries, and turn or small flop queries solved with the full profile).
//
// usage: ev_tool spec.txt policy.bin < ranges (2 x 1326 float32)
// spec.txt: "board pot_start commit0 commit1 stack0 stack1", then one line per decision,
//           tab separated: player, offset, actions (space separated), board, history.
// stdout:   root values for seat 0 and 1 (2 x 1326), then for each first-street decision in file order
//           one row of 1326 per action: the acting hand's chips won (final pot share minus chips added after
//           the root), summed over the opponent hands that reach the decision. Divide by that mass for an EV.
// exit 5:   the strategy stops before the end of the hand.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "binary_io.h"
#include "cards.h"
#include "equity.h"

namespace {
constexpr int N = nlhe::kNumHands;
using Row = std::vector<float>;

struct Decision {
  int player;
  size_t offset;
  std::vector<std::string> actions;
  int record = -1;  // index among first-street decisions
};
struct Incomplete {};
struct State {
  double pot;
  int commit[2], stack[2], added[2];
};

std::unordered_map<std::string, Decision> nodes;
std::vector<float> policy;
std::vector<std::vector<Row>> recorded;
std::map<std::string, std::unique_ptr<nlhe::EquityTable>> tables;
const Row ones(N, 1.f);

// Opponent reach that shares no card with each hand.
void mass(const Row& ro, Row& out) {
  const auto& t = nlhe::hands();
  double card[52] = {}, total = 0;
  for (int h = 0; h < N; ++h) {
    card[t.cards[h][0]] += ro[h];
    card[t.cards[h][1]] += ro[h];
    total += ro[h];
  }
  for (int h = 0; h < N; ++h) out[h] = static_cast<float>(total - card[t.cards[h][0]] - card[t.cards[h][1]] + ro[h]);
}

void showdown(const std::string& board, int p, const State& s, const Row& ro, Row& out) {
  auto& table = tables[board];
  if (!table) table = std::make_unique<nlhe::EquityTable>(nlhe::parse_cards(board), (1ull << 52) - 1);
  Row eq(N, 0.f), other(N, 0.f), m(N);
  if (p == 0) table->compute(ones.data(), ro.data(), eq.data(), other.data());
  else table->compute(ro.data(), ones.data(), other.data(), eq.data());
  mass(ro, m);
  for (int h = 0; h < N; ++h) out[h] = static_cast<float>(m[h] * (eq[h] * s.pot - s.added[p]));
}

void value(const std::string& board, const std::string& hist, State s, int p, const Row& ro, Row& out);

void deal(const std::string& board, const std::string& hist, State s, int p, const Row& ro, Row& out) {
  const auto& t = nlhe::hands();
  const uint64_t used = nlhe::card_mask(nlhe::parse_cards(board));
  const double share = 1.0 / (52 - static_cast<int>(board.size() / 2) - 4);
  s.commit[0] = s.commit[1] = 0;
  std::fill(out.begin(), out.end(), 0.f);
  Row r(N), v(N);
  for (int c = 0; c < 52; ++c) {
    if (used >> c & 1) continue;
    for (int h = 0; h < N; ++h) r[h] = (t.cards[h][0] == c || t.cards[h][1] == c) ? 0.f : ro[h];
    const std::string card = nlhe::card_str(c);
    value(board + card, hist + (hist.empty() ? "/" : " /") + card, s, p, r, v);
    for (int h = 0; h < N; ++h)
      if (t.cards[h][0] != c && t.cards[h][1] != c) out[h] += static_cast<float>(share * v[h]);
  }
}

void value(const std::string& board, const std::string& hist, State s, int p, const Row& ro, Row& out) {
  auto it = nodes.find(board + "|" + hist);
  if (it == nodes.end()) throw Incomplete{};
  const Decision& d = it->second;
  const int a = d.player, A = static_cast<int>(d.actions.size());
  std::vector<Row> child(A, Row(N));
  Row r(N);
  std::fill(out.begin(), out.end(), 0.f);
  for (int i = 0; i < A; ++i) {
    const std::string& token = d.actions[i];
    const float* prob = policy.data() + d.offset + static_cast<size_t>(i) * N;
    const Row* reach = &ro;
    if (a != p) {
      for (int h = 0; h < N; ++h) r[h] = ro[h] * (prob[h] > 0 ? prob[h] : 0.f);
      reach = &r;
    }
    State n = s;
    const std::string next = hist.empty() ? token : hist + " " + token;
    if (token == "f") {
      Row m(N);
      mass(*reach, m);
      const double win = a == p ? -double(n.added[p]) : n.pot - n.added[p];
      for (int h = 0; h < N; ++h) child[i][h] = static_cast<float>(m[h] * win);
    } else {
      int add = 0;
      if (token == "c") add = std::min(n.commit[1 - a] - n.commit[a], n.stack[a]);
      else if (token[0] == 'b') add = std::stoi(token.substr(1)) - n.commit[a];
      n.commit[a] += add, n.stack[a] -= add, n.added[a] += add, n.pot += add;
      if (token == "c" && n.commit[1 - a] > n.commit[a]) {  // return the uncalled part of a larger bet
        const int back = n.commit[1 - a] - n.commit[a];
        n.commit[1 - a] -= back, n.stack[1 - a] += back, n.added[1 - a] -= back, n.pot -= back;
      }
      const bool closes = token == "c" || (token == "x" && !nodes.count(board + "|" + next));
      if (!closes) value(board, next, n, p, *reach, child[i]);
      else if (board.size() == 10 || n.stack[0] == 0 || n.stack[1] == 0) showdown(board, p, n, *reach, child[i]);
      else deal(board, next, n, p, *reach, child[i]);
    }
    if (a == p)
      for (int h = 0; h < N; ++h) out[h] += (prob[h] > 0 ? prob[h] : 0.f) * child[i][h];
    else
      for (int h = 0; h < N; ++h) out[h] += child[i][h];
  }
  if (a == p && d.record >= 0) recorded[d.record] = std::move(child);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    std::ifstream spec(argv[1]);
    std::string root, line;
    State s{};
    spec >> root >> s.pot >> s.commit[0] >> s.commit[1] >> s.stack[0] >> s.stack[1];
    s.pot += s.commit[0] + s.commit[1];
    std::getline(spec, line);
    int count = 0;
    while (std::getline(spec, line)) {
      std::vector<std::string> f;
      std::stringstream row(line);
      for (std::string x; std::getline(row, x, '\t');) f.push_back(x);
      if (f.size() == 4) f.push_back("");
      if (f.size() != 5) return 3;
      Decision d{std::stoi(f[0]), std::stoull(f[1]), {}, f[3] == root ? count++ : -1};
      std::stringstream actions(f[2]);
      for (std::string x; actions >> x;) d.actions.push_back(x);
      nodes[f[3] + "|" + f[4]] = d;
    }
    std::ifstream bin(argv[2], std::ios::binary | std::ios::ate);
    policy.resize(static_cast<size_t>(bin.tellg()) / sizeof(float));
    bin.seekg(0);
    bin.read(reinterpret_cast<char*>(policy.data()), policy.size() * sizeof(float));
    for (const auto& kv : nodes)
      if (kv.second.offset + kv.second.actions.size() * N > policy.size()) return 3;
    Row range[2] = {Row(N), Row(N)}, top[2] = {Row(N), Row(N)};
    for (auto& r : range)
      if (std::fread(r.data(), sizeof(float), N, stdin) != static_cast<size_t>(N)) return 3;
    const auto& t = nlhe::hands();
    const uint64_t used = nlhe::card_mask(nlhe::parse_cards(root));
    for (auto& r : range)
      for (int h = 0; h < N; ++h)
        if ((used >> t.cards[h][0] & 1) || (used >> t.cards[h][1] & 1)) r[h] = 0.f;
    recorded.resize(count);
    for (int p = 0; p < 2; ++p) value(root, "", s, p, range[1 - p], top[p]);
    for (auto& r : top) std::fwrite(r.data(), sizeof(float), N, stdout);
    // File order of the first-street decisions.
    std::vector<const Decision*> order(count);
    for (const auto& kv : nodes)
      if (kv.second.record >= 0) order[kv.second.record] = &kv.second;
    for (int i = 0; i < count; ++i) {
      if (recorded[i].size() != order[i]->actions.size()) return 4;
      for (const Row& r : recorded[i]) std::fwrite(r.data(), sizeof(float), N, stdout);
    }
  } catch (const Incomplete&) {
    return 5;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
