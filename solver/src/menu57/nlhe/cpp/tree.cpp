#include "tree.h"

#include <algorithm>
#include <stdexcept>

namespace nlhe {

const char* street_name(int s) {
  static const char* names[] = {"preflop", "flop", "turn", "river"};
  return names[s];
}

int street_from_name(const std::string& s) {
  for (int i = 0; i < 4; ++i)
    if (s == street_name(i)) return i;
  throw std::runtime_error("unknown street: " + s);
}

namespace {
inline int pct_of(int f, int x) { return static_cast<int>((static_cast<int64_t>(f) * x + 50) / 100); }
}  // namespace

Tree::RiverSize Tree::river_size(const State& root, const Abstraction& abs) {
  if (root.street != kRiver) throw std::runtime_error("river_size requires a river");
  RiverSize size;
  Tree(root, abs, {}, &size);
  return size;
}

Tree::Tree(const State& root, const Abstraction& abs, TreeOptions opt)
    : Tree(root, abs, std::move(opt), nullptr) {}

Tree::Tree(const State& root, const Abstraction& abs, TreeOptions opt, RiverSize* size)
    : root_(root), abs_(abs), opt_(opt) {
  if (static_cast<int>(root.board.size()) != board_size_for_street(root.street))
    throw std::runtime_error("board size does not match street");
  if (root.street > opt.depth_limit_street)
    throw std::runtime_error("root street beyond depth limit");
  if (opt.expand_menu_on && opt.expand_leaves.empty())
    throw std::runtime_error("expand_menu: needs expand_leaves (the continuation menu of expanded leaves only)");
  if (!opt.expand_leaves.empty()) {
    // A-turn (TreeOptions::expand_leaves): turn roots solved to the turn's end only; A1 (flop_expand.h): flop roots
    // solved to the flop's end only.
    if (!((root.street == kTurn && opt.depth_limit_street == kTurn) ||
          (root.street == kFlop && opt.depth_limit_street == kFlop)) ||
        opt.chance_root)
      throw std::runtime_error("expand_leaves: a turn root with depth_limit_street turn, or a flop root with "
                               "depth_limit_street flop (no chance root) only");
    for (const std::string& h : opt.expand_leaves) {
      for (const auto& e : expand_hits_)
        if (e.first == h) throw std::runtime_error("expand_leaves: \"" + h + "\" is listed twice");
      expand_hits_.push_back({h, 0});
    }
  }
  Node n;
  n.type = NodeType::kDecision;
  n.street = static_cast<int8_t>(root.street);
  n.player = static_cast<int8_t>(root.to_act);
  n.pot = root.pot();
  n.stack[0] = root.stack[0];
  n.stack[1] = root.stack[1];
  n.commit[0] = root.commit[0];
  n.commit[1] = root.commit[1];
  n.last_raise = root.last_raise;
  n.num_raises = root.num_raises;
  if (opt.chance_root) {
    if (root.street >= kRiver || root.street == kPreflop || root.street + 1 > opt.depth_limit_street)
      throw std::runtime_error("chance root needs a postflop street with a later street");
    if (root.commit[0] != root.commit[1]) throw std::runtime_error("chance root needs equal commitments");
    State nx = root;
    nx.street = root.street + 1;
    nx.pot_start = root.pot();
    nx.commit[0] = nx.commit[1] = 0;
    nx.last_raise = root.bb;
    nx.num_raises = 0;
    nx.to_act = 0;
    n.type = NodeType::kChance;
    n.street = static_cast<int8_t>(nx.street);
    n.player = -1;
    n.first_child = 1;
    n.num_children = 1;
    nodes_.push_back(n);
    Node c = n;
    c.type = NodeType::kDecision;
    c.player = 0;
    c.parent = 0;
    c.token = "/";
    c.chance_depth = 1;
    c.first_child = -1;
    c.num_children = 0;
    c.commit[0] = c.commit[1] = 0;
    c.last_raise = nx.last_raise;
    c.num_raises = 0;
    nodes_.push_back(c);
    build(1, nx);
  } else {
    nodes_.push_back(n);
    build(0, root, size);
    if (size) return;
  }
  for (auto& nd : nodes_)
    if (nd.type == NodeType::kDecision) nd.storage = num_decision_++;
  for (const auto& e : expand_hits_)
    if (e.second != 1)
      throw std::runtime_error("expand_leaves: \"" + e.first + "\" is not a depth-limit leaf of this tree");
  expand_hits_.clear();
}

// Fills the children of decision node `idx` (state `s`) and recurses.
void Tree::build(int idx, const State& s, RiverSize* size, size_t history_length) {
  const int p = s.to_act, o = 1 - p;
  const int d = s.commit[o] - s.commit[p];
  const int P = s.pot();
  // TreeOptions::expand_menu: below an expanded leaf the search's own menu; everywhere else the abstraction's.
  const StreetAbstraction& a =
      opt_.expand_menu_on && nodes_[idx].chance_depth >= 1 ? opt_.expand_menu : abs_.street[s.street];
  const int cap = std::min(s.commit[p] + s.stack[p], s.commit[o] + s.stack[o]);
  const bool avail = cap > s.commit[o] && s.num_raises < a.max_raises;

  std::vector<int> targets;
  std::string line;
  if (opt_.explicit_lines) {
    line = history(idx, {});
    auto it = opt_.bets.find(line);
    if (it != opt_.bets.end()) {
      targets = it->second;
      for (int target : targets)
        if (target <= s.commit[o] || target > cap)
          throw std::runtime_error("invalid bet-to amount on line " + line);
    }
  } else if (avail) {
    if (d == 0) {
      if (opt_.split_later && s.street > kFlop && !(opt_.wide_turn && s.street == kTurn) && a.bet_sizes.size() == 2) {
        // Timed search only. Bet larger after a checked flop, smaller
        // after a bet-call. On the river select by the acting seat.
        const int big = s.street == kTurn ? P == root_.pot() : p == 1;
        targets.push_back(s.commit[p] + std::max(pct_of(a.bet_sizes[big], P), s.bb));
      } else {
        for (int f : a.bet_sizes) targets.push_back(s.commit[p] + std::max(pct_of(f, P), s.bb));
      }
    } else {
      for (int f : a.raise_sizes)
        targets.push_back(s.commit[o] + std::max(pct_of(f, P + d), s.last_raise));
    }
    const bool allow_shove = a.allin_max_pot_pct == 0 ||
        int64_t(cap - s.commit[p]) * 100 <= int64_t(a.allin_max_pot_pct) * P;
    if (!allow_shove) {
      targets.erase(std::remove_if(targets.begin(), targets.end(), [cap](int t) { return t >= cap; }), targets.end());
    }
    if (a.allin && allow_shove) targets.push_back(cap);
    for (int& t : targets) {
      if (t >= cap) t = cap;
      if (allow_shove && a.allin_threshold_pct > 0 && t - s.commit[p] >= pct_of(a.allin_threshold_pct, s.stack[p]))
        t = cap;
    }
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
  }

  struct Child {
    std::string token;
    State st;
    enum Kind { kFold, kContinue, kStreetEnd } kind;
  };
  std::vector<Child> kids;
  if (d > 0) kids.push_back({"f", s, Child::kFold});
  if (d == 0) {
    State t = s;
    bool ends = (s.street == kPreflop) ? (p == 0) : (p == 1);
    t.to_act = o;
    kids.push_back({"x", t, ends ? Child::kStreetEnd : Child::kContinue});
  } else {
    State t = s;
    int pay = std::min(d, s.stack[p]);
    t.commit[p] += pay;
    t.stack[p] -= pay;
    t.to_act = o;
    bool limp = s.street == kPreflop && p == 1 && s.num_raises == 0;
    kids.push_back({"c", t, limp ? Child::kContinue : Child::kStreetEnd});
  }
  for (int T : targets) {
    State t = s;
    t.stack[p] -= T - s.commit[p];
    t.commit[p] = T;
    t.last_raise = std::max(s.last_raise, T - s.commit[o]);
    t.num_raises += 1;
    t.to_act = o;
    kids.push_back({"b" + std::to_string(T), t, Child::kContinue});
  }

  if (opt_.explicit_lines) {
    auto it = opt_.excluded_actions.find(line);
    if (it != opt_.excluded_actions.end()) {
      const auto& excluded = it->second;
      kids.erase(std::remove_if(kids.begin(), kids.end(), [&](const Child& c) {
        return std::find(excluded.begin(), excluded.end(), c.token) != excluded.end();
      }), kids.end());
    }
    if (kids.empty()) throw std::runtime_error("no legal actions at " + line);
  }
  if (size) {
    // Allow for nodes, vector growth, parsed exchange objects, actions and
    // copies of the history string during import. Leave 1.6 GB for solver
    // tables, file data, worker scratch and the Python driver.
    ++size->nodes;
    size->rows += kids.size();
    size->estimate += 3072 + 704 * kids.size() + 8 * history_length;
    if (size->estimate >= 2400000000ULL)
      throw std::runtime_error("river profile exceeds the full-tree metadata budget");
  }
  const int first = static_cast<int>(nodes_.size());
  nodes_[idx].first_child = first;
  nodes_[idx].num_children = static_cast<int>(kids.size());
  const Node parent = nodes_[idx];
  for (size_t k = 0; k < kids.size(); ++k) {
    Node n;
    n.parent = idx;
    n.token = kids[k].token;
    n.street = parent.street;
    n.chance_depth = parent.chance_depth;
    const State& t = kids[k].st;
    n.pot = t.pot();
    n.stack[0] = t.stack[0];
    n.stack[1] = t.stack[1];
    n.commit[0] = t.commit[0];
    n.commit[1] = t.commit[1];
    n.last_raise = t.last_raise;
    n.num_raises = t.num_raises;
    for (int q = 0; q < 2; ++q)
      n.added[q] = parent.added[q] + (t.commit[q] - s.commit[q]);
    nodes_.push_back(n);
  }
  for (size_t k = 0; k < kids.size(); ++k) {
    const int ci = first + static_cast<int>(k);
    const Child& ch = kids[k];
    Node& n = nodes_[ci];
    if (ch.kind == Child::kFold) {
      n.type = NodeType::kFold;
      n.player = static_cast<int8_t>(p);
      continue;
    }
    if (ch.kind == Child::kContinue) {
      n.type = NodeType::kDecision;
      n.player = static_cast<int8_t>(ch.st.to_act);
      build(ci, ch.st, size, history_length + ch.token.size() + 1);
      continue;
    }
    // Street end.
    const State& t = ch.st;
    const bool allin = t.stack[0] == 0 || t.stack[1] == 0;
    if (allin || t.street == kRiver) {
      n.type = NodeType::kShowdown;  // remaining board (if any) dealt by chance
      continue;
    }
    if (t.street + 1 > opt_.depth_limit_street) {
      // A listed street-end leaf (TreeOptions::expand_leaves; matched at chance depth 0 only) is built below as the
      // deeper tree builds it: a turn root's as the full-depth tree (A-turn); a flop root's with the turn's betting, whose
      // own street ends come back here at chance depth 1 and are leaves (A1).
      bool expand = false;
      if (!expand_hits_.empty() && n.chance_depth == 0) {
        const std::string h = history(ci, {});
        for (auto& e : expand_hits_)
          if (e.first == h) ++e.second, expand = true;
      }
      if (!expand) {
        n.type = NodeType::kLeaf;
        continue;
      }
    }
    n.type = NodeType::kChance;
    n.street = static_cast<int8_t>(t.street + 1);
    State nx = t;
    nx.street = t.street + 1;
    nx.pot_start = t.pot();
    nx.commit[0] = nx.commit[1] = 0;
    nx.last_raise = t.bb;
    nx.num_raises = 0;
    nx.to_act = 0;
    Node c;
    c.type = NodeType::kDecision;
    c.player = 0;
    c.parent = ci;
    c.token = "/";
    c.street = static_cast<int8_t>(nx.street);
    c.chance_depth = static_cast<int8_t>(n.chance_depth + 1);
    c.pot = nx.pot();
    c.stack[0] = nx.stack[0];
    c.stack[1] = nx.stack[1];
    c.last_raise = nx.last_raise;
    c.added[0] = n.added[0];
    c.added[1] = n.added[1];
    const int di = static_cast<int>(nodes_.size());
    nodes_[ci].first_child = di;
    nodes_[ci].num_children = 1;
    nodes_.push_back(c);
    build(di, nx);
  }
  if (size) nodes_.resize(first);
}

State Tree::state_at(int node, const std::vector<int>& dealt) const {
  const Node& nd = nodes_[node];
  if (nd.type != NodeType::kDecision) throw std::runtime_error("state_at: not a decision node");
  State s;
  s.street = nd.street;
  s.board = root_.board;
  s.board.insert(s.board.end(), dealt.begin(), dealt.end());
  if (static_cast<int>(s.board.size()) != board_size_for_street(s.street))
    throw std::runtime_error("state_at: dealt cards do not match street");
  s.commit[0] = nd.commit[0];
  s.commit[1] = nd.commit[1];
  s.pot_start = nd.pot - nd.commit[0] - nd.commit[1];
  s.stack[0] = nd.stack[0];
  s.stack[1] = nd.stack[1];
  s.to_act = nd.player;
  s.last_raise = nd.last_raise;
  s.num_raises = nd.num_raises;
  s.sb = root_.sb;
  s.bb = root_.bb;
  return s;
}

std::string Tree::history(int node, const std::vector<int>& dealt) const {
  std::vector<int> path;
  for (int i = node; nodes_[i].parent >= 0; i = nodes_[i].parent) path.push_back(i);
  std::reverse(path.begin(), path.end());
  std::string out;
  size_t used = 0;
  for (int i : path) {
    if (!out.empty()) out += ' ';
    out += nodes_[i].token;
    if (nodes_[i].token == "/") {
      // A chance level deals the cards of one street: 3 on the flop, else 1.
      size_t k = nodes_[i].street == kFlop ? 3 : 1;
      for (size_t j = 0; j < k && used < dealt.size(); ++j) out += card_str(dealt[used++]);
    }
  }
  return out;
}

}  // namespace nlhe
