#include "turn_expand.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include "cards.h"
#include "dl.h"

namespace nlhe {

namespace {

std::string num_text(double x) {
  if (!std::isfinite(x)) return "null";
  std::ostringstream o;
  o.precision(12);
  o << x;
  return o.str();
}

// The keys' echo, without the closing brace (both JSON forms append their own members).
std::string keys_json_open(const TurnExpandKeys& k) {
  std::ostringstream o;
  o << "{\"rule\": \"" << k.rule << "\"";
  if (k.rule == "top_k") o << ", \"k\": " << k.k;
  else o << ", \"mass\": " << num_text(k.mass);
  o << ", \"river\": \"" << k.river << "\", \"presolve_iterations\": " << k.presolve_iterations
    << ", \"max_units\": " << num_text(k.max_units);
  return o.str();
}

std::string str_list(const std::vector<std::string>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + json_escape(v[i]);
  return o + "]";
}

}  // namespace

TurnExpandKeys turn_expand_keys(const Json& j) {
  if (j.type != Json::kObject) throw std::runtime_error("turn_expand must be an object");
  for (const auto& kv : j.obj)
    if (kv.first != "rule" && kv.first != "k" && kv.first != "mass" && kv.first != "river" &&
        kv.first != "presolve_iterations" && kv.first != "max_units")
      throw std::runtime_error("turn_expand: unknown key \"" + kv.first + "\"");
  TurnExpandKeys k;
  k.on = true;
  if (!j.has("rule") || j.at("rule").type != Json::kString ||
      (j.at("rule").str != "top_k" && j.at("rule").str != "reach_mass"))
    throw std::runtime_error("turn_expand.rule is required: \"top_k\" or \"reach_mass\" (no default)");
  k.rule = j.at("rule").str;
  auto integer = [&](const char* key, double lo, double hi) {
    const Json& v = j.at(key);
    if (v.type != Json::kNumber || !std::isfinite(v.num) || v.num != std::floor(v.num) || v.num < lo || v.num > hi)
      throw std::runtime_error(std::string("turn_expand.") + key + " must be an integer in [" +
                               std::to_string(static_cast<long>(lo)) + ", " + std::to_string(static_cast<long>(hi)) +
                               "]");
    return static_cast<int>(v.num);
  };
  if (k.rule == "top_k") {
    if (!j.has("k")) throw std::runtime_error("turn_expand.k is required with rule top_k");
    if (j.has("mass")) throw std::runtime_error("turn_expand.mass goes with rule reach_mass, not top_k");
    k.k = integer("k", 0, 1e6);
  } else {
    if (!j.has("mass")) throw std::runtime_error("turn_expand.mass is required with rule reach_mass");
    if (j.has("k")) throw std::runtime_error("turn_expand.k goes with rule top_k, not reach_mass");
    const Json& m = j.at("mass");
    if (m.type != Json::kNumber || !std::isfinite(m.num) || m.num < 0 || m.num > 1)
      throw std::runtime_error("turn_expand.mass must be a number in [0, 1]");
    k.mass = m.num;
  }
  if (!j.has("river") || j.at("river").type != Json::kString || j.at("river").str != "exact")
    throw std::runtime_error("turn_expand.river is required and must be \"exact\" (the expanded leaf's exact river "
                             "subtree, solved in the turn's own iterations)");
  if (!j.has("presolve_iterations")) throw std::runtime_error("turn_expand.presolve_iterations is required (>= 1)");
  k.presolve_iterations = integer("presolve_iterations", 1, 1e6);
  if (j.has("max_units")) {
    const Json& m = j.at("max_units");
    if (m.type != Json::kNumber || !std::isfinite(m.num) || m.num < 0)
      throw std::runtime_error("turn_expand.max_units must be a number >= 0 (0 = no cap)");
    k.max_units = m.num;
  }
  return k;
}

std::vector<LeafExpansionCost> turn_leaf_costs(const Tree& dl_tree, uint64_t deck, int hands, bool compact) {
  const State& root = dl_tree.root();
  const uint64_t off = deck & ~card_mask(root.board);
  int dummy = -1;
  for (int c = 0; c < kNumCards && dummy < 0; ++c)
    if (off >> c & 1) dummy = c;
  if (dummy < 0) throw std::runtime_error("turn_expand: no river card in the deck");
  const int K = __builtin_popcountll(off);
  std::vector<LeafExpansionCost> out;
  for (int i = 0; i < static_cast<int>(dl_tree.nodes().size()); ++i) {
    const Node& nd = dl_tree.node(i);
    if (nd.type != NodeType::kLeaf) continue;
    // The river subtree the mixed-depth tree builds below this leaf (Tree::build's chance branch): the river root with
    // the leaf's pot and stacks, player 0 to act; its shape does not depend on the river card.
    State rs;
    rs.street = kRiver;
    rs.board = root.board;
    rs.board.push_back(dummy);
    rs.pot_start = nd.pot;
    rs.stack[0] = nd.stack[0];
    rs.stack[1] = nd.stack[1];
    rs.to_act = 0;
    rs.last_raise = root.bb;
    rs.num_raises = 0;
    rs.sb = root.sb;
    rs.bb = root.bb;
    const Tree rt(rs, dl_tree.abstraction());
    LeafExpansionCost c;
    c.river_cards = K;
    c.hands = hands;
    for (const Node& r : rt.nodes()) {
      if (r.type == NodeType::kDecision) {
        ++c.river_decisions;
        c.river_actions += r.num_children;
      } else if (r.type == NodeType::kFold || r.type == NodeType::kShowdown) {
        ++c.river_terminals;
      }
    }
    c.units = double(K) * hands * (c.river_actions + c.river_terminals);
    c.bytes = double(K) * c.river_actions * hands * (compact ? 6.0 : 12.0);
    out.push_back(c);
  }
  return out;
}

double compatible_pair_mass(const std::vector<double>& r0, const std::vector<double>& r1) {
  const auto& H = hands();
  double T = 0, CS[kNumCards] = {0};
  for (int h = 0; h < kNumHands; ++h) {
    if (!(r1[h] > 0)) continue;
    T += r1[h];
    CS[H.cards[h][0]] += r1[h];
    CS[H.cards[h][1]] += r1[h];
  }
  double W = 0;
  for (int h = 0; h < kNumHands; ++h) {
    if (!(r0[h] > 0)) continue;
    // r1's mass on hands disjoint from h: the total, less the hands holding either card, plus h itself (held both).
    const double m = T - CS[H.cards[h][0]] - CS[H.cards[h][1]] + (r1[h] > 0 ? r1[h] : 0.0);
    if (m > 0) W += r0[h] * m;
  }
  return W;
}

std::vector<double> leaf_pair_mass(const Tree& dl_tree, Solver& s) {
  s.forward_reaches(true);
  std::vector<double> w;
  for (int i = 0; i < static_cast<int>(dl_tree.nodes().size()); ++i)
    if (dl_tree.node(i).type == NodeType::kLeaf) w.push_back(compatible_pair_mass(s.leaf_range(i, 0), s.leaf_range(i, 1)));
  return w;
}

TurnExpandSelection select_turn_expansions(const TurnExpandKeys& k, const std::vector<double>& weight,
                                           const std::vector<double>& cost) {
  const int L = static_cast<int>(weight.size());
  if (k.max_units > 0 && static_cast<int>(cost.size()) != L)
    throw std::runtime_error("turn_expand: one cost per leaf is needed with max_units");
  TurnExpandSelection s;
  s.rank.resize(L);
  for (int i = 0; i < L; ++i) s.rank[i] = i;
  std::stable_sort(s.rank.begin(), s.rank.end(), [&](int a, int b) { return weight[a] > weight[b]; });
  int want = 0;
  if (k.rule == "top_k") {
    want = std::min(k.k, L);
    s.stopped_by = "k";
  } else if (k.rule == "reach_mass") {
    s.stopped_by = "mass";
    double total = 0;
    for (int i : s.rank) total += weight[i];  // summed in rank order: the prefix sums below end exactly at total
    if (k.mass > 0 && total > 0) {
      const double need = k.mass * total;
      double cum = 0;
      for (int j = 0; j < L; ++j) {
        cum += weight[s.rank[j]];
        if (cum >= need) {
          want = j + 1;
          break;
        }
      }
    }
  } else {
    throw std::runtime_error("turn_expand: unknown rule " + k.rule);
  }
  if (k.max_units > 0) {
    double sum = 0;
    for (int j = 0; j < want; ++j) {
      sum += cost[s.rank[j]];
      if (sum > k.max_units) {
        want = j;
        s.stopped_by = "cap";
        break;
      }
    }
  }
  if (want == 0) s.stopped_by = "none";
  else if (want == L) s.stopped_by = "all";
  s.picked.assign(s.rank.begin(), s.rank.begin() + want);
  std::sort(s.picked.begin(), s.picked.end());
  return s;
}

TurnExpandPlan plan_turn_expand(const TurnExpandKeys& keys, const State& root, const Abstraction& abs, uint64_t deck,
                                const std::array<std::vector<double>, 2>& ranges, const SolverParams& prm,
                                const DLSettings& dls,
                                const std::function<LeafBatchFn(const std::vector<int>& hand_ids)>& make_leaf,
                                const TurnExpandCostFn& cost) {
  if (!keys.on) throw std::runtime_error("plan_turn_expand: turn_expand is off");
  if (root.street != kTurn) throw std::runtime_error("turn_expand: turn roots only");
  const auto t0 = std::chrono::steady_clock::now();
  TurnExpandPlan p;
  p.keys = keys;
  TreeOptions to;
  to.depth_limit_street = kTurn;
  const Tree dl(root, abs, to);
  for (int i = 0; i < static_cast<int>(dl.nodes().size()); ++i)
    if (dl.node(i).type == NodeType::kLeaf) {
      p.leaf_nodes.push_back(i);
      p.histories.push_back(dl.history(i, {}));
      p.pots.push_back(dl.node(i).pot);
    }
  const int L = static_cast<int>(p.leaf_nodes.size());
  const auto& hands_table = hands();
  std::vector<double> w(L, 0.0);
  int n_hands = 0;  // the solver's hand count (the costs' rows)
  if (keys.can_expand() && L > 0) {
    Solver pre(dl, ranges, prm);
    pre.set_leaf_fn(make_leaf(pre.hand_ids()));
    configure_dl_solver(dls, &pre);
    pre.run(keys.presolve_iterations);
    p.presolve_ran = true;
    p.presolve_iterations = pre.iteration();
    p.presolve_leaf_calls = pre.stats().leaf_calls;
    p.presolve_digest = strategy_digest(dl, pre);
    w = leaf_pair_mass(dl, pre);
    p.weight = w;
    n_hands = pre.num_hands();
  } else {
    // No pre-solve: the hand count a Solver over these ranges keeps (its constructor's rule: hands off the board and in
    // the deck; the listed ones with SolverParams::hand_list, all with keep_all_hands, else those either player holds),
    // for the costs only.
    const uint64_t bm = card_mask(root.board);
    std::vector<uint8_t> listed(kNumHands, 0);
    for (int h : prm.hand_list) listed.at(h) = 1;
    for (int h = 0; h < kNumHands; ++h) {
      const uint64_t m = (1ull << hands_table.cards[h][0]) | (1ull << hands_table.cards[h][1]);
      if ((m & bm) || (m & ~prm.deck)) continue;
      if (!prm.hand_list.empty() ? listed[h] != 0 : prm.keep_all_hands || ranges[0][h] > 0 || ranges[1][h] > 0) ++n_hands;
    }
  }
  p.costs = turn_leaf_costs(dl, deck, n_hands, prm.compact);
  for (int i = 0; i < L; ++i) p.hook_cost.push_back(cost ? cost(i, p.costs[i]) : p.costs[i].units);
  p.sel = select_turn_expansions(keys, w, p.hook_cost);
  for (int i : p.sel.picked) p.expanded.push_back(p.histories[i]);
  p.presolve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return p;
}

std::string TurnExpandPlan::json() const {
  const int L = static_cast<int>(leaf_nodes.size());
  std::vector<int> rank_of(L, 0);
  for (int j = 0; j < static_cast<int>(sel.rank.size()); ++j) rank_of[sel.rank[j]] = j + 1;
  std::vector<uint8_t> on(L, 0);
  for (int i : sel.picked) on[i] = 1;
  double total = 0, got = 0, units = 0, units_all = 0, bytes = 0, bytes_all = 0;
  for (int i : sel.rank) total += weight.empty() ? 0.0 : weight[i];
  for (int i = 0; i < L; ++i) {
    units_all += costs[i].units;
    bytes_all += costs[i].bytes;
    if (!on[i]) continue;
    got += weight.empty() ? 0.0 : weight[i];
    units += costs[i].units;
    bytes += costs[i].bytes;
  }
  std::ostringstream o;
  o << keys_json_open(keys) << ", \"presolve\": {\"ran\": " << (presolve_ran ? "true" : "false")
    << ", \"iterations\": " << presolve_iterations << ", \"leaf_calls\": " << presolve_leaf_calls
    << ", \"dl_digest\": " << (presolve_ran ? "\"" + digest_hex(presolve_digest) + "\"" : std::string("null"))
    << ", \"seconds\": " << num_text(presolve_s) << "}, \"leaves\": " << L << ", \"expanded\": " << str_list(expanded)
    << ", \"learned\": " << L - static_cast<int>(expanded.size()) << ", \"stopped_by\": \"" << sel.stopped_by << "\""
    << ", \"expanded_weight_share\": " << (presolve_ran && total > 0 ? num_text(got / total) : std::string("null"))
    << ", \"units\": " << num_text(units) << ", \"units_all\": " << num_text(units_all)
    << ", \"units_share\": " << (units_all > 0 ? num_text(units / units_all) : std::string("null"))
    << ", \"bytes\": " << num_text(bytes) << ", \"bytes_all\": " << num_text(bytes_all) << ", \"per_leaf\": [";
  for (int i = 0; i < L; ++i) {
    const LeafExpansionCost& c = costs[i];
    o << (i ? ", " : "") << "{\"leaf\": " << json_escape(histories[i]) << ", \"pot\": " << pots[i]
      << ", \"weight\": " << (presolve_ran ? num_text(weight[i]) : std::string("null"))
      << ", \"share\": " << (presolve_ran && total > 0 ? num_text(weight[i] / total) : std::string("null"))
      << ", \"rank\": " << (presolve_ran ? std::to_string(rank_of[i]) : std::string("null"))
      << ", \"expanded\": " << (on[i] ? "true" : "false") << ", \"river_cards\": " << c.river_cards
      << ", \"hands\": " << c.hands << ", \"river_decisions\": " << c.river_decisions
      << ", \"river_actions\": " << c.river_actions << ", \"river_terminals\": " << c.river_terminals
      << ", \"units\": " << num_text(c.units) << ", \"cost\": " << num_text(hook_cost[i])
      << ", \"bytes\": " << num_text(c.bytes) << "}";
  }
  o << "]}";
  return o.str();
}

std::string TurnExpandPlan::export_json() const {
  return keys_json_open(keys) + ", \"leaves\": " + std::to_string(leaf_nodes.size()) + ", \"expanded\": " +
         str_list(expanded) + "}";
}

void project_turn_strategy(const Tree& mixed, const Solver& ms, const Tree& dl, Solver* ds) {
  std::vector<int> a, b;
  for (int i = 0; i < static_cast<int>(mixed.nodes().size()); ++i)
    if (mixed.node(i).type == NodeType::kDecision && mixed.node(i).chance_depth == 0) a.push_back(i);
  for (int i = 0; i < static_cast<int>(dl.nodes().size()); ++i)
    if (dl.node(i).type == NodeType::kDecision && dl.node(i).chance_depth == 0) b.push_back(i);
  if (a.size() != b.size()) throw std::runtime_error("project_turn_strategy: the trees' turns differ");
  if (ms.hand_ids() != ds->hand_ids()) throw std::runtime_error("project_turn_strategy: the solvers' hands differ");
  const int n = ms.num_hands();
  const std::vector<int>& ids = ms.hand_ids();
  for (size_t j = 0; j < a.size(); ++j) {
    const int A = mixed.node(a[j]).num_children;
    if (A != dl.node(b[j]).num_children || mixed.history(a[j], {}) != dl.history(b[j], {}))
      throw std::runtime_error("project_turn_strategy: the trees' turns differ at " + dl.history(b[j], {}));
    // depth0_tables: the node's regret table, then its average-sum table (A x n each, local order), then the rest.
    const std::vector<float> t = ms.depth0_tables(a[j]);
    const size_t len = static_cast<size_t>(A) * n;
    if (t.size() < 2 * len) throw std::runtime_error("project_turn_strategy: no average sums at a turn node");
    std::vector<float> table(static_cast<size_t>(A) * kNumHands, 0.0f);
    for (int act = 0; act < A; ++act)
      for (int h = 0; h < n; ++h)
        table[static_cast<size_t>(act) * kNumHands + ids[h]] = t[len + static_cast<size_t>(act) * n + h];
    ds->set_average_strategy(b[j], {}, table.data());
  }
}

}  // namespace nlhe
