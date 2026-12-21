#include "flop_expand.h"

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
std::string keys_json_open(const FlopExpandKeys& k) {
  std::ostringstream o;
  o << "{\"rule\": \"" << k.rule << "\"";
  if (k.rule == "top_k") o << ", \"k\": " << k.k;
  else o << ", \"mass\": " << num_text(k.mass);
  o << ", \"turn\": \"" << k.turn << "\"";
  // river_leaf "oracle" (probe-a1rule): echoed only then, so the default's echo is byte for byte an earlier build's.
  if (k.oracle()) o << ", \"river_leaf\": \"oracle\", \"oracle_iterations\": " << k.oracle_iterations;
  else if (k.turn_end_net()) {
    // TE4's turn_end "net" (echoed only then; net_river only when given, for the shadow audit's teacher).
    o << ", \"turn_end\": \"net\", \"net_turn_end\": " << json_escape(k.net_turn_end);
    if (k.turn_end_zero_sum) o << ", \"turn_end_zero_sum\": true";
    if (!k.net_river.empty()) o << ", \"net_river\": " << json_escape(k.net_river);
  } else if (k.turn_end_equity()) {
    o << ", \"turn_end\": \"equity\"";
  } else
    o << ", \"net_river\": " << json_escape(k.net_river);
  o << ", \"presolve_iterations\": " << k.presolve_iterations << ", \"max_units\": " << num_text(k.max_units);
  // The engine items only when set (a line or export without them is byte for byte an earlier build's).
  if (k.turn_allin_matrix) o << ", \"turn_allin_matrix\": true";
  if (k.river_board_cache != "call") o << ", \"river_board_cache\": " << json_escape(k.river_board_cache);
  // probe-a25f's turn_menu, only when given (every field it reads, in abstraction_to_json's form).
  if (k.turn_menu_on) {
    const StreetAbstraction& m = k.turn_menu;
    o << ", \"turn_menu\": {\"bet_sizes\": [";
    for (size_t i = 0; i < m.bet_sizes.size(); ++i) o << (i ? ", " : "") << m.bet_sizes[i];
    o << "], \"raise_sizes\": [";
    for (size_t i = 0; i < m.raise_sizes.size(); ++i) o << (i ? ", " : "") << m.raise_sizes[i];
    o << "], \"allin\": " << (m.allin ? "true" : "false") << ", \"max_raises\": " << m.max_raises
      << ", \"allin_max_pot_pct\": " << m.allin_max_pot_pct
      << ", \"allin_threshold_pct\": " << m.allin_threshold_pct << "}";
  }
  return o.str();
}

std::string str_list(const std::vector<std::string>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + json_escape(v[i]);
  return o + "]";
}

// The solver's per-item leaf arrays, bytes per hand (FlopLeafExpansionCost::bytes): reaches, values, last values and
// shared raw values (2 players x float each), the mass-consistent C and M (2 players x 2 x double), the last raw
// values per traverser (2 x float).
constexpr double kLeafItemBytesPerHand = 8 + 8 + 8 + 8 + 32 + 8;

}  // namespace

TurnExpandKeys FlopExpandKeys::selection() const {
  TurnExpandKeys t;
  t.on = on;
  t.rule = rule;
  t.k = k;
  t.mass = mass;
  t.river = "exact";  // unused by the selection
  t.presolve_iterations = presolve_iterations;
  t.max_units = max_units;
  return t;
}

FlopExpandKeys flop_expand_keys(const Json& j) {
  if (j.type != Json::kObject) throw std::runtime_error("flop_expand must be an object");
  for (const auto& kv : j.obj)
    if (kv.first != "rule" && kv.first != "k" && kv.first != "mass" && kv.first != "turn" && kv.first != "net_river" &&
        kv.first != "presolve_iterations" && kv.first != "max_units" && kv.first != "river_leaf" &&
        kv.first != "oracle_iterations" && kv.first != "turn_allin_matrix" && kv.first != "river_board_cache" &&
        kv.first != "turn_end" && kv.first != "net_turn_end" && kv.first != "turn_end_zero_sum" &&
        kv.first != "turn_menu")
      throw std::runtime_error("flop_expand: unknown key \"" + kv.first + "\"");
  FlopExpandKeys k;
  k.on = true;
  if (!j.has("rule") || j.at("rule").type != Json::kString ||
      (j.at("rule").str != "top_k" && j.at("rule").str != "reach_mass"))
    throw std::runtime_error("flop_expand.rule is required: \"top_k\" or \"reach_mass\" (no default)");
  k.rule = j.at("rule").str;
  auto integer = [&](const char* key, double lo, double hi) {
    const Json& v = j.at(key);
    if (v.type != Json::kNumber || !std::isfinite(v.num) || v.num != std::floor(v.num) || v.num < lo || v.num > hi)
      throw std::runtime_error(std::string("flop_expand.") + key + " must be an integer in [" +
                               std::to_string(static_cast<long>(lo)) + ", " + std::to_string(static_cast<long>(hi)) +
                               "]");
    return static_cast<int>(v.num);
  };
  if (k.rule == "top_k") {
    if (!j.has("k")) throw std::runtime_error("flop_expand.k is required with rule top_k");
    if (j.has("mass")) throw std::runtime_error("flop_expand.mass goes with rule reach_mass, not top_k");
    k.k = integer("k", 0, 1e6);
  } else {
    if (!j.has("mass")) throw std::runtime_error("flop_expand.mass is required with rule reach_mass");
    if (j.has("k")) throw std::runtime_error("flop_expand.k goes with rule top_k, not reach_mass");
    const Json& m = j.at("mass");
    if (m.type != Json::kNumber || !std::isfinite(m.num) || m.num < 0 || m.num > 1)
      throw std::runtime_error("flop_expand.mass must be a number in [0, 1]");
    k.mass = m.num;
  }
  if (!j.has("turn") || j.at("turn").type != Json::kString || j.at("turn").str != "dl")
    throw std::runtime_error("flop_expand.turn is required and must be \"dl\" (the expanded leaf's turn subtree with "
                             "river-start leaves at its turn-end leaves, solved in the flop's own iterations)");
  // river_leaf (probe-a1rule, 2026-10-30): "net" (the default) or "oracle" (oracle_iterations, no net_river).
  if (j.has("river_leaf")) {
    const Json& r = j.at("river_leaf");
    if (r.type != Json::kString || (r.str != "net" && r.str != "oracle"))
      throw std::runtime_error("flop_expand.river_leaf must be \"net\" (the default) or \"oracle\"");
    k.river_leaf = r.str;
  }
  // turn_end (TE4, branch te4-engine, 2026-11-11): "river_avg" (the default), "net" (net_turn_end), or "equity".
  if (j.has("turn_end")) {
    const Json& t = j.at("turn_end");
    if (t.type != Json::kString || (t.str != "river_avg" && t.str != "net" && t.str != "equity"))
      throw std::runtime_error("flop_expand.turn_end must be \"river_avg\" (the default), \"net\", or \"equity\"");
    k.turn_end = t.str;
  }
  if (j.has("turn_end_zero_sum")) {
    if (j.at("turn_end_zero_sum").type != Json::kBool)
      throw std::runtime_error("flop_expand.turn_end_zero_sum must be true or false");
    k.turn_end_zero_sum = j.at("turn_end_zero_sum").b;
  }
  if (k.turn_end_net()) {
    if (k.oracle())
      throw std::runtime_error("flop_expand.turn_end \"net\" goes with river_leaf \"net\", not \"oracle\"");
    if (!j.has("net_turn_end") || j.at("net_turn_end").type != Json::kString || j.at("net_turn_end").str.empty())
      throw std::runtime_error("flop_expand.net_turn_end is required with turn_end \"net\": the turn-end net (a path)");
    k.net_turn_end = j.at("net_turn_end").str;
  } else if (j.has("net_turn_end")) {
    throw std::runtime_error("flop_expand.net_turn_end goes with turn_end \"net\"");
  }
  if (k.turn_end_equity() && k.oracle())
    throw std::runtime_error("flop_expand.turn_end \"equity\" cannot be combined with river_leaf \"oracle\"");
  if (k.oracle()) {
    if (j.has("net_river"))
      throw std::runtime_error("flop_expand.net_river goes with river_leaf \"net\", not \"oracle\"");
    if (!j.has("oracle_iterations"))
      throw std::runtime_error("flop_expand.oracle_iterations is required with river_leaf \"oracle\" (>= 1)");
    k.oracle_iterations = integer("oracle_iterations", 1, 1e6);
  } else {
    if (j.has("oracle_iterations"))
      throw std::runtime_error("flop_expand.oracle_iterations goes with river_leaf \"oracle\", not \"net\"");
    if ((k.turn_end_net() || k.turn_end_equity()) && !j.has("net_river")) {
      // TE4 / equity: net_river is optional.
    } else {
      if (!j.has("net_river") || j.at("net_river").type != Json::kString || j.at("net_river").str.empty())
        throw std::runtime_error("flop_expand.net_river is required: the river-start net of the turn-end leaves (a path)");
      k.net_river = j.at("net_river").str;
    }
  }
  if (!j.has("presolve_iterations")) throw std::runtime_error("flop_expand.presolve_iterations is required (>= 1)");
  k.presolve_iterations = integer("presolve_iterations", 1, 1e6);
  if (j.has("max_units")) {
    const Json& m = j.at("max_units");
    if (m.type != Json::kNumber || !std::isfinite(m.num) || m.num < 0)
      throw std::runtime_error("flop_expand.max_units must be a number >= 0 (0 = no cap)");
    k.max_units = m.num;
  }
  if (j.has("turn_allin_matrix")) {
    if (j.at("turn_allin_matrix").type != Json::kBool)
      throw std::runtime_error("flop_expand.turn_allin_matrix must be true or false (E2; default false)");
    k.turn_allin_matrix = j.at("turn_allin_matrix").b;
  }
  if (j.has("river_board_cache")) {
    const Json& c = j.at("river_board_cache");
    if (c.type != Json::kString || (c.str != "call" && c.str != "solve"))
      throw std::runtime_error("flop_expand.river_board_cache must be \"call\" (the default) or \"solve\" (E1)");
    k.river_board_cache = c.str;
    if (k.oracle() && c.str != "call")
      throw std::runtime_error("flop_expand.river_board_cache \"solve\" goes with river_leaf \"net\" (E1 keeps the "
                               "river-start net's tables; the oracle leaf has none)");
    if (k.turn_end_net() && c.str != "call")
      throw std::runtime_error("flop_expand.river_board_cache \"solve\" goes with turn_end \"river_avg\" (E1 keeps the "
                               "river-start leaf's tables; turn_end \"net\" keeps its own turn boards)");
  }
  if (j.has("turn_menu")) {
    // probe-a25f: the search's own turn menu (flop_expand.h). Strict: an object with bet_sizes and raise_sizes (arrays
    // of integer pot percentages >= 1, no repeats), optional allin / max_raises / allin_threshold_pct, nothing else;
    // at least one bet (a listed size or the all-in), so the turn has betting.
    const Json& m = j.at("turn_menu");
    if (m.type != Json::kObject) throw std::runtime_error("flop_expand.turn_menu must be an object");
    for (const auto& kv : m.obj)
      if (kv.first != "bet_sizes" && kv.first != "raise_sizes" && kv.first != "allin" && kv.first != "max_raises" &&
          kv.first != "allin_threshold_pct" && kv.first != "allin_max_pot_pct")
        throw std::runtime_error("flop_expand.turn_menu: unknown key \"" + kv.first + "\"");
    auto sizes = [&](const char* key) {
      if (!m.has(key) || m.at(key).type != Json::kArray)
        throw std::runtime_error(std::string("flop_expand.turn_menu.") + key + " is required: an array of integers");
      std::vector<int> out;
      for (const Json& v : m.at(key).arr) {
        if (v.type != Json::kNumber || !std::isfinite(v.num) || v.num != std::floor(v.num) || v.num < 1 || v.num > 1e5)
          throw std::runtime_error(std::string("flop_expand.turn_menu.") + key + ": integer pot percentages >= 1");
        const int x = static_cast<int>(v.num);
        for (int y : out)
          if (y == x) throw std::runtime_error(std::string("flop_expand.turn_menu.") + key + ": a size is repeated");
        out.push_back(x);
      }
      return out;
    };
    auto whole = [&](const char* key, int dflt, double lo, double hi) {
      if (!m.has(key)) return dflt;
      const Json& v = m.at(key);
      if (v.type != Json::kNumber || !std::isfinite(v.num) || v.num != std::floor(v.num) || v.num < lo || v.num > hi)
        throw std::runtime_error(std::string("flop_expand.turn_menu.") + key + ": an integer in range");
      return static_cast<int>(v.num);
    };
    k.turn_menu.bet_sizes = sizes("bet_sizes");
    k.turn_menu.raise_sizes = sizes("raise_sizes");
    if (m.has("allin") && m.at("allin").type != Json::kBool)
      throw std::runtime_error("flop_expand.turn_menu.allin must be true or false");
    k.turn_menu.allin = m.get_bool("allin", true);
    k.turn_menu.max_raises = whole("max_raises", 1000, 1, 1e6);
    k.turn_menu.allin_max_pot_pct = whole("allin_max_pot_pct", 0, 0, 1000000);
    k.turn_menu.allin_threshold_pct = whole("allin_threshold_pct", 0, 0, 100);
    if (k.turn_menu.bet_sizes.empty() && !k.turn_menu.allin)
      throw std::runtime_error("flop_expand.turn_menu: no bet at all (bet_sizes empty and allin false)");
    k.turn_menu_on = true;
  }
  return k;
}

std::vector<FlopLeafExpansionCost> flop_leaf_costs(const Tree& dl_tree, uint64_t deck, int hands,
                                                   const StreetAbstraction* turn_menu) {
  const State& root = dl_tree.root();
  if (root.street != kFlop) throw std::runtime_error("flop_expand: flop roots only");
  const uint64_t off = deck & ~card_mask(root.board);
  int dummy = -1;
  for (int c = 0; c < kNumCards && dummy < 0; ++c)
    if (off >> c & 1) dummy = c;
  if (dummy < 0) throw std::runtime_error("flop_expand: no turn card in the deck");
  const int K = __builtin_popcountll(off);
  std::vector<FlopLeafExpansionCost> out;
  for (int i = 0; i < static_cast<int>(dl_tree.nodes().size()); ++i) {
    const Node& nd = dl_tree.node(i);
    if (nd.type != NodeType::kLeaf) continue;
    // The turn subtree the mixed-depth tree builds below this leaf (Tree::build's chance branch): the turn root with the
    // leaf's pot and stacks, player 0 to act, its street ends leaves; its shape does not depend on the turn card.
    State ts;
    ts.street = kTurn;
    ts.board = root.board;
    ts.board.push_back(dummy);
    ts.pot_start = nd.pot;
    ts.stack[0] = nd.stack[0];
    ts.stack[1] = nd.stack[1];
    ts.to_act = 0;
    ts.last_raise = root.bb;
    ts.num_raises = 0;
    ts.sb = root.sb;
    ts.bb = root.bb;
    TreeOptions to;
    to.depth_limit_street = kTurn;
    Abstraction turn_abs = dl_tree.abstraction();
    if (turn_menu) turn_abs.street[kTurn] = *turn_menu;  // flop_expand.turn_menu: the menu the mixed tree builds in
    const Tree tt(ts, turn_abs, to);
    FlopLeafExpansionCost c;
    c.turn_cards = K;
    c.hands = hands;
    c.river_cards = K - 1;
    for (const Node& r : tt.nodes()) {
      if (r.type == NodeType::kDecision) {
        ++c.turn_decisions;
        c.turn_actions += r.num_children;
      } else if (r.type == NodeType::kFold) {
        ++c.turn_folds;
      } else if (r.type == NodeType::kShowdown) {
        ++c.turn_showdowns;
      } else if (r.type == NodeType::kLeaf) {
        ++c.turn_leaves;
      }
    }
    c.units = double(K) * hands *
              (c.turn_actions + c.turn_folds + c.turn_leaves + double(c.river_cards) * c.turn_showdowns);
    c.net_rows = double(K) * c.turn_leaves * c.river_cards * hands;
    c.bytes = double(K) * c.turn_actions * hands * 12.0 + double(K) * c.turn_leaves * hands * kLeafItemBytesPerHand;
    out.push_back(c);
  }
  return out;
}

FlopExpandPlan plan_flop_expand(const FlopExpandKeys& keys, const State& root, const Abstraction& abs, uint64_t deck,
                                const std::array<std::vector<double>, 2>& ranges, const SolverParams& prm,
                                const FlopPresolveFn& presolve, const FlopExpandCostFn& cost) {
  if (!keys.on) throw std::runtime_error("plan_flop_expand: flop_expand is off");
  if (root.street != kFlop) throw std::runtime_error("flop_expand: flop roots only");
  const auto t0 = std::chrono::steady_clock::now();
  FlopExpandPlan p;
  p.keys = keys;
  TreeOptions to;
  to.depth_limit_street = kFlop;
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
  // Every line expanded (top_k with k >= the flop-end lines, no max_units cap): the weights select nothing (picked is
  // every line, in node order, whatever the ranks), so the pre-solve is skipped; the mixed tree, and so the solve, is
  // the same (TreeOptions::expand_leaves is the node-ordered list either way).
  const bool expand_all = keys.rule == "top_k" && keys.k >= L && !(keys.max_units > 0);
  if (expand_all && L > 0) p.presolve_skipped = "every line expanded";
  if (keys.can_expand() && L > 0 && !expand_all) {
    Solver pre(dl, ranges, prm);
    presolve(dl, &pre, keys.presolve_iterations);
    p.presolve_ran = true;
    p.presolve_iterations = pre.iteration();
    p.presolve_leaf_calls = pre.stats().leaf_calls;
    p.presolve_digest = strategy_digest(dl, pre);
    w = leaf_pair_mass(dl, pre);
    p.weight = w;
    n_hands = pre.num_hands();
  } else {
    // No pre-solve: the hand count a Solver over these ranges keeps (its constructor's rule), for the costs only.
    const uint64_t bm = card_mask(root.board);
    std::vector<uint8_t> listed(kNumHands, 0);
    for (int h : prm.hand_list) listed.at(h) = 1;
    for (int h = 0; h < kNumHands; ++h) {
      const uint64_t m = (1ull << hands_table.cards[h][0]) | (1ull << hands_table.cards[h][1]);
      if ((m & bm) || (m & ~prm.deck)) continue;
      if (!prm.hand_list.empty() ? listed[h] != 0 : prm.keep_all_hands || ranges[0][h] > 0 || ranges[1][h] > 0) ++n_hands;
    }
  }
  p.costs = flop_leaf_costs(dl, deck, n_hands, keys.turn_menu_on ? &keys.turn_menu : nullptr);
  for (int i = 0; i < L; ++i) p.hook_cost.push_back(cost ? cost(i, p.costs[i]) : p.costs[i].units);
  p.sel = select_turn_expansions(keys.selection(), w, p.hook_cost);
  for (int i : p.sel.picked) p.expanded.push_back(p.histories[i]);
  p.presolve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return p;
}

std::string FlopExpandPlan::json() const {
  const int L = static_cast<int>(leaf_nodes.size());
  std::vector<int> rank_of(L, 0);
  for (int j = 0; j < static_cast<int>(sel.rank.size()); ++j) rank_of[sel.rank[j]] = j + 1;
  std::vector<uint8_t> on(L, 0);
  for (int i : sel.picked) on[i] = 1;
  double total = 0, got = 0, units = 0, units_all = 0, bytes = 0, bytes_all = 0, rows = 0, rows_all = 0;
  for (int i : sel.rank) total += weight.empty() ? 0.0 : weight[i];
  for (int i = 0; i < L; ++i) {
    units_all += costs[i].units;
    bytes_all += costs[i].bytes;
    rows_all += costs[i].net_rows;
    if (!on[i]) continue;
    got += weight.empty() ? 0.0 : weight[i];
    units += costs[i].units;
    bytes += costs[i].bytes;
    rows += costs[i].net_rows;
  }
  std::ostringstream o;
  o << keys_json_open(keys) << ", \"presolve\": {\"ran\": " << (presolve_ran ? "true" : "false");
  if (!presolve_skipped.empty()) o << ", \"reason\": " << json_escape(presolve_skipped);
  o << ", \"iterations\": " << presolve_iterations << ", \"leaf_calls\": " << presolve_leaf_calls
    << ", \"dl_digest\": " << (presolve_ran ? "\"" + digest_hex(presolve_digest) + "\"" : std::string("null"))
    << ", \"seconds\": " << num_text(presolve_s) << "}, \"leaves\": " << L << ", \"expanded\": " << str_list(expanded)
    << ", \"learned\": " << L - static_cast<int>(expanded.size()) << ", \"stopped_by\": \"" << sel.stopped_by << "\""
    << ", \"expanded_weight_share\": " << (presolve_ran && total > 0 ? num_text(got / total) : std::string("null"))
    << ", \"units\": " << num_text(units) << ", \"units_all\": " << num_text(units_all)
    << ", \"units_share\": " << (units_all > 0 ? num_text(units / units_all) : std::string("null"))
    << ", \"net_rows\": " << num_text(rows) << ", \"net_rows_all\": " << num_text(rows_all)
    << ", \"bytes\": " << num_text(bytes) << ", \"bytes_all\": " << num_text(bytes_all)
    << ", \"solve\": {\"leaf_calls\": " << solve_leaf_calls << ", \"turn_end_calls\": " << turn_end_calls
    << ", \"turn_end_items\": " << turn_end_items;
  if (keys.oracle())
    o << ", \"oracle_solves\": " << oracle_solves << ", \"oracle_fallback_solves\": " << oracle_fallback_solves;
  o << "}";
  // The engine items' meters, only with their keys set.
  if (keys.turn_allin_matrix)
    o << ", \"turn_allin\": {\"nodes\": " << allin_turn_nodes << ", \"bytes\": " << num_text(allin_turn_bytes)
      << ", \"seconds\": " << num_text(allin_turn_s) << "}";
  if (keys.turn_end_net())
    o << ", \"turn_end_net\": {\"calls\": " << te_net_calls << ", \"queries\": " << te_net_queries
      << ", \"cache_bound\": " << te_cache_bound << ", \"hand_boards\": " << te_cache_boards
      << ", \"hand_board_builds\": " << te_cache_builds << ", \"board_cache_builds\": " << te_eq_builds
      << ", \"bytes\": " << num_text(te_cache_bytes) << "}";
  if (keys.river_board_cache != "call")
    o << ", \"river_cache\": {\"bound\": " << river_cache_bound << ", \"boards\": " << river_cache_boards
      << ", \"hand_board_builds\": " << river_cache_builds << ", \"board_cache_builds\": " << river_eq_builds
      << ", \"bytes\": " << num_text(river_cache_bytes) << "}";
  o << ", \"per_leaf\": [";
  for (int i = 0; i < L; ++i) {
    const FlopLeafExpansionCost& c = costs[i];
    o << (i ? ", " : "") << "{\"leaf\": " << json_escape(histories[i]) << ", \"pot\": " << pots[i]
      << ", \"weight\": " << (presolve_ran ? num_text(weight[i]) : std::string("null"))
      << ", \"share\": " << (presolve_ran && total > 0 ? num_text(weight[i] / total) : std::string("null"))
      << ", \"rank\": " << (presolve_ran ? std::to_string(rank_of[i]) : std::string("null"))
      << ", \"expanded\": " << (on[i] ? "true" : "false") << ", \"turn_cards\": " << c.turn_cards
      << ", \"hands\": " << c.hands << ", \"turn_decisions\": " << c.turn_decisions
      << ", \"turn_actions\": " << c.turn_actions << ", \"turn_folds\": " << c.turn_folds
      << ", \"turn_showdowns\": " << c.turn_showdowns << ", \"turn_leaves\": " << c.turn_leaves
      << ", \"river_cards\": " << c.river_cards << ", \"units\": " << num_text(c.units)
      << ", \"net_rows\": " << num_text(c.net_rows) << ", \"cost\": " << num_text(hook_cost[i])
      << ", \"bytes\": " << num_text(c.bytes) << "}";
  }
  o << "]}";
  return o.str();
}

std::string flop_expand_keys_json(const FlopExpandKeys& keys) { return keys_json_open(keys) + "}"; }

std::string FlopExpandPlan::export_json() const {
  return keys_json_open(keys) + ", \"leaves\": " + std::to_string(leaf_nodes.size()) + ", \"expanded\": " +
         str_list(expanded) + "}";
}

OracleOptions flop_expand_oracle_options(const FlopExpandKeys& keys, const Abstraction& abs, uint64_t deck, int threads) {
  if (!keys.oracle()) throw std::runtime_error("flop_expand_oracle_options: river_leaf is not \"oracle\"");
  OracleOptions oo;
  oo.abs = abs;
  oo.deck = deck;
  oo.iterations = keys.oracle_iterations;
  oo.best_response_values = false;
  oo.node_hands = true;
  oo.sequential_leaves = false;
  oo.threads = threads;
  return oo;
}

LeafBatchFn route_leaf_items(LeafBatchFn flop_end, LeafBatchFn turn_end, long* turn_end_calls, long* turn_end_items,
                             bool batch_turn_end) {
  return [flop_end, turn_end, turn_end_calls, turn_end_items, batch_turn_end](
             const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
    std::vector<int> fi;                                   // flop-end items, in order
    std::vector<std::vector<int>> boards;                  // turn-end items per 4-card board, boards in first order
    std::vector<std::vector<int>> board_cards;
    for (int i = 0; i < static_cast<int>(items.size()); ++i) {
      const size_t bs = items[i].board.size();
      if (bs == 3) {
        fi.push_back(i);
      } else if (bs == 4) {
        size_t g = 0;
        while (g < board_cards.size() && board_cards[g] != items[i].board) ++g;
        if (g == board_cards.size()) {
          board_cards.push_back(items[i].board);
          boards.emplace_back();
        }
        boards[g].push_back(i);
      } else {
        throw std::runtime_error("flop_expand: a leaf item with a " + std::to_string(bs) + "-card board");
      }
    }
    auto call = [&](const LeafBatchFn& fn, const std::vector<int>& idx) {
      std::vector<LeafItem> sub;
      sub.reserve(idx.size());
      for (int i : idx) sub.push_back(items[i]);
      std::vector<std::vector<float>> a(idx.size()), b(idx.size());
      fn(sub, a.data(), b.data());
      for (size_t j = 0; j < idx.size(); ++j) {
        v0[idx[j]] = std::move(a[j]);
        v1[idx[j]] = std::move(b[j]);
      }
    };
    if (!fi.empty()) call(flop_end, fi);
    // The turn-end leaf once per turn card: RiverAvgLeaf groups its items by board, so one call per board holds the
    // same groups (and values) as one call over every item, with its workspace (one row block per item and river
    // card) bounded by one board's items.
    if (batch_turn_end) {
      // TE4 (turn_end "net"): one call over every turn-end item, in item order (NetLeaf groups them by board itself).
      std::vector<int> all;
      for (int i = 0; i < static_cast<int>(items.size()); ++i)
        if (items[i].board.size() == 4) all.push_back(i);
      if (!all.empty()) call(turn_end, all);
    } else {
      for (const std::vector<int>& g : boards) call(turn_end, g);
    }
    if (!boards.empty()) {
      if (turn_end_calls) ++*turn_end_calls;
      if (turn_end_items) {
        long n = 0;
        for (const auto& g : boards) n += static_cast<long>(g.size());
        *turn_end_items += n;
      }
    }
  };
}

}  // namespace nlhe
