// Large river menus. A strategy for seat p can be trained with a smaller
// support for p against an opponent who still has every legal action.
// The opponent's best response against that strategy is therefore also a
// best response in the original game. Train the two seats separately and
// measure the sum of their opponents' best responses against the same pot.
#pragma once
#include <array>
#include <fstream>
#include <unordered_map>
#include "cli.h"
#include "config.h"
#include "sl.h"

namespace nlhe::river_profile {
using Ranges = std::array<std::vector<double>, 2>;
constexpr size_t kBinaryLimit = 360000000;
constexpr size_t kWork = 2500000;
struct Support { int free; bool half; int spread; };

// Prefer all openings, then all first raises. If even the largest response
// to every opening costs too much, spread both early menus over the grid.
// Each retained size is a legal original chip target, with no translation.
inline bool support(const Tree& full, int i, int p, Support plan,
                    TreeOptions& opt, size_t& rows_left, size_t& output_left) {
  const Node& n = full.node(i);
  if (n.type != NodeType::kDecision) return true;
  if (n.player == p) {
    if (output_left < size_t(n.num_children)) return false;
    output_left -= n.num_children;
  }
  const int depth = n.num_raises - full.root().num_raises;
  const bool narrow = n.player == p && depth >= plan.free;
  int medium = -1, smallest = -1;
  if (narrow && plan.spread >= 2 && depth < 2) {
    // Keep the largest size and the log midpoint of the pot after a call.
    // With room for three, also take the smallest. The midpoint maximizes
    // the smaller ratio to either endpoint, so no logarithms are needed.
    const int lo = n.commit[0] == n.commit[1] ? 1 : 2;
    const int hi = n.num_children - 1;
    if (plan.spread == 3) smallest = lo;
    auto price = [&](int a) {
      return n.pot + 2.0 * full.node(n.first_child + a).commit[p] - n.commit[0] - n.commit[1];
    };
    double best = 0;
    for (int a = lo; a < hi; ++a) {
      const double ratio = std::min(price(a) / price(lo), price(hi) / price(a));
      if (ratio > best) { best = ratio; medium = a; }
    }
  } else if (narrow && plan.half && depth == 1) {
    // When all openings fit, prefer a response near half pot alongside the largest.
    const auto target = int64_t(n.commit[1 - p]) + (int64_t(full.node(n.first_child + 1).pot) + 1) / 2;
    for (int a = 2; a < n.num_children; ++a)
      if (medium < 0 || std::abs(full.node(n.first_child + a).commit[p] - target) <
                        std::abs(full.node(n.first_child + medium).commit[p] - target))
        medium = a;
  }
  for (int a = 0; a < n.num_children; ++a) {
    const int child = n.first_child + a;
    const Node& c = full.node(child);
    if (c.token[0] == 'b') {
      if (narrow && a != medium && a != smallest && a != n.num_children - 1) continue;
      opt.bets[full.history(i, {})].push_back(c.commit[n.player]);
    }
    if (!rows_left) return false;
    --rows_left;
    if (!support(full, child, p, plan, opt, rows_left, output_left)) return false;
  }
  return true;
}

// Exchange v1 uses offsets in floats. Once a player took a zero-probability
// action, no unilateral deviation by the opponent reaches that player's later
// decisions. All such histories still have a normalized entry for every hand.
// Their identical uniform tables can share the same offset for each arity.
inline size_t write(const std::string& path, const Ranges& ranges, const Tree& full,
                    const Tree* const trees[2], const Solver* const policies[2]) {
  std::unordered_map<std::string, int> source;
  for (int p = 0; p < 2; ++p) {
    const Tree& t = *trees[p];
    for (int i = 0; i < int(t.nodes().size()); ++i)
      if (t.node(i).type == NodeType::kDecision && t.node(i).player == p)
        source.emplace(t.history(i, {}), i);
  }
  std::ofstream js(path + ".json"), bin(path + ".bin", std::ios::binary);
  js.exceptions(std::ios::failbit | std::ios::badbit);
  bin.exceptions(std::ios::failbit | std::ios::badbit);
  js << "{\"version\": 1, \"root\": " << state_to_json(full.root()) << ", \"ranges\": " << ranges_to_json(ranges)
     << ", \"abstraction\": {\"river\": " << street_abstraction_to_json(full.abstraction().street[kRiver])
     << "}, \"nodes\": [";
  const auto prefix = cards_str(full.root().board) + "|";
  size_t offset = 0;
  std::map<int, size_t> uniform;
  for (int i = 0; i < int(full.nodes().size()); ++i) {
    const Node& n = full.node(i);
    if (n.type != NodeType::kDecision) continue;
    const int p = n.player, A = n.num_children;
    const auto history = full.history(i, {});
    auto it = source.find(history);
    size_t at = offset;
    std::vector<float> table;
    if (it != source.end()) {
      const Tree& t = *trees[p];
      const Node& m = t.node(it->second);
      auto probs = policies[p]->average_strategy(it->second, {});
      table.assign(size_t(A) * kNumHands, 0.f);
      int b = 0;
      for (int a = 0; a < A && b < m.num_children; ++a)
        if (full.node(n.first_child + a).token == t.node(m.first_child + b).token) {
          std::copy_n(probs.data() + b * kNumHands, kNumHands, table.data() + a * kNumHands);
          ++b;
        }
      if (b != m.num_children) throw std::runtime_error("river export: inconsistent actions");
    } else {
      auto slot = uniform.emplace(A, offset);
      at = slot.first->second;
      if (slot.second) table.assign(size_t(A) * kNumHands, 1.f / A);
    }
    if (!table.empty()) {
      bin.write(reinterpret_cast<const char*>(table.data()), sizeof(float) * table.size());
      offset += table.size();
    }
    js << (i ? ", " : "") << "{\"key\": " << json_escape(prefix + history)
       << ", \"player\": " << p << ", \"actions\": [";
    for (int a = 0; a < A; ++a) js << (a ? ", " : "") << json_escape(full.node(n.first_child + a).token);
    js << "], \"offset\": " << at << "}";
  }
  js << "]}\n";
  bin.close();
  js.close();
  return offset / kNumHands;
}

template<typename Clock>
int solve(const Json& cfg, const State& root, const Abstraction& abs, const Ranges& ranges,
          SolverParams prm, Tree::RiverSize size, size_t hands, Clock secs) {
  const Tree full(root, abs);
  TreeOptions opt[2];
  Support plan{};
  size_t active = 0;
  for (Support choice : {Support{2, false, 0}, {1, true, 0}, {1, false, 0},
                         {0, false, 3}, {0, false, 2}, {0, false, 1}}) {
    // Count both traversals, accounting for fixed overhead on tiny supports.
    // Allow more work before dropping the midpoint. Bound the final
    // one-size traversal separately so the live tables still fit.
    const size_t work = choice.spread == 1 ? 24000000 : choice.spread == 2 ? 2 * kWork : kWork;
    size_t left = work / std::max<size_t>(hands, 128);
    const size_t limit = kBinaryLimit / (kNumHands * sizeof(float)) - 32 * 33 / 2;
    size_t output = limit;
    for (auto& o : opt) { o = TreeOptions{}; o.explicit_lines = true; }
    if (support(full, 0, 0, choice, opt[0], left, output) &&
        support(full, 0, 1, choice, opt[1], left, output)) {
      plan = choice;
      active = limit - output;
      break;
    }
  }
  if (!plan.free && !plan.spread) throw std::runtime_error("river exceeds training or export budget");
  const Tree t0(root, abs, std::move(opt[0])), t1(root, abs, std::move(opt[1]));
  prm.alpha = cfg.get_num("alpha", 1.2);
  Solver s0(t0, ranges, prm), s1(t1, ranges, prm);
  const int limit = cfg.get_int("iterations", 300), period = std::clamp(cfg.get_int("eval_every", 50), 1, 32);
  const double target = cfg.get_num("target_pct", 0), budget = cfg.get_num("time_budget_s", 0);
  const bool check = !cfg.get_bool("no_eval", false);
  const double setup = secs();
  // Leave time for writing, hashing and indexing the returned profile.
  const double reserve = 0.06 + 0.000008 * size.nodes + 0.000010 * active;
  double dt = 0, cpu = 0, duration = 0;
  int done = 0;
  // One seat can improve while the other oscillates. The two BR bounds
  // depend on disjoint policy rows, so choose their best checkpoints independently.
  Solver::AverageSnapshot best0, best1;
  double low0 = std::numeric_limits<double>::infinity(), low1 = low0;
  while (done < limit) {
    if (done && budget > 0 && secs() + dt + reserve >= budget) break;
    const double start = secs(), begin_cpu = process_cpu_s();
    s0.run(1);
    s1.run(1);
    cpu += process_cpu_s() - begin_cpu;
    dt = secs() - start;
    duration += dt;
    ++done;
    if (!check || (done % period != 0 && done != limit && !(budget > 0 && secs() + dt + reserve >= budget)))
      continue;
    const double br0 = s1.br_value(0), br1 = s0.br_value(1);
    if (br0 < low0) { s1.save_average(&best1); low0 = br0; }
    if (br1 < low1) { s0.save_average(&best0); low1 = br1; }
    const double gap = 50 * (low0 + low1 - root.pot()) / root.pot();
    std::printf("{\"iter\": %d, \"solve_s\": %.6f, \"wall_s\": %.6f, \"expl_pct\": %.9f, "
                "\"br\": [%.12f, %.12f], \"pot\": %d}\n", done, duration, secs(), gap, low0, low1, root.pot());
    if (target > 0 && gap < target) break;
  }
  if (best0.iteration >= 0) s0.restore_average(best0);
  if (best1.iteration >= 0) s1.restore_average(best1);
  const Tree* trees[] = {&t0, &t1};
  const Solver* policies[] = {&s0, &s1};
  const size_t exported = write(cfg.at("export").str, ranges, full, trees, policies);
  std::printf("{\"solve_cpu_s\": %.4f}\n", cpu);
  std::printf("{\"summary\": true, \"iterations\": %d, \"nodes\": %zu, \"decision_nodes\": %d, \"hands\": %d, "
              "\"storage_bytes\": %zu, \"setup_s\": %.4f, \"solve_s\": %.4f, \"total_s\": %.4f, \"peak_rss_bytes\": %lld, "
              "\"full_raises\": %d, \"largest_later\": true, \"spread\": %d, \"half_pot_first\": %s, \"alpha\": %.4f, "
              "\"chosen_updates\": [%d, %d], \"training_rows\": [%zu, %zu], \"exported_rows\": %zu}\n",
              done, full.nodes().size(), full.num_decision_nodes(), s0.num_hands(), s0.storage_bytes() + s1.storage_bytes(),
              setup, duration, secs(), peak_rss_bytes(), plan.free, plan.spread,
              plan.half ? "true" : "false", prm.alpha, s0.average_iteration(), s1.average_iteration(),
              t0.nodes().size() - 1, t1.nodes().size() - 1, exported);
  return 0;
}

// Import the original full game independently. No assumptions about which
// nodes are reached or which actions have zero probability enter the BR.
inline int judge(const Json& cfg, const State& root, const Abstraction& abs, const Ranges& ranges, SolverParams prm) {
  if (cfg.get_int("iterations", 0) != 0 || prm.compact || cfg.has("export"))
    throw std::runtime_error("evaluate_profile requires zero updates and a float import");
  const ExchangeProfile prof = read_exchange_profile(cfg.at("evaluate_profile").str);
  if (state_to_json(prof.root) != state_to_json(root) || abstraction_to_json(prof.abs) != abstraction_to_json(abs))
    throw std::runtime_error("evaluate_profile: root or menu mismatch");
  const Tree full(root, abs);
  // Version 1 allows arbitrary offsets in floats, padding and shared tables.
  // Equal offsets with different action counts need distinct local spans.
  // import_profile still validates the actor, action order and distribution at every key.
  std::map<std::pair<size_t, int>, size_t> slots;
  size_t next = 0;
  std::vector<size_t> rows(full.num_decision_nodes());
  for (int i = 0; i < int(full.nodes().size()); ++i) {
    const Node& n = full.node(i);
    if (n.type != NodeType::kDecision) continue;
    const auto* e = prof.entry(profile_key(full, i, {}, ""));
    if (!e) throw std::runtime_error("missing river profile node");
    auto slot = slots.emplace(std::make_pair(e->offset, n.num_children), next);
    if (slot.second) next += n.num_children;
    rows[n.storage] = slot.first->second;
  }
  Solver s(full, ranges, prm, rows);
  import_profile(s, full, prof, "", prm.deck);
  const EvalResult e = s.evaluate();
  std::printf("{\"iter\": 0, \"expl_pct\": %.12f, \"br\": [%.12f, %.12f], "
              "\"ev\": [%.12f, %.12f], \"pot\": %.1f, \"renormalized\": %d}\n",
              e.expl_pct(), e.br[0], e.br[1], e.ev[0], e.ev[1], e.pot, prof.rows_renormalized);
  return 0;
}
}  // namespace nlhe::river_profile
