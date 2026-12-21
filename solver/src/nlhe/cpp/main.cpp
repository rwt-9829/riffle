// nlhe_solve: solve a subgame described by a JSON config and report
// exploitability over time. Usage: nlhe_solve config.json
// Each evaluation line has the exploitability of the average profile after
// `iterations` in steps of `eval_every` (solve_s excludes the evaluations);
// continuation=true adds its continuation error budget (per later street:
// reach and pot_growth K = sum_S P(S) pot_S / pot; Solver::continuation_budget).
// A configuration or input error prints {"error": message} on stdout (after any
// result lines already printed) and exits 2, as in every tool (cli.h).
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <ctime>
#include <algorithm>
#include "cli.h"
#include "config.h"
#include "json.h"
#include "sl.h"
#include "solver.h"
#include "river_profile.h"

using namespace nlhe;

namespace {

// Solves the subgame in config file `path`, printing one JSON line per
// evaluation and a summary line.
int solve(const char* path) {
  const auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  const Json cfg = load_json_file(path);

  State root = state_from_json(cfg.at("root"));
  Abstraction abs = abstraction_from_json(cfg.at("abstraction"));
  SolverParams prm;
  prm.batch_showdown = cfg.get_bool("batch_showdown", true);
  prm.river_major = cfg.get_bool("river_major", true);
  prm.skip_discarded_average = cfg.get_bool("skip_discarded_average", false);
  prm.skip_avg_until = cfg.get_int("skip_avg_until", 0);
  prm.compact = cfg.get_bool("compact", false);
  prm.threads = cfg.get_int("threads", 4);
  const std::string algo = cfg.get_str("algo", "dcfr");
  if (algo == "dcfr") prm.algo = Algo::kDCFR;
  else if (algo == "pcfr+") prm.algo = Algo::kPCFRPlus;
  else if (algo == "pdcfr+") prm.algo = Algo::kPDCFRPlus;
  else throw std::runtime_error("unknown algo " + algo);
  const double dflt_alpha = prm.algo == Algo::kPDCFRPlus ? 2.3 : 1.5;
  const double dflt_gamma = prm.algo == Algo::kPDCFRPlus ? 5.0 : 2.0;
  prm.alpha = cfg.get_num("alpha", dflt_alpha);
  prm.beta = cfg.get_num("beta", 0.0);
  prm.gamma = cfg.get_num("gamma", dflt_gamma);
  prm.deck = deck_from_config(cfg);
  prm.reset_average_pow4 = cfg.get_bool("reset_pow4", false);

  if (root.street == kRiver) {
    const auto ranges = parse_ranges(cfg, card_mask(root.board), prm.deck, false);
    // Offline imports can use legacy profiles larger than the online export budget.
    if (cfg.has("evaluate_profile")) return river_profile::judge(cfg, root, abs, ranges, prm);
    const auto size = Tree::river_size(root, abs);
    size_t hands = 0;
    for (int i = 0; i < kNumHands; ++i) hands += ranges[0][i] > 0 || ranges[1][i] > 0;
    if (size.rows * std::max<size_t>(hands, 128) > river_profile::kWork) {
      if (cfg.has("export") && !cfg.get_bool("export_street_only", false) &&
          !cfg.has("warm_start_profile") && !cfg.has("snapshot_at") && !prm.compact && prm.algo == Algo::kDCFR)
        return river_profile::solve(cfg, root, abs, ranges, prm, size, hands, secs);
      if (size.estimate + size.rows * hands * 16 >= 3500000000ULL)
        throw std::runtime_error("river exceeds dense storage budget");
    }
  }

  const auto ranges = parse_ranges(cfg, card_mask(root.board), prm.deck, /*default_uniform=*/false);

  Tree tree(root, abs);
  Solver solver(tree, ranges, prm);
  if (cfg.has("evaluate_profile")) {
    if (cfg.get_int("iterations", 0) != 0 || prm.compact || cfg.has("export"))
      throw std::runtime_error("evaluate_profile requires zero updates and a float import");
    const ExchangeProfile prof = read_exchange_profile(cfg.at("evaluate_profile").str);
    if (state_to_json(prof.root) != state_to_json(root) ||
        abstraction_to_json(prof.abs) != abstraction_to_json(abs))
      throw std::runtime_error("evaluate_profile: root or menu mismatch");
    import_profile(solver, tree, prof, "", prm.deck);
    const EvalResult e = solver.evaluate();
    std::printf("{\"iter\": 0, \"expl_pct\": %.12f, \"br\": [%.12f, %.12f], "
                "\"ev\": [%.12f, %.12f], \"pot\": %.1f, \"renormalized\": %d}\n",
                e.expl_pct(), e.br[0], e.br[1], e.ev[0], e.ev[1], e.pot, prof.rows_renormalized);
    return 0;
  }
  const int warm_lock_iters = cfg.get_int("warm_lock_iters", 0);
  if (cfg.has("warm_start_profile") && warm_lock_iters > 0) {
    const ExchangeProfile wp = read_exchange_profile(cfg.at("warm_start_profile").str);
    for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
      const Node& nd = tree.node(i);
      if (nd.type != NodeType::kDecision || nd.chance_depth != 0) continue;
      const std::string hist = profile_key(tree, i, {}, "");
      const auto* ent = wp.entry(hist);
      const float* tbl = wp.table(hist);
      if (!ent || !tbl || static_cast<int>(ent->actions.size()) != nd.num_children)
        throw std::runtime_error("warm_start_profile missing or mismatched node \"" + hist + "\"");
      solver.set_lock(i, tbl);
    }
  }
  const double setup = secs();
  const int iters = cfg.get_int("iterations", 300);
  const int every = cfg.get_int("eval_every", 50);
  const double target = cfg.get_num("target_pct", 0.0);
  const int minimum_budget_iterations = cfg.get_int("minimum_budget_iterations", 0);
  const double time_budget_s = cfg.get_num("time_budget_s", 0.0);
  const bool continuation = cfg.get_bool("continuation", false);
  double solve_time = 0;
  EvalResult last;
  // bench_r5/hybrid (opt-in keys): export_street_only (flop tables only), snapshot_at [n1, ...] (a street-only export
  // EXPORT_itN after N iterations, with the solve's process CPU-s so far), no_eval (skip the exploitability passes).
  const bool street_only = cfg.get_bool("export_street_only", false), no_eval = cfg.get_bool("no_eval", false);
  std::vector<int> snaps;
  if (cfg.has("snapshot_at"))
    for (const Json& j : cfg.at("snapshot_at").arr) snaps.push_back(static_cast<int>(j.num));
  double solve_cpu = 0;
  auto cpu_now = [] { return double(std::clock()) / CLOCKS_PER_SEC; };
  int done = 0;
  bool warm_locked = cfg.has("warm_start_profile") && warm_lock_iters > 0;
  for (; done < iters;) {
    int step = std::min(every, iters - done);
    if (warm_locked && done < warm_lock_iters) step = std::min(step, warm_lock_iters - done);
    for (int sn : snaps)
      if (sn > done) step = std::min(step, sn - done);
    const double ts = secs(), tc = cpu_now();
    solver.run(step);
    const double dt = secs() - ts;
    solve_time += dt;
    solve_cpu += cpu_now() - tc;
    done += step;
    if (warm_locked && done >= warm_lock_iters) {
      solver.clear_locks();
      warm_locked = false;
    }
    if (std::find(snaps.begin(), snaps.end(), done) != snaps.end()) {
      solver.export_profile(cfg.at("export").str + "_it" + std::to_string(done), true);
      std::printf("{\"snapshot\": %d, \"solve_s\": %.4f, \"solve_cpu_s\": %.4f}\n", done, solve_time, solve_cpu);
      std::fflush(stdout);
    }
    if (done >= minimum_budget_iterations && time_budget_s > 0.0 && secs() + dt * 0.5 >= time_budget_s) break;
    if (no_eval) continue;
    last = solver.evaluate();
    std::string extra;
    if (continuation) {
      // Continuation error budget of the average profile (Solver::continuation_budget).
      extra = ", \"continuation\": [";
      const auto cb = solver.continuation_budget();
      char row[160];
      for (size_t i = 0; i < cb.size(); ++i) {
        std::snprintf(row, sizeof row, "%s{\"street\": \"%s\", \"reach\": %.8f, \"pot_growth\": %.8f}", i ? ", " : "",
                      street_name(cb[i].street), cb[i].reach, cb[i].pot_growth);
        extra += row;
      }
      extra += "]";
    }
    std::printf(
        "{\"iter\": %d, \"solve_s\": %.4f, \"wall_s\": %.4f, \"expl_pct\": %.6f, \"br\": [%.12f, %.12f], "
        "\"ev\": [%.12f, %.12f], \"pot\": %.1f%s}\n",
        done, solve_time, secs(), last.expl_pct(), last.br[0], last.br[1], last.ev[0], last.ev[1], last.pot,
        extra.c_str());
    std::fflush(stdout);
    if (target > 0 && last.expl_pct() < target) break;
  }
  if (cfg.has("export") && snaps.empty()) solver.export_profile(cfg.at("export").str, street_only);
  std::printf("{\"solve_cpu_s\": %.4f}\n", solve_cpu);
  std::printf(
      "{\"summary\": true, \"iterations\": %d, \"nodes\": %zu, \"decision_nodes\": %d, \"hands\": %d, \"storage_bytes\": %zu, "
      "\"setup_s\": %.4f, \"solve_s\": %.4f, \"total_s\": %.4f, \"peak_rss_bytes\": %lld, \"expl_pct\": %.6f}\n",
      done, tree.nodes().size(), tree.num_decision_nodes(), solver.num_hands(), solver.storage_bytes(), setup, solve_time,
      secs(), peak_rss_bytes(), no_eval ? 0.0 : last.expl_pct());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  return run_tool(argc, argv, 1, "nlhe_solve config.json", [&] { return solve(argv[1]); });
}
