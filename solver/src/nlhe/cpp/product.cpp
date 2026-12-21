#include "product.h"

#include <sstream>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nlhe {

void set_product_exact_params(SolverParams* p) {
  p->algo = Algo::kDCFR;
  p->alpha = 1.5;
  p->beta = 0.0;
  p->gamma = 4.0;
  p->reset_average_pow4 = true;
  p->compact = true;
  p->batch_showdown = true;
  p->river_major = true;
  p->skip_discarded_average = true;
}

CertifyResult certified_solve(Solver& solver, double target, double budget, int first_check, int check_every,
                              int iters, const std::function<double()>& secs) {
  return certified_solve(solver, target, budget, first_check, check_every, iters, secs, CertifyOptions{});
}

CertifyResult certified_solve(Solver& solver, double target, double budget, int first_check, int check_every,
                              int iters, const std::function<double()>& secs, const CertifyOptions& opt) {
  CertifyResult res;
  DecisionBudget deadline(budget);
  const bool floor_on = opt.floor_pct > target;
  Solver::AverageSnapshot snap;  // keep_best: the best checked average that did not end the solve
  double best = std::numeric_limits<double>::infinity();
  int best_it = -1;
  // Keep the predictive crossing model; check the wall budget between every
  // complete alternating update, including the first certification chunk.
  int next = first_check;
  while (solver.iteration() < iters) {
    const int before = solver.iteration();
    const int chunk = std::min(next, iters) - before;
    double last = secs();
    int observed = before;
    auto stop = [&] {
      const double now = secs();
      if (solver.iteration() != observed) {
        deadline.observe_iteration(now - last);
        observed = solver.iteration();
      }
      last = now;
      return deadline.stop(now);
    };
    if (budget > 0) solver.run_interruptible(chunk, stop);
    else solver.run(chunk);
    const bool interrupted = solver.iteration() < before + chunk;
    res.deadline_hit = interrupted;
    // The final iteration in a completed chunk has not called stop() yet.
    if (budget > 0 && solver.iteration() != observed) deadline.observe_iteration(secs() - last);
    if (solver.iteration() == before && !res.check_iterations.empty()) {
      res.deadline_hit = true;
      break;
    }
    const double tb = secs();
    const EvalResult e = solver.evaluate_br();
    const double c = e.expl_pct();
    const double br_s = secs() - tb;
    res.certified_pct = c;
    res.check_pcts.push_back(c);
    deadline.observe_check(br_s);
    res.br_check_s += br_s;
    res.check_iterations.push_back(solver.iteration());
    if (floor_on && res.floor_iteration < 0 && c < opt.floor_pct) res.floor_iteration = solver.iteration();
    if (res.certified_pct < target) break;
    const bool cut = interrupted || deadline.stop(secs());
    if (opt.keep_best && c < best) {
      best = c;
      best_it = solver.iteration();
      // A check that ends the solve needs no copy: its average is the one returned.
      if (!cut && solver.iteration() < iters) {
        const double ts = secs();
        solver.save_average(&snap);
        const double snap_s = secs() - ts;
        res.snapshot_s += snap_s;
        res.snapshot_bytes = snap.bytes();
        ++res.snapshots;
        // The final restore costs about one copy: the reserve covers it beside the final check.
        deadline.observe_check(br_s + snap_s);
      }
    }
    if (cut) {
      res.deadline_hit = true;
      break;
    }
    const double t = solver.iteration();
    const double aim = floor_on && res.floor_iteration < 0 ? opt.floor_pct : target;
    const double need = t * std::pow(res.certified_pct / aim, 1.0 / 1.5);
    next = static_cast<int>(t + std::min(40.0, std::max(static_cast<double>(check_every), 0.5 * (need - t))));
  }
  res.last_check_pct = res.check_pcts.empty() ? -1 : res.check_pcts.back();
  res.returned_iteration = solver.iteration();
  if (opt.keep_best && !res.check_pcts.empty() && !(res.certified_pct < target) && best_it >= 0 &&
      best < res.last_check_pct) {
    if (snap.iteration != best_it) throw std::logic_error("certified_solve: the best check has no snapshot");
    const double ts = secs();
    solver.restore_average(snap);
    res.snapshot_s += secs() - ts;
    res.restored = true;
    res.certified_pct = best;
    res.returned_iteration = best_it;
  }
  res.iteration_s = deadline.iteration_s();
  res.reserve_s = deadline.reserve_s();
  return res;
}

DLSettings dl_settings(const Json& cfg) {
  DLSettings d;
  d.iterations = cfg.get_int("dl_iterations", d.iterations);
  d.leaf_mode = cfg.get_str("leaf_mode", d.leaf_mode);
  d.leaf_cap = cfg.get_num("leaf_cap", d.leaf_cap);
  d.leaf_ema = cfg.get_num("leaf_ema", d.leaf_ema);
  d.leaf_share = cfg.get_bool("leaf_share", d.leaf_share);
  d.leaf_every = cfg.get_int("leaf_every", d.leaf_every);
  d.leaf_phase = cfg.get_int("leaf_phase", d.leaf_phase);
  d.alpha = cfg.get_num("dl_alpha", d.alpha);
  d.beta = cfg.get_num("dl_beta", d.beta);
  d.gamma = cfg.get_num("dl_gamma", d.gamma);
  d.reset_pow4 = cfg.get_bool("dl_reset_pow4", d.reset_pow4);
  d.river_sample = cfg.get_int("river_sample", d.river_sample);
  d.leaf_consistent = cfg.get_bool("leaf_consistent", d.leaf_consistent);
  d.leaf_freeze_after = cfg.get_int("leaf_freeze_after", d.leaf_freeze_after);
  d.simultaneous = cfg.get_bool("dl_simultaneous", d.simultaneous);
  d.pending_traverse = cfg.get_bool("leaf_pending_traverse", d.pending_traverse);
  d.reg_tau0 = cfg.get_num("reg_tau0", d.reg_tau0);
  d.reg_anneal_end = cfg.get_int("reg_anneal_end", d.reg_anneal_end);
  d.search_reg = cfg.get_str("search_reg", d.search_reg);
  d.mmd_eta = cfg.get_num("mmd_eta", d.mmd_eta);
  d.mmd_theta = cfg.get_num("mmd_theta", d.mmd_theta);
  d.mmd_theta_end = cfg.get_int("mmd_theta_end", d.mmd_theta_end);
  d.mmd_magnet_rate = cfg.get_num("mmd_magnet_rate", d.mmd_magnet_rate);
  d.mmd_magnet_every = cfg.get_int("mmd_magnet_every", d.mmd_magnet_every);
  d.algo = cfg.get_str("dl_algo", d.algo);
  return d;
}

std::string dl_settings_json(const DLSettings& d) {
  std::ostringstream o;
  o.precision(12);
  o << "{\"dl_iterations\": " << d.iterations << ", \"leaf_mode\": " << json_escape(d.leaf_mode)
    << ", \"leaf_cap\": " << d.leaf_cap << ", \"leaf_ema\": " << d.leaf_ema
    << ", \"leaf_share\": " << (d.leaf_share ? "true" : "false") << ", \"leaf_every\": " << d.leaf_every
    << ", \"leaf_phase\": " << d.leaf_phase
    << ", \"dl_alpha\": " << d.alpha << ", \"dl_beta\": " << d.beta << ", \"dl_gamma\": " << d.gamma
    << ", \"dl_reset_pow4\": " << (d.reset_pow4 ? "true" : "false") << ", \"river_sample\": " << d.river_sample
    << ", \"leaf_consistent\": " << (d.leaf_consistent ? "true" : "false");
  if (d.r1s())
    o << ", \"leaf_freeze_after\": " << d.leaf_freeze_after << ", \"dl_simultaneous\": "
      << (d.simultaneous ? "true" : "false") << ", \"leaf_pending_traverse\": "
      << (d.pending_traverse ? "true" : "false");
  if (d.r2s()) o << ", \"reg_tau0\": " << d.reg_tau0 << ", \"reg_anneal_end\": " << d.reg_anneal_end;
  if (d.mmd())
    o << ", \"search_reg\": \"mmd\", \"mmd_eta\": " << d.mmd_eta << ", \"mmd_theta\": " << d.mmd_theta
      << ", \"mmd_theta_end\": " << d.mmd_theta_end << ", \"mmd_magnet_rate\": " << d.mmd_magnet_rate
      << ", \"mmd_magnet_every\": " << d.mmd_magnet_every;
  if (d.cfrvar()) o << ", \"dl_algo\": " << json_escape(d.algo);
  o << "}";
  return o.str();
}

void set_dl_params(const DLSettings& d, SolverParams* p) {
  if (d.algo == "dcfr") p->algo = Algo::kDCFR;
  else if (d.algo == "pcfr+") p->algo = Algo::kPCFRPlus;
  else if (d.algo == "pdcfr+") p->algo = Algo::kPDCFRPlus;
  else throw std::runtime_error("dl_algo must be \"dcfr\", \"pcfr+\" or \"pdcfr+\"");
  p->alpha = d.alpha;
  p->beta = d.beta;
  p->gamma = d.gamma;
  p->reset_average_pow4 = d.reset_pow4;
}

void configure_dl_solver(const DLSettings& d, Solver* s) {
  // "modK": modified CFR-AVG with leaf weights t^K (K >= 0).
  double kappa = -1;
  if (d.leaf_mode.rfind("mod", 0) == 0 && d.leaf_mode.size() > 3) {
    size_t used = 0;
    try {
      kappa = std::stod(d.leaf_mode.substr(3), &used);
    } catch (const std::exception&) {
      used = 0;
    }
    if (used != d.leaf_mode.size() - 3 || !(kappa >= 0)) kappa = -1;
  }
  const bool modified = kappa >= 0;
  if (d.leaf_mode == "avg") s->set_leaf_average(true);
  else if (modified) s->set_leaf_modified(kappa);
  else if (d.leaf_mode != "current") throw std::runtime_error("unknown leaf_mode " + d.leaf_mode);
  s->set_leaf_extrapolation(d.leaf_cap, d.leaf_ema);
  s->set_leaf_share(d.leaf_share);
  s->set_leaf_every(d.leaf_every, d.leaf_phase);
  // The consistency identity holds for leaf weights t^kappa; they must be the
  // average strategy's weights t^gamma.
  if (d.leaf_consistent && !(modified && kappa == d.gamma))
    throw std::runtime_error("leaf_consistent needs leaf_mode modK with K = dl_gamma");
  if (d.leaf_consistent && d.reset_pow4) throw std::runtime_error("leaf_consistent does not support dl_reset_pow4");
  s->set_leaf_consistent(d.leaf_consistent);
  // The R2S arm E and the R1S variants are not combined: the regularized update (Solver::reg_update) returns before
  // the kernels the R1S variants change, so together they would apply only in part.
  if (d.r2s() && d.r1s())
    throw std::runtime_error("reg_tau0 (the R2S arm) is not combined with the R1S variants (leaf_freeze_after, "
                             "dl_simultaneous, leaf_pending_traverse)");
  // R1S variants: set only when asked, so the default configuration calls nothing new.
  // A freeze at or after dl_iterations never takes effect (the run is the leaf_every schedule's), so a deadline-cut
  // run replays untimed at its printed iteration count with the same keys, before or after the freeze.
  if (d.leaf_freeze_after != 0) {
    if (d.leaf_freeze_after < 0) throw std::runtime_error("leaf_freeze_after must be >= 1 (0 = off)");
    s->set_leaf_freeze_after(d.leaf_freeze_after);
  }
  if (d.simultaneous) {
    if (!d.leaf_share) throw std::runtime_error("dl_simultaneous needs leaf_share");
    s->set_simultaneous(true);
  }
  if (d.pending_traverse) {
    if (!d.leaf_consistent) throw std::runtime_error("leaf_pending_traverse needs leaf_consistent");
    s->set_leaf_pending_traverse(true);
  }
  // R2S arm E: set only when asked (reg_tau0 != 0), like the R1S keys.
  if (d.r2s()) {
    if (!std::isfinite(d.reg_tau0) || d.reg_tau0 < 0) throw std::runtime_error("reg_tau0 must be finite and >= 0");
    if (d.reg_anneal_end < 1) throw std::runtime_error("reg_anneal_end must be >= 1");
    s->set_search_reg(d.reg_tau0, d.reg_anneal_end);
  } else if (d.reg_anneal_end != DLSettings{}.reg_anneal_end) {
    throw std::runtime_error("reg_anneal_end needs reg_tau0 > 0");
  }
  // R2S arm M (Solver::set_search_mmd): set only when asked (search_reg "mmd"); its operator is one fresh leaf query
  // per update at the current beliefs with both players against one snapshot, so every other leaf rule is refused.
  const DLSettings def;
  if (!d.search_reg.empty() && !d.mmd()) throw std::runtime_error("search_reg must be \"\" (off) or \"mmd\"");
  if (d.mmd()) {
    if (d.r2s()) throw std::runtime_error("search_reg mmd (R2S's M) is not combined with reg_tau0 (R2S's E)");
    if (d.r1s())
      throw std::runtime_error("search_reg mmd is not combined with the R1S variants (leaf_freeze_after, "
                               "dl_simultaneous, leaf_pending_traverse)");
    if (d.leaf_mode != "current" || d.leaf_every != 1 || d.leaf_phase != 0 || !d.leaf_share || d.leaf_consistent ||
        d.reset_pow4)
      throw std::runtime_error("search_reg mmd needs leaf_mode current, leaf_every 1, leaf_share, leaf_consistent "
                               "false and no dl_reset_pow4 (one fresh leaf query per update at the current beliefs)");
    MmdParams m;
    m.eta = d.mmd_eta;
    m.theta = d.mmd_theta;
    m.theta_end = d.mmd_theta_end;
    m.magnet_rate = d.mmd_magnet_rate;
    m.magnet_every = d.mmd_magnet_every;
    s->set_search_mmd(m);  // checks the values (std::invalid_argument)
  } else if (d.mmd_eta != def.mmd_eta || d.mmd_theta != def.mmd_theta || d.mmd_theta_end != def.mmd_theta_end ||
             d.mmd_magnet_rate != def.mmd_magnet_rate || d.mmd_magnet_every != def.mmd_magnet_every) {
    throw std::runtime_error("mmd_eta / mmd_theta / mmd_theta_end / mmd_magnet_rate / mmd_magnet_every need "
                             "search_reg \"mmd\"");
  }
}

}  // namespace nlhe
