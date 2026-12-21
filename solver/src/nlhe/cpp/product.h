// The exact product's solve settings and certified stop, shared by nlhe_node
// and by evaluation harnesses: when a learned (depth-limited) solution is
// assembled into a full-game profile, each next-street subgame is re-solved
// exactly as the product would solve that node when it is reached.
#pragma once
#include <functional>
#include <vector>

#include "json.h"
#include "node_policy.h"
#include "solver.h"

namespace nlhe {

// Certified exploitability target (% of the node's pot) by street: river nodes
// are cheap, so the product solves them tighter than the 0.5% requirement.
inline double product_target_pct(int street) { return street == kRiver ? 0.05 : 0.49; }

// Iteration cap of the exact product (the certified target and the time budget
// decide; the cap only bounds pathological cases).
constexpr int kProductMaxIterations = 4000;

// Exact-product solver parameters (DCFR 1.5/0/4, power-of-4 average resets,
// compact storage, batched terminals); threads and deck are set by the caller.
void set_product_exact_params(SolverParams* p);

struct CertifyResult {
  // Exploitability of the returned average profile at its check (-1 when no check ran): the last check, or with
  // CertifyOptions::keep_best the best check when an earlier average was returned. A checked value can be slightly
  // negative (float rounding) when the true value is ~0, e.g. a river where nearly every hand chops.
  double certified_pct = -1;
  bool deadline_hit = false;
  double br_check_s = 0;
  std::vector<int> check_iterations;
  double iteration_s = 0, reserve_s = 0;  // budget diagnostics
  // Every check's certificate, in check order (engine-speed, 2026-10-16).
  std::vector<double> check_pcts;
  // keep_best (CertifyOptions): the iteration whose average is returned (Solver::average_iteration(); the iterations
  // run when nothing was restored), whether an earlier checked average was put back (restored), the last check's
  // certificate (the cut iterate's), the snapshots taken and their copy seconds (restore included).
  int returned_iteration = -1;
  bool restored = false;
  double last_check_pct = -1;
  int snapshots = 0;
  double snapshot_s = 0;
  size_t snapshot_bytes = 0;
  // floor_pct (CertifyOptions): the first check below it (-1: none, or no floor).
  int floor_iteration = -1;
};

// Options of certified_solve (engine-speed, 2026-10-16; the lead's decision (a) of 2026-10-16: "the product returns
// the BEST CERTIFIED iterate at a deadline cut"). The defaults are the earlier rule bit for bit.
struct CertifyOptions {
  // keep_best: when the solve ends without a certificate below target_pct (a deadline cut or the iteration cap), the
  // returned average is the checked one with the lowest certificate (the final check at the cut included; the
  // earliest on a tie), put back by Solver::restore_average, instead of the last iterate. A snapshot of the average
  // is taken at every check that improves the best and does not end the solve. Iterates are not otherwise changed:
  // with floor_pct 0, a certified solve returns what it returned before.
  bool keep_best = false;
  // floor_pct > target_pct: the next check is scheduled toward floor_pct until a check certifies below it, then
  // toward target_pct (a two-rung ladder). Up to that check the checks, and so the iterate certified there, are those
  // of a solve with target_pct = floor_pct, bit for bit; with keep_best that iterate (or a better checked one) is
  // what a later deadline cut returns. The ladder re-schedules certified solves too: a solve with target_pct below
  // floor_pct can certify at another iteration than with no floor. 0 (or <= target_pct): no floor, the earlier
  // schedule.
  double floor_pct = 0;
};

// A certificate: a best-response check ran and certified the returned profile below target_pct (a slightly
// negative rounding value counts; the -1 sentinel of "no check" does not).
inline bool is_certified(const CertifyResult& r, double target_pct) {
  return !r.check_iterations.empty() && r.certified_pct < target_pct;
}

// Runs DCFR with exact best-response checks on the node schedule until the
// average profile's exploitability is below target_pct, max_iterations is
// reached, or (budget_s > 0) the decision budget runs out. `elapsed` returns
// seconds since the decision started.
CertifyResult certified_solve(Solver& solver, double target_pct, double budget_s, int first_check, int check_every,
                              int max_iterations, const std::function<double()>& elapsed);
CertifyResult certified_solve(Solver& solver, double target_pct, double budget_s, int first_check, int check_every,
                              int max_iterations, const std::function<double()>& elapsed, const CertifyOptions& opt);


// Learned-product (depth-limited) settings. Defaults are the product's; every
// tool reads the same keys so evaluation harnesses cannot silently diverge.
// Budget since 2026-09-24 (X5, pre-registered, results/2026-09-24_x5_dlbudget):
// 480 its with leaves refreshed every 3rd (160 leaf calls; 26 learned-dev roots,
// rhn3: mean / max 0.625 -> 0.574 / 1.096 -> 1.067%, passes 10 -> 7; idle laptop
// 3.96 / 4.27 s mean / max; sustained runs are cut to 301-409 its). Keys:
// dl_iterations, leaf_mode ("mod2" = modified CFR-AVG kappa 2, "modK" = kappa K,
// "avg", "current"), leaf_cap, leaf_ema, leaf_share, leaf_every, leaf_phase,
// dl_alpha, dl_beta, dl_gamma, dl_reset_pow4, river_sample, leaf_consistent; and the R1S variants (off by default)
// leaf_freeze_after, dl_simultaneous, leaf_pending_traverse.
struct DLSettings {
  int iterations = 480;
  std::string leaf_mode = "mod2";
  double leaf_cap = 16, leaf_ema = 1;
  bool leaf_share = true;
  int leaf_every = 3;
  // Refresh phase (Solver::set_leaf_every): leaves are refreshed at iterations
  // t with (t - 1) mod leaf_every == leaf_phase, and at t = 1. 0 is the product
  // schedule; a nonzero phase is a shifted refresh schedule (M1.5 R0'), not a
  // pure null: at a given iteration count the last refresh lies at a different
  // distance (e.g. every 3rd: phase 0 last refreshes at 478 / 799 / 1600, phase
  // 2 at 480 / 798 / 1599), and a run whose length is a multiple of leaf_every
  // makes one call more (the extra call at t = 1).
  int leaf_phase = 0;
  double alpha = 1.5, beta = 0.0, gamma = 2.0;
  bool reset_pow4 = false;
  int river_sample = 0;  // river-averaged leaves: river cards per leaf call (0 = all)
  // Mass-consistent modified CFR-AVG leaves (Solver::set_leaf_consistent);
  // needs leaf_mode "modK" with K = dl_gamma and no dl_reset_pow4. Product
  // default since 2026-09-24 (26 learned-dev roots at 400 its, refresh every
  // 4th, paired vs the capped rule: better on 20/26, mean -0.091 pp, passes
  // 6 -> 10; identical laptop cost); leaf_cap / leaf_ema do not apply to it.
  bool leaf_consistent = true;
  // R1S search-rule variants (results/2026-10-01_teh_r1s; docs/research_2026-10-01_r1_search.md). Defaults off: the
  // product rule above, unchanged bit for bit. Not product settings: a candidate rule is adopted only by a later
  // registration.
  // leaf_freeze_after (B2, Solver::set_leaf_freeze_after): leaves are refreshed (leaf_every / leaf_phase) only at
  // iterations t <= leaf_freeze_after; later iterations reuse the last values (0 = never freeze; a value >= the
  // iterations run never takes effect, so a deadline-cut run replays at its printed iteration count).
  int leaf_freeze_after = 0;
  // dl_simultaneous (B4, Solver::set_simultaneous): coherent simultaneous updates; needs leaf_share.
  bool simultaneous = false;
  // leaf_pending_traverse (B3, Solver::set_leaf_pending_traverse): zero-reach subtrees with depth-limit leaves are
  // traversed so that the consistent rule's pending corrections are delivered; needs leaf_consistent.
  bool pending_traverse = false;
  // True when any R1S variant is set (tools that cannot run them refuse; nlhe_node echoes them).
  bool r1s() const { return leaf_freeze_after != 0 || simultaneous || pending_traverse; }
  // R2S arm E (Solver::set_search_reg; docs/research_2026-10-07_regularized_search.md section 2.4;
  // results/2026-10-08_flop_search): annealed entropy-gradient DCFR, tau_t / pot_n = reg_tau0 x max(0, 1 -
  // t / reg_anneal_end)^2. reg_tau0 0 = off (the default: the product rule bit for bit); R2S's declared E is
  // reg_tau0 0.01, reg_anneal_end 160. Not a product setting: a candidate rule is adopted only by a later registration.
  double reg_tau0 = 0;
  int reg_anneal_end = 160;
  // True when the R2S arm is set (reg_tau0 != 0); its keys are echoed only then.
  bool r2s() const { return reg_tau0 != 0; }
  // R2S arm M (Solver::set_search_mmd; docs/research_2026-10-07_regularized_search.md section 2.3;
  // results/2026-10-08_flop_search Amendment 3): moving-magnet magnetic mirror descent, the last iterate returned.
  // search_reg "" = off (the default: the product rule bit for bit), "mmd" = M. Each update is one fresh leaf query at
  // the current policies' beliefs (both players against one snapshot), so M needs leaf_mode "current", leaf_every 1,
  // leaf_share, no leaf_consistent, no reset, no reg_tau0 and no R1S variant (configure_dl_solver refuses the rest);
  // dl_iterations is the number of updates. The mmd_* keys (refused without search_reg "mmd"): mmd_eta (the step,
  // > 0), mmd_theta (theta_0, the magnet strength as a fraction of the local pot, >= 0; 0 = M0, plain multiplicative
  // weights), mmd_theta_end (0 = constant theta; K > 0: theta_t = theta_0 max(0, 1 - t / K)^2), mmd_magnet_rate
  // (r in [0, 1]: the geometric magnet mu+ ∝ mu^(1 - r) (pi+)^r after each update; 0 = no geometric move) and
  // mmd_magnet_every (K >= 0: mu <- pi+ after every K-th update; 0 = off; not with mmd_magnet_rate > 0). R2S's three
  // declared settings: (a) eta 1, theta 0.01, theta_end 80, rate 0.05; (b) eta 1, theta 0.05, rate 0.05; (c) eta 1,
  // theta 0.1, rate 0, every 20. The defaults below are (b). Not a product setting.
  std::string search_reg;
  double mmd_eta = 1, mmd_theta = 0.05, mmd_magnet_rate = 0.05;
  int mmd_theta_end = 0, mmd_magnet_every = 0;
  // True when the R2S arm M is set (search_reg "mmd"); its keys are echoed only then.
  bool mmd() const { return search_reg == "mmd"; }
  // dl_algo (probe-cfrvar, 2026-10-28; Solver Algo): the CFR variant of the depth-limited search. "dcfr" (the default:
  // the product rule bit for bit), "pcfr+" (predictive CFR+, Farina et al. 2021: regrets clipped at zero, the last
  // instantaneous regret as the prediction; dl_alpha and dl_beta unused) or "pdcfr+" (predictive discounted CFR+, Xu et
  // al. 2024: dl_alpha discounts the clipped regrets; dl_beta unused). Every variant weighs the average by t^dl_gamma
  // (Solver::update_player), so the mass-consistent leaves (leaf_mode modK with K = dl_gamma) hold for each. Echoed
  // only when not "dcfr", so the default settings line is byte-identical to earlier builds'. Not a product setting: a
  // candidate rule is adopted only by a later registration. The predictive variants keep no stored policy, so
  // dl_simultaneous, reg_tau0 and search_mmd refuse them (the Solver throws).
  std::string algo = "dcfr";
  bool cfrvar() const { return algo != "dcfr"; }
};
DLSettings dl_settings(const Json& cfg);
// Every key dl_settings reads, with its effective value; the R1S keys only when one of them is set (r1s()), so the
// echo of every earlier setting is byte-identical to earlier builds'.
std::string dl_settings_json(const DLSettings& d);
void set_dl_params(const DLSettings& d, SolverParams* p);   // DCFR weights of the depth-limited solve
void configure_dl_solver(const DLSettings& d, Solver* s);    // leaf averaging / refresh / sharing

}  // namespace nlhe
