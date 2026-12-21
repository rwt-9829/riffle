// nlhe_sl: street-local exploitability e_SL of a product strategy (SPEC "Street-local exploitability (the gate
// metric; owner 2026-09-29)"). Usage: nlhe_sl config.json   (prints one JSON line; sl.h sl_run_config)
// Config keys:
//   profile (required): the product's profile in the SPEC exchange format (nlhe_node export=PATH writes the
//     returned solution; in dl mode its turn tree, in exact mode the full own profile). lambda_A = its tables at
//     A's decisions before the first chance node (the current street), bit for bit, except that a row whose sum is
//     off 1 by more than float rounding (1e-6) and at most 1e-5 is renormalized in double at import (the played
//     strategy is the normalized row; counted in provenance.inputs.*.rows_renormalized); rows off by more are
//     refused. Every imported profile (lambda_profile, completions, reference_profile) is read the same way.
//   root, abstraction: default the profile's (if given they must equal it). ranges: default the profile's (the
//     export prints 6 significant digits: pass the product config's exact ranges; a gate number needs them, see
//     gate_eligible). deck_ranks / deck_suits (config.h; default the 52-card deck).
//   node: optional internal node, a history from the profile root (e.g. "x b300", or "x x /Qs b200" for a
//     next-street node of a full profile): Gamma_n is rooted there, with the ranges implied by the profile's
//     play on the path (profile_node). lambda is the profile's slice below it (same street: the contract's
//     "follow the parent"; after a chance token: a parent-read slice, reported as a diagnostic, since the contract
//     re-solves every river reached: a plain certified 0.05% river solve at the average strategy's ranges), unless
//   lambda_profile: an exchange-format profile rooted at `node` (the strategy actually played there, e.g. the
//     product's re-solve export; same menu from the node's street on): lambda and its completion are read from
//     it, at the parent-implied ranges.
//   completions: optional [{"name": str, "profile": path, "class": "own" | "contract_played" |
//     "diagnostic_assembly" | "other"}] full-depth profiles rooted where lambda is: more candidates for U (and B
//     profiles for L), each with its own e_full and its max |difference| from lambda per player
//     (lambda_max_abs_diff); a "contract_played" completion's e_full is the played number printed beside the gate
//     number ("played_contract": name, e_full_pct, lambda_identical, lambda_max_abs_diff, lambda_tolerance,
//     follows_lambda; else "not supplied"). For the learned product the played profile is the plain-river assembly
//     (nlhe_node export_assembled; alignment review 17 item 2); any other assembly is "diagnostic_assembly".
//   expect_street_digest: optional hex; the evaluated strategy's current-street digest at the evaluated node (at a
//     root: nlhe_node digest=true's dl_digest / strategy_digest of the returned solution) must equal it, else error.
//   evaluation_abstraction: optional reference menu for a street-only root export. The locked street must
//     match the export; every later street must be explicit. The report echoes the resulting judge menu.
//   menu: the query menu's registered name (label and fingerprint; default "abstraction <sha256 prefix>").
//   product: optional {"build": str, "binary_sha256": str, ...}: the product run's provenance, printed verbatim.
//   registered_run: the registered product run the evaluated strategy must come from (required for gate_eligible;
//     review 15 item 5; alignment review 17 item 2). Every value is read from a file nlhe_sl does not write, never
//     typed into the config:
//     {"registration": the run's registration record, a JSON object naming the frozen product (SPEC "The learned
//      product, frozen"): "frozen_binary_sha256", "frozen_build" (the build string the binary prints; not "-dirty" and
//      not an "unknown" revision, with or without an options suffix), "product_tree" (tools/product_tree.py; 64 hex),
//      "build_flags", "net_sha256", "settings_sha256", with lambda_profile "river_settings_sha256"
//      (bench_nodes.settings_sha256 of the turn / river query configs), and "rebuild_receipt_sha256";
//      "registration_sha256": its pinned sha256; "rebuild_receipt": the freeze's rebuild receipt (a JSON object:
//      "commit" (40 hex, beginning with frozen_build's revision), "build_flags", "product_tree" and "binary_sha256",
//      each equal to the registration's; its sha256 is the registration's rebuild_receipt_sha256); "binary": the
//      frozen product binary (hashed: must equal the registration's frozen_binary_sha256); "bench_rows": the timed
//      run's bench_nodes jsonl; "node": the row's node name; "node_config": the node config that run solved (its
//      sha256 must equal the row's node_config_sha256, and its ranges, deck and root must equal this config's exact
//      ranges, deck and the profile root); with lambda_profile also "resolve_node": the river query's row in
//      bench_rows, and optionally "resolve_node_config": the config that river query solved (for
//      river_by_construction only)}.
//     Each node must have exactly one gate row in bench_rows (no error, precondition_ok true, not diagnostic,
//     cooled_ok not false; a second gate row refuses: one timed run per node), whose bin_sha256 is the frozen
//     binary's, whose build is frozen_build, whose net_sha256 and settings_sha256 are the registration's (the river
//     row: no net, settings_sha256 = river_settings_sha256), whose export_json_sha256 / export_bin_sha256
//     (bench_nodes hashes the product's export after the solve) are `profile`'s (the river row: lambda_profile's)
//     files, whose printed dl_digest / strategy_digest is the profile's root street digest (for a `node`, the
//     parent's; the river row: lambda's street digest) and whose recorded overrides set no per-node key (root, ranges,
//     deck_ranks, deck_suits). A mismatch or a missing key is a gate_ineligible reason, not an error. Outcomes
//     (deadline_hit, certified, timing) are never eligibility conditions: a deadline-cut or uncertified run is
//     evaluated as returned (its played companion and river sample come from an untimed replay at the row's printed
//     iterations: SPEC "Gate inputs"). No measured-safety panel is read (since 2026-10-01).
//   players ([0, 1]), iterations (800), first_check (50), check_every (50), stop_gap_pct (0: no anytime stop),
//   reference (false: the unrestricted solve for per-player intervals and Loss vs. Fixed GTO; not reported at the
//   flop), threads (8), thresholds ([0.5]: verdicts PASS / FAIL / UNDETERMINED with the margin), aims
//   ([0.12]: compared, never a verdict), gap_budget_pct (0.04), log (true: progress on stderr).
//   stop_file (SL-F0; default none): a path checked at every checkpoint (after the cap and gap stops); when the file
//     exists (a stat error on the path counts as present, logged), the running restricted solve ends at that
//     checkpoint (the lock's "stop": "file"; its checkpoints stay valid witnesses and its reach split is still
//     computed there), a running reference solve ends at its next checkpoint (its bounds still taken; reference_export
//     is then not written), and no further lock, completion or reference work starts (top-level "stopped_by_file":
//     true; a skipped contract_played completion prints played_contract "supplied, skipped by stop_file (not
//     evaluated)"); the first lock always reaches its first checkpoint. A compute cap's graceful stop (e.g. a watchdog
//     creating the file). U / L stay certified when both locks ran; with one lock the run is not evaluable.
//   profile / lambda_profile may be a current-street-only export (nlhe_node export_street_only: JSON "scope":
//     "current_street"; lambda needs only the current street's tables; provenance.inputs then names the scope);
//     such a profile is refused, before any solve, as a completion or reference_profile (it has no later-street
//     tables). A "scope" key with any other value (or not a string) is refused on read.
//   reference_export: write the reference sigma^u (exchange format) for reuse; reference_profile: read sigma^u
//     from such a file (root = the evaluated node) instead of solving it (implies the reference; its per-player
//     bounds then come from that profile's exact BRs alone).
//   Restricted solves use the exact product's parameters (product.h set_product_exact_params: DCFR 1.5/0/4,
//   power-of-4 average resets, compact rivers) unless overridden: alpha, beta, gamma, reset_pow4, compact.
//   reach_split_thresholds ([0.001]): the reach split of each lock's best response at its last checkpoint (sl.h
//     SLReachSplit; output "reach_split": per lock the gain G_A, the gain on lines whose joint reach under the
//     evaluated profile is below each threshold, the share, the identity residual; the pooled share; its wall time is
//     locks[].split_s, not in br_s); [] disables; anything but an array is refused.
// River roots (and river internal nodes): U = L = e_full(lambda), no restricted solve.
// Other modes (one JSON line each):
//   sample {"seed": str, "k": int, "epsilon": num}: no evaluation; the pre-registered reach-weighted sample of the
//     profile's internal current-street nodes (sl.h sample_internal_nodes) at the config's ranges (profile, ranges,
//     deck, expect_street_digest as above): "nodes" [{history (a `node` value), joint_reach, marginal_reach, u,
//     sort_key, pot}], candidates, eligible, street_digest, ranges_source (as below), provenance.
//   convert_dl_strategy {"strategy": PATH, "iterations": N, "out": PATH, "expect_street_digest"?}: with root,
//     abstraction, ranges (and deck) of the dumped solve: reads the record at N of an LT1 depth-limited strategy dump
//     (sl.h read_dl_strategy_dump) and writes its average strategy as a street-only exchange profile OUT.json / .bin
//     (write_street_profile, ranges with 17 significant digits), bit for bit; prints its street digest (== the dump
//     row's dl_digest). OUT is written as OUT.tmp.json / .bin and renamed only after every check (the digest against
//     the dump's and expect_street_digest): a refused conversion leaves OUT as it was. The publish removes the old
//     OUT.json, renames OUT.tmp.bin, and renames OUT.tmp.json last: an exchange .json does not pin its .bin (the reader
//     checks only that the offsets fit), so a failure or crash between these steps leaves OUT without a .json, which
//     the readers refuse (they open the .json first), never the new .bin read through the old .json.
//   next_street {"out": DIR, "nodes"?: [str]}: no evaluation (the F3 panel's turn-root sample, 2026-10-15; sl.h
//     next_street_cells): the next street's roots below the profile's current street, at the config's ranges (profile,
//     ranges, deck, expect_street_digest as above): every street-end chance node reached from the root without a chance
//     node, in node order, times every deck card off the board, ascending. Without "nodes": DIR/stats.jsonl, one line
//     per cell {node ("<history> /<card>", an nlhe_sl `node` value), leaf (the history), card, decision (false below
//     an all-in: no next-street decision), mass [2] and pair_mass (W of the ranges there; 17 significant digits),
//     pairs, root (decision cells: the next-street root state)}. With "nodes" (histories of decision cells): DIR/next_K.json
//     per listed node K, an nlhe_node config {root, abstraction (the profile's), ranges (profile_node's parent-implied
//     ranges on the hands valid there, 0 elsewhere, 17 significant digits, checked equal to the cell's bit for bit), deck
//     keys, source}; source holds the parent's label as "parent_query_scope": the profile's "query_scope" when the
//     profile carries one (a labelled query's export: nlhe_node answers the written query with parent_labelled, SPEC
//     "Query contract"), else next_street.parent_query_scope when given (contract-r9q: the profile's query's label as
//     nlhe_node gives it, the gated form {"claim": "gated", "reasons": [], "spr"} included, e.g. from nlhe_node
//     scope_only via tools/handoff/label_handoff.py; checked: the profile's label when it has one, its root / menu /
//     deck reasons the profile's, its spr the profile root's (12 significant digits), and for a profile without a
//     label its provenance reasons v1's generator's on the profile's root and ranges (and the config's ranges when
//     given) as a root query's, never parent_labelled / parent_unscoped (contract-r9small, 2026-10-29: so the gated
//     form is refused for an unlabelled export of ranges off the generator, a gated next-street query's included), else
//     none: an unlabelled export (a gated query's too) may be an earlier build's, so its written queries read
//     parent_unscoped at v1 roots.
//     Its one line:
//     cells, decision_cells, chance_nodes, root, root_mass, root_pair_mass, root_pairs, street_digest, ranges_source,
//     files, provenance [, parent_query_scope: the label written, when one is]. The ranges are those nlhe_sl evaluates
//     at `node` with lambda_profile (profile_node).
// The report lines repeat the evaluated profiles' labels (contract-r9q, 2026-10-29; review 22 R9): the evaluation line
// ends with "query_scope" (the profile's) and "lambda_query_scope" (lambda_profile's) when they carry one, the sample
// line with the profile's; a gated query's export carries none and its lines are unchanged.
// Output: sl_json's fields (U / L unpadded and U_pct_padded / L_pct_padded = U + margin rounded up / max(0, L -
// margin) rounded down, likewise the street-start and per-player numbers; margin = the declared 1e-4 chips + the
// derived row-sum term (margin_terms); the label prints the padded U; verdicts and aims by the interval rule, decision_rule) plus
// per lock (locks[]) the timings solve_s, br_s (checkpoint best responses) and split_s (the reach split; wall seconds),
// solve_cpu_s and br_cpu_s (process CPU seconds, user + sys, over the same spans as solve_s and br_s; SL-F0) and
// "stop" ("cap": ran `iterations`; "gap": the anytime stop_gap_pct stop; "file": the stop_file stop; "river": no
// restricted solve), the options echoed (iterations, first_check, check_every, stop_gap_pct, threads, params,
// stop_file) and stopped_by_file, strategy_source, ranges_source ("config", or
// the profile's: "profile (6 significant digits)" as nlhe_node exports print them, "profile (17 significant digits,
// as convert_dl_strategy writes)" when a weight needs more), played_contract, root_street_digest,
// gate_input_fingerprint (sha256 of the node state, menu, deck, exact ranges, source and street digest), evaluable
// with its reasons (both locks: a certified [L, U] for this input), gate_eligible with its reasons (evaluable; the
// query's exact ranges; a named menu; not a parent-read next-street slice; lambda_profile only at a declared
// re-solve point, i.e. a node whose history ends with a chance token; registered_run matched; on turn and river nodes
// a contract_played completion whose current street follows lambda within kSlPlayedLambdaTol = 1e-6 per probability
// for both players), river_by_construction (null except at a declared re-solve point: row_matched, row_certified,
// row_certified_expl_pct, row_deadline_hit, target_pct, query_config_at_node, query_ranges_max_rel_diff, applies:
// an eligible run's certified river row at <= 0.05% whose pinned resolve_node_config is this node (root, deck) at the
// parent-implied ranges, compared per player after normalizing each; certificate_consistent: the measured U minus the
// margin is not above the row's certificate by more than 1e-4 pp (null without one); a cross-check: the measured U
// governs; SPEC "River by construction"), registered_row (the matched gate row's node, iterations, deadline_hit, decision_s, wall_s,
// maxrss_bytes and certified, printed for the registration's checks; null when no row matched), provenance (evaluator
// build and binary sha256, the product's, the registered run, sha256 and renormalized-row count of every input
// file), timing and RSS.
// Errors: {"error": message} on stdout, exit 2 (cli.h).
#include <cstdio>
#include <string>

#include "cli.h"
#include "sl.h"

using namespace nlhe;

int main(int argc, char** argv) {
  return run_tool(argc, argv, 1, "nlhe_sl config.json", [&] {
    const Json cfg = load_json_file(argv[1]);
    if (cfg.has("sample")) std::puts(sl_sample_config(cfg, "/proc/self/exe").c_str());
    else if (cfg.has("convert_dl_strategy")) std::puts(sl_convert_config(cfg).c_str());
    else if (cfg.has("next_street")) std::puts(sl_next_street_config(cfg, "/proc/self/exe").c_str());
    else std::puts(sl_run_config(cfg, "/proc/self/exe").c_str());
    return 0;
  });
}
