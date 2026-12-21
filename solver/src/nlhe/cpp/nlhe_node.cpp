// nlhe_node: the solver product. Solves one public node from a JSON config and
// prints one JSON line. Usage: nlhe_node config.json
// Input (semantics in SPEC.md; parsing in config.h):
//   root {street, board, pot_start, commit[2], stack[2] (chips behind), to_act,
//         sb=50, bb=100, last_raise=bb, num_raises=0}
//   abstraction {<street>: {bet_sizes, raise_sizes, allin=true, max_raises (required),
//                allin_threshold_pct=0}}, required for the root's street and every later street
//   The query / menu contract (query_contract.h; SPEC "Query contract"; 2026-10-16, extended 2026-10-29): refused
//   before anything is built: a top-level key no mode below reads (query_keys(); "note", free text, and "source", a
//   next-street writer's provenance object, are the two documentation keys) or another mode, a malformed root or menu
//   (unknown keys, other types or ranges), a missing entry for the root's street or a later street (no default menu
//   is played), a flop / turn / river root with SPR > 50. Outside the gated v1 scope the line ends with "query_scope"
//   {claim, reasons, spr[, leaf_menu][, parent]}: preflop_root, spr_gap (20 < SPR <= 50), internal_root,
//   stacks_not_100bb, blinds_not_50_100, reduced_deck, menus_not_v1, board_off_generator / ranges_off_generator (a
//   root query at a v1 root whose board or ranges v1's generator cannot produce: v1_generator.h), leaf_menu_mismatch,
//   parent_labelled (a written next-street query whose source.parent_query_scope holds its labelled parent's label),
//   parent_unscoped (a written next-street query at a v1 root whose source holds no parent label: fail closed), and
//   every profile the query exports (export, snapshot_export, export_assembled, the shadows') carries the same object
//   as "query_scope". The L-rebel answers carry their turn query's label (lrebel_turn) or their river root's with it
//   as the parent (lrebel_river): the turn query writes its whole label into its state file (2026-10-29: the gated
//   form included), and the state modes take it from there (they refuse "source").
//   scope_only=true (contract-r9q): no solve; after the contract's checks (before a solve's settings checks; no net
//   opened) the line {"mode": "scope_only", "solve_mode", "query_scope" (the label, the gated form {"claim": "gated",
//   "reasons": [], "spr"} included), "generator" ({"checked": false}, or the generator check: "board" ("" when
//   drawable), "family", "why")} (the hand-off tools, tools/handoff/label_handoff.py, read a query's label this way).
//   ranges "uniform" (default when absent) or [[1326],[1326]] finite weights >= 0
//   in SPEC hand order; anything else is rejected. deck_ranks / deck_suits
//   (default: full 52-card deck)
// mode: "auto" (default: "dl" for a turn root when net or net_river is given,
//   for a flop root when a flop key below is given, else "exact"), "exact", or "dl"
//   (turn roots; flop roots with the flop keys).
//   exact: full-depth DCFR 1.5/0/4 with power-of-4 average resets (product.h).
//     Stops once an exact BR check certifies target_pct (% of node pot; default
//     0.05 on river roots, 0.49 otherwise), at `iterations` (cap, default 4000)
//     or at the time budget. target_pct <= 0 disables checks and runs
//     `iterations` (still cut short by time_budget_s unless it is 0).
//     Overrides: alpha, gamma, reset_pow4, first_check / check_every
//     (default: node_policy.h schedule).
//     Best-certified return (engine-speed, 2026-10-16; the lead's decision (a); product.h CertifyOptions):
//     return_best (default true): a solve that ends uncertified (the time budget's cut or the `iterations` cap)
//     returns the checked average with the lowest certificate (the cut's own final check included), not the
//     last iterate; certified_expl_pct is then that check's value; the line adds returned_iteration and
//     best_restored. floor_pct (default: the street's product target, 0.49 off the river, when target_pct is
//     below it; else 0 = none): checks are scheduled toward floor_pct until one certifies below it, then toward
//     target_pct, so the floor-target solve's certified iterate is among the checks. The floor rung re-schedules
//     the checks of every solve whose target_pct is below floor_pct, certified ones included, so such a solve can
//     certify at another iteration than the earlier rule (PB-1's g011 at 0.25: 201 instead of 202 iterations);
//     return_best alone changes nothing on a certified solve. return_best false with floor_pct 0 is the earlier
//     rule bit for bit: reproducing an archived row needs both unless it is a solve certified at a target of 0.49
//     or above. diagnostics adds check_pcts, return_best, floor_pct, floor_iteration, last_check_pct, snapshots,
//     snapshot_s, snapshot_bytes.
//   dl: depth-limited turn solve with a value net at turn-end leaves: net
//     (turn-end net; zero_sum) or net_river (river-start net averaged over
//     river cards; river_sample). Settings are the DLSettings keys in product.h
//     (dl_iterations, leaf_*, dl_alpha/beta/gamma, ...; the R1S variants
//     leaf_freeze_after / dl_simultaneous / leaf_pending_traverse, off by default,
//     are echoed as "dl_r1s" when set and refused with lrebel; the R2S arm E,
//     reg_tau0 (0 = off) / reg_anneal_end (results/2026-10-08_flop_search), likewise
//     as "dl_r2s" with its counters regularized_updates / regularized_entries; the R2S arm M,
//     search_reg "mmd" with the mmd_* keys (results/2026-10-08_flop_search Amendment 3), likewise
//     as "dl_mmd" with its counters updates / entries); `iterations` is
//     rejected (exact mode only). Runs dl_iterations (cut short by the time
//     budget); target_pct and check keys are ignored, so certified=false.
//     leaf_game_expl=true (offline) adds leaf_game_expl_pct: the returned profile's exploitability
//     in the depth-limited leaf game with fresh leaf values at its beliefs (Solver::evaluate, "J").
//   turn_expand (A-turn; research only, off by default, not a product setting; branch aturn-prep, 2026-10-29;
//     turn_expand.h, SPEC "A-turn: reach-selected river expansion", docs/design_2026-10-29_aturn.md): an object
//     {rule "top_k" (k >= 0) | "reach_mass" (mass in [0, 1]), river "exact", presolve_iterations >= 1, max_units >= 0
//     (0 = no cap)}, a dl-mode turn query only (refused with lrebel, shadow_averages, the R1S / R2S keys and
//     search_reg; with dl_algo "pcfr+" / "pdcfr+" since branch aturn-pcfr, 2026-10-30, the pre-solve and the mixed
//     solve both run that variant, float storage only: the Solver refuses compact with it). A pre-solve of
//     presolve_iterations (the query's own depth-limited search) ranks the turn-end leaves by the pair mass of the
//     average reaches there; the rule's prefix of that ranking is expanded: the solve runs on the
//     mixed-depth tree (TreeOptions::expand_leaves) whose expanded leaves carry the exact river subtree, solved in the
//     same iterations, the rest keeping the learned leaf. Nothing expanded: the dl solve as before (digest, export);
//     every leaf: the full-depth solve with the dl DCFR settings (or the dl_algo variant). The line adds "turn_expand"
//     {the keys, presolve, leaves, expanded, learned, stopped_by, shares, units / bytes, per_leaf}; exports add a
//     "turn_expand" member when a leaf is expanded; exploitability / export_assembled / river_log assemble the
//     depth-limited tree holding the mixed solve's turn strategy bit for bit.
//   flop_expand (A1; research only, off by default, not a product setting; branch a1-prep, 2026-10-29; flop_expand.h,
//     SPEC "A1: reach-selected turn expansion at the flop", docs/design_2026-10-29_a1.md): an object {rule
//     "top_k" (k >= 0) | "reach_mass" (mass in [0, 1]), turn "dl", net_river (the river-start net of the turn-end
//     leaves, e.g. rhn-G), presolve_iterations >= 1, max_units >= 0 (0 = no cap)}, a dl-mode flop query only (the flop
//     keys; refused with shadow_averages, the R1S / R2S keys, search_reg, flop_query_budget, flop_inject,
//     flop_oracle_record and flop_oracle_replay; with dl_algo "pcfr+" / "pdcfr+" since branch aturn-pcfr, 2026-10-30,
//     as turn_expand). A pre-solve of presolve_iterations (the query's own depth-limited flop search: its flop_leaf and
//     DLSettings) ranks the flop-end leaves by the pair mass of the average reaches there; the rule's prefix of that
//     ranking (A-turn's selection rule) is expanded: the solve runs on the mixed-depth tree (TreeOptions::expand_leaves
//     at a flop root) whose expanded leaves carry their turn subtree (every turn card, the query's turn menu) with
//     river-start leaves (RiverAvgLeaf over net_river, every river card) at its turn-end leaves, solved in the same
//     iterations, the rest keeping the flop-end leaf. Nothing expanded: the flop dl solve as before (digest, export);
//     every leaf: the flop-through-turn depth-limited search with river-start leaves. The line adds "flop_expand" {the
//     keys, presolve, leaves, expanded, learned, stopped_by, shares, units / net_rows / bytes, solve {leaf_calls,
//     turn_end_calls, turn_end_items}, per_leaf}; exports add a "flop_expand" member when a leaf is expanded;
//     exploitability / export_assembled assemble the flop-limited tree holding the mixed solve's flop strategy bit for
//     bit (the contract re-solves every turn reached, below an expanded leaf too).
//     river_leaf "oracle" with oracle_iterations N (probe-a1rule, 2026-10-30; research only, an instrument; instead of
//     net_river): the turn-end leaves are OracleLeaf (each item's river solved from its beliefs on the query's river
//     menu, N DCFR iterations, the query's hands only), refreshed on the same schedule; the line's "solve" member adds
//     oracle_solves and oracle_fallback_solves. Without it every path is the one before it, bit for bit.
//     Engine items (branch engine-e1e2, 2026-11-10; optional, off by default; echoed only when set): turn_allin_matrix
//     true (E2: the mixed solve's turn all-in showdowns from one equity matrix per turn card, the same values up to
//     float rounding; the line's flop_expand adds "turn_allin" {nodes, bytes, seconds}) and river_board_cache "solve"
//     (E1, river_leaf "net" only: the river-start net's per-board tables kept for the solve, the same values bit for
//     bit; adds "river_cache" {bound, boards, hand_board_builds, board_cache_builds, bytes}).
//   flop_expand_record (probe-teint TE0; research only, off by default; branch probe-teint, 2026-10-30; te_record.h):
//     an object {path, rate in (0, 1], seed >= 0 (default 1), max_iteration >= 1}, with flop_expand only (a rule that
//     can expand a leaf; refused if the pre-solve expands none): after every leaf call of the mixed solve, the turn-end
//     items (4-card boards) picked by a deterministic hash of (seed, iteration, node, board) at iterations <=
//     max_iteration are appended with the values the solve used to path (a LeafRecorder file over the solver's hands)
//     and indexed in path.idx.jsonl; the solve, its digest and its exports are unchanged; the line adds
//     "flop_expand_record" {the keys, calls, turn_end_items_seen, records}. With river_leaf "oracle" it is refused.
//     With flop_expand.turn_end "net" (TE4) it records the turn-end net's values (the ones the solve used).
//   flop_expand.turn_end "net" with net_turn_end (TE4, branch te4-engine, 2026-11-11; research only, off by default;
//     flop_expand.h): the expanded lines' turn-end items are evaluated by ONE NetLeaf query each on the 4-card board
//     (the net's per-board tables kept for the solve), one NetLeaf call over all of a leaf call's turn-end items,
//     instead of RiverAvgLeaf's 48 river-start queries; RiverAvgLeaf is not built. net_river is then read only by
//     flop_expand_shadow (refused without it). The line's flop_expand adds "turn_end_net" {calls, queries,
//     cache_bound, hand_boards, hand_board_builds, board_cache_builds, bytes}.
//   flop_expand.turn_menu (probe-a25f, 2026-11-11; research only, off unless given; flop_expand.h): {bet_sizes,
//     raise_sizes, allin (true), max_raises (1000), allin_threshold_pct (0)}: the expanded lines' turn betting is built
//     in this menu (TreeOptions::expand_menu) instead of abstraction.turn: the search's MODEL of the turn, usually
//     coarser. The query's abstraction is unchanged everywhere else: the pre-solve, the flop's own betting, and the
//     export's "abstraction" (so nlhe_sl evaluates the exported flop strategy in the query's game, with the full
//     turn and river menus). The line's flop_expand and an export's flop_expand member echo "turn_menu"; per_leaf
//     counts the subtrees in it. A turn_menu equal to abstraction.turn builds the same tree node for node. Refused
//     (fail closed) with every output that carries or evaluates a turn table of the mixed tree: an export without
//     export_street_only, snapshots / snapshot_export, river_log, export_assembled, exploitability, leaf_game_expl,
//     continuation, flop_expand_record, flop_expand_shadow, and with river_leaf "oracle".
//   flop_expand_shadow (TE4's shadow audit; research only, off by default; te_record.h): an object {path, every >= 1,
//     rate in (0, 1] (default 1), unit "node" (default) | "item", seed (default 1), max_iteration >= 1}, with
//     flop_expand.turn_end "net" and flop_expand.net_river only: at every every-th leaf call the picked turn-end items
//     are also evaluated by RiverAvgLeaf(net_river) (the teacher; never fed to the solve: the digest and exports are
//     unchanged) and written to path (te_record's layout, the teacher's values), path.idx.jsonl and path.diff.jsonl
//     (per record the in-solve differences' sw / s2 / max, te_tool's weights); the line adds "flop_expand_shadow"
//     {the keys, calls, audited_calls, turn_end_items_seen, records, rms_w, max_on, teacher_s}.
//   Note: the harnesses (teh_panel/teh_gen/teh_dl) name the nets leaf_net /
//   leaf_net_river and use a different (panel) config schema.
//   dl at a flop root (flop_dl.h; branch nlhe-flop-dl 2026-10-08; off unless a flop key is given, and every
//     other path is then unchanged bit for bit): the flop is solved to its end with flop-end values at the
//     depth-limit leaves from flop_leaf: "turn_net" (net_turn: a per-card turn-start HandNet on every turn
//     card's 4-card board, averaged with the card-removal chance weights: RiverAvgLeaf one street earlier;
//     river_sample = turn cards per leaf call), "flop_net" (net_flop: a chance-integrated flop-end HandNet,
//     one query per leaf, e.g. F3's integrated nets; zero_sum; flop_int_group: items per HandNet group, 64
//     default, 0 = auto, ceil(leaf nodes / threads)), "flop_exact" (flop_net's code path with the exact
//     card averages in place of the net's forward pass, net_flop its input builder only: tests and toys;
//     the oracle keys, zero_sum, flop_int_group), "turn_oracle" (exact per-card turn-start solves averaged the
//     same way; flop_oracle_iterations, default 200, flop_oracle_br_values; since probe-onpolicy also
//     flop_oracle_hands "node" (each per-card solve over the node's hands) and flop_oracle_record (the card
//     averages) and flop_inject, so a shadow audit can label with it at a per-card solve's memory), "oracle" (OracleLeaf, one
//     chance-root turn + river solve per leaf; the same two keys; flop_oracle_hands "all" (default, every deck
//     hand) or "node" (the node's hands only, the same values up to summation order); flop_oracle_record, a
//     LeafRecorder file of every leaf call; flop_oracle_replay (probe-instab 2026-10-22; off by default), a
//     LeafRecorder file whose values answer the oracle's calls in order, each call's items checked against it bit for
//     bit (dl.h LeafReplay: a mismatch is an error), so a recorded oracle solve re-runs without its oracle cost (e.g.
//     with other snapshots); flop_oracle_replay_live (default false) sends the calls after the record's last complete
//     call to the live oracle instead of stopping with an error, and the line's flop_dl adds "oracle_replay" {path,
//     file_records, replayed_calls, replayed_records, live_calls, live}; flop_oracle_parallel "leaves" (default: a call's leaves in parallel,
//     one thread each) or "solve" (one leaf at a time on every thread; the same values)) or "checkdown" (check-down values: a stub,
//     never a value). flop_inject (oracle only; probe-leaftol 2026-10-21; flop_dl.h FlopInjectKeys): the leaf-error
//     tolerance probe's controlled error, v = v_o + alpha (v_n - v_o) + pot (bias + noise) with a learned leaf v_n
//     ({net, kind turn_net | flop_net, alpha, bias_rms, noise_rms, seed, oracle_every, int_group, zero_sum, log}),
//     and its rms_w statistics in flop_dl.inject; alpha 0 / 1 without noise are the plain oracle / net solves bit for
//     bit; in a shadow audit (alpha 1, no noise) probe-onpolicy's oracle_at (the audited calls), oracle_items (the
//     oracle answers an audited call's M largest-weight items only) and log_items (per-item log statistics) harvest
//     the product search's own flop-end beliefs with exact labels (flop_oracle_record). Since probe-anchor (2026-11-10) also anchor_at / anchor_source / cv_cards / cv_seed / cv_net (flop_dl.h "The
//     anchor keys": the net tracks the beliefs, a deep source sets the level at the anchor calls). flop_leaf defaults to turn_net with net_turn and flop_net with net_flop. The DLSettings keys
//     apply (dl_iterations, leaf_every, ...); flop_query_budget (0 = off) raises leaf_every to the smallest
//     value whose CFR leaf calls x queries per call fit it (flop_dl.h flop_leaf_every; a deterministic
//     function of the config and the tree); flop_warm (default true) builds the net's per-board caches before
//     the solve (inside setup_s). The abstraction must list flop, turn and river; net / net_river / lrebel are
//     refused. Output adds "flop_dl" {leaf, net, leaf_nodes, next_cards, queries_per_call, query_budget,
//     leaf_every_in, leaf_every (the effective one: a replay of a cut solve sets it and no budget),
//     leaf_calls, queries (CFR calls only), oracle_iterations / oracle_br_values (oracles, flop_exact),
//     zero_sum / int_group_in / int_group (flop_net, flop_exact), exact_solves (flop_exact), warm, warm_s,
//     net_load_s, dl_settings (every DLSettings key, effective)}.
//     exploitability=true assembles the flop solution with exact product turn re-solves (their own rivers)
//     under every leaf and turn card: offline, and long at the full deck; its exact BR is streamed by default
//     (br_mode "streamed": ev printed 0; "in_memory" or "both" for small decks and export_assembled; "both"
//     adds streamed_br / streamed_expl_pct; the line adds br_mode).
// Common: threads (default: all hardware threads, spread over cores by a
//   one-time re-exec), time_budget_s (4.8, from process start incl. the
//   re-exec; 0 = none), compact (default true in exact, false in dl),
//   batch_showdown / river_major / skip_discarded_average (default true).
// Output: mode, iterations, setup_s, solve_s, decision_s, peak_rss_bytes,
//   certified_expl_pct (-1 if no BR check ran; a check can print a slightly
//   negative value when the true value is ~0), certified (product.h is_certified),
//   deadline_hit, actions. Optional (after the timed decision): diagnostics=true
//   adds schedule/timing fields; print_strategy=true adds strategy[action][1326];
//   export=PATH writes the full profile (SPEC exchange format);
//   export_street_only=true (with export; default false; SL-F0) writes only the decision nodes before the first
//   chance node (the root's street), tables bit for bit the full export's, and adds "scope": "current_street" to
//   the JSON: e.g. a flop lambda for nlhe_sl without the turn and river tables (nlhe_sl refuses it as a completion
//   or reference). It applies to export only (not snapshot_export or export_assembled);
//   exploitability=true adds an exact BR (exploitability_pct, ev, br, certify_s;
//   in dl mode, of the assembled profile whose river re-solves are the product's
//   own, or with product_rivers=false fixed river_iterations=200 DCFR re-solves);
//   continuation=true adds the continuation error budget of the returned profile
//   (per later street: reach and pot_growth K = sum_S P(S) pot_S / pot; for a dl
//   solve, of its turn-end leaves; Solver::continuation_budget).
//   digest=true adds the strategy_digest (dl.h) of the returned solution's
//   decision nodes before the first chance node: dl_digest in dl mode,
//   strategy_digest in exact mode. In dl mode exploitability=true also reports
//   assembled_dl_digest, resolves, uncertified_resolves and max_resolve_pct of
//   the assembly;
//   export_assembled=PATH writes the assembled profile (SPEC exchange format);
//   snapshots=[k1, k2, ...] with snapshot_export=PATH (offline; fixed-iteration runs only: time_budget_s 0,
//   exact mode target_pct 0): the run stops at each k (a run() boundary, where the average equals that of a
//   solve stopped at k), writes PATH_itK (SPEC exchange format) and reports its strategy_digest, then continues
//   (for street-local evaluation of an f-curve from one run; SPEC "Street-local exploitability");
//   river_log=DIR (river_log_top, default 12; river_log_random, default 0;
//   river_log_seed, default 1) logs the river re-solves and writes some of them as
//   nlhe_node configs (write_river_log below; each carries this query's label as source.parent_query_scope, the
//   gated form included since 2026-10-29).
//   river_record=PATH (probe-wsfit, 2026-11-11; dl turn query with net_river, exploitability=true, no expanded turn
//   leaf; off when absent): the assembly writes every river re-solve's river-start belief and root values to PATH
//   (a LeafRecorder file, AssembleOptions::river_record) with PATH.jobs.tsv, and evaluates net_river on those beliefs
//   (AssembleOptions::river_net); the line then also has river_record, river_net_rmse_w and river_net_rmse_u. The
//   assembly's exact BR is then streamed (AssembleBR::kStreamed: the same BR, ev printed 0; not with
//   export_assembled).
// L-rebel agent form (lrebel.h; owner 2026-09-30 late evening: the random-draw agent form; off unless these keys are
//   given, and then the solve itself is unchanged bit for bit):
//   turn query (dl mode): "lrebel": {"seat": 0 | 1, "seed": str (the seat's private seed), "rule": "pibar" |
//     "pi" | "refresh" (the river belief rule; required, no default: the frozen rule is D2.md's), "state_out": PATH,
//     "hand": optional "AsKd"}. The solve is recorded on a tape; the seat draws u in 1..T (T = the iterations run)
//     with probability u^gamma / sum, keeps it for the hand, and PATH receives the state (the turn root, u, the
//     beliefs of u at every turn-end leaf under the rule, the seat's pi^u at its turn decisions, the dl_digest;
//     lrebel.h LRebelState; with the query's label, the gated form included, as "query_scope"). The draw and the state
//     write are inside the timed decision. Output adds "lrebel":
//     {seat, rule, seed, u, T, q_u, state, state_digest, dl_digest; with hand: hand_strategy, the seat's pi^u row at
//     the root when it acts there, else null} (and with diagnostics: lrebel_tape_bytes, lrebel_tape_s = the tape's
//     own wall seconds inside the solve, lrebel_replacements = the reservoir's replacements). The returned strategy /
//     export stay the average (the law of the turn play over the draw: the tape identity).
//   later turn decision: mode "lrebel_turn", "lrebel_state": PATH, "lrebel_node": the turn history of a decision of
//     the seat, optional "hand" / print_strategy: prints pi^u there from the state (no solve), with its
//     strategy_digest (FNV of the [action][1326] table; nlhe_lrebel draw_check's turn_policy_digests). root /
//     abstraction / ranges / deck keys / net / net_river / lrebel / source come from the state (giving them is an
//     error, 2026-10-29: they used to be ignored).
//   river query: mode "lrebel_river", "lrebel_state": PATH, "lrebel_leaf": the turn line ending at a depth-limit leaf
//     (e.g. "x b300 c"), "lrebel_card": the river card, optional "lrebel_node" (a river history below the river root;
//     default the root) and "hand" (a hand of the seat, who must act at that node). root / abstraction / ranges /
//     deck / net / net_river / lrebel / source come from the state (giving them is an error). The river is solved
//     exactly as an exact-mode river root (certified 0.05% of the river pot, cap 4000, the time budget from process
//     start, which includes the state load) from the draw's beliefs under the rule at that leaf, card removed
//     (lrebel.h river_belief), no gadget;
//     the output is the exact-mode line plus "lrebel": {seat, rule, u, T, q_u, leaf, card, fell_back, incompatible,
//     belief_mass, state_digest, dl_digest, node, node_player, node_actions, node_strategy_digest, hand,
//     hand_strategy}.
// Errors: a configuration or input error (bad JSON, missing key, malformed
//   ranges, unreadable net, a query the contract refuses, ...) prints {"error": message} instead and exits 2.
// Stderr: the first line is {"build": REV, "argv": [...]} (build_info.h).
//   Both conventions are shared by every nlhe tool (cli.h run_tool). nlhe_node then prints {"blocker_direct": N} on
//   stderr when N > 0 HandNet summaries took fix 1's direct float64 sums (net.h kBlockerDirectTau).
#include <omp.h>
#ifdef __linux__
#include <unistd.h>
#endif

#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "bucket_river_leaf.h"
#include "cli.h"
#include "config.h"
#include "dl.h"
#include "flop_dl.h"
#include "flop_expand.h"
#include "hand_support.h"
#include "json.h"
#include "net.h"
#include "product.h"
#include "node_policy.h"
#include "te_record.h"
#include "lrebel.h"
#include "query_contract.h"
#include "turn_expand.h"

using namespace nlhe;

namespace {

// The product configures its own OpenMP thread placement (threads spread over
// physical cores, passive waiting). libgomp reads its environment when it is
// loaded, so the variables are set and the process re-executes itself once;
// explicit user settings are kept.
void configure_openmp(char** argv, std::chrono::steady_clock::time_point start) {
#ifdef __linux__
  if (std::getenv("NLHE_OMP_CONFIGURED")) return;
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();
  setenv("NLHE_PROCESS_START_NS", std::to_string(ns).c_str(), 1);
  setenv("NLHE_OMP_CONFIGURED", "1", 1);
  setenv("OMP_PROC_BIND", "spread", 0);
  setenv("OMP_PLACES", "cores", 0);
  setenv("OMP_WAIT_POLICY", "passive", 0);
  execv("/proc/self/exe", argv);  // on failure: continue with the defaults
#endif
}

// river_log (dl mode, offline): writes dir/stats.jsonl, one line per product river re-solve of the
// assembly (leaf history, card, iterations, certified_pct, decision_nodes, hands, fell_back), and
// nlhe_node configs of river roots as the product would solve them (the product's beliefs there):
// dir/cont_wNN.json for the `top` re-solves with the most work (iterations x decision nodes x hands)
// and dir/cont_rNN.json for `random` others drawn with `seed`; top < 0 writes every one instead
// (dir/cont_aNNNN.json). Only re-solves that play can reach are candidates: those where at most one
// player fell back to the uniform belief (the other player's river strategy is what the product
// plays after an opponent's off-path line). Each config's "source" records the re-solve (leaf, card, the assembly's
// iterations and certificate, fell_back) and this query's label as "parent_query_scope" (query_contract.h
// query_scope_label: since 2026-10-29 also when this query is gated, {"claim": "gated", "reasons": [], "spr": S}), so
// the written next-street query takes this query's stratum and one without it fails closed (the hand-off, SPEC "Query
// contract", "Provenance"). Returns the number of configs written.
int write_river_log(const std::string& dir, int top, int random, uint64_t seed, const std::vector<ResolveStat>& stats,
                    const Tree& tree, const Solver& solver, const State& root, const Abstraction& abs, uint64_t deck,
                    const Json& cfg, const std::string& parent_scope) {
  std::filesystem::create_directories(dir);
  std::ofstream out(dir + "/stats.jsonl");
  out.precision(12);
  for (const ResolveStat& st : stats)
    out << "{\"leaf\": " << json_escape(tree.history(st.leaf, {})) << ", \"card\": \"" << card_str(st.card)
        << "\", \"iterations\": " << st.iterations << ", \"certified_pct\": " << st.certified_pct
        << ", \"decision_nodes\": " << st.decision_nodes << ", \"hands\": " << st.hands << ", \"fell_back\": ["
        << (st.fell_back[0] ? "true" : "false") << ", " << (st.fell_back[1] ? "true" : "false") << "]}\n";
  std::vector<size_t> order;
  for (size_t i = 0; i < stats.size(); ++i)
    if (!(stats[i].fell_back[0] && stats[i].fell_back[1])) order.push_back(i);
  auto work = [&](size_t i) { return double(stats[i].iterations) * stats[i].decision_nodes * stats[i].hands; };
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return work(a) > work(b); });
  std::vector<std::pair<std::string, size_t>> picks;  // file name, stats index
  char name[32];
  if (top < 0) {
    for (size_t k = 0; k < order.size(); ++k) {
      std::snprintf(name, sizeof(name), "cont_a%04zu.json", k);
      picks.push_back({name, order[k]});
    }
  } else {
    const size_t nt = std::min<size_t>(top, order.size());
    for (size_t k = 0; k < nt; ++k) {
      std::snprintf(name, sizeof(name), "cont_w%02zu.json", k);
      picks.push_back({name, order[k]});
    }
    std::vector<size_t> rest(order.begin() + nt, order.end());
    std::mt19937_64 rng(seed);
    std::shuffle(rest.begin(), rest.end(), rng);
    for (size_t k = 0; k < std::min<size_t>(random, rest.size()); ++k) {
      std::snprintf(name, sizeof(name), "cont_r%02zu.json", k);
      picks.push_back({name, rest[k]});
    }
  }
  for (const auto& pk : picks) {
    const ResolveStat& st = stats[pk.second];
    const NextStreetNode ns = next_street_node(tree, solver, root, deck, st.leaf, st.card);
    std::ofstream c(dir + "/" + pk.first);
    c.precision(12);
    c << "{\"root\": " << state_to_json(ns.state) << ", \"abstraction\": " << abstraction_to_json(abs)
      << ", \"ranges\": " << ranges_to_json(ns.ranges);
    for (const char* key : {"deck_ranks", "deck_suits"})
      if (cfg.has(key)) c << ", \"" << key << "\": " << json_escape(cfg.at(key).str);
    c << ", \"source\": {\"leaf\": " << json_escape(tree.history(st.leaf, {})) << ", \"card\": \""
      << card_str(st.card) << "\", \"assembly_iterations\": " << st.iterations
      << ", \"assembly_certified_pct\": " << st.certified_pct << ", \"fell_back\": ["
      << (ns.fell_back[0] ? "true" : "false") << ", " << (ns.fell_back[1] ? "true" : "false") << "]";
    c << ", \"parent_query_scope\": " << parent_scope;
    c << "}}\n";
  }
  return static_cast<int>(picks.size());
}

// ---- L-rebel agent form (lrebel.h; keys documented at the top of this file) ----

// A hand "AsKd" -> its SPEC index; throws unless both cards are distinct, in the deck and off `board`.
int lrebel_hand(const std::string& text, const std::vector<int>& board, uint64_t deck) {
  const std::vector<int> c = parse_cards(text);
  if (c.size() != 2 || c[0] == c[1]) throw std::runtime_error("lrebel: hand must be two cards, e.g. \"AsKd\"");
  const uint64_t bm = card_mask(board);
  for (int x : c)
    if (!(deck >> x & 1) || (bm >> x & 1)) throw std::runtime_error("lrebel: hand card outside the deck or on the board");
  return hands().index[c[0]][c[1]];
}

std::string lrebel_row_json(const std::vector<float>& table, int A, int h) {
  std::ostringstream o;
  o.precision(9);
  o << "[";
  for (int a = 0; a < A; ++a) o << (a ? ", " : "") << table[static_cast<size_t>(a) * kNumHands + h];
  o << "]";
  return o.str();
}

std::string lrebel_actions_json(const Tree& t, int node) {
  std::string o = "[";
  const Node& nd = t.node(node);
  for (int a = 0; a < nd.num_children; ++a) o += (a ? ", " : "") + json_escape(t.node(nd.first_child + a).token);
  return o + "]";
}

// The decision node of `t` with history `h` (chance cards omitted), or -1.
int lrebel_find_node(const Tree& t, const std::string& h, NodeType type) {
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i)
    if (t.node(i).type == type && t.history(i, {}) == h) return i;
  return -1;
}

struct LRebelTurnKeys {
  int seat = 0;
  std::string seed, state_out, hand;
  BeliefRule rule = BeliefRule::kAverage;
};

LRebelTurnKeys lrebel_turn_keys(const Json& j, const State& root) {
  if (j.type != Json::kObject) throw std::runtime_error("lrebel must be an object");
  for (const auto& kv : j.obj)
    if (kv.first != "seat" && kv.first != "seed" && kv.first != "rule" && kv.first != "state_out" && kv.first != "hand")
      throw std::runtime_error("lrebel: unknown key " + kv.first);
  LRebelTurnKeys k;
  k.seat = j.at("seat").as_int();
  if (k.seat != 0 && k.seat != 1) throw std::runtime_error("lrebel.seat must be 0 or 1");
  if (j.at("seed").type != Json::kString || j.at("seed").str.empty())
    throw std::runtime_error("lrebel.seed must be a non-empty string (the seat's private seed)");
  k.seed = j.at("seed").str;
  if (!j.has("rule")) throw std::runtime_error("lrebel.rule is required (\"pibar\", \"pi\" or \"refresh\"; no default)");
  k.rule = belief_rule_from_name(j.at("rule").str);
  k.state_out = j.at("state_out").str;
  k.hand = j.get_str("hand", "");
  if (root.street != kTurn) throw std::runtime_error("lrebel: turn roots only");
  return k;
}

// scope: the turn query's whole label (query_contract.h query_scope_label: the gated form included), kept in the state
// for the hand's later queries.
std::string lrebel_turn_finish(const LRebelTurnKeys& k, const Tree& tree, const DLTape& tape, const Solver& solver,
                               const State& root, const Abstraction& abs, uint64_t deck, const std::string& scope) {
  const std::string dig = digest_hex(strategy_digest(tree, solver));
  LRebelState st = lrebel_make_state(tree, tape, root, abs, deck, k.rule, k.seat, k.seed, dig);
  st.query_scope = scope;
  const std::string pd = write_lrebel_state(k.state_out, st);
  std::ostringstream o;
  o.precision(12);
  o << "{\"seat\": " << k.seat << ", \"rule\": \"" << belief_rule_name(k.rule) << "\", \"seed\": " << json_escape(k.seed)
    << ", \"u\": " << st.u << ", \"T\": " << st.T << ", \"q_u\": " << st.q_u << ", \"state\": "
    << json_escape(k.state_out) << ", \"state_digest\": \"" << pd << "\", \"dl_digest\": \"" << dig << "\"";
  if (!k.hand.empty()) {
    const int h = lrebel_hand(k.hand, root.board, deck);
    o << ", \"hand\": " << json_escape(k.hand);
    if (tree.node(0).player == k.seat) {
      for (size_t i = 0; i < st.node_history.size(); ++i)
        if (st.node_history[i].empty()) o << ", \"hand_strategy\": " << lrebel_row_json(st.policy[i], tree.node(0).num_children, h);
    } else {
      o << ", \"hand_strategy\": null";
    }
  }
  o << "}";
  return o.str();
}

// The L-rebel state modes' game, leaves and parent come from the state file: giving them is refused (they used to be
// ignored by lrebel_turn), and so is "source" (the hand-off's parent label is the state's: lrebel.h LRebelState).
void lrebel_state_query_keys(const Json& cfg, const char* mode) {
  for (const char* k : {"root", "abstraction", "ranges", "deck_ranks", "deck_suits", "net", "net_river", "lrebel",
                        "source"})
    if (cfg.has(k)) throw std::runtime_error(std::string(mode) + ": " + k + " comes from the state file");
  if (cfg.has("scope_only")) throw std::runtime_error(std::string(mode) + ": scope_only is for queries that solve");
  // A-turn's key is a dl turn query's (aturn-prep review, RECOMMENDED: refused here, never ignored).
  if (cfg.has("turn_expand"))
    throw std::runtime_error(std::string(mode) + ": turn_expand is a dl turn query's key (A-turn), not a state mode's");
  if (cfg.has("flop_expand"))
    throw std::runtime_error(std::string(mode) + ": flop_expand is a dl flop query's key (A1), not a state mode's");
}

// The turn query's label from its state (query_contract.h): the label the turn query printed, kept in the state's
// header (read_lrebel_state checked it against the state's root, abstraction and deck: lrebel.h).
QueryScope lrebel_state_scope(const LRebelState& st) {
  return parse_query_scope(Json::parse(st.query_scope), "lrebel state: query_scope", 0, true);
}

// Later turn decision of the seat: pi^u at `lrebel_node` from the state (no solve).
int lrebel_turn_query(const Json& cfg, const std::function<double()>& secs) {
  lrebel_state_query_keys(cfg, "lrebel_turn");
  std::string pd;
  const LRebelState st = read_lrebel_state(cfg.at("lrebel_state").str, &pd);
  TreeOptions to;
  to.depth_limit_street = kTurn;
  const Tree dl(st.root, st.abs, to);
  const std::string hist = cfg.get_str("lrebel_node", "");
  const int node = lrebel_find_node(dl, hist, NodeType::kDecision);
  if (node < 0) throw std::runtime_error("lrebel_turn: no turn decision node \"" + hist + "\"");
  if (dl.node(node).player != st.seat) throw std::runtime_error("lrebel_turn: \"" + hist + "\" is not the seat's decision");
  int slot = -1;
  for (size_t i = 0; i < st.node_history.size(); ++i)
    if (st.node_history[i] == hist) slot = static_cast<int>(i);
  if (slot < 0) throw std::runtime_error("lrebel_turn: the state has no policy at \"" + hist + "\"");
  const int A = dl.node(node).num_children;
  std::ostringstream js;
  js.precision(12);
  js << "{\"mode\": \"lrebel_turn\", \"decision_s\": " << secs() << ", \"peak_rss_bytes\": " << peak_rss_bytes()
     << ", \"actions\": " << lrebel_actions_json(dl, node) << ", \"lrebel\": {\"seat\": " << st.seat << ", \"rule\": \""
     << belief_rule_name(st.rule) << "\", \"u\": " << st.u << ", \"T\": " << st.T << ", \"q_u\": " << st.q_u
     << ", \"node\": " << json_escape(hist) << ", \"state_digest\": \"" << pd << "\", \"dl_digest\": \"" << st.dl_digest
     << "\", \"strategy_digest\": \"" << lrebel_table_digest(st.policy[slot]) << "\"";
  if (cfg.has("hand")) {
    const int h = lrebel_hand(cfg.at("hand").str, st.root.board, st.deck);
    js << ", \"hand\": " << json_escape(cfg.at("hand").str) << ", \"hand_strategy\": " << lrebel_row_json(st.policy[slot], A, h);
  }
  js << "}";
  if (cfg.get_bool("print_strategy", false)) {
    js << ", \"strategy\": [";
    for (int a = 0; a < A; ++a) {
      js << (a ? ", [" : "[");
      for (int h = 0; h < kNumHands; ++h) js << (h ? "," : "") << st.policy[slot][static_cast<size_t>(a) * kNumHands + h];
      js << "]";
    }
    js << "]";
  }
  // The turn query's label (query_contract.h; its game is the state's, its leaves the turn net's, its parent the
  // state's): this policy is that solve's play, so it carries the same scope (nothing inside the gated scope).
  js << query_scope_json(lrebel_state_scope(st));
  js << "}";
  std::puts(js.str().c_str());
  return 0;
}

struct LRebelRiverQuery {
  bool active = false;
  State state;
  Abstraction abs;
  uint64_t deck = 0;
  std::array<std::vector<double>, 2> ranges;
  std::string info;  // the "lrebel" fields known before the solve
  std::string node, hand;
  int seat = 0;
  // The river root's own label with the state's turn query as its parent (the turn-to-river hand-off).
  QueryScope scope;
};

LRebelRiverQuery lrebel_river_query(const Json& cfg) {
  lrebel_state_query_keys(cfg, "lrebel_river");
  LRebelRiverQuery q;
  q.active = true;
  std::string pd;
  const LRebelState st = read_lrebel_state(cfg.at("lrebel_state").str, &pd);
  TreeOptions to;
  to.depth_limit_street = kTurn;
  const Tree dl(st.root, st.abs, to);
  const std::string leaf_hist = cfg.at("lrebel_leaf").str;
  const int leaf = lrebel_find_node(dl, leaf_hist, NodeType::kLeaf);
  if (leaf < 0) throw std::runtime_error("lrebel_river: no turn-end leaf \"" + leaf_hist + "\"");
  int li = -1;
  for (size_t i = 0; i < st.leaf_history.size(); ++i)
    if (st.leaf_history[i] == leaf_hist) li = static_cast<int>(i);
  if (li < 0) throw std::runtime_error("lrebel_river: the state has no belief at \"" + leaf_hist + "\"");
  const std::vector<int> cv = parse_cards(cfg.at("lrebel_card").str);
  if (cv.size() != 1 || !(st.deck >> cv[0] & 1) || (card_mask(st.root.board) >> cv[0] & 1))
    throw std::runtime_error("lrebel_river: lrebel_card must be one card in the deck and off the board");
  q.state = lrebel_river_state(dl, leaf, cv[0]);
  q.abs = st.abs;
  q.deck = st.deck;
  std::array<std::vector<double>, 2> lb;
  for (int p = 0; p < 2; ++p) lb[p].assign(st.belief[li][p].begin(), st.belief[li][p].end());
  const RiverBelief rb = river_belief(lb, q.state.board, st.deck);
  q.ranges = rb.ranges;
  q.seat = st.seat;
  q.node = cfg.get_str("lrebel_node", "");
  q.hand = cfg.get_str("hand", "");
  q.scope = query_scope(q.state, q.abs, q.deck, LeafMenu::kNone);
  add_parent_scope(&q.scope, lrebel_state_scope(st));
  std::ostringstream o;
  o.precision(12);
  o << "{\"seat\": " << st.seat << ", \"rule\": \"" << belief_rule_name(st.rule) << "\", \"u\": " << st.u
    << ", \"T\": " << st.T << ", \"q_u\": " << st.q_u << ", \"leaf\": " << json_escape(leaf_hist) << ", \"card\": \""
    << card_str(cv[0]) << "\", \"fell_back\": [" << (rb.fell_back[0] ? "true" : "false") << ", "
    << (rb.fell_back[1] ? "true" : "false") << "], \"incompatible\": " << (rb.incompatible ? "true" : "false")
    << ", \"belief_mass\": [" << rb.mass[0] << ", " << rb.mass[1] << "], \"state_digest\": \"" << pd
    << "\", \"dl_digest\": \"" << st.dl_digest << "\"";
  q.info = o.str();
  return q;
}

std::string lrebel_river_finish(const LRebelRiverQuery& q, const Tree& tree, const Solver& solver) {
  const int node = lrebel_find_node(tree, q.node, NodeType::kDecision);
  if (node < 0) throw std::runtime_error("lrebel_river: no river decision node \"" + q.node + "\"");
  std::ostringstream o;
  o << q.info << ", \"node\": " << json_escape(q.node) << ", \"node_player\": " << int(tree.node(node).player)
    << ", \"node_actions\": " << lrebel_actions_json(tree, node) << ", \"node_strategy_digest\": \"";
  const std::vector<float> table = solver.average_strategy(node, {});
  uint64_t h = 1469598103934665603ull;
  for (float x : table) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    h = (h ^ b) * 1099511628211ull;
  }
  o << digest_hex(h) << "\"";
  if (!q.hand.empty()) {
    if (tree.node(node).player != q.seat) throw std::runtime_error("lrebel_river: the node is not the seat's decision");
    const int hi = lrebel_hand(q.hand, q.state.board, q.deck);
    o << ", \"hand\": " << json_escape(q.hand) << ", \"hand_strategy\": "
      << lrebel_row_json(table, tree.node(node).num_children, hi);
  }
  o << "}";
  return o.str();
}

// The general method's turn-end leaf over a solver's hand list: RiverAvgLeaf over net_river (dls.river_sample) or
// NetLeaf over net (zero_sum). One builder for dl mode's solve and turn_expand's pre-solve (the aturn-prep review's
// REQUIRED 3: the two leaves cannot drift apart); `river` / `net` are kept for the line's leaf_calls and the L-rebel
// tape.
struct TurnLeaf {
  std::shared_ptr<RiverAvgLeaf> river;
  std::shared_ptr<NetLeaf> net;
  LeafBatchFn fn;
};
TurnLeaf make_turn_leaf(const ValueMLP& net, bool river_net, const std::vector<int>& hand_ids, uint64_t deck,
                        const DLSettings& dls, bool zero_sum) {
  TurnLeaf t;
  if (river_net) {
    t.river = std::make_shared<RiverAvgLeaf>(net, hand_ids, deck);
    t.river->set_sample(dls.river_sample);
    auto l = t.river;
    t.fn = [l](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*l)(it, a, b); };
  } else {
    t.net = std::make_shared<NetLeaf>(net, hand_ids);
    t.net->set_zero_sum(zero_sum);
    auto l = t.net;
    t.fn = [l](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*l)(it, a, b); };
  }
  return t;
}

// Solves the node in config file `path` and prints the result line. Timing
// (setup_s, decision_s, the time budget) is measured from t0.
int solve_node(const char* path, std::chrono::steady_clock::time_point t0) {
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  const Json cfg = load_json_file(path);
  // The query / menu contract (query_contract.h; SPEC "Query contract"): its refusals come before anything is built.
  // Every mode's keys first (a key no mode reads is refused, never ignored).
  check_query_keys(cfg);
  const bool hand_support = hand_support_key(cfg);
  // L-rebel agent queries after the turn query (lrebel.h): a later turn decision plays the drawn iterate's policy
  // (no solve); a river query solves the river from the draw's beliefs in exact mode below.
  if (cfg.get_str("mode", "") == "lrebel_turn") return lrebel_turn_query(cfg, secs);
  LRebelRiverQuery lq;
  if (cfg.get_str("mode", "") == "lrebel_river") lq = lrebel_river_query(cfg);
  // The L-rebel river query's game comes from its state file (written by a checked turn query).
  if (!lq.active) check_query(cfg);
  const State root = lq.active ? lq.state : state_from_json(cfg.at("root"));
  if (!lq.active) check_query_spr(root);
  const Abstraction abs = lq.active ? lq.abs : abstraction_from_json(cfg.at("abstraction"));
  const uint64_t deck = lq.active ? lq.deck : deck_from_config(cfg);
  const auto ranges = lq.active ? lq.ranges : parse_ranges(cfg, card_mask(root.board), deck, /*default_uniform=*/true);
  std::string mode = lq.active ? "exact" : cfg.get_str("mode", "auto");
  // Flop keys (flop_dl.h): a dl-mode flop query; without them every path below is the one before they existed.
  const bool flop_keys = !lq.active && has_flop_dl_keys(cfg);
  if (mode == "auto")
    mode = (root.street == kTurn && (cfg.has("net") || cfg.has("net_river"))) ? "dl"
           : (root.street == kFlop && flop_keys)                               ? "dl"
                                                                                : "exact";
  const bool flop_dl = mode == "dl" && root.street == kFlop && flop_keys;
  if (flop_keys && !flop_dl)
    throw std::runtime_error("net_turn / net_flop / flop_leaf / flop_*: a dl-mode flop query only");
  if (mode == "dl" && root.street == kFlop && !flop_dl)
    throw std::runtime_error("dl mode at a flop root needs net_turn, net_flop or flop_leaf");
  if (mode == "dl" && root.street != kTurn && !flop_dl) throw std::runtime_error("dl mode supports turn nodes");
  const FlopDLKeys flop_keys_cfg = flop_dl ? flop_dl_keys(cfg) : FlopDLKeys{};
  // A1 (flop_expand.h; branch a1-prep, 2026-10-29; research only, off unless the key is given, and then every path
  // below is the one before it existed): parsed here, before the label, since its turn-end leaves are learned
  // (river-start, RM-v1 inside the net) whenever its rule can expand a leaf.
  const FlopExpandKeys fexp_keys = cfg.has("flop_expand") ? flop_expand_keys(cfg.at("flop_expand")) : FlopExpandKeys{};
  if (fexp_keys.on && !flop_dl)
    throw std::runtime_error("flop_expand: a dl-mode flop query only (net_turn, net_flop or flop_leaf)");
  // probe-teint TE0 (te_record.h; branch probe-teint, 2026-10-30; research only, off unless the key is given): the
  // turn-end record hook of A1's mixed solve. It needs flop_expand with a rule that can expand a leaf.
  const FlopExpandRecordKeys fexp_rec_keys =
      cfg.has("flop_expand_record") ? flop_expand_record_keys(cfg.at("flop_expand_record")) : FlopExpandRecordKeys{};
  if (fexp_rec_keys.on && !(fexp_keys.on && fexp_keys.can_expand()))
    throw std::runtime_error("flop_expand_record: needs flop_expand with a rule that can expand a leaf");
  // TE4's shadow audit (te_record.h TurnEndShadow; branch te4-engine, 2026-11-11; research only, off unless the key is
  // given): it needs flop_expand with turn_end "net" (a rule that can expand a leaf) and net_river (the teacher), and
  // net_river with turn_end "net" is read by nothing else (refused without the audit, never ignored).
  const FlopExpandShadowKeys fexp_sh_keys =
      cfg.has("flop_expand_shadow") ? flop_expand_shadow_keys(cfg.at("flop_expand_shadow")) : FlopExpandShadowKeys{};
  if (fexp_sh_keys.on && !(fexp_keys.on && fexp_keys.can_expand() && fexp_keys.turn_end_net()))
    throw std::runtime_error("flop_expand_shadow: needs flop_expand with turn_end \"net\" and a rule that can expand a leaf");
  if (fexp_sh_keys.on && fexp_keys.net_river.empty())
    throw std::runtime_error("flop_expand_shadow: needs flop_expand.net_river (the teacher's river-start net)");
  if (fexp_keys.on && fexp_keys.turn_end_net() && !fexp_keys.net_river.empty() && !fexp_sh_keys.on)
    throw std::runtime_error("flop_expand.net_river with turn_end \"net\" is read only by flop_expand_shadow (the "
                             "audit's teacher): give the audit or leave net_river out");
  // The query's scope label (query_contract.h), appended to the result line and written into every exported profile
  // only outside the gated v1 scope. A flop query's learned leaves: turn_net / flop_net, or flop_inject's net when its
  // values enter the oracle's (alpha > 0). A written next-street query takes its labelled parent's stratum
  // (source.parent_query_scope); the L-rebel river query's parent is the turn query of its state.
  const bool flop_net_leaf = flop_keys_cfg.leaf == "turn_net" || flop_keys_cfg.leaf == "flop_net" ||
                             (flop_keys_cfg.inject.on && !flop_keys_cfg.inject.net.empty() && flop_keys_cfg.inject.alpha > 0);
  // A1 (flop_expand): a query whose rule can expand a leaf plans river-start leaves (RM-v1 on the river) at the
  // expanded leaves' turn ends, even when the pre-solve ends up expanding none (the set is decided after it; scope_only
  // does not solve): with an exact flop-end leaf it takes the turn root's river condition (fail closed); a learned
  // flop-end leaf's condition already covers the river.
  const LeafMenu leaf_menu = mode != "dl"                               ? LeafMenu::kNone
                             : !flop_dl                                 ? LeafMenu::kTurnNet
                             : flop_net_leaf                            ? LeafMenu::kFlopNet
                             : fexp_keys.on && fexp_keys.can_expand()   ? LeafMenu::kTurnNet
                                                                        : LeafMenu::kNone;
  // Its provenance (contract-r9q; SPEC "Query contract", "Provenance"): at a v1 root, a root query's board and ranges
  // against v1's generator, a written next-street query's parent label from its source (parent_unscoped without one).
  QueryScope scope = lq.active ? lq.scope : query_scope(root, abs, deck, leaf_menu);
  ProvenanceCheck provenance;
  if (!lq.active) add_provenance(&scope, root, query_source(cfg), ranges, &provenance);
  if (cfg.get_bool("scope_only", false)) {
    std::ostringstream so;
    so << "{\"mode\": \"scope_only\", \"solve_mode\": " << json_escape(mode)
       << ", \"query_scope\": " << query_scope_label(scope) << ", \"generator\": {\"checked\": "
       << (provenance.checked ? "true" : "false");
    if (provenance.checked)
      so << ", \"board\": " << json_escape(provenance.generator.board)
         << ", \"family\": " << json_escape(provenance.generator.family)
         << ", \"why\": " << json_escape(provenance.generator.why);
    so << "}}";
    std::puts(so.str().c_str());
    return 0;
  }
  const std::string scope_json = query_scope_json(scope);
  // Exported profiles carry the same label as a top-level "query_scope" (nothing inside the gated scope).
  const std::string scope_object = query_scope_object(scope);
  const std::string export_label = scope_object.empty() ? "" : "\"query_scope\": " + scope_object;
  // Default: every hardware thread (8 on the 4-core/8-thread target laptop), spread over cores.
  const int threads = cfg.get_int("threads", omp_get_num_procs());
  // Exact mode stops on the certified target; "iterations" is only its cap. The
  // learned iteration count is dl_iterations, as in every tool (product.h).
  const DLSettings dls = dl_settings(cfg);  // learned-mode settings (product defaults; see product.h)
  if (mode == "dl" && cfg.has("iterations")) throw std::runtime_error("dl mode: set dl_iterations, not iterations");
  if (cfg.get_bool("export_street_only", false) && !cfg.has("export"))
    throw std::runtime_error("export_street_only needs export");
  const int iters = mode == "exact" ? cfg.get_int("iterations", kProductMaxIterations) : dls.iterations;

  SolverParams prm;
  if (mode == "exact") set_product_exact_params(&prm);  // defaults; config keys below may override
  prm.hand_support = hand_support;
  prm.batch_showdown = cfg.get_bool("batch_showdown", true);
  prm.river_major = cfg.get_bool("river_major", true);
  prm.skip_discarded_average = cfg.get_bool("skip_discarded_average", true);
  // Compact 16-bit storage (faster at 8 threads, 45% less memory); the certificate is
  // computed on the stored profile that is returned.
  prm.compact = cfg.get_bool("compact", mode == "exact");
  if (cfg.has("open_mix")) {
    prm.open_mix = static_cast<float>(cfg.get_num("open_mix", 0));
    if (root.street != kRiver || mode != "exact" || !(prm.open_mix >= 0 && prm.open_mix < 1))
      throw std::runtime_error("open_mix requires an exact river solve and 0 <= mix < 1");
    prm.compact = false;
    prm.batch_showdown = false;
  }
  prm.threads = threads;
  prm.deck = deck;
  if (mode == "exact") {
    prm.alpha = cfg.get_num("alpha", prm.alpha);
    prm.gamma = cfg.get_num("gamma", prm.gamma);
    prm.reset_average_pow4 = cfg.get_bool("reset_pow4", prm.reset_average_pow4);
  } else {
    set_dl_params(dls, &prm);
    if (cfg.has("reset_pow4")) prm.reset_average_pow4 = cfg.get_bool("reset_pow4", prm.reset_average_pow4);
    if (const char* rp = std::getenv("NLHE_RESET_POW4")) {
      if (*rp) prm.reset_average_pow4 = (std::atoi(rp) != 0);
    }
  }
  prm.skip_avg_until = static_cast<int>(cfg.get_int("skip_avg_until", prm.skip_avg_until));
  if (const char* su = std::getenv("NLHE_SKIP_AVG_UNTIL")) {
    if (*su) prm.skip_avg_until = std::atoi(su);
  }
  TreeOptions to;
  if (mode == "dl") to.depth_limit_street = flop_dl ? kFlop : kTurn;
  // A-turn (turn_expand.h; branch aturn-prep, 2026-10-29; research only, off unless the key is given, and then every
  // path below is the one before it existed): a pre-solve of the depth-limited turn ranks the turn-end leaves by reach,
  // the rule picks a prefix, and the solve below runs on the mixed-depth tree whose picked leaves carry their exact
  // river subtrees. The net is loaded here for the pre-solve and kept for the solve.
  std::unique_ptr<ValueMLP> net;
  TurnExpandPlan texp;
  if (cfg.has("turn_expand")) {
    const TurnExpandKeys tk = turn_expand_keys(cfg.at("turn_expand"));
    if (mode != "dl" || root.street != kTurn || flop_dl)
      throw std::runtime_error("turn_expand: a dl-mode turn query only (net or net_river leaves)");
    if (cfg.has("lrebel")) throw std::runtime_error("turn_expand: not with lrebel (no tape for mixed-depth trees yet)");
    if (cfg.has("shadow_averages"))
      throw std::runtime_error("turn_expand: not with shadow_averages (shadows need a tree without chance nodes)");
    // dl_algo (pcfr+ / pdcfr+; branch aturn-pcfr, 2026-10-30) is allowed: prm carries the variant (set_dl_params), so
    // the pre-solve (plan_turn_expand's Solver on prm) and the mixed solve below run it, and the extremes are the dl
    // solve and the full-depth solve with that variant (nlhe_test aturn; results/2026-10-30_aturn_pcfr).
    if (dls.r1s() || dls.r2s() || dls.mmd())
      throw std::runtime_error("turn_expand: not combined with the R1S / R2S variants or search_reg yet");
    net = std::make_unique<ValueMLP>(cfg.has("net_river") ? cfg.at("net_river").str : cfg.at("net").str);
    net->set_threads(threads);
    // The general method's leaf for the pre-solve's hand list, from the builder the dl branch below uses for the solve.
    auto make_leaf = [&](const std::vector<int>& ids) -> LeafBatchFn {
      const bool river_net = cfg.has("net_river");
      return make_turn_leaf(*net, river_net, ids, deck, dls, !river_net && cfg.get_bool("zero_sum", false)).fn;
    };
    texp = plan_turn_expand(tk, root, abs, deck, ranges, prm, dls, make_leaf);
    to.expand_leaves = texp.expanded;
  }
  // A1 (flop_expand.h): a pre-solve of the depth-limited flop (the query's FlopDL leaf and DLSettings) ranks the
  // flop-end leaves by reach, the rule picks a prefix, and the solve below runs on the mixed-depth tree whose picked
  // leaves carry their turn subtrees with river-start leaves.
  FlopExpandPlan fexp;
  if (fexp_keys.on) {
    if (cfg.has("lrebel")) throw std::runtime_error("flop_expand: not with lrebel (turn queries only)");
    if (cfg.has("shadow_averages"))
      throw std::runtime_error("flop_expand: not with shadow_averages (shadows need a tree without chance nodes)");
    // dl_algo (pcfr+ / pdcfr+) is allowed, as for turn_expand: the pre-solve's and the mixed solve's Solvers run on
    // prm.
    if (dls.r1s() || dls.r2s() || dls.mmd())
      throw std::runtime_error("flop_expand: not combined with the R1S / R2S variants or search_reg yet");
    if (flop_keys_cfg.query_budget > 0)
      throw std::runtime_error("flop_expand: not with flop_query_budget (it counts the flop-end leaf's queries only)");
    if (flop_keys_cfg.inject.on || !flop_keys_cfg.oracle_record.empty() || !flop_keys_cfg.oracle_replay.empty())
      throw std::runtime_error("flop_expand: not with flop_inject, flop_oracle_record or flop_oracle_replay (their "
                               "records follow the flop-limited tree's calls)");
    // The pre-solve: the general method's flop solve (FlopDL, as the dl flop branch below builds it).
    auto presolve = [&](const Tree& t, Solver* s, int its) {
      FlopDL pre(flop_keys_cfg, t, s, abs, deck, threads, dls);
      configure_dl_solver(pre.settings(), s);
      s->run(its);
    };
    fexp = plan_flop_expand(fexp_keys, root, abs, deck, ranges, prm, presolve);
    to.expand_leaves = fexp.expanded;
    // probe-a25f (flop_expand.turn_menu): the expanded turn subtrees in the search's own menu. `abs` (the query's
    // abstraction: the pre-solve's, FlopDL's and the export's) is unchanged, so an exported flop strategy is a
    // strategy of the query's game and nlhe_sl evaluates it there.
    if (fexp_keys.turn_menu_on) {
      // The mixed tree's turn tables are the model's, not the query's game: only the flop leaves this solve. Every
      // output that would carry or evaluate a turn table of the mixed tree is refused (fail closed).
      if (cfg.has("export") && !cfg.get_bool("export_street_only", false))
        throw std::runtime_error("flop_expand.turn_menu: export needs export_street_only (the expanded turn tables are "
                                 "in the search's menu, not the query's abstraction)");
      for (const char* key : {"snapshots", "snapshot_export", "river_log", "export_assembled", "flop_expand_record",
                              "flop_expand_shadow"})
        if (cfg.has(key))
          throw std::runtime_error(std::string("flop_expand.turn_menu: not with ") + key +
                                   " (it reads the mixed tree's turn, which is in the search's menu)");
      for (const char* key : {"exploitability", "leaf_game_expl", "continuation"})
        if (cfg.get_bool(key, false))
          throw std::runtime_error(std::string("flop_expand.turn_menu: not with ") + key +
                                   " (it reads the mixed tree's turn, which is in the search's menu)");
      if (fexp_keys.oracle())
        throw std::runtime_error("flop_expand.turn_menu: not with river_leaf \"oracle\" (untested with the model menu)");
    }
    if (fexp_keys.turn_menu_on && !fexp.expanded.empty()) {
      to.expand_menu_on = true;
      to.expand_menu = fexp_keys.turn_menu;
    }
    // E2 (flop_expand.turn_allin_matrix): the mixed solve's chance-depth-1 all-in showdowns from the per-card matrices
    // (the pre-solve's flop-limited tree has none, so it is unaffected either way).
    prm.allin_turn_matrix = fexp_keys.turn_allin_matrix;
  }
  Tree tree(root, abs, to);
  Solver solver(tree, ranges, prm);
  // Exports carry turn_expand's / flop_expand's provenance (the rule and the expanded leaves) when a leaf is expanded;
  // with none expanded the solve, and so its export, is the depth-limited one's byte for byte.
  std::string export_extra =
      texp.expanded.empty() ? export_label
                            : export_label + (export_label.empty() ? "" : ", ") + "\"turn_expand\": " + texp.export_json();
  if (!fexp.expanded.empty())
    export_extra += (export_extra.empty() ? "" : ", ") + std::string("\"flop_expand\": ") + fexp.export_json();
  if (hand_support) export_extra += (export_extra.empty() ? "" : ", ") + std::string("\"hand_support\": true");
  solver.set_export_extra(export_extra);  // export, snapshot_export and the shadows' exports
  // Shadow averages (probe-cfrvar, 2026-10-28; dl.h shadow_average_specs): output-only averages of the same iterates,
  // exported beside every snapshot and the final export; none unless shadow_averages is given.
  const std::vector<ShadowAverageSpec> shadows = shadow_average_specs(cfg);
  if (!shadows.empty() && mode != "dl") throw std::runtime_error("shadow_averages: dl mode only");
  if (!shadows.empty() && cfg.has("lrebel")) throw std::runtime_error("shadow_averages: not with lrebel");
  add_shadow_averages(&solver, shadows);
  std::vector<std::string> shadow_snaps(shadows.size());
  std::shared_ptr<NetLeaf> leaf;
  std::shared_ptr<RiverAvgLeaf> river_leaf;
  std::unique_ptr<FlopDL> flop;
  std::unique_ptr<ValueMLP> fexp_net;           // A1: the river-start net of the turn-end leaves
  std::shared_ptr<RiverAvgLeaf> fexp_leaf;
  std::shared_ptr<OracleLeaf> fexp_oracle;      // A1 with river_leaf "oracle" (probe-a1rule): the turn-end leaves
  std::unique_ptr<TurnEndRecorder> fexp_rec;   // probe-teint TE0: flop_expand_record's hook (te_record.h)
  std::unique_ptr<ValueMLP> fexp_te_net;        // TE4: the turn-end net (flop_expand.turn_end "net")
  std::shared_ptr<NetLeaf> fexp_te_leaf;
  std::unique_ptr<TurnEndShadow> fexp_shadow;   // TE4: flop_expand_shadow's audit (te_record.h)
  if (fexp_sh_keys.on && fexp.expanded.empty())
    throw std::runtime_error("flop_expand_shadow: the pre-solve expanded no leaf (no turn-end item to audit)");
  if (fexp_rec_keys.on && fexp.expanded.empty())
    throw std::runtime_error("flop_expand_record: the pre-solve expanded no leaf (no turn-end item to record)");
  // (the merge of probe-teint with probe-a1rule's oracle leaf, 2026-11-11: the hook is wired on the net path only)
  if (fexp_rec_keys.on && fexp_keys.oracle())
    throw std::runtime_error("flop_expand_record: river_leaf \"oracle\" is not supported (the net path only)");
  if (flop_dl) {
    // Depth-limited flop (flop_dl.h): the leaf source, its refresh schedule and the per-board cache warm-up.
    flop = std::make_unique<FlopDL>(flop_keys_cfg, tree, &solver, abs, deck, threads, dls);
    configure_dl_solver(flop->settings(), &solver);
    if (!fexp.expanded.empty() && fexp_keys.oracle()) {
      // A1 with river_leaf "oracle" (probe-a1rule, 2026-10-30; research only): the turn-end items go to OracleLeaf,
      // each item's river solved from its beliefs on the query's river menu (flop_expand_oracle_options), at the same
      // refresh schedule as the net it replaces; no net is loaded.
      fexp_oracle = std::make_shared<OracleLeaf>(flop_expand_oracle_options(fexp_keys, abs, deck, threads),
                                                 solver.hand_ids());
      auto o = fexp_oracle;
      solver.set_leaf_fn(route_leaf_items(
          flop->leaf_fn(),
          [o](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*o)(it, a, b); },
          &fexp.turn_end_calls, &fexp.turn_end_items));
    } else if (!fexp.expanded.empty()) {
      // A1: the mixed tree's flop-end items go to the flop's source, its turn-end items (one per turn card) to the
      // river-start net averaged over every river card (RiverAvgLeaf, as dl mode's net_river at a turn root), or with
      // TE4's turn_end "net" to the turn-end net, one NetLeaf call over all of them.
      const long K = __builtin_popcountll(deck & ~card_mask(root.board));
      // RiverAvgLeaf over net_river: the turn-end leaf (turn_end "river_avg"), or the shadow audit's teacher.
      auto make_river_leaf = [&] {
        fexp_net = std::make_unique<ValueMLP>(fexp_keys.net_river);
        fexp_net->set_threads(threads);
        // E1 (flop_expand.river_board_cache "solve"): every 5-card board of the solve, C(K, 2), kept for the solve.
        if (fexp_keys.river_board_cache == "solve") fexp_net->set_board_cache(static_cast<size_t>(K * (K - 1) / 2));
        fexp_leaf = std::make_shared<RiverAvgLeaf>(*fexp_net, solver.hand_ids(), deck);
        fexp_leaf->set_sample(0);
        auto l = fexp_leaf;
        return LeafBatchFn(
            [l](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*l)(it, a, b); });
      };
      LeafBatchFn turn_end_fn;
      const char* lm_env = std::getenv("NLHE_LEAF_MODE");
      const std::string leaf_mode = lm_env ? std::string(lm_env) : std::string();
      const bool use_bucket_leaf = (leaf_mode == "bucket");
      const bool use_hybrid_ring = (leaf_mode == "hybrid_ring");
      std::shared_ptr<BucketRiverLeaf> fexp_bucket_leaf;
      if (use_bucket_leaf) {
        BucketRiverConfig bcfg = BucketRiverConfig::from_env(threads);
        fexp_bucket_leaf = std::make_shared<BucketRiverLeaf>(solver.hand_ids(), deck, abs.street[kRiver], bcfg);
        fexp_bucket_leaf->share_matrices(solver.allin_turn_matrices());
        auto l = fexp_bucket_leaf;
        turn_end_fn = [l](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
          (*l)(it, a, b);
        };
      } else if (use_hybrid_ring && fexp_keys.turn_end_net()) {
        // Hybrid fv4-anchored residual ring buffer:
        // EV(h) = (1 - w) * fv4(h) + w * BucketRiverLeaf_ring(h), w = min(w_max, coverage^w_pow).
        fexp_te_net = std::make_unique<ValueMLP>(fexp_keys.net_turn_end);
        fexp_te_net->set_threads(threads);
        fexp_te_net->set_board_cache(static_cast<size_t>(K));
        fexp_te_net->set_river_menu(abs.street[kRiver]);
        fexp_te_net->share_matrices(solver.allin_turn_matrices());
        fexp_te_leaf = std::make_shared<NetLeaf>(*fexp_te_net, solver.hand_ids());
        fexp_te_leaf->set_zero_sum(fexp_keys.turn_end_zero_sum);

        BucketRiverConfig bcfg = BucketRiverConfig::from_env(threads);
        bcfg.ring_cv = 1;  // hybrid_ring always uses incremental 48-river ring buffer
        fexp_bucket_leaf = std::make_shared<BucketRiverLeaf>(solver.hand_ids(), deck, abs.street[kRiver], bcfg);
        fexp_bucket_leaf->share_matrices(solver.allin_turn_matrices());

        auto env_d = [](const char* k, double d) {
          const char* v = std::getenv(k);
          return (v && *v) ? std::atof(v) : d;
        };
        auto env_i = [](const char* k, int d) {
          const char* v = std::getenv(k);
          return (v && *v) ? std::atoi(v) : d;
        };
        const double warm_frac = env_d("NLHE_HYBRID_WARM_FRAC", 0.0);
        const int warm_iters = env_i("NLHE_HYBRID_WARM_ITERS", 0);
        const int top_m = env_i("NLHE_HYBRID_TOP_M", 0);
        const int top_nodes = env_i("NLHE_HYBRID_TOP_NODES", 0);
        const float w_max = static_cast<float>(env_d("NLHE_HYBRID_W_MAX", 1.0));
        const float w_pow = static_cast<float>(env_d("NLHE_HYBRID_W_POW", 1.0));
        const int w_max_auto = env_i("NLHE_HYBRID_W_MAX_AUTO", 0);
        const float w_s0 = static_cast<float>(env_d("NLHE_HYBRID_W_S0", 8.5));
        const float w_p = static_cast<float>(env_d("NLHE_HYBRID_W_P", 2.5));
        const float w_floor = static_cast<float>(env_d("NLHE_HYBRID_W_FLOOR", 0.25));
        const float w_ceil = static_cast<float>(env_d("NLHE_HYBRID_W_CEIL", 1.0));
        const float w_zr = static_cast<float>(env_d("NLHE_HYBRID_W_ZR", -1.0));
        const double budget_s = cfg.get_num("time_budget_s", 4.8);
        const auto t_start = std::chrono::steady_clock::now();
        const int n_hands = static_cast<int>(solver.hand_ids().size());
        auto call_cnt = std::make_shared<int>(0);
        auto nl = fexp_te_leaf;
        auto bl = fexp_bucket_leaf;

        turn_end_fn = [nl, bl, warm_frac, warm_iters, top_m, top_nodes, w_max, w_pow, w_max_auto, w_s0, w_p, w_floor,
                       w_ceil, w_zr, budget_s, t_start, n_hands,
                       call_cnt](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
          const int cur_call = (*call_cnt)++;
          const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
          const bool in_warm =
              (warm_iters > 0 && cur_call < warm_iters) ||
              (warm_frac > 0.0 && budget_s > 0.0 && elapsed < warm_frac * budget_s);
          if (in_warm) {
            (*nl)(it, a, b);
            return;
          }

          const int m = static_cast<int>(it.size());
          std::vector<uint8_t> update_mask;
          if (top_m > 0 && top_m < m) {
            update_mask.assign(m, 0);
            std::vector<std::pair<double, int>> scored;
            scored.reserve(m);
            for (int i = 0; i < m; ++i) {
              if (std::min(it[i].stack[0], it[i].stack[1]) <= 0) continue;
              double s0 = 0.0, s1 = 0.0;
              for (int h = 0; h < n_hands; ++h) {
                s0 += std::max(0.0f, it[i].reach[0][h]);
                s1 += std::max(0.0f, it[i].reach[1][h]);
              }
              scored.push_back({static_cast<double>(it[i].pot) * s0 * s1, i});
            }
            const int take = std::min(top_m, static_cast<int>(scored.size()));
            if (take > 0) {
              std::nth_element(scored.begin(), scored.begin() + take, scored.end(),
                               [](const auto& x, const auto& y) { return x.first > y.first; });
              for (int k = 0; k < take; ++k) update_mask[scored[k].second] = 1;
            }
          } else if (top_nodes > 0) {
            std::unordered_map<int, double> node_score;
            for (int i = 0; i < m; ++i) {
              if (std::min(it[i].stack[0], it[i].stack[1]) <= 0) continue;
              double s0 = 0.0, s1 = 0.0;
              for (int h = 0; h < n_hands; ++h) {
                s0 += std::max(0.0f, it[i].reach[0][h]);
                s1 += std::max(0.0f, it[i].reach[1][h]);
              }
              node_score[it[i].node] += static_cast<double>(it[i].pot) * s0 * s1;
            }
            if (static_cast<int>(node_score.size()) > top_nodes) {
              std::vector<std::pair<double, int>> scored;
              scored.reserve(node_score.size());
              for (const auto& kv : node_score) scored.push_back({kv.second, kv.first});
              std::nth_element(scored.begin(), scored.begin() + top_nodes, scored.end(),
                               [](const auto& x, const auto& y) { return x.first > y.first; });
              std::unordered_set<int> keep;
              for (int k = 0; k < top_nodes; ++k) keep.insert(scored[k].second);
              update_mask.assign(m, 0);
              for (int i = 0; i < m; ++i) {
                if (keep.count(it[i].node)) update_mask[i] = 1;
              }
            }
          }

          std::vector<std::vector<float>> bv0(m), bv1(m);
          std::vector<float> cov;
          bl->eval_with_coverage(it, update_mask, bv0.data(), bv1.data(), &cov);

          std::vector<float> weights(m, 0.0f);
          std::vector<int> fv_idx;
          std::vector<LeafItem> fv_items;
          fv_idx.reserve(m);
          fv_items.reserve(m);
          for (int i = 0; i < m; ++i) {
            const float c = std::clamp(cov[i], 0.0f, 1.0f);
            float wm_i = w_max;
            if (w_max_auto != 0) {
              const float item_spr = static_cast<float>(std::min(it[i].stack[0], it[i].stack[1])) /
                                     std::max(1.0f, static_cast<float>(it[i].pot));
              const float ratio = (w_s0 > 1e-6f) ? (item_spr / w_s0) : 0.0f;
              wm_i = w_floor + (w_ceil - w_floor) / (1.0f + std::pow(std::max(0.0f, ratio), w_p));
            }
            const float w = (c <= 0.0f) ? 0.0f : std::min(wm_i, (w_pow == 1.0f) ? c : std::pow(c, w_pow));
            weights[i] = w;
            if (w < 1.0f - 1e-6f || (w_zr >= 0.0f && w_zr < 1.0f - 1e-6f)) {
              fv_idx.push_back(i);
              fv_items.push_back(it[i]);
            }
          }

          std::vector<std::vector<float>> fv0(fv_items.size()), fv1(fv_items.size());
          if (!fv_items.empty()) {
            (*nl)(fv_items, fv0.data(), fv1.data());
          }
          std::vector<int> rev_idx(m, -1);
          for (int k = 0; k < static_cast<int>(fv_idx.size()); ++k) rev_idx[fv_idx[k]] = k;

          for (int i = 0; i < m; ++i) {
            const float w = weights[i];
            if (w <= 1e-6f) {
              const int k = rev_idx[i];
              a[i] = std::move(fv0[k]);
              b[i] = std::move(fv1[k]);
            } else if (w >= 1.0f - 1e-6f && w_zr < 0.0f) {
              a[i] = std::move(bv0[i]);
              b[i] = std::move(bv1[i]);
            } else if (w_zr >= 0.0f) {
              // Reach-gated blending: active hands get w, zero-reach hands get min(w, w_zr).
              const int k = rev_idx[i];
              const float wz = std::min(w, w_zr);
              const float omw = 1.0f - w;
              const float omz = 1.0f - wz;
              const float* r0p = it[i].reach[0];
              const float* r1p = it[i].reach[1];
              float max0 = 0.0f, max1 = 0.0f;
              for (int h = 0; h < n_hands; ++h) {
                if (r0p[h] > max0) max0 = r0p[h];
                if (r1p[h] > max1) max1 = r1p[h];
              }
              const float thr0 = max0 * 1e-4f;
              const float thr1 = max1 * 1e-4f;
              a[i].resize(n_hands);
              b[i].resize(n_hands);
              for (int h = 0; h < n_hands; ++h) {
                const bool act0 = (r0p[h] > thr0);
                const bool act1 = (r1p[h] > thr1);
                a[i][h] = act0 ? (omw * fv0[k][h] + w * bv0[i][h]) : (omz * fv0[k][h] + wz * bv0[i][h]);
                b[i][h] = act1 ? (omw * fv1[k][h] + w * bv1[i][h]) : (omz * fv1[k][h] + wz * bv1[i][h]);
              }
            } else {
              const int k = rev_idx[i];
              const float omw = 1.0f - w;
              a[i].resize(n_hands);
              b[i].resize(n_hands);
              for (int h = 0; h < n_hands; ++h) {
                a[i][h] = omw * fv0[k][h] + w * bv0[i][h];
                b[i][h] = omw * fv1[k][h] + w * bv1[i][h];
              }
            }
          }
        };
      } else if (fexp_keys.turn_end_net()) {
        // TE4 (flop_expand.turn_end "net"): NetLeaf over the solver's hands (optional zero-sum, group cap 64: te_tool
        // eval's NetLeaf), its K turn boards' tables kept for the solve (exact: each a function of its board).
        fexp_te_net = std::make_unique<ValueMLP>(fexp_keys.net_turn_end);
        fexp_te_net->set_threads(threads);
        fexp_te_net->set_board_cache(static_cast<size_t>(K));
        fexp_te_net->set_river_menu(abs.street[kRiver]);
        // engine-net: the net's packed products take their entries from E2's per-card matrices (exact counts).
        fexp_te_net->share_matrices(solver.allin_turn_matrices());
        fexp_te_leaf = std::make_shared<NetLeaf>(*fexp_te_net, solver.hand_ids());
        fexp_te_leaf->set_zero_sum(fexp_keys.turn_end_zero_sum);
        auto l = fexp_te_leaf;
        turn_end_fn = [l](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) { (*l)(it, a, b); };
      } else if (fexp_keys.turn_end_equity()) {
        // Zero-learning check-down showdown equity leaf at turn-end (4-card board, averaged over all 44 rivers).
        struct EquityTurnEndLeaf {
          std::vector<int> hand_ids;
          std::vector<std::array<int, 2>> hc;
          int n = 0;
          int threads = 1;
          std::vector<std::unique_ptr<EquityMatrix>> owned;
          std::array<const EquityMatrix*, kNumCards> by_card{};
          std::array<std::vector<int>, kNumCards> loc_by_card;
          void operator()(const std::vector<LeafItem>& it, std::vector<float>* v0, std::vector<float>* v1) const {
            std::array<std::vector<int>, kNumCards> groups;
            std::vector<int> active_cards;
            for (int b = 0; b < static_cast<int>(it.size()); ++b) {
              const int tc = it[b].board.back();
              if (groups[tc].empty()) active_cards.push_back(tc);
              groups[tc].push_back(b);
            }
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (threads > 1 && active_cards.size() > 1)
            for (int g = 0; g < static_cast<int>(active_cards.size()); ++g) {
              const int tc = active_cards[g];
              const EquityMatrix& W = *by_card[tc];
              const auto& loc = loc_by_card[tc];
              const auto& idxs = groups[tc];
              const int B = static_cast<int>(idxs.size());
              const int nk = W.n();
              const double rpp = W.rivers_per_pair();
              std::vector<float> x0(static_cast<size_t>(B) * nk), x1(static_cast<size_t>(B) * nk);
              std::vector<float> wr0(static_cast<size_t>(B) * nk), wr1(static_cast<size_t>(B) * nk);
              for (int j = 0; j < B; ++j) {
                const LeafItem& item = it[idxs[j]];
                float* d0 = x0.data() + static_cast<size_t>(j) * nk;
                float* d1 = x1.data() + static_cast<size_t>(j) * nk;
                for (int t = 0; t < nk; ++t) {
                  const int h = loc[t];
                  d0[t] = item.reach[0][h];
                  d1[t] = item.reach[1][h];
                }
              }
              W.apply(x1.data(), wr0.data(), B);
              W.apply_t(x0.data(), wr1.data(), B);
              for (int j = 0; j < B; ++j) {
                const int b = idxs[j];
                const LeafItem& item = it[b];
                const double pot = item.pot;
                const double kk = pot / rpp;
                const float* w0 = wr0.data() + static_cast<size_t>(j) * nk;
                const float* w1 = wr1.data() + static_cast<size_t>(j) * nk;
                double tot0 = 0, tot1 = 0, cs0[kNumCards] = {0}, cs1[kNumCards] = {0};
                for (int t = 0; t < nk; ++t) {
                  const int h = loc[t];
                  const float r0 = item.reach[0][h], r1 = item.reach[1][h];
                  tot0 += r0; cs0[hc[h][0]] += r0; cs0[hc[h][1]] += r0;
                  tot1 += r1; cs1[hc[h][0]] += r1; cs1[hc[h][1]] += r1;
                }
                v0[b].assign(n, 0.0f);
                v1[b].assign(n, 0.0f);
                for (int t = 0; t < nk; ++t) {
                  const int h = loc[t];
                  const double c1 = tot1 - cs1[hc[h][0]] - cs1[hc[h][1]] + item.reach[1][h];
                  const double c0 = tot0 - cs0[hc[h][0]] - cs0[hc[h][1]] + item.reach[0][h];
                  v0[b][h] = c1 > 0 ? static_cast<float>(kk * w0[t] / c1) : static_cast<float>(0.5 * pot);
                  v1[b][h] = c0 > 0 ? static_cast<float>(pot - kk * w1[t] / c0) : static_cast<float>(0.5 * pot);
                }
              }
            }
          }
        };
        auto eq_leaf = std::make_shared<EquityTurnEndLeaf>();
        eq_leaf->hand_ids = solver.hand_ids();
        eq_leaf->n = static_cast<int>(eq_leaf->hand_ids.size());
        eq_leaf->threads = threads;
        eq_leaf->hc.resize(eq_leaf->n);
        for (int h = 0; h < eq_leaf->n; ++h) eq_leaf->hc[h] = hands().cards[eq_leaf->hand_ids[h]];
        for (const EquityMatrix* m : solver.allin_turn_matrices())
          if (m && m->board().size() == 4) eq_leaf->by_card[m->board()[3]] = m;
        std::vector<int> missing;
        const uint64_t off_flop = deck & ~card_mask(root.board);
        for (int c = 0; c < kNumCards; ++c) {
          if (!(off_flop >> c & 1)) continue;
          for (int h = 0; h < eq_leaf->n; ++h)
            if (eq_leaf->hc[h][0] != c && eq_leaf->hc[h][1] != c) eq_leaf->loc_by_card[c].push_back(h);
          if (!eq_leaf->by_card[c]) missing.push_back(c);
        }
        eq_leaf->owned.resize(missing.size());
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (threads > 1 && missing.size() > 1)
        for (int i = 0; i < static_cast<int>(missing.size()); ++i) {
          const int c = missing[i];
          std::vector<int> b = root.board;
          b.push_back(c);
          std::vector<int> ids;
          ids.reserve(eq_leaf->loc_by_card[c].size());
          for (int h : eq_leaf->loc_by_card[c]) ids.push_back(eq_leaf->hand_ids[h]);
          eq_leaf->owned[i] = std::make_unique<EquityMatrix>(b, deck, ids, 1);
          eq_leaf->by_card[c] = eq_leaf->owned[i].get();
        }
        turn_end_fn = [eq_leaf](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
          (*eq_leaf)(it, a, b);
        };
      } else {
        turn_end_fn = make_river_leaf();
      }
      LeafBatchFn routed = route_leaf_items(
          flop->leaf_fn(), turn_end_fn, &fexp.turn_end_calls, &fexp.turn_end_items,
          /*batch_turn_end=*/use_bucket_leaf || use_hybrid_ring || fexp_keys.turn_end_net() || fexp_keys.turn_end_equity());
      if (fexp_rec_keys.on) {
        // probe-teint TE0: after the router filled every item's values, the hook records the picked 4-card items with
        // the values the solve uses (read only: the solve is the one without the key, bit for bit).
        fexp_rec = std::make_unique<TurnEndRecorder>(fexp_rec_keys, solver.hand_ids(), &tree);
        TurnEndRecorder* r = fexp_rec.get();
        const Solver* sp = &solver;
        routed = [routed, r, sp](const std::vector<LeafItem>& it, std::vector<float>* a, std::vector<float>* b) {
          routed(it, a, b);
          r->record(it, a, b, sp->iteration());
        };
      }
      if (fexp_sh_keys.on) {
        // TE4's shadow audit: after the router (and the hook), the teacher on the audited items; read only.
        fexp_shadow = std::make_unique<TurnEndShadow>(fexp_sh_keys, solver.hand_ids(), &tree, make_river_leaf());
        TurnEndShadow* a = fexp_shadow.get();
        const Solver* sp = &solver;
        routed = [routed, a, sp](const std::vector<LeafItem>& it, std::vector<float>* v0, std::vector<float>* v1) {
          routed(it, v0, v1);
          a->audit(it, v0, v1, sp->iteration());
        };
      }
      solver.set_leaf_fn(std::move(routed));
    }
  } else if (mode == "dl") {
    // Turn-end values from a river-start net averaged over river cards (net_river) or a turn-end net (net);
    // turn_expand loaded the net above. make_turn_leaf is the pre-solve's builder too.
    if (!net) net = std::make_unique<ValueMLP>(cfg.has("net_river") ? cfg.at("net_river").str : cfg.at("net").str);
    net->set_threads(threads);
    const bool river_net = cfg.has("net_river");
    // zero_sum is read for a NetLeaf only, as before.
    TurnLeaf tl = make_turn_leaf(*net, river_net, solver.hand_ids(), deck, dls,
                                 !river_net && cfg.get_bool("zero_sum", false));
    river_leaf = tl.river;
    leaf = tl.net;
    solver.set_leaf_fn(std::move(tl.fn));
    configure_dl_solver(dls, &solver);
  }
  // L-rebel turn query (dl mode, key "lrebel"): the solve is recorded on a tape (lrebel.h; the same solve bit for
  // bit) so the seat's private draw u, its turn policy pi^u and its river beliefs can be kept for the hand.
  std::unique_ptr<DLTape> tape;
  LRebelTurnKeys lk;
  if (cfg.has("lrebel")) {
    if (mode != "dl") throw std::runtime_error("lrebel: a dl-mode turn query only");
    if (cfg.has("snapshots")) throw std::runtime_error("lrebel: not with snapshots");
    if (dls.r1s()) throw std::runtime_error("lrebel: not with the R1S variants (product.h DLSettings)");
    if (dls.r2s()) throw std::runtime_error("lrebel: not with the R2S arm (reg_tau0; product.h DLSettings)");
    if (dls.mmd()) throw std::runtime_error("lrebel: not with the R2S arm M (search_reg mmd; product.h DLSettings)");
    lk = lrebel_turn_keys(cfg.at("lrebel"), root);
    TapeOptions topt;
    topt.iterate_beliefs = lk.rule == BeliefRule::kIterate;
    topt.average_beliefs = lk.rule == BeliefRule::kAverage;
    topt.refresh_beliefs = lk.rule == BeliefRule::kRefresh;
    topt.policy_player = lk.seat;
    topt.reservoir = true;  // O(1) memory: only the seat's draw is kept (lrebel.h TapeOptions::reservoir)
    topt.reservoir_seed = lrebel_seat_seed(lk.seed, lk.seat);
    tape = std::make_unique<DLTape>(tree, solver, prm, topt);
    LeafBatchFn inner = river_leaf ? LeafBatchFn([&](const std::vector<LeafItem>& it, std::vector<float>* a,
                                                     std::vector<float>* b) { (*river_leaf)(it, a, b); })
                                   : LeafBatchFn([&](const std::vector<LeafItem>& it, std::vector<float>* a,
                                                     std::vector<float>* b) { (*leaf)(it, a, b); });
    solver.set_leaf_fn(tape->wrap(inner));
  }
  // bench_r10/riverleaf_speed: optional flop warm-start (presolve flop with Uni_R9_gen / SN128k / checkdown,
  // lock flop decision nodes for lock_iterations so turn subtrees & turn-end leaves converge to warm flop ranges,
  // then unlock flop and run remaining iterations).
  double warm_start_s = 0.0;
  int warm_lock_iters = 0;
  if (cfg.has("warm_start")) {
    if (mode != "dl" || root.street != kFlop) throw std::runtime_error("warm_start: dl flop queries only");
    const double tw0 = secs();
    const Json& ws = cfg.at("warm_start");
    const std::string ws_leaf = ws.get_str("leaf", "flop_net");
    const std::string ws_net = ws.get_str("net_flop", "");
    const int ws_iters = ws.get_int("presolve_iterations", 400);
    warm_lock_iters = ws.get_int("lock_iterations", 40);
    const bool ws_zs = ws.get_bool("zero_sum", true);
    TreeOptions pre_to;
    pre_to.depth_limit_street = kFlop;
    Tree pre_tree(root, abs, pre_to);
    SolverParams pre_prm = prm;
    pre_prm.allin_matrix = true;
    pre_prm.allin_turn_matrix = false;
    Solver pre_solver(pre_tree, ranges, pre_prm);
    FlopDLKeys pre_fk;
    pre_fk.leaf = ws_leaf;
    pre_fk.net = ws_net;
    pre_fk.zero_sum = ws_zs;
    pre_fk.int_group = 64;
    pre_fk.warm = true;
    FlopDL pre_dl(pre_fk, pre_tree, &pre_solver, abs, deck, threads, dls);
    configure_dl_solver(pre_dl.settings(), &pre_solver);
    pre_solver.run(ws_iters);
    std::function<void(int, int)> lock_walk = [&](int pn, int mn) {
      const Node& pnd = pre_tree.node(pn);
      const Node& mnd = tree.node(mn);
      if (pnd.type != NodeType::kDecision || mnd.type != NodeType::kDecision) return;
      if (pnd.num_children != mnd.num_children) return;
      std::vector<float> st = pre_solver.average_strategy(pn, {});
      solver.set_lock(mn, st.data());
      for (int a = 0; a < pnd.num_children; ++a)
        lock_walk(pnd.first_child + a, mnd.first_child + a);
    };
    lock_walk(0, 0);
    warm_start_s = secs() - tw0;
  }
  const double setup = secs();
  // Exact mode stops on a certified target: exact BR of the average profile at
  // scheduled checks, until the exploitability is below `target_pct`. With a
  // time budget (default 4.8 s elapsed, starting before the OpenMP re-exec)
  // each iteration reserves time for a final BR, output and process teardown; if the target is not reached the
  // profile is returned with its (honest, uncertified) exploitability.
  const double target = cfg.get_num("target_pct", product_target_pct(root.street));
  const double budget = cfg.get_num("time_budget_s", 4.8);
  const double spr = double(std::min(root.stack[0], root.stack[1])) / std::max(1, tree.node(0).pot);
  const auto schedule = node_schedule(root.street == kTurn, spr, solver.num_hands(), tree.num_decision_nodes());
  const int check_every = std::max(1, cfg.get_int("check_every", schedule.step));
  const int first_check = std::max(1, cfg.get_int("first_check", schedule.first));
  double certified = -1, br_check_s = 0, iteration_s_diag = 0, reserve_s_diag = 0;
  std::vector<std::string> snapshots;
  if (cfg.has("snapshots") && ((mode == "exact" && target > 0) || budget > 0 || !cfg.has("snapshot_export")))
    throw std::runtime_error("snapshots need a fixed-iteration run (time_budget_s 0; exact mode: target_pct 0) and snapshot_export");
  bool is_cert = false;
  bool deadline_hit = false;
  std::vector<int> check_iterations;
  // The best-certified return and the floor rung (product.h CertifyOptions; engine-speed, 2026-10-16, the lead's
  // decision (a)): return_best (default true) returns the checked average with the lowest certificate when the exact
  // solve ends uncertified (deadline cut or the iterations cap); floor_pct (default: the street's product target when
  // target_pct is below it, else 0 = none) schedules the checks toward floor_pct until one certifies below it, on
  // certified solves too (their iterate can change). return_best false and floor_pct 0 give the earlier rule bit for
  // bit.
  CertifyOptions copt;
  copt.keep_best = cfg.get_bool("return_best", true);
  copt.floor_pct = cfg.get_num("floor_pct", target < product_target_pct(root.street) ? product_target_pct(root.street) : 0.0);
  if (!(copt.floor_pct >= 0)) throw std::runtime_error("floor_pct must be >= 0");
  CertifyResult cert_res;
  if (mode == "exact" && target > 0) {
    const CertifyResult cr =
        certified_solve(solver, target, budget, first_check, check_every, iters, [&] { return secs(); }, copt);
    cert_res = cr;
    certified = cr.certified_pct;
    is_cert = is_certified(cr, target);
    deadline_hit = cr.deadline_hit;
    br_check_s = cr.br_check_s;
    check_iterations = cr.check_iterations;
    iteration_s_diag = cr.iteration_s;
    reserve_s_diag = cr.reserve_s;
  } else if (budget > 0) {
    // Learned mode: fixed iteration count, cut short (and reported) if the
    // decision budget would be exceeded.
    DecisionBudget deadline(budget);
    double last = secs();
    int observed = 0;
    auto stop = [&] {
      const double now = secs();
      if (solver.iteration() != observed) {
        deadline.observe_iteration(now - last);
        observed = solver.iteration();
      }
      last = now;
      return deadline.stop(now);
    };
    if (warm_lock_iters > 0 && solver.num_locks() > 0) {
      const int lk = std::min(warm_lock_iters, iters);
      solver.run_interruptible(lk, stop);
      solver.clear_locks();
      const int rem = iters - solver.iteration();
      if (rem > 0 && !stop()) solver.run_interruptible(rem, stop);
    } else if (tape) tape->run(iters, stop);
    else solver.run_interruptible(iters, stop);
    deadline_hit = solver.iteration() < iters;
  } else if (cfg.has("snapshots")) {
    // Snapshots (offline; SL evaluation of one run at several stops): the returned average at each listed
    // iteration, exported and digested at that run() boundary (identical to a solve stopped there).
    for (const Json& k : cfg.at("snapshots").arr) {
      const int at = k.as_int();
      if (at <= solver.iteration() || at > iters) throw std::runtime_error("snapshots: increasing iterations <= the run's");
      solver.run(at - solver.iteration());
      const std::string path = cfg.at("snapshot_export").str + "_it" + std::to_string(at);
      solver.export_profile(path);
      snapshots.push_back("{\"iterations\": " + std::to_string(at) + ", \"digest\": \"" +
                          digest_hex(strategy_digest(tree, solver)) + "\", \"export\": " + json_escape(path) + "}");
      for (size_t i = 0; i < shadows.size(); ++i)
        shadow_snaps[i] += (shadow_snaps[i].empty() ? "" : ", ") +
                           shadow_export_json(solver, tree, static_cast<int>(i), cfg.at("snapshot_export").str + "_" +
                                              shadows[i].name + "_it" + std::to_string(at), false, false);
    }
    solver.run(iters - solver.iteration());
  } else if (tape) {
    tape->run(iters);
  } else {
    if (warm_lock_iters > 0 && solver.num_locks() > 0) {
      const int lk = std::min(warm_lock_iters, iters);
      solver.run(lk);
      solver.clear_locks();
      const int rem = iters - solver.iteration();
      if (rem > 0) solver.run(rem);
    } else {
      solver.run(iters);
    }
  }
  const double solve = secs() - setup;
  // Root strategy (the product output).
  std::vector<float> strat = solver.average_strategy(0, {});
  // L-rebel turn query: the seat's draw and its state file are part of the timed decision.
  std::string lrebel_json;
  if (tape)
    lrebel_json = lrebel_turn_finish(lk, tree, *tape, solver, root, abs, deck, query_scope_label(scope));
  if (lq.active) lrebel_json = lrebel_river_finish(lq, tree, solver);
  const double decision_s = secs();
  const long long rss_solve = peak_rss_bytes();

  std::ostringstream js;
  js.precision(12);
  js << "{\"mode\": \"" << mode << "\", \"iterations\": " << solver.iteration() << ", \"setup_s\": " << setup
     << ", \"solve_s\": " << solve << ", \"decision_s\": " << decision_s << ", \"peak_rss_bytes\": " << rss_solve
     << ", \"certified_expl_pct\": " << certified
     << ", \"certified\": " << (is_cert ? "true" : "false")
     << ", \"deadline_hit\": " << (deadline_hit ? "true" : "false");
  if (warm_start_s > 0) js << ", \"warm_start_s\": " << warm_start_s;
  // The best-certified return (exact mode with a target): the iteration whose average is returned and whether it was
  // an earlier checked one (best_restored).
  if (mode == "exact" && target > 0)
    js << ", \"returned_iteration\": " << cert_res.returned_iteration
       << ", \"best_restored\": " << (cert_res.restored ? "true" : "false");
  js << ", \"actions\": [";
  const Node& rn = tree.node(0);
  for (int a = 0; a < rn.num_children; ++a) js << (a ? ", " : "") << json_escape(tree.node(rn.first_child + a).token);
  js << "]";
  if (cfg.get_bool("diagnostics", false)) {
    js << ", \"threads\": " << threads << ", \"hands\": " << solver.num_hands()
       << ", \"tree_decisions\": " << tree.num_decision_nodes()
       << ", \"first_check\": " << first_check << ", \"check_every\": " << check_every
       << ", \"recent_iteration_s\": " << iteration_s_diag
       << ", \"finish_reserve_s\": " << reserve_s_diag;
    js << ", \"br_check_s\": " << br_check_s << ", \"check_iterations\": [";
    for (size_t i = 0; i < check_iterations.size(); ++i) js << (i ? ", " : "") << check_iterations[i];
    js << "]";
    if (mode == "exact" && target > 0) {
      js << ", \"check_pcts\": [";
      for (size_t i = 0; i < cert_res.check_pcts.size(); ++i) js << (i ? ", " : "") << cert_res.check_pcts[i];
      js << "], \"return_best\": " << (copt.keep_best ? "true" : "false") << ", \"floor_pct\": " << copt.floor_pct
         << ", \"floor_iteration\": " << cert_res.floor_iteration << ", \"last_check_pct\": "
         << cert_res.last_check_pct << ", \"snapshots\": " << cert_res.snapshots << ", \"snapshot_s\": "
         << cert_res.snapshot_s << ", \"snapshot_bytes\": " << cert_res.snapshot_bytes;
    }
    if (mode == "dl")
      js << ", \"leaf_fn_s\": " << solver.stats().leaf_fn_s
         << ", \"leaf_calls\": "
         << (flop ? flop->leaf_calls() : river_leaf ? river_leaf->calls() : leaf ? leaf->calls() : 0)
         << ", \"boundary_s\": " << solver.stats().boundary_s
         << ", \"traverse_s\": " << solver.stats().traverse_s;
    if (std::getenv("NLHE_PROF")) {
      const double* np = net_prof();
      std::fprintf(stderr,
                   "[PROF] solve=%.3fs bound=%.3fs (leaf=%.3fs allin1=%.3fs other=%.3fs) trav=%.3fs | "
                   "NetLeaf wall=%.3fs run=%.3fs (thr-sum: prep=%.3fs summ=%.3fs dec=%.3fs post=%.3fs)\n",
                   solve, solver.stats().boundary_s, solver.stats().leaf_fn_s, solver.stats().allin_turn_s,
                   solver.stats().boundary_s - solver.stats().leaf_fn_s - solver.stats().allin_turn_s,
                   solver.stats().traverse_s, np[4], np[3], np[0], np[1], np[2], np[5]);
    }
  }
  // The R1S variants (product.h DLSettings), echoed only when one is set (the default line is unchanged).
  if (mode == "dl" && dls.r1s())
    js << ", \"dl_r1s\": {\"leaf_freeze_after\": " << dls.leaf_freeze_after << ", \"dl_simultaneous\": "
       << (dls.simultaneous ? "true" : "false") << ", \"leaf_pending_traverse\": "
       << (dls.pending_traverse ? "true" : "false") << "}";
  // The R2S arm E (product.h DLSettings reg_tau0), echoed only when set, with its counters: node updates and
  // (hand, action) entries regularized (Solver::search_reg_updates / _entries).
  if (mode == "dl" && dls.r2s())
    js << ", \"dl_r2s\": {\"reg_tau0\": " << dls.reg_tau0 << ", \"reg_anneal_end\": " << dls.reg_anneal_end
       << ", \"regularized_updates\": " << solver.search_reg_updates()
       << ", \"regularized_entries\": " << solver.search_reg_entries() << "}";
  // The R2S arm M (product.h DLSettings search_reg "mmd"), echoed only when set, with its counters: node updates and
  // (hand, action) entries updated (Solver::search_mmd_updates / _entries).
  if (mode == "dl" && dls.mmd())
    js << ", \"dl_mmd\": {\"mmd_eta\": " << dls.mmd_eta << ", \"mmd_theta\": " << dls.mmd_theta
       << ", \"mmd_theta_end\": " << dls.mmd_theta_end << ", \"mmd_magnet_rate\": " << dls.mmd_magnet_rate
       << ", \"mmd_magnet_every\": " << dls.mmd_magnet_every << ", \"updates\": " << solver.search_mmd_updates()
       << ", \"entries\": " << solver.search_mmd_entries() << "}";
  if (flop) js << ", \"flop_dl\": " << flop->json();
  if (!lrebel_json.empty()) js << ", \"lrebel\": " << lrebel_json;
  if (tape && cfg.get_bool("diagnostics", false))
    js << ", \"lrebel_tape_bytes\": " << tape->bytes() << ", \"lrebel_tape_s\": " << tape->overhead_s()
       << ", \"lrebel_replacements\": " << tape->replacements();
  if (!snapshots.empty()) {
    js << ", \"snapshots\": [";
    for (size_t i = 0; i < snapshots.size(); ++i) js << (i ? ", " : "") << snapshots[i];
    js << "]";
  }
  if (hand_support) js << ", \"hand_support\": true";
  // digest=true: strategy_digest of the returned solution (its decision nodes before the first chance node).
  if (cfg.get_bool("digest", false))
    js << (mode == "dl" ? ", \"dl_digest\": \"" : ", \"strategy_digest\": \"") << digest_hex(strategy_digest(tree, solver))
       << "\"";
  if (cfg.get_bool("print_strategy", false)) {
    js << ", \"strategy\": [";
    for (int a = 0; a < rn.num_children; ++a) {
      js << (a ? ", [" : "[");
      for (int h = 0; h < kNumHands; ++h) js << (h ? "," : "") << strat[static_cast<size_t>(a) * kNumHands + h];
      js << "]";
    }
    js << "]";
  }
  // Full solved profile in the SPEC exchange format (for independent checks);
  // written after the timed decision.
  if (cfg.has("export")) solver.export_profile(cfg.at("export").str, cfg.get_bool("export_street_only", false));
  if (cfg.get_bool("exploitability", false)) {
    // Offline certification, not part of the timed decision.
    const double te = secs();
    EvalResult e;
    AssembleResult ar;
    std::vector<ResolveStat> stats;
    // turn_expand with an expanded leaf: the assembly (and river_log) runs on the depth-limited tree, holding the
    // mixed-depth solve's turn strategy bit for bit (project_turn_strategy): the contract re-solves every river reached,
    // below an expanded leaf too. Otherwise the solve's own tree and solver, as before.
    std::unique_ptr<Tree> ptree;
    std::unique_ptr<Solver> psolver;
    const Tree* atree = &tree;
    Solver* asolver = &solver;
    if (!texp.expanded.empty() || !fexp.expanded.empty()) {
      // (A1, flop_expand: the flop-limited tree holding the mixed solve's flop strategy; the contract re-solves every
      // turn reached, below an expanded leaf too.)
      TreeOptions dto;
      dto.depth_limit_street = flop_dl ? kFlop : kTurn;
      ptree = std::make_unique<Tree>(root, abs, dto);
      psolver = std::make_unique<Solver>(*ptree, ranges, prm);
      project_turn_strategy(tree, solver, *ptree, psolver.get());
      atree = ptree.get();
      asolver = psolver.get();
    }
    if (mode == "exact") {
      e = solver.evaluate();
    } else {
      // Both keys affect only this offline assembly: river re-solves as the product
      // solves those nodes (default), or fixed river_iterations of DCFR when
      // product_rivers is false.
      AssembleOptions ao;
      ao.product_rivers = cfg.get_bool("product_rivers", true);
      ao.river_iterations = cfg.get_int("river_iterations", 200);
      ao.threads = threads;
      if (cfg.has("river_log")) {
        if (!ao.product_rivers) throw std::runtime_error("river_log needs product_rivers");
        ao.resolve_stats = &stats;
      }
      ao.export_path = cfg.get_str("export_assembled", "");
      ao.export_extra = export_extra;
      if (cfg.has("river_record")) {
        // probe-wsfit (2026-11-11): the re-solves' river-start beliefs and values (AssembleOptions::river_record) and
        // the river net's error on them (AssembleOptions::river_net, the diagnostic); a dl turn query with net_river.
        if (mode != "dl" || flop || !cfg.has("net_river") || !net)
          throw std::runtime_error("river_record: a dl turn query with net_river only");
        if (!texp.expanded.empty()) throw std::runtime_error("river_record: not with an expanded turn leaf");
        if (!ao.export_path.empty()) throw std::runtime_error("river_record: not with export_assembled");
        ao.river_record = cfg.at("river_record").str;
        ao.river_net = net.get();
        // The exact BR streamed (AssembleBR::kStreamed, the same BR; ev printed 0): one re-solve per thread in memory.
        ao.br = AssembleBR::kStreamed;
      }
      if (flop) {
        // Depth-limited flop: the assembly's exact BR is streamed by default (AssembleBR, dl.h; ev printed 0): the
        // in-memory profile of a full-deck flop holds every turn and river table. br_mode "in_memory" or "both" (the
        // streamed BR beside it, "streamed_br") for small decks and export_assembled.
        const std::string bm = cfg.get_str("br_mode", "streamed");
        if (bm == "streamed") ao.br = AssembleBR::kStreamed;
        else if (bm == "in_memory") ao.br = AssembleBR::kInMemory;
        else if (bm == "both") ao.br = AssembleBR::kBoth;
        else throw std::runtime_error("br_mode must be streamed, in_memory or both");
        if (!ao.export_path.empty() && ao.br == AssembleBR::kStreamed)
          throw std::runtime_error("export_assembled needs br_mode in_memory or both");
      }
      ar = assemble_and_evaluate(*atree, *asolver, root, abs, ranges, deck, ao);
      e = ar.eval;
    }
    js << ", \"exploitability_pct\": " << e.expl_pct() << ", \"ev\": [" << e.ev[0] << ", " << e.ev[1]
       << "], \"br\": [" << e.br[0] << ", " << e.br[1] << "], \"certify_s\": " << secs() - te;
    if (mode == "dl")
      js << ", \"assembled_dl_digest\": \"" << digest_hex(ar.dl_digest) << "\", \"resolves\": " << ar.resolves
         << ", \"uncertified_resolves\": " << ar.uncertified_resolves
         << ", \"max_resolve_pct\": " << ar.max_resolve_pct;
    if (cfg.has("river_record"))
      js << ", \"river_record\": " << json_escape(cfg.at("river_record").str) << ", \"river_net_rmse_w\": "
         << ar.net_rmse_w << ", \"river_net_rmse_u\": " << ar.net_rmse_u;
    if (flop) {
      js << ", \"br_mode\": " << json_escape(cfg.get_str("br_mode", "streamed"));
      if (cfg.get_str("br_mode", "streamed") == "both")
        js << ", \"streamed_br\": [" << ar.streamed.br[0] << ", " << ar.streamed.br[1] << "], \"streamed_expl_pct\": "
           << ar.streamed.expl_pct();
    }
    if (!stats.empty())
      js << ", \"river_log_configs\": "
         << write_river_log(cfg.at("river_log").str, cfg.get_int("river_log_top", 12), cfg.get_int("river_log_random", 0),
                            static_cast<uint64_t>(cfg.get_int("river_log_seed", 1)), stats, *atree, *asolver, root, abs,
                            deck, cfg, query_scope_label(scope));
  }
  // leaf_game_expl=true (dl mode; offline, after everything above): the returned profile's exploitability in the
  // depth-limited leaf game with fresh leaf values at its beliefs (Solver::evaluate: "J" in
  // docs/research_2026-10-07_regularized_search.md, the R2S stability smoke's criterion), % of the node pot. Its leaf
  // call comes after the counters printed above (flop_dl.leaf_calls excludes it).
  if (cfg.get_bool("leaf_game_expl", false)) {
    if (mode != "dl") throw std::runtime_error("leaf_game_expl: dl mode only");
    js << ", \"leaf_game_expl_pct\": " << solver.evaluate().expl_pct();
  }
  if (cfg.get_bool("continuation", false)) {
    // Continuation error budget of the returned profile (Solver::continuation_budget):
    // per later street, the reach of its subgames and K = sum_S P(S) pot_S / pot.
    js << ", \"continuation\": [";
    const auto cb = solver.continuation_budget();
    for (size_t i = 0; i < cb.size(); ++i)
      js << (i ? ", " : "") << "{\"street\": \"" << street_name(cb[i].street) << "\", \"reach\": " << cb[i].reach
         << ", \"pot_growth\": " << cb[i].pot_growth << "}";
    js << "]";
  }
  // Shadow averages (probe-cfrvar; only with shadow_averages, so the default line is unchanged): per shadow its spec,
  // its snapshots (snapshot_export + "_" + name + "_itK") and its final average (digest; export + "_" + name when export
  // is set, street-only as export_street_only; its leaf-game exploitability when leaf_game_expl, after the own one's).
  if (!shadows.empty()) {
    const std::string fin = cfg.has("export") ? cfg.at("export").str : "";
    js << ", \"shadows\": [";
    for (size_t i = 0; i < shadows.size(); ++i)
      js << (i ? ", " : "") << shadow_spec_json_open(shadows[i]) << ", \"snapshots\": [" << shadow_snaps[i]
         << "], \"final\": "
         << shadow_export_json(solver, tree, static_cast<int>(i), fin.empty() ? "" : fin + "_" + shadows[i].name,
                               cfg.get_bool("export_street_only", false), cfg.get_bool("leaf_game_expl", false))
         << "}";
    js << "]";
  }
  // turn_expand (A-turn): the pre-solve, the ranking, the expanded leaves and their costs; only with the key, so every
  // other line is unchanged.
  if (texp.keys.on) js << ", \"turn_expand\": " << texp.json();
  // flop_expand (A1): likewise, with the mixed solve's leaf counters (taken here: every leaf call above is counted,
  // leaf_game_expl's included).
  if (fexp.keys.on) {
    fexp.solve_leaf_calls = solver.stats().leaf_calls;
    if (fexp_oracle) {
      fexp.oracle_solves = fexp_oracle->solves();
      fexp.oracle_fallback_solves = fexp_oracle->fallback_solves();
    }
    fexp.allin_turn_nodes = solver.allin_turn_nodes();
    fexp.allin_turn_bytes = static_cast<double>(solver.allin_turn_bytes());
    fexp.allin_turn_s = solver.stats().allin_turn_s;
    if (fexp_net) {
      const ValueMLP::CacheStats cs = fexp_net->cache_stats();
      fexp.river_cache_bound = static_cast<long>(fexp_net->board_cache_bound());
      fexp.river_cache_boards = static_cast<long>(cs.hand_boards);
      fexp.river_cache_builds = cs.hand_board_builds;
      fexp.river_eq_builds = cs.board_cache_builds;
      fexp.river_cache_bytes = static_cast<double>(cs.bytes);
    }
    if (fexp_te_net) {
      // TE4 (turn_end "net"): one query per turn-end item, NetLeaf's calls and the turn-end net's caches.
      const ValueMLP::CacheStats cs = fexp_te_net->cache_stats();
      fexp.te_net_queries = fexp.turn_end_items;
      fexp.te_net_calls = fexp_te_leaf->calls();
      fexp.te_cache_bound = static_cast<long>(fexp_te_net->board_cache_bound());
      fexp.te_cache_boards = static_cast<long>(cs.hand_boards);
      fexp.te_cache_builds = cs.hand_board_builds;
      fexp.te_eq_builds = cs.board_cache_builds;
      fexp.te_cache_bytes = static_cast<double>(cs.bytes);
    }
    js << ", \"flop_expand\": " << fexp.json();
  }
  // flop_expand_record (probe-teint TE0): the hook's keys and counts; only with the key.
  if (fexp_rec) js << ", \"flop_expand_record\": " << fexp_rec->json();
  // flop_expand_shadow (TE4): the audit's keys and counts; only with the key.
  if (fexp_shadow) js << ", \"flop_expand_shadow\": " << fexp_shadow->json();
  // Last on the line, so a line without it is byte for byte an earlier build's.
  js << scope_json;
  js << "}";
  std::puts(js.str().c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  auto t0 = std::chrono::steady_clock::now();
  configure_openmp(argv, t0);  // re-executes once: print the build line after it
  // Configuration and input errors (bad JSON, missing keys, malformed ranges,
  // unreadable nets) are reported as one JSON line {"error": ...} on stdout,
  // exit code 2, in place of the result line (cli.h).
  return run_tool(argc, argv, 1, "nlhe_node config.json", [&] {
    if (const char* start = std::getenv("NLHE_PROCESS_START_NS"))
      t0 = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(std::stoll(start)));
    const int rc = solve_node(argv[1], t0);
    // Fix 1's diagnostic (net.h kBlockerDirectTau): HandNet summaries this solve took by the direct float64 sums (a
    // disjoint mass below the threshold, the 0 / 0 included), on stderr only when there were any.
    if (const long long c = net_blocker_direct_count()) std::fprintf(stderr, "{\"blocker_direct\": %lld}\n", c);
    return rc;
  });
}
