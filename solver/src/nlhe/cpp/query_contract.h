// The product's query / menu contract (SPEC "Product interface (nlhe_node)", "Query contract"; alignment review 21
// R10, 2026-10-16; results/2026-10-16_query_contract; extended 2026-10-29 for review 22 R9, branch contract-r10,
// results/2026-10-29_contract_r10, and branch contract-r9q, results/2026-10-29_contract_r9q: the provenance below).
// nlhe_node checks every query's keys (check_query_keys, every mode) and every query it solves with check_query before
// anything is built (not the L-rebel state queries, whose game comes from the state file) and appends "query_scope" to
// its result line, and to every profile it exports, when the query lies outside the gated v1 claim scope. A refusal is
// a configuration error (cli.h: {"error": ...} on stdout, exit 2, nothing solved). A query inside the gated scope
// prints nothing new: its line, strategy, exports and digests are those of the builds before this file.
//
// Refused (check_query_keys, check_query):
//   - a top-level key that no nlhe_node mode reads (query_keys(); a misspelled key such as "net_rivr" used to take its
//     default silently: the exact route), a mode other than auto / exact / dl / lrebel_turn / lrebel_river, a "note"
//     that is not a string, a "source" that is not an object, or a malformed source.parent_query_scope;
//   - a root that is not an object of integers (street, board, pot_start >= 0, commit[2] >= 0, stack[2] >= 0,
//     to_act 0 / 1, sb >= 1, bb >= 1, last_raise >= 0, num_raises >= 0; each at most 5e8 chips; pot_start +
//     commitments >= 1) or that has a key
//     state_from_json does not read (a misspelled key would otherwise take its default silently);
//   - an abstraction without an explicit entry for the root's street and every later street: no default menu is played
//     (StreetAbstraction's default is "check or all-in, 3 raises", which a turn query without a river entry used to
//     play on every river silently);
//   - an abstraction key that is not a street name, or a street entry with a key nlhe_node does not read (per-player,
//     per-raise-level, multiple-of-the-bet, geometric or fixed-chip menus cannot be stated in the format: SPEC
//     Amendment 1 item 1), or with a value of another type or range: bet_sizes / raise_sizes arrays of integers
//     1..100000 (% of the pot), allin a JSON bool, max_raises an integer >= 0 and REQUIRED (the one menu field whose
//     defaults disagree: StreetAbstraction 3, config.h 1000, router v2's tree port 3), allin_threshold_pct an integer
//     0..100 (default 0, as everywhere);
//   - a flop, turn or river root whose SPR (the smaller stack behind / the node pot) is above 50: outside the product's
//     scope (SPEC "SPR scope").
// Labelled (query_scope; printed only when a reason applies), in this order:
//   preflop_root        a preflop root: the preflop product is the flop-subset path (SPEC "Flop-subset game"), not
//                       nlhe_node's full-game solve;
//   spr_gap             20 < SPR <= 50: the reported gap (SPEC "SPR scope"), never gated;
//   internal_root       a root inside a street (commitments, raises, or the in-position player to act first): a
//                       separately solved internal query; v1's populations hold street-start roots only, and inside a
//                       solved street the product follows its own solve (owner, 2026-10-01 evening);
//   stacks_not_100bb    some player's stack + commitment + half the street-start pot is not 100 bb (unequal stacks,
//                       or another depth);
//   blinds_not_50_100   sb / bb other than 50 / 100;
//   reduced_deck        deck_ranks / deck_suits other than the full deck;
//   menus_not_v1        menus outside v1's declared ones (river roots: teh, small, large or multi; turn roots: one of
//                       the four on the turn and RM-v1 on the river; flop roots: the TEH menu on every street);
//   board_off_generator (provenance, a root query at a v1 root: below) the board is one v1's draw cannot produce;
//   ranges_off_generator (provenance, likewise) the ranges fit none of v1's range families (v1_generator.h; lognormal
//                       / random on the weights' marginal and, since contract-r9small, a monotone association of the
//                       weights with hand strength beyond 1e-9 bands; a non-monotone dependence of the weights on
//                       strength, or a weak monotone tilt, passes): a solve-derived range, a stripped next-street query;
//   leaf_menu_mismatch  a learned leaf planned in a declared leaf menu that is not the user's later-street menu (a turn
//                       root's net leaves are RM-v1: "rivers in the user's menu; turn leaves RM-v1", SPEC Amendment 1
//                       item 7; a flop root's turn_net / flop_net leaves, or flop_inject's net mixed into the oracle's
//                       values, are TM-v1 / RM-v1: "turns in the user's menu; flop leaves TM-v1", Amendment 2 item 7;
//                       a flop root with an exact flop-end leaf and A1's flop_expand whose rule can expand a leaf
//                       plans river-start leaves at the expanded leaves' turn ends: the turn root's river condition
//                       and label, 2026-10-29);
//   parent_labelled     a next-street query (the flop-to-turn or turn-to-river hand-off) whose parent query was
//                       labelled: its source.parent_query_scope (written by nlhe_node's river_log and nlhe_sl's
//                       next_street from a labelled export) is printed as "parent". SPEC "SPR scope": a query's
//                       next-street nodes take its stratum, so the claim is the weaker of the query's own and its
//                       parent's;
//   parent_unscoped     (provenance) a written next-street query at a v1 root whose source holds no parent label (a
//                       frozen writer's, t0_tool / t3_tool, or a build's before 2026-10-29): fail closed.
// Provenance (contract-r9q, 2026-10-29; SPEC "Query contract", "Provenance"): at a v1 root (a flop, turn or river root
// whose own reasons are none or spr_gap only) a query reads as gated only when the provenance of its ranges and board
// is known: a root query (no "source") is checked against v1's generator (v1_generator.h); a written next-street query
// ("source" present: its ranges are its parent's line's) takes its parent's label from source.parent_query_scope,
// which river_log and the L-rebel state write for every parent, the gated one as {"claim": "gated", "reasons": [],
// "spr": S}, nlhe_sl's next_street only from a labelled export or a given label; without it, parent_unscoped. Off a
// v1 root the claim is "none" either way and provenance is not examined (a labelled parent still adds parent_labelled).
// A carrier's spr (contract-r9small, 2026-10-29; the contract-r9q review's RECOMMENDED 4): SPR cannot rise from one
// street to the next (every action moves chips from a stack into the pot), so source.parent_query_scope's spr must be
// at least the written query's own, both as the label prints them (12 significant digits; the given spr is rounded
// too since the contract-r9small review's RECOMMENDED 1, so a hand-written full-precision spr of a true parent is not
// refused); a smaller one is refused (add_provenance, before anything is solved, at any root). Every parsed label's spr
// must agree with its reasons (parse_query_scope: spr_gap exactly when spr > 20, else spr <= 20 but for a preflop root;
// so a gated form states spr <= 20). spr_gap has no upper bound in a label (the review's REQUIRED 2): nlhe_node refuses
// a root above SPR 50, but nlhe_lrebel has no SPR scope and labels such a root spr_gap (the review's repro at SPR 60:
// spr_gap and stacks_not_100bb, claim none), and its exports and export_law's river profiles are read back. The
// parent's spr itself is not known to the written query: a gated form with any spr in [own, 20] is taken as stated.
// nlhe_sl's next_street checks a given label's spr against the profile root's and, for an export without a label, its
// provenance reasons against v1's generator (sl.cpp).
// claim: "reported" when spr_gap is the only reason, else "none" (no population claim covers the number; an exact
// solve's runtime certificate is its own and covers its own menus); with a parent, the weaker of that and the parent's
// claim (none < reported < gated).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.h"
#include "tree.h"
#include "v1_generator.h"

namespace nlhe {

constexpr int kSprGatedMax = 20;  // SPEC "SPR scope": SPR <= 20 gated
constexpr int kSprScopeMax = 50;  // 20 < SPR <= 50 the reported gap; above 50 out of scope (refused)
constexpr int kMaxSizePct = 100000;
constexpr double kMaxChips = 5.0e8;  // per root field, so the node pot (three of them) stays inside an int

namespace query_detail {

inline bool is_int(const Json& v, double lo, double hi) {
  return v.type == Json::kNumber && std::isfinite(v.num) && v.num == std::floor(v.num) && v.num >= lo && v.num <= hi;
}

inline void need_int(const Json& parent, const std::string& key, const std::string& where, double lo, double hi,
                     bool required) {
  if (!parent.has(key)) {
    if (required) throw std::runtime_error(where + "." + key + " is required");
    return;
  }
  if (!is_int(parent.at(key), lo, hi))
    throw std::runtime_error(where + "." + key + " must be an integer in [" + std::to_string(static_cast<long>(lo)) +
                             ", " + std::to_string(static_cast<long>(hi)) + "]");
}

inline void need_int_pair(const Json& root, const std::string& key) {
  if (!root.has(key)) throw std::runtime_error("root." + key + " is required");
  const Json& v = root.at(key);
  if (v.type != Json::kArray || v.arr.size() != 2 || !is_int(v.arr[0], 0, kMaxChips) || !is_int(v.arr[1], 0, kMaxChips))
    throw std::runtime_error("root." + key + " must be two integers in [0, 500000000]");
}

// A menu as the tree plays it: sizes sorted and without repeats (Tree::build sorts and dedups the targets).
inline bool same_menu(const StreetAbstraction& a, const StreetAbstraction& b) {
  auto norm = [](std::vector<int> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
  };
  return norm(a.bet_sizes) == norm(b.bet_sizes) && norm(a.raise_sizes) == norm(b.raise_sizes) && a.allin == b.allin &&
         a.allin_max_pot_pct == b.allin_max_pot_pct && a.max_raises == b.max_raises && a.allin_threshold_pct == b.allin_threshold_pct;
}

inline StreetAbstraction menu(std::vector<int> bets, std::vector<int> raises, bool allin) {
  StreetAbstraction m;
  m.bet_sizes = std::move(bets);
  m.raise_sizes = std::move(raises);
  m.allin = allin;
  m.max_raises = 1000;
  m.allin_threshold_pct = 0;
  return m;
}

}  // namespace query_detail

// v1's declared menus (SPEC "Populations v1"): teh (= RM-v1 = TM-v1), small, large, multi.
inline const std::vector<std::pair<std::string, StreetAbstraction>>& v1_menus() {
  using query_detail::menu;
  static const std::vector<std::pair<std::string, StreetAbstraction>> m = {
      {"teh", menu({50, 100}, {75}, true)},
      {"small", menu({33, 75}, {75}, false)},
      {"large", menu({50, 150}, {100}, true)},
      {"multi", menu({33, 75, 150}, {75}, true)},
  };
  return m;
}

// The name of a street's menu among v1's four, or "" when it is none of them.
inline std::string v1_menu_name(const StreetAbstraction& a) {
  for (const auto& kv : v1_menus())
    if (query_detail::same_menu(a, kv.second)) return kv.first;
  return "";
}

// Every top-level key nlhe_node reads in some mode: the game (config.h: state, abstraction, ranges, deck), nlhe_node.cpp's
// own keys (SPEC "Product interface (nlhe_node)"; the key list at the top of nlhe_node.cpp), the DLSettings keys
// (product.cpp dl_settings), the flop keys (flop_dl.cpp kFlopKeys) and shadow_averages (dl.cpp); and two documentation
// keys the solve does not read: "note" (free text: py/nlhe_population.py's configs carry one) and "source" (an object:
// the next-street writers' provenance, nlhe_node's river_log and nlhe_sl's next_street; it holds parent_query_scope
// when the parent query was labelled). A key valid in another mode only (e.g. target_pct in dl mode) keeps its
// documented meaning there and is not refused. nlhe/py/tests/test_query_contract.py checks this list against the keys
// those sources read.
inline const std::vector<std::string>& query_keys() {
  static const std::vector<std::string> k = {
      // the game
      "root", "abstraction", "ranges", "deck_ranks", "deck_suits",
      // nlhe_node.cpp: mode, budget, exact settings, leaves, outputs, offline evaluation, shadows, L-rebel, A-turn
      "mode", "threads", "time_budget_s", "target_pct", "iterations", "alpha", "gamma", "reset_pow4", "check_every",
      "open_mix", "first_check", "return_best", "floor_pct", "compact", "batch_showdown", "river_major", "skip_discarded_average",
      "net", "net_river", "zero_sum", "diagnostics", "print_strategy", "digest", "export", "export_street_only",
      "snapshots", "snapshot_export", "exploitability", "product_rivers", "river_iterations", "export_assembled",
      "br_mode", "river_log", "river_log_top", "river_log_random", "river_log_seed", "river_record", "continuation",
      "leaf_game_expl", "shadow_averages", "lrebel", "lrebel_state", "lrebel_node", "lrebel_leaf", "lrebel_card", "hand",
      "scope_only", "hand_support", "turn_expand", "flop_expand", "flop_expand_record", "flop_expand_shadow", "warm_start",
      // product.cpp dl_settings
      "dl_iterations", "leaf_mode", "leaf_cap", "leaf_ema", "leaf_share", "leaf_every", "leaf_phase", "dl_alpha",
      "dl_beta", "dl_gamma", "dl_reset_pow4", "river_sample", "leaf_consistent", "leaf_freeze_after",
      "dl_simultaneous", "leaf_pending_traverse", "reg_tau0", "reg_anneal_end", "search_reg", "mmd_eta", "mmd_theta",
      "mmd_theta_end", "mmd_magnet_rate", "mmd_magnet_every", "dl_algo",
      // flop_dl.cpp kFlopKeys
      "net_turn", "net_flop", "flop_leaf", "flop_query_budget", "flop_warm", "flop_oracle_iterations",
      "flop_oracle_br_values", "flop_oracle_hands", "flop_oracle_record", "flop_oracle_replay",
      "flop_oracle_replay_live", "flop_oracle_parallel", "flop_int_group", "flop_inject",
      // documentation
      "note", "source"};
  return k;
}

// The query's top-level keys and mode (every mode, the L-rebel ones included): a key no mode reads is refused, never
// ignored.
inline void check_query_keys(const Json& cfg) {
  if (cfg.type != Json::kObject) throw std::runtime_error("the query must be a JSON object");
  const auto& known = query_keys();
  for (const auto& kv : cfg.obj)
    if (std::find(known.begin(), known.end(), kv.first) == known.end())
      throw std::runtime_error("unknown key \"" + kv.first + "\" (no nlhe_node mode reads it, and a misspelled key "
                               "would take its default silently: SPEC \"Query contract\"; free text goes in \"note\")");
  if (cfg.has("mode")) {
    const Json& m = cfg.at("mode");
    if (m.type != Json::kString ||
        (m.str != "auto" && m.str != "exact" && m.str != "dl" && m.str != "lrebel_turn" && m.str != "lrebel_river"))
      throw std::runtime_error("mode must be \"auto\", \"exact\", \"dl\", \"lrebel_turn\" or \"lrebel_river\"");
  }
  if (cfg.has("note") && cfg.at("note").type != Json::kString) throw std::runtime_error("note must be a string");
  if (cfg.has("source") && cfg.at("source").type != Json::kObject)
    throw std::runtime_error("source must be an object (a next-street writer's provenance)");
}

// The query's root object: integer fields of the documented ranges, no key state_from_json does not read.
inline void check_query_root(const Json& root) {
  using query_detail::need_int;
  if (root.type != Json::kObject) throw std::runtime_error("root must be an object");
  for (const auto& kv : root.obj) {
    static const char* known[] = {"street", "board", "pot_start", "commit", "stack", "to_act",
                                  "sb", "bb", "last_raise", "num_raises"};
    if (std::find_if(std::begin(known), std::end(known), [&](const char* k) { return kv.first == k; }) ==
        std::end(known))
      throw std::runtime_error("root: unknown key \"" + kv.first + "\" (SPEC exchange format: street, board, "
                               "pot_start, commit, stack, to_act, sb, bb, last_raise, num_raises)");
  }
  if (!root.has("street") || root.at("street").type != Json::kString) throw std::runtime_error("root.street is required");
  street_from_name(root.at("street").str);  // throws on an unknown street
  if (!root.has("board") || root.at("board").type != Json::kString) throw std::runtime_error("root.board is required");
  need_int(root, "pot_start", "root", 0, kMaxChips, true);
  query_detail::need_int_pair(root, "commit");
  query_detail::need_int_pair(root, "stack");
  need_int(root, "to_act", "root", 0, 1, true);
  need_int(root, "sb", "root", 1, kMaxChips, false);
  need_int(root, "bb", "root", 1, kMaxChips, false);
  need_int(root, "last_raise", "root", 0, kMaxChips, false);
  need_int(root, "num_raises", "root", 0, kMaxChips, false);
  const double pot = root.at("pot_start").num + root.at("commit").arr[0].num + root.at("commit").arr[1].num;
  if (pot < 1) throw std::runtime_error("root: the node pot (pot_start + commitments) must be >= 1");
}

// The query's abstraction: an explicit, well-formed entry for the root's street and every later street.
inline void check_query_abstraction(const Json& abstraction, int root_street) {
  using query_detail::need_int;
  if (abstraction.type != Json::kObject) throw std::runtime_error("abstraction must be an object");
  for (const auto& kv : abstraction.obj) {
    int s = -1;
    for (int i = 0; i < 4; ++i)
      if (kv.first == street_name(i)) s = i;
    if (s < 0)
      throw std::runtime_error("abstraction: unknown street \"" + kv.first +
                               "\" (one menu per street name: preflop, flop, turn, river)");
    const Json& e = kv.second;
    const std::string where = "abstraction." + kv.first;
    if (e.type != Json::kObject) throw std::runtime_error(where + " must be an object");
    for (const auto& f : e.obj)
      if (f.first != "bet_sizes" && f.first != "raise_sizes" && f.first != "allin" && f.first != "max_raises" &&
          f.first != "allin_threshold_pct" && f.first != "allin_max_pot_pct")
        throw std::runtime_error(where + ": unknown key \"" + f.first +
                                 "\" (a menu is bet_sizes, raise_sizes, allin, max_raises, allin_threshold_pct, one for "
                                 "both players and every raise level; other menu forms cannot be stated)");
    for (const char* k : {"bet_sizes", "raise_sizes"}) {
      if (!e.has(k)) throw std::runtime_error(where + "." + k + " is required");
      const Json& v = e.at(k);
      if (v.type != Json::kArray) throw std::runtime_error(where + "." + k + " must be an array");
      for (const Json& x : v.arr)
        if (!query_detail::is_int(x, 1, kMaxSizePct))
          throw std::runtime_error(where + "." + k + ": every size is an integer % of the pot in [1, " +
                                   std::to_string(kMaxSizePct) + "]");
    }
    if (e.has("allin") && e.at("allin").type != Json::kBool) throw std::runtime_error(where + ".allin must be true or false");
    need_int(e, "max_raises", where, 0, 1.0e6, true);
    need_int(e, "allin_max_pot_pct", where, 0, 1000000, false);
    need_int(e, "allin_threshold_pct", where, 0, 100, false);
  }
  for (int s = root_street; s <= kRiver; ++s)
    if (!abstraction.has(street_name(s)))
      throw std::runtime_error(std::string("abstraction: no entry for the ") + street_name(s) +
                               " (a query names its own street's menu and every later street's: no default menu is "
                               "played; SPEC \"Query contract\")");
}

// SPR of a root: the smaller stack behind over the node pot (SPEC "SPR scope").
inline double query_spr(const State& s) {
  return static_cast<double>(std::min(s.stack[0], s.stack[1])) / std::max(1, s.pot());
}

// An spr as a label prints it (query_scope_object: 12 significant digits), as text and read back (json.h's strtod).
inline std::string spr_label_text(double x) {
  std::ostringstream o;
  o.precision(12);
  o << x;
  return o.str();
}
inline double spr_as_printed(double x) { return std::strtod(spr_label_text(x).c_str(), nullptr); }

// Exact on the integers: SPR > k iff min stack > k x pot.
inline bool spr_above(const State& s, int k) {
  return static_cast<int64_t>(std::min(s.stack[0], s.stack[1])) > static_cast<int64_t>(k) * std::max(1, s.pot());
}

// Refuses a flop, turn or river root above the scope's SPR (preflop roots have no SPR scope).
inline void check_query_spr(const State& s) {
  if (s.street != kPreflop && spr_above(s, kSprScopeMax)) {
    std::ostringstream o;
    o.precision(6);
    o << "out of scope: SPR " << query_spr(s) << " > " << kSprScopeMax
      << " (the smaller stack behind over the node pot; the product serves flop, turn and river roots with SPR <= "
      << kSprScopeMax << ": SPEC \"SPR scope\")";
    throw std::runtime_error(o.str());
  }
}

// The scope reasons in their declared order (query_scope; SPEC "Query contract").
inline const std::vector<std::string>& query_scope_reasons() {
  static const std::vector<std::string> r = {"preflop_root",        "spr_gap",
                                             "internal_root",       "stacks_not_100bb",
                                             "blinds_not_50_100",   "reduced_deck",
                                             "menus_not_v1",        "board_off_generator",
                                             "ranges_off_generator", "leaf_menu_mismatch",
                                             "parent_labelled",     "parent_unscoped"};
  return r;
}

// The learned leaves' declared leaf menus (SPEC Amendments 1-2, item 2): a turn root's net (net / net_river) is
// planned in RM-v1 on the river; a flop root's turn_net / flop_net (and flop_inject's net, when its values enter the
// oracle's: alpha > 0) in TM-v1 / RM-v1. The exact leaf sources (turn_oracle, oracle, flop_exact) solve in the query's
// own menus and carry no mismatch.
enum class LeafMenu { kNone, kTurnNet, kFlopNet };

struct QueryScope {
  std::vector<std::string> reasons;
  std::string claim = "gated";  // "gated" (no reason), "reported" (spr_gap only, and no weaker parent), "none"
  double spr = 0;
  std::string leaf_menu;  // the SPEC's mismatch label when leaf_menu_mismatch applies
  std::shared_ptr<const QueryScope> parent;  // a next-street query's labelled parent (reason parent_labelled)
};

namespace query_detail {

// The claim of a label's own reasons (parent_labelled aside).
inline std::string own_claim(const std::vector<std::string>& reasons) {
  std::vector<std::string> own;
  for (const std::string& r : reasons)
    if (r != "parent_labelled") own.push_back(r);
  if (own.empty()) return "gated";
  return own.size() == 1 && own[0] == "spr_gap" ? "reported" : "none";
}

// The weaker of two claims: none < reported < gated.
inline std::string weaker_claim(const std::string& a, const std::string& b) {
  auto rank = [](const std::string& c) { return c == "gated" ? 2 : c == "reported" ? 1 : 0; };
  return rank(a) <= rank(b) ? a : b;
}

}  // namespace query_detail

inline QueryScope query_scope(const State& s, const Abstraction& a, uint64_t deck, LeafMenu leaf) {
  QueryScope q;
  q.spr = query_spr(s);
  auto add = [&](const char* r) { q.reasons.push_back(r); };
  if (s.street == kPreflop) add("preflop_root");
  if (s.street != kPreflop && spr_above(s, kSprGatedMax)) add("spr_gap");
  if (s.street != kPreflop && (s.commit[0] != 0 || s.commit[1] != 0 || s.num_raises != 0 || s.to_act != 0))
    add("internal_root");
  bool line = true;
  for (int p = 0; p < 2; ++p)
    line = line && 2 * (static_cast<int64_t>(s.stack[p]) + s.commit[p]) + s.pot_start == 200 * static_cast<int64_t>(s.bb);
  if (!line) add("stacks_not_100bb");
  if (s.sb != 50 || s.bb != 100) add("blinds_not_50_100");
  if (deck != (1ull << kNumCards) - 1) add("reduced_deck");
  const std::string teh = "teh";
  bool v1 = true;
  if (s.street == kRiver) v1 = !v1_menu_name(a.street[kRiver]).empty();
  if (s.street == kTurn) v1 = !v1_menu_name(a.street[kTurn]).empty() && v1_menu_name(a.street[kRiver]) == teh;
  if (s.street == kFlop)
    v1 = v1_menu_name(a.street[kFlop]) == teh && v1_menu_name(a.street[kTurn]) == teh &&
         v1_menu_name(a.street[kRiver]) == teh;
  if (s.street != kPreflop && !v1) add("menus_not_v1");
  const bool mismatch = (leaf == LeafMenu::kTurnNet && v1_menu_name(a.street[kRiver]) != teh) ||
                        (leaf == LeafMenu::kFlopNet &&
                         (v1_menu_name(a.street[kTurn]) != teh || v1_menu_name(a.street[kRiver]) != teh));
  if (mismatch) {
    add("leaf_menu_mismatch");
    q.leaf_menu = leaf == LeafMenu::kTurnNet ? "rivers in the user's menu; turn leaves RM-v1"
                                             : "turns in the user's menu; flop leaves TM-v1";
  }
  q.claim = query_detail::own_claim(q.reasons);
  return q;
}

// A next-street query's label below a labelled parent (the hand-off; SPEC "SPR scope": a query's next-street nodes
// take its stratum): reason parent_labelled, the parent kept for the output, the claim the weaker of the two. An
// unlabelled parent (no reasons) changes nothing.
inline void add_parent_scope(QueryScope* q, const QueryScope& parent) {
  if (parent.reasons.empty()) return;
  q->reasons.push_back("parent_labelled");
  q->parent = std::make_shared<const QueryScope>(parent);
  q->claim = query_detail::weaker_claim(q->claim, parent.claim);
}

// The label object {"claim", "reasons", "spr"[, "leaf_menu"][, "parent"]}, or "" inside the gated scope (no reason).
inline std::string query_scope_object(const QueryScope& q) {
  if (q.reasons.empty()) return "";
  std::ostringstream o;
  o.precision(12);
  o << "{\"claim\": \"" << q.claim << "\", \"reasons\": [";
  for (size_t i = 0; i < q.reasons.size(); ++i) o << (i ? ", " : "") << "\"" << q.reasons[i] << "\"";
  o << "], \"spr\": " << q.spr;
  if (!q.leaf_menu.empty()) o << ", \"leaf_menu\": " << json_escape(q.leaf_menu);
  if (q.parent) o << ", \"parent\": " << query_scope_object(*q.parent);
  o << "}";
  return o.str();
}

// `"query_scope": {...}` for nlhe_node's line (with its leading ", "), or "" inside the gated scope.
inline std::string query_scope_json(const QueryScope& q) {
  return q.reasons.empty() ? "" : ", \"query_scope\": " + query_scope_object(q);
}

// The label as a hand-off carries it (contract-r9q): query_scope_object's object, and for a gated query
// {"claim": "gated", "reasons": [], "spr": S}, so a written next-street query (source.parent_query_scope) and an L-rebel
// state ("query_scope") always say what their parent was; a carrier without it fails closed (parent_unscoped).
inline std::string query_scope_label(const QueryScope& q) {
  if (!q.reasons.empty()) return query_scope_object(q);
  std::ostringstream o;
  o.precision(12);
  o << "{\"claim\": \"gated\", \"reasons\": [], \"spr\": " << q.spr << "}";
  return o.str();
}

// A label as query_scope_object writes it (a next-street query's source.parent_query_scope, an export's
// "query_scope"), checked: the keys and types, reasons known and in their declared order, leaf_menu with
// leaf_menu_mismatch only, a parent with parent_labelled only (at most three levels: the streets below a flop), and the
// claim the one its reasons and parent give. query_scope_object(parse) reproduces the text it parsed. With
// allow_gated (a hand-off carrier's top level: source.parent_query_scope, an L-rebel state's "query_scope"), the gated
// form {"claim": "gated", "reasons": [], "spr": S} is accepted (query_scope_label(parse) reproduces it); a nested parent
// is always labelled.
inline QueryScope parse_query_scope(const Json& j, const std::string& where, int depth = 0, bool allow_gated = false) {
  if (depth > 2) throw std::runtime_error(where + ": parents nested deeper than the streets below a flop");
  if (j.type != Json::kObject) throw std::runtime_error(where + " must be an object");
  for (const auto& kv : j.obj)
    if (kv.first != "claim" && kv.first != "reasons" && kv.first != "spr" && kv.first != "leaf_menu" &&
        kv.first != "parent")
      throw std::runtime_error(where + ": unknown key \"" + kv.first + "\"");
  QueryScope q;
  if (allow_gated && depth == 0 && j.has("reasons") && j.at("reasons").type == Json::kArray &&
      j.at("reasons").arr.empty()) {
    for (const auto& kv : j.obj)
      if (kv.first != "claim" && kv.first != "reasons" && kv.first != "spr")
        throw std::runtime_error(where + ": a gated label has claim, reasons and spr only");
    if (!j.has("spr") || j.at("spr").type != Json::kNumber || !std::isfinite(j.at("spr").num) || j.at("spr").num < 0)
      throw std::runtime_error(where + ".spr must be a number >= 0");
    if (!j.has("claim") || j.at("claim").type != Json::kString || j.at("claim").str != "gated")
      throw std::runtime_error(where + ".claim must be \"gated\" (no reasons)");
    q.spr = j.at("spr").num;
    if (q.spr > kSprGatedMax)  // contract-r9small: a gated root has SPR <= 20 (no spr_gap)
      throw std::runtime_error(where + ".spr " + spr_label_text(q.spr) + " is above " + std::to_string(kSprGatedMax) +
                               ": a gated label's root has SPR <= " + std::to_string(kSprGatedMax));
    return q;
  }
  if (!j.has("reasons") || j.at("reasons").type != Json::kArray || j.at("reasons").arr.empty())
    throw std::runtime_error(where + ".reasons must be a non-empty array" +
                             (allow_gated && depth == 0 ? " (or [] with claim \"gated\")" : ""));
  const auto& known = query_scope_reasons();
  size_t next = 0;  // reasons appear in their declared order, each at most once
  for (const Json& r : j.at("reasons").arr) {
    const auto it = r.type == Json::kString ? std::find(known.begin() + next, known.end(), r.str) : known.end();
    if (it == known.end())
      throw std::runtime_error(where + ".reasons: unknown, repeated or out-of-order reason" +
                               (r.type == Json::kString ? " \"" + r.str + "\"" : std::string()));
    q.reasons.push_back(r.str);
    next = static_cast<size_t>(it - known.begin()) + 1;
  }
  auto has = [&](const char* r) { return std::find(q.reasons.begin(), q.reasons.end(), r) != q.reasons.end(); };
  // The provenance reasons (contract-r9q): a root query's (board_off_generator, ranges_off_generator) and a written
  // next-street query's (parent_labelled, parent_unscoped) exclude each other, and all but parent_labelled come only at
  // a v1 root (no own reason but spr_gap).
  const bool generator = has("board_off_generator") || has("ranges_off_generator");
  if ((generator && (has("parent_labelled") || has("parent_unscoped"))) ||
      (has("parent_labelled") && has("parent_unscoped")))
    throw std::runtime_error(where + ".reasons: a root query's provenance (board_off_generator, ranges_off_generator), "
                             "parent_labelled and parent_unscoped exclude each other");
  if (generator || has("parent_unscoped"))
    for (const std::string& r : q.reasons)
      if (r != "spr_gap" && r != "board_off_generator" && r != "ranges_off_generator" && r != "parent_unscoped")
        throw std::runtime_error(where + ".reasons: " + r + " with a provenance reason (those come at v1 roots only)");
  if (!j.has("spr") || j.at("spr").type != Json::kNumber || !std::isfinite(j.at("spr").num) || j.at("spr").num < 0)
    throw std::runtime_error(where + ".spr must be a number >= 0");
  q.spr = j.at("spr").num;
  // The spr agrees with spr_gap (contract-r9small; query_scope: a flop, turn or river root has spr_gap exactly when its
  // SPR is above 20; a preflop root never has it), as printed (12 significant digits keep the integer SPRs above 20
  // above it). No upper bound (the contract-r9small review's REQUIRED 2): nlhe_lrebel, which has no SPR scope, labels a
  // root above SPR 50 spr_gap (nlhe_node refuses such a root as a query, not as a label).
  if (has("spr_gap") ? !(q.spr > kSprGatedMax) : !has("preflop_root") && q.spr > kSprGatedMax)
    throw std::runtime_error(where + ".spr " + spr_label_text(q.spr) + " disagrees with its reasons (spr_gap exactly when "
                             "SPR > 20; SPR <= 20 without it, a preflop root aside)");
  if (j.has("leaf_menu") != has("leaf_menu_mismatch"))
    throw std::runtime_error(where + ": leaf_menu goes with leaf_menu_mismatch (and only with it)");
  if (j.has("leaf_menu")) {
    if (j.at("leaf_menu").type != Json::kString || j.at("leaf_menu").str.empty())
      throw std::runtime_error(where + ".leaf_menu must be a non-empty string");
    q.leaf_menu = j.at("leaf_menu").str;
  }
  if (j.has("parent") != has("parent_labelled"))
    throw std::runtime_error(where + ": parent goes with parent_labelled (and only with it)");
  q.claim = query_detail::own_claim(q.reasons);
  if (j.has("parent")) {
    q.parent = std::make_shared<const QueryScope>(parse_query_scope(j.at("parent"), where + ".parent", depth + 1));
    q.claim = query_detail::weaker_claim(q.claim, q.parent->claim);
  }
  if (!j.has("claim") || j.at("claim").type != Json::kString || j.at("claim").str != q.claim)
    throw std::runtime_error(where + ".claim must be \"" + q.claim + "\" (its reasons' and parent's)");
  return q;
}

// A query's hand-off record (contract-r9q): "source" present marks a written next-street query (its ranges are its
// parent's line's, not a generator's); source.parent_query_scope, when present, is its parent's label (the gated form
// included: query_scope_label), checked.
struct QuerySource {
  bool present = false;     // the query carries a "source" object
  bool has_parent = false;  // source.parent_query_scope present
  QueryScope parent;        // that label (no reasons: a gated parent)
};

inline QuerySource query_source(const Json& cfg) {
  QuerySource s;
  if (!cfg.has("source")) return s;
  if (cfg.at("source").type != Json::kObject)
    throw std::runtime_error("source must be an object (a next-street writer's provenance)");
  s.present = true;
  if (cfg.at("source").has("parent_query_scope")) {
    s.has_parent = true;
    s.parent = parse_query_scope(cfg.at("source").at("parent_query_scope"), "source.parent_query_scope", 0, true);
  }
  return s;
}

// A query at a v1 root: a flop, turn or river root whose own reasons (query_scope) are none or spr_gap only, so the
// provenance of its ranges and board decides between the population's claim and none.
inline bool at_v1_root(const State& s, const QueryScope& own) {
  if (s.street == kPreflop) return false;
  for (const std::string& r : own.reasons)
    if (r != "spr_gap") return false;
  return true;
}

// The provenance reasons and the parent (SPEC "Query contract", "Provenance"), on a label holding the query's own
// reasons (query_scope): at a v1 root a root query is checked against v1's generator (board_off_generator,
// ranges_off_generator) and a written next-street query without a parent label gets parent_unscoped; a parent label is
// added everywhere (add_parent_scope: parent_labelled when the parent was labelled). `out`, when given, receives the
// generator check (`checked` false when none ran: off a v1 root, or a written next-street query).
struct ProvenanceCheck {
  bool checked = false;
  V1GeneratorCheck generator;
};

inline void add_provenance(QueryScope* q, const State& s, const QuerySource& src,
                           const std::array<std::vector<double>, 2>& ranges, ProvenanceCheck* out = nullptr) {
  // The carrier's spr (contract-r9small): at least the query's own, both as printed (rounding to 12 digits is monotone,
  // so a true parent's printed spr is never below its child's; the given spr is rounded too, the contract-r9small
  // review's RECOMMENDED 1: a hand-written full-precision 0.6666666666666666 is not below 2 / 3's printed
  // 0.666666666667).
  if (src.has_parent && spr_as_printed(src.parent.spr) < spr_as_printed(q->spr))
    throw std::runtime_error("source.parent_query_scope.spr " + spr_label_text(src.parent.spr) +
                             " is below this query's own SPR " + spr_label_text(q->spr) +
                             " (SPR cannot rise from one street to the next: the label is not this query's parent's)");
  if (at_v1_root(s, *q)) {
    if (src.present) {
      if (!src.has_parent) q->reasons.push_back("parent_unscoped");
    } else {
      const V1GeneratorCheck g = v1_generator_check(s, ranges);
      if (!g.board.empty()) q->reasons.push_back("board_off_generator");
      if (g.family.empty()) q->reasons.push_back("ranges_off_generator");
      if (out) {
        out->checked = true;
        out->generator = g;
      }
    }
    q->claim = query_detail::own_claim(q->reasons);
  }
  if (src.has_parent) add_parent_scope(q, src.parent);
}

// Every refusal of the contract on a query's JSON (keys, root, abstraction, a next-street query's parent label); its
// SPR is check_query_spr's, on the parsed root.
inline void check_query(const Json& cfg) {
  check_query_keys(cfg);
  if (!cfg.has("root")) throw std::runtime_error("root is required");
  check_query_root(cfg.at("root"));
  if (!cfg.has("abstraction")) throw std::runtime_error("abstraction is required");
  check_query_abstraction(cfg.at("abstraction"), street_from_name(cfg.at("root").at("street").str));
  query_source(cfg);
}

}  // namespace nlhe
