// probe-teint TE0 (branch probe-teint, 2026-10-30; results/2026-10-30_probe_teint, docs/research_2026-10-30_a2.md
// section 7): the turn-end record hook of the flop searched through the turn (A1, flop_expand.h). Research only, off by
// default: nlhe_node's top-level key `flop_expand_record` (absent, every path is the one before this file bit for bit).
// It writes a declared subsample of the turn-end leaf items of the mixed solve (the 4-card items that A1's router sends
// to RiverAvgLeaf over the river-start net) with the values the solve itself used: the training and screening data of
// a chance-integrated turn-end leaf (TE-int) distilled from RiverAvgLeaf(rhn-G). It reads the leaf function's outputs
// after they are computed and changes nothing the solver sees (the same solve, digest and exports).
//
// The key flop_expand_record (an object; every key checked, an unknown one refused; it needs flop_expand):
//   path (required): the record file, a LeafRecorder file (dl.h; its header's hand list is the solver's hand list);
//     beside it PATH.idx.jsonl, one JSON line per record: {"r": record index, "call": the solver's leaf call (1-based,
//     counted by this hook), "t": Solver::iteration() at the call, "item": the item's index in the call, "node": the
//     item's tree node, "h": Tree::history(node, {}) (the flop-end line, " /", the turn line)};
//   rate (required): a number in (0, 1]: an item is recorded iff u < rate, u = unit(mix(seed, t, node, board mask)), a
//     deterministic function of the item (not of the call's item order, threads or grouping);
//   seed (optional, default 1): an integer >= 0;
//   max_iteration (required): an integer >= 1; items of calls at iterations above it are not recorded (the calls after
//     the solve, e.g. an evaluation at the final iteration, count as calls at that iteration).
// The file is flushed after every call (a job ended between calls keeps every finished call's records).
// With flop_expand.turn_end "net" (TE4, branch te4-engine, 2026-11-11) the values the solve used, and so the recorded
// ones, are the turn-end net's (NetLeaf), not RiverAvgLeaf's: te_tool eval with that net reads differences of 0 on
// them (the parity of nlhe_test te4), and te_tool check (RiverAvgLeaf) does not apply.
//
// TE4's shadow audit (branch te4-engine, 2026-11-11; docs/research_2026-10-30_a2.md section 7, TE0 "shadow_every";
// research only, off by default): nlhe_node's top-level key `flop_expand_shadow`, with flop_expand.turn_end "net" and
// flop_expand.net_river (the teacher's river-start net). At every `every`-th solver leaf call (counted from 1 by the
// audit; calls at iterations above max_iteration are skipped) the picked turn-end items are also evaluated by the
// teacher, RiverAvgLeaf(net_river) over every river card, one call per turn board as A1's router calls it with
// turn_end "river_avg"; the teacher's values are written, and never fed to the solve (the solve, its digest and its
// exports are the ones without the key, bit for bit: nlhe_test te4 and the laptop runs). Its files:
//   path: a LeafRecorder file over the solver's hands holding the TEACHER's values (te_record's layout, so te_tool
//     eval with the turn-end net reads d = (net - teacher) / pot and its census statistics apply: a group is complete
//     when unit is "node");
//   path.idx.jsonl: the index, as the record hook's ({r, call, t, item, node, h}; call = the audit's solver leaf call);
//   path.diff.jsonl: per record {"r", "call", "t", "node", "pot", "sw", "s2", "max_on", "max_all"}: the in-solve
//     differences d = (solve's value - teacher's) / pot with te_tool eval's weights (w = own reach x the opponent's
//     compatible reach, over the hands with own reach > 0; leaf_audit.h audit_diff's), 17 significant digits.
// The key (an object; every key checked): path (required); every (required, an integer >= 1); rate (optional, default
// 1, in (0, 1]); unit (optional, "node" (the default): a (call, node) group is picked whole, u = te_pick_u(seed, t,
// node, 0), so every picked group is complete; "item": each item by itself, u = te_pick_u(seed, t, node, board mask),
// the record hook's rule); seed (optional, default 1); max_iteration (required, >= 1).
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cards.h"
#include "dl.h"
#include "json.h"
#include "solver.h"
#include "tree.h"

namespace nlhe {

struct FlopExpandRecordKeys {
  bool on = false;
  std::string path;
  double rate = 0;
  uint64_t seed = 1;
  int max_iteration = 0;
};

inline FlopExpandRecordKeys flop_expand_record_keys(const Json& j) {
  if (j.type != Json::kObject) throw std::runtime_error("flop_expand_record must be an object");
  for (const auto& kv : j.obj)
    if (kv.first != "path" && kv.first != "rate" && kv.first != "seed" && kv.first != "max_iteration")
      throw std::runtime_error("flop_expand_record: unknown key \"" + kv.first + "\"");
  FlopExpandRecordKeys k;
  k.on = true;
  if (!j.has("path") || j.at("path").type != Json::kString || j.at("path").str.empty())
    throw std::runtime_error("flop_expand_record.path is required (the record file)");
  k.path = j.at("path").str;
  if (!j.has("rate") || j.at("rate").type != Json::kNumber || !std::isfinite(j.at("rate").num) ||
      !(j.at("rate").num > 0) || j.at("rate").num > 1)
    throw std::runtime_error("flop_expand_record.rate is required: a number in (0, 1]");
  k.rate = j.at("rate").num;
  if (j.has("seed")) {
    const Json& s = j.at("seed");
    if (s.type != Json::kNumber || !std::isfinite(s.num) || s.num != std::floor(s.num) || s.num < 0 || s.num > 9e15)
      throw std::runtime_error("flop_expand_record.seed must be an integer >= 0");
    k.seed = static_cast<uint64_t>(s.num);
  }
  if (!j.has("max_iteration")) throw std::runtime_error("flop_expand_record.max_iteration is required (>= 1)");
  const Json& m = j.at("max_iteration");
  if (m.type != Json::kNumber || !std::isfinite(m.num) || m.num != std::floor(m.num) || m.num < 1 || m.num > 1e9)
    throw std::runtime_error("flop_expand_record.max_iteration must be an integer >= 1");
  k.max_iteration = static_cast<int>(m.num);
  return k;
}

// SplitMix64's finalizer (as flop_slice.h's splitmix64; repeated here so this header needs no other research header).
inline uint64_t te_mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// The pick's uniform in [0, 1): the top 53 bits of mix(seed, t, node, board mask).
inline double te_pick_u(uint64_t seed, int t, int node, uint64_t board_mask) {
  uint64_t h = te_mix64(seed ^ 0x7465696e74ull);
  h = te_mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(t)));
  h = te_mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(node)));
  h = te_mix64(h ^ board_mask);
  return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

class TurnEndRecorder {
 public:
  TurnEndRecorder(const FlopExpandRecordKeys& k, const std::vector<int>& hand_ids, const Tree* tree)
      : keys_(k), ids_(hand_ids), tree_(tree), rec_(k.path, hand_ids, 1.0, 1) {
    idx_ = std::fopen((k.path + ".idx.jsonl").c_str(), "wb");
    if (!idx_) throw std::runtime_error("flop_expand_record: cannot open " + k.path + ".idx.jsonl");
  }
  ~TurnEndRecorder() {
    if (idx_) std::fclose(idx_);
  }
  TurnEndRecorder(const TurnEndRecorder&) = delete;
  TurnEndRecorder& operator=(const TurnEndRecorder&) = delete;

  // One solver leaf call, after the leaf function filled v0 / v1: the 4-card items the rule picks are recorded.
  void record(const std::vector<LeafItem>& items, const std::vector<float>* v0, const std::vector<float>* v1, int t) {
    ++calls_;
    bool any = false;
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i].board.size() != 4) continue;
      ++seen_;
      if (t > keys_.max_iteration) continue;
      if (!(te_pick_u(keys_.seed, t, items[i].node, card_mask(items[i].board)) < keys_.rate)) continue;
      if (v0[i].size() != ids_.size() || v1[i].size() != ids_.size())
        throw std::runtime_error("flop_expand_record: a value vector does not match the solver's hands");
      rec_.record(items[i], ids_, v0[i], v1[i]);
      std::fprintf(idx_, "{\"r\": %ld, \"call\": %ld, \"t\": %d, \"item\": %zu, \"node\": %d, \"h\": %s}\n",
                   written_, calls_, t, i, items[i].node, json_escape(tree_->history(items[i].node, {})).c_str());
      ++written_;
      any = true;
    }
    if (any) {
      rec_.flush();
      std::fflush(idx_);
    }
  }
  long calls() const { return calls_; }
  long seen() const { return seen_; }
  long written() const { return written_; }
  // The line's member: the keys and the counts.
  std::string json() const {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", keys_.rate);
    return "{\"path\": " + json_escape(keys_.path) + ", \"rate\": " + buf + ", \"seed\": " + std::to_string(keys_.seed) +
           ", \"max_iteration\": " + std::to_string(keys_.max_iteration) + ", \"calls\": " + std::to_string(calls_) +
           ", \"turn_end_items_seen\": " + std::to_string(seen_) + ", \"records\": " + std::to_string(written_) + "}";
  }

 private:
  FlopExpandRecordKeys keys_;
  std::vector<int> ids_;
  const Tree* tree_;
  LeafRecorder rec_;
  std::FILE* idx_ = nullptr;
  long calls_ = 0, seen_ = 0, written_ = 0;
};

struct FlopExpandShadowKeys {
  bool on = false;
  std::string path;
  int every = 0;
  double rate = 1;
  std::string unit = "node";
  uint64_t seed = 1;
  int max_iteration = 0;
};

inline FlopExpandShadowKeys flop_expand_shadow_keys(const Json& j) {
  if (j.type != Json::kObject) throw std::runtime_error("flop_expand_shadow must be an object");
  for (const auto& kv : j.obj)
    if (kv.first != "path" && kv.first != "every" && kv.first != "rate" && kv.first != "unit" && kv.first != "seed" &&
        kv.first != "max_iteration")
      throw std::runtime_error("flop_expand_shadow: unknown key \"" + kv.first + "\"");
  FlopExpandShadowKeys k;
  k.on = true;
  if (!j.has("path") || j.at("path").type != Json::kString || j.at("path").str.empty())
    throw std::runtime_error("flop_expand_shadow.path is required (the audit's record file)");
  k.path = j.at("path").str;
  auto integer = [&](const char* key, double lo) {
    const Json& v = j.at(key);
    if (v.type != Json::kNumber || !std::isfinite(v.num) || v.num != std::floor(v.num) || v.num < lo || v.num > 1e9)
      throw std::runtime_error(std::string("flop_expand_shadow.") + key + " must be an integer >= " +
                               std::to_string(static_cast<long>(lo)));
    return v.num;
  };
  if (!j.has("every")) throw std::runtime_error("flop_expand_shadow.every is required (>= 1)");
  k.every = static_cast<int>(integer("every", 1));
  if (!j.has("max_iteration")) throw std::runtime_error("flop_expand_shadow.max_iteration is required (>= 1)");
  k.max_iteration = static_cast<int>(integer("max_iteration", 1));
  if (j.has("rate")) {
    const Json& r = j.at("rate");
    if (r.type != Json::kNumber || !std::isfinite(r.num) || !(r.num > 0) || r.num > 1)
      throw std::runtime_error("flop_expand_shadow.rate must be a number in (0, 1]");
    k.rate = r.num;
  }
  if (j.has("unit")) {
    const Json& u = j.at("unit");
    if (u.type != Json::kString || (u.str != "node" && u.str != "item"))
      throw std::runtime_error("flop_expand_shadow.unit must be \"node\" (the default) or \"item\"");
    k.unit = u.str;
  }
  if (j.has("seed")) {
    const Json& s = j.at("seed");
    if (s.type != Json::kNumber || !std::isfinite(s.num) || s.num != std::floor(s.num) || s.num < 0 || s.num > 9e15)
      throw std::runtime_error("flop_expand_shadow.seed must be an integer >= 0");
    k.seed = static_cast<uint64_t>(s.num);
  }
  return k;
}

// The audit's per-record differences (te_tool eval's record_err, the same weights and units): d = (a - b) / pot.
struct ShadowDiff {
  double sw = 0, s2 = 0, max_on = 0, max_all = 0;
};
inline ShadowDiff shadow_diff(const LeafItem& it, const std::vector<int>& ids, const std::vector<float>& a0,
                              const std::vector<float>& a1, const std::vector<float>& b0, const std::vector<float>& b1) {
  const auto& H = hands();
  const size_t n = ids.size();
  ShadowDiff e;
  for (int q = 0; q < 2; ++q) {
    const float* own = it.reach[q];
    const float* opp = it.reach[1 - q];
    const std::vector<float>& a = q ? a1 : a0;
    const std::vector<float>& b = q ? b1 : b0;
    double T = 0, CS[kNumCards] = {0};
    for (size_t h = 0; h < n; ++h) {
      T += opp[h];
      CS[H.cards[ids[h]][0]] += opp[h];
      CS[H.cards[ids[h]][1]] += opp[h];
    }
    for (size_t h = 0; h < n; ++h) {
      const double d = (static_cast<double>(a[h]) - b[h]) / it.pot;
      e.max_all = std::max(e.max_all, std::fabs(d));
      if (!(own[h] > 0)) continue;
      e.max_on = std::max(e.max_on, std::fabs(d));
      const double w = own[h] * (T - CS[H.cards[ids[h]][0]] - CS[H.cards[ids[h]][1]] + opp[h]);
      e.sw += w;
      e.s2 += w * d * d;
    }
  }
  return e;
}

class TurnEndShadow {
 public:
  // teacher: the audit's leaf (nlhe_node: RiverAvgLeaf over flop_expand.net_river, every river card).
  TurnEndShadow(const FlopExpandShadowKeys& k, const std::vector<int>& hand_ids, const Tree* tree, LeafBatchFn teacher)
      : keys_(k), ids_(hand_ids), tree_(tree), teacher_(std::move(teacher)), rec_(k.path, hand_ids, 1.0, 1) {
    idx_ = std::fopen((k.path + ".idx.jsonl").c_str(), "wb");
    if (!idx_) throw std::runtime_error("flop_expand_shadow: cannot open " + k.path + ".idx.jsonl");
    diff_ = std::fopen((k.path + ".diff.jsonl").c_str(), "wb");
    if (!diff_) throw std::runtime_error("flop_expand_shadow: cannot open " + k.path + ".diff.jsonl");
  }
  ~TurnEndShadow() {
    if (idx_) std::fclose(idx_);
    if (diff_) std::fclose(diff_);
  }
  TurnEndShadow(const TurnEndShadow&) = delete;
  TurnEndShadow& operator=(const TurnEndShadow&) = delete;

  bool picked(const LeafItem& it, int t) const {
    const uint64_t bm = keys_.unit == "node" ? 0ull : card_mask(it.board);
    return te_pick_u(keys_.seed, t, it.node, bm) < keys_.rate;
  }
  // One solver leaf call, after the leaf function filled v0 / v1 (the solve's values): read only.
  void audit(const std::vector<LeafItem>& items, const std::vector<float>* v0, const std::vector<float>* v1, int t) {
    ++calls_;
    for (const LeafItem& it : items) seen_ += it.board.size() == 4;
    if (calls_ % keys_.every != 0 || t > keys_.max_iteration) return;
    std::vector<int> sel;
    for (int i = 0; i < static_cast<int>(items.size()); ++i)
      if (items[i].board.size() == 4 && picked(items[i], t)) sel.push_back(i);
    if (sel.empty()) return;
    ++audited_calls_;
    // The teacher once per turn board (first-appearance order), as A1's router calls RiverAvgLeaf.
    std::vector<std::vector<int>> boards;
    std::vector<std::vector<int>> board_cards;
    for (int i : sel) {
      size_t g = 0;
      while (g < board_cards.size() && board_cards[g] != items[i].board) ++g;
      if (g == board_cards.size()) {
        board_cards.push_back(items[i].board);
        boards.emplace_back();
      }
      boards[g].push_back(i);
    }
    std::vector<std::vector<float>> t0(items.size()), t1(items.size());
    const auto c0 = std::chrono::steady_clock::now();
    for (const std::vector<int>& g : boards) {
      std::vector<LeafItem> sub;
      for (int i : g) sub.push_back(items[i]);
      std::vector<std::vector<float>> a(g.size()), b(g.size());
      teacher_(sub, a.data(), b.data());
      for (size_t j = 0; j < g.size(); ++j) {
        t0[g[j]] = std::move(a[j]);
        t1[g[j]] = std::move(b[j]);
      }
    }
    teacher_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
    for (int i : sel) {
      if (v0[i].size() != ids_.size() || v1[i].size() != ids_.size() || t0[i].size() != ids_.size() ||
          t1[i].size() != ids_.size())
        throw std::runtime_error("flop_expand_shadow: a value vector does not match the solver's hands");
      rec_.record(items[i], ids_, t0[i], t1[i]);
      std::fprintf(idx_, "{\"r\": %ld, \"call\": %ld, \"t\": %d, \"item\": %d, \"node\": %d, \"h\": %s}\n", written_,
                   calls_, t, i, items[i].node, json_escape(tree_->history(items[i].node, {})).c_str());
      const ShadowDiff e = shadow_diff(items[i], ids_, v0[i], v1[i], t0[i], t1[i]);
      std::fprintf(diff_,
                   "{\"r\": %ld, \"call\": %ld, \"t\": %d, \"node\": %d, \"pot\": %d, \"sw\": %.17g, \"s2\": %.17g, "
                   "\"max_on\": %.17g, \"max_all\": %.17g}\n",
                   written_, calls_, t, items[i].node, items[i].pot, e.sw, e.s2, e.max_on, e.max_all);
      sw_ += e.sw;
      s2_ += e.s2;
      max_on_ = std::max(max_on_, e.max_on);
      ++written_;
    }
    rec_.flush();
    if (std::fflush(idx_) != 0 || std::fflush(diff_) != 0 || std::ferror(idx_) || std::ferror(diff_))
      throw std::runtime_error("flop_expand_shadow: a write to " + keys_.path + ".idx.jsonl / .diff.jsonl failed");
  }
  long calls() const { return calls_; }
  long audited_calls() const { return audited_calls_; }
  long written() const { return written_; }
  // The line's member: the keys, the counts, the pooled in-solve rms_w and max |d| (descriptive) and the teacher's
  // wall seconds (a timing field).
  std::string json() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  ", \"calls\": %ld, \"audited_calls\": %ld, \"turn_end_items_seen\": %ld, \"records\": %ld, "
                  "\"rms_w\": %.17g, \"max_on\": %.17g, \"teacher_s\": %.6f}",
                  calls_, audited_calls_, seen_, written_, sw_ > 0 ? std::sqrt(s2_ / sw_) : 0.0, max_on_, teacher_s_);
    char r[64];
    std::snprintf(r, sizeof(r), "%.17g", keys_.rate);
    return "{\"path\": " + json_escape(keys_.path) + ", \"every\": " + std::to_string(keys_.every) + ", \"rate\": " + r +
           ", \"unit\": " + json_escape(keys_.unit) + ", \"seed\": " + std::to_string(keys_.seed) +
           ", \"max_iteration\": " + std::to_string(keys_.max_iteration) + buf;
  }

 private:
  FlopExpandShadowKeys keys_;
  std::vector<int> ids_;
  const Tree* tree_;
  LeafBatchFn teacher_;
  LeafRecorder rec_;
  std::FILE* idx_ = nullptr;
  std::FILE* diff_ = nullptr;
  long calls_ = 0, seen_ = 0, audited_calls_ = 0, written_ = 0;
  double sw_ = 0, s2_ = 0, max_on_ = 0, teacher_s_ = 0;
};

}  // namespace nlhe
