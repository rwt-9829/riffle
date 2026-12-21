// Shared JSON config parsing for the command-line tools: deck, the TEH betting
// abstraction, the root state, per-street abstractions and user ranges.
// Semantics of every object are in nlhe/SPEC.md.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cards.h"
#include "json.h"
#include "tree.h"

namespace nlhe {

// Deck mask from "deck_ranks" (default all 13, "23456789TJQKA") x "deck_suits"
// (default "cdhs"); e.g. T24 = ranks "789TJQKA", suits "cdh".
inline uint64_t deck_from_config(const Json& cfg) {
  static const std::string ranks = "23456789TJQKA", suits = "cdhs";
  const std::string rs = cfg.get_str("deck_ranks", ranks), ss = cfg.get_str("deck_suits", suits);
  uint64_t m = 0;
  for (char r : rs)
    for (char u : ss) {
      const auto ri = ranks.find(r), ui = suits.find(u);
      if (ri == std::string::npos || ui == std::string::npos) throw std::runtime_error("bad deck spec");
      m |= 1ull << (4 * ri + ui);
    }
  return m;
}

// TEH (ReBeL App. C.2) abstraction on every street: bets 50% / 100% pot,
// raises 75% pot, all-in always available, no raise cap.
inline Abstraction teh_abstraction() {
  Abstraction a;
  for (int s = 0; s < 4; ++s) {
    a.street[s].bet_sizes = {50, 100};
    a.street[s].raise_sizes = {75};
    a.street[s].allin = true;
    a.street[s].max_raises = 1000;
    a.street[s].allin_threshold_pct = 0;
  }
  return a;
}

// Root state object: street, board, pot_start, commit[2], stack[2] and to_act
// are required; sb (50), bb (100), last_raise (bb) and num_raises (0) are optional.
inline State state_from_json(const Json& j) {
  State s;
  s.street = street_from_name(j.at("street").str);
  s.board = parse_cards(j.at("board").str);
  s.pot_start = j.at("pot_start").as_int();
  for (int p = 0; p < 2; ++p) {
    s.commit[p] = j.at("commit")[p].as_int();
    s.stack[p] = j.at("stack")[p].as_int();
  }
  s.to_act = j.at("to_act").as_int();
  s.sb = j.get_int("sb", 50);
  s.bb = j.get_int("bb", 100);
  s.last_raise = j.get_int("last_raise", s.bb);
  s.num_raises = j.get_int("num_raises", 0);
  return s;
}

// Inverse of state_from_json: every field it reads.
inline std::string state_to_json(const State& s) {
  std::ostringstream o;
  o << "{\"street\": " << json_escape(street_name(s.street)) << ", \"board\": " << json_escape(cards_str(s.board))
    << ", \"pot_start\": " << s.pot_start << ", \"commit\": [" << s.commit[0] << ", " << s.commit[1]
    << "], \"stack\": [" << s.stack[0] << ", " << s.stack[1] << "], \"to_act\": " << s.to_act << ", \"sb\": " << s.sb
    << ", \"bb\": " << s.bb << ", \"last_raise\": " << s.last_raise << ", \"num_raises\": " << s.num_raises << "}";
  return o.str();
}

// Ranges as parse_ranges reads them ([[1326], [1326]]), with enough digits to read back exactly.
inline std::string ranges_to_json(const std::array<std::vector<double>, 2>& r) {
  std::ostringstream o;
  o.precision(17);
  o << "[";
  for (int p = 0; p < 2; ++p) {
    o << (p ? ", [" : "[");
    for (size_t h = 0; h < r[p].size(); ++h) o << (h ? "," : "") << r[p][h];
    o << "]";
  }
  o << "]";
  return o.str();
}

// Abstraction object {<street name>: {bet_sizes, raise_sizes, allin (true),
// max_raises (1000), allin_threshold_pct (0)}}; streets not listed keep the
// Abstraction defaults.
inline Abstraction abstraction_from_json(const Json& j) {
  Abstraction a;
  for (int s = 0; s < 4; ++s) {
    if (!j.has(street_name(s))) continue;
    const Json& x = j.at(street_name(s));
    StreetAbstraction& sa = a.street[s];
    sa.bet_sizes.clear();
    sa.raise_sizes.clear();
    for (const Json& v : x.at("bet_sizes").arr) sa.bet_sizes.push_back(v.as_int());
    for (const Json& v : x.at("raise_sizes").arr) sa.raise_sizes.push_back(v.as_int());
    sa.allin = x.get_bool("allin", true);
    sa.max_raises = x.get_int("max_raises", 1000);
    sa.allin_max_pot_pct = x.get_int("allin_max_pot_pct", 0);
    if (sa.allin_max_pot_pct < 0) throw std::runtime_error("negative all-in pot cap");
    sa.allin_threshold_pct = x.get_int("allin_threshold_pct", 0);
  }
  return a;
}

inline std::string street_abstraction_to_json(const StreetAbstraction& sa) {
  std::ostringstream o;
  o << "{\"bet_sizes\": [";
  for (size_t i = 0; i < sa.bet_sizes.size(); ++i) o << (i ? ", " : "") << sa.bet_sizes[i];
  o << "], \"raise_sizes\": [";
  for (size_t i = 0; i < sa.raise_sizes.size(); ++i) o << (i ? ", " : "") << sa.raise_sizes[i];
  o << "], \"allin\": " << (sa.allin ? "true" : "false") << ", \"max_raises\": " << sa.max_raises
    << ", \"allin_max_pot_pct\": " << sa.allin_max_pot_pct
      << ", \"allin_threshold_pct\": " << sa.allin_threshold_pct << "}";
  return o.str();
}

// Inverse of abstraction_from_json: every street, every field it reads.
inline std::string abstraction_to_json(const Abstraction& a) {
  std::ostringstream o;
  o << "{";
  for (int s = 0; s < 4; ++s)
    o << (s ? ", " : "") << json_escape(street_name(s)) << ": " << street_abstraction_to_json(a.street[s]);
  o << "}";
  return o.str();
}

// cfg["ranges"]: the string "uniform" or [[1326 weights], [1326 weights]] in
// SPEC hand order, range index = SPEC player. Weights are finite and >= 0 and
// need not be normalized; hands that overlap the board or leave the deck are
// ignored by the solver. A missing key means uniform when default_uniform,
// else it is an error. Anything else, or Z = 0 (no board/deck-compatible pair
// of disjoint hands with positive weight for both players), throws before any
// solve.
inline std::array<std::vector<double>, 2> parse_ranges(const Json& cfg, uint64_t board_mask, uint64_t deck,
                                                       bool default_uniform) {
  std::array<std::vector<double>, 2> r;
  const std::string shape = "\"uniform\" or [[1326 weights],[1326 weights]] in SPEC hand order";
  if (!cfg.has("ranges")) {
    if (!default_uniform) throw std::runtime_error("ranges is required: " + shape);
    r[0].assign(kNumHands, 1.0);
    r[1].assign(kNumHands, 1.0);
  } else if (cfg.at("ranges").type == Json::kString) {
    if (cfg.at("ranges").str != "uniform") throw std::runtime_error("ranges: " + shape);
    r[0].assign(kNumHands, 1.0);
    r[1].assign(kNumHands, 1.0);
  } else {
    const Json& j = cfg.at("ranges");
    if (j.type != Json::kArray || j.arr.size() != 2) throw std::runtime_error("ranges: " + shape);
    for (int p = 0; p < 2; ++p) {
      const Json& x = j.arr[p];
      if (x.type != Json::kArray || x.arr.size() != static_cast<size_t>(kNumHands))
        throw std::runtime_error("ranges: " + shape);
      r[p].resize(kNumHands);
      for (int h = 0; h < kNumHands; ++h) {
        const Json& v = x.arr[h];
        if (v.type != Json::kNumber || !std::isfinite(v.num) || v.num < 0)
          throw std::runtime_error("ranges[" + std::to_string(p) + "][" + std::to_string(h) +
                                   "] must be a finite weight >= 0");
        r[p][h] = v.num;
      }
    }
  }
  // Z > 0 check, exact on the positive-weight supports: pairs (h0, h1) of
  // compatible hands minus the pairs that share a card.
  long n[2] = {0, 0}, same = 0;
  std::array<std::array<long, kNumCards>, 2> by_card{};
  for (int h = 0; h < kNumHands; ++h) {
    const auto& hc = hands().cards[h];
    const uint64_t hm = 1ull << hc[0] | 1ull << hc[1];
    if ((hm & deck) != hm || (hm & board_mask)) continue;
    bool pos[2];
    for (int p = 0; p < 2; ++p) {
      pos[p] = r[p][h] > 0;
      if (!pos[p]) continue;
      ++n[p];
      ++by_card[p][hc[0]];
      ++by_card[p][hc[1]];
    }
    same += pos[0] && pos[1];
  }
  for (int p = 0; p < 2; ++p)
    if (n[p] == 0)
      throw std::runtime_error("ranges[" + std::to_string(p) +
                               "] has no weight on hands compatible with the board/deck");
  long conflicts = -same;  // a hand held by both is counted once per card below
  for (int c = 0; c < kNumCards; ++c) conflicts += by_card[0][c] * by_card[1][c];
  if (n[0] * n[1] - conflicts <= 0)
    throw std::runtime_error("ranges: Z = 0 (no pair of disjoint compatible hands has positive weight for both players)");
  return r;
}

}  // namespace nlhe
