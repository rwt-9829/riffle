// Cards, hands and the 7-card evaluator (see nlhe/SPEC.md for indexing).
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace nlhe {

constexpr int kNumCards = 52;
constexpr int kNumHands = 1326;

inline int card_rank(int c) { return c >> 2; }
inline int card_suit(int c) { return c & 3; }

inline int parse_card(const std::string& s, size_t pos = 0) {
  static const std::string ranks = "23456789TJQKA", suits = "cdhs";
  if (pos + 2 > s.size()) throw std::runtime_error("bad card text: " + s);
  auto r = ranks.find(s[pos]), u = suits.find(s[pos + 1]);
  if (r == std::string::npos || u == std::string::npos)
    throw std::runtime_error("bad card text: " + s);
  return static_cast<int>(4 * r + u);
}

inline std::vector<int> parse_cards(const std::string& s) {
  if (s.size() % 2) throw std::runtime_error("bad board text: " + s);
  std::vector<int> out;
  for (size_t i = 0; i < s.size(); i += 2) out.push_back(parse_card(s, i));
  return out;
}

inline std::string card_str(int c) {
  static const char* ranks = "23456789TJQKA";
  static const char* suits = "cdhs";
  return std::string{ranks[c >> 2], suits[c & 3]};
}

inline std::string cards_str(const std::vector<int>& cs) {
  std::string s;
  for (int c : cs) s += card_str(c);
  return s;
}

struct HandTable {
  std::array<std::array<int, 2>, kNumHands> cards;  // hand -> (lo, hi)
  std::array<std::array<int, kNumCards>, kNumCards> index;  // (a,b) -> hand
  HandTable() {
    int h = 0;
    for (auto& row : index) row.fill(-1);
    for (int i = 0; i < kNumCards; ++i)
      for (int j = i + 1; j < kNumCards; ++j) {
        cards[h] = {i, j};
        index[i][j] = index[j][i] = h;
        ++h;
      }
  }
};

inline const HandTable& hands() {
  static const HandTable t;
  return t;
}

// Returns a value where larger is stronger; equal values tie. Category in bits
// 20..23, then up to five 4-bit rank kickers.
uint32_t eval7(const int* cards, int n);

inline uint64_t card_mask(const std::vector<int>& cs) {
  uint64_t m = 0;
  for (int c : cs) m |= 1ull << c;
  return m;
}

}  // namespace nlhe
