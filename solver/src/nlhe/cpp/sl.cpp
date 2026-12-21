#include "sl.h"

#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "build_info.h"
#include "cards.h"
#include "cli.h"
#include "config.h"
#include "dl.h"
#include "json.h"
#include "product.h"
#include "query_contract.h"

namespace nlhe {

namespace {

std::string strip_ext(const std::string& path) {
  for (const char* ext : {".json", ".bin"}) {
    const std::string e = ext;
    if (path.size() > e.size() && path.compare(path.size() - e.size(), e.size(), e) == 0)
      return path.substr(0, path.size() - e.size());
  }
  return path;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string join_history(const std::string& prefix, const std::string& h) {
  if (prefix.empty()) return h;
  if (h.empty()) return prefix;
  return prefix + " " + h;
}

std::vector<std::string> split_tokens(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream in(s);
  std::string tok;
  while (in >> tok) out.push_back(tok);
  return out;
}

}  // namespace

double process_cpu_s() {
#ifdef _WIN32
  FILETIME created, exited, kernel, user;
  if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) return 0;
  auto ticks = [](FILETIME t) { return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
  return 1e-7 * (ticks(kernel) + ticks(user));
#else
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return u.ru_utime.tv_sec + u.ru_stime.tv_sec + 1e-6 * (u.ru_utime.tv_usec + u.ru_stime.tv_usec);
#endif
}

const ExchangeProfile::Entry* ExchangeProfile::entry(const std::string& key) const {
  auto it = nodes.find(key);
  return it == nodes.end() ? nullptr : &it->second;
}

const float* ExchangeProfile::table(const std::string& key) const {
  const Entry* e = entry(key);
  return e ? data.data() + e->offset : nullptr;
}

const float* ExchangeProfile::raw_table(const std::string& key) const {
  const Entry* e = entry(key);
  return e ? (raw.empty() ? data : raw).data() + e->offset : nullptr;
}

ExchangeProfile read_exchange_profile(const std::string& path) {
  const std::string base = strip_ext(path);
  std::ifstream js(base + ".json");
  if (!js) throw std::runtime_error("cannot read profile " + base + ".json");
  std::stringstream buf;
  buf << js.rdbuf();
  const Json meta = Json::parse(buf.str());
  if (meta.get_int("version", 0) != 1) throw std::runtime_error("profile " + base + ": expected exchange version 1");
  ExchangeProfile p;
  p.root = state_from_json(meta.at("root"));
  if (meta.has("scope")) {  // when present, "current_street" (a non-string would read as "", a full profile)
    const Json& sc = meta.at("scope");
    if (sc.type != Json::kString || sc.str != "current_street")
      throw std::runtime_error("profile " + base + ": unknown scope " +
                               (sc.type == Json::kString ? "\"" + sc.str + "\"" : std::string("(not a string)")));
    p.scope = sc.str;
  }
  if (meta.has("query_scope"))
    p.query_scope = query_scope_object(parse_query_scope(meta.at("query_scope"), "profile " + base + ": query_scope"));
  p.abs = abstraction_from_json(meta.at("abstraction"));
  const Json& r = meta.at("ranges");
  p.ranges_json = r;
  for (int q = 0; q < 2; ++q) {
    if (r[q].arr.size() != static_cast<size_t>(kNumHands)) throw std::runtime_error("profile ranges: expected 1326");
    for (const Json& x : r[q].arr) {
      if (x.type != Json::kNumber || !std::isfinite(x.num) || x.num < 0)
        throw std::runtime_error("profile " + base + ": range weights must be finite and >= 0");
      p.ranges[q].push_back(x.num);
    }
  }
  std::ifstream bin(base + ".bin", std::ios::binary | std::ios::ate);
  if (!bin) throw std::runtime_error("cannot read profile " + base + ".bin");
  const std::streamsize bytes = bin.tellg();
  if (bytes < 0 || bytes % 4) throw std::runtime_error("profile " + base + ".bin: invalid binary size");
  p.data.resize(static_cast<size_t>(bytes) / 4);
  bin.seekg(0);
  if (!bin.read(reinterpret_cast<char*>(p.data.data()), bytes))
    throw std::runtime_error("cannot read profile " + base + ".bin");
  for (const Json& n : meta.at("nodes").arr) {
    ExchangeProfile::Entry e;
    const Json& player = n.at("player");
    if (player.type != Json::kNumber || !(player.num == 0 || player.num == 1))
      throw std::runtime_error("profile " + base + ": invalid player");
    e.player = player.as_int();
    for (const Json& a : n.at("actions").arr) e.actions.push_back(a.str);
    // Validate before the unsigned conversion and use subtraction so a
    // malformed offset cannot wrap around the end-of-file check.
    const Json& offset = n.at("offset");
    if (offset.type != Json::kNumber || !(offset.num >= 0 && offset.num <= p.data.size()) ||
        offset.num != std::floor(offset.num))
      throw std::runtime_error("profile " + base + ": invalid offset at " + n.at("key").str);
    e.offset = static_cast<size_t>(offset.num);
    if (e.actions.size() > (p.data.size() - e.offset) / kNumHands)
      throw std::runtime_error("profile " + base + ": offset beyond the binary at " + n.at("key").str);
    if (!p.nodes.emplace(n.at("key").str, std::move(e)).second)
      throw std::runtime_error("profile " + base + ": duplicate key " + n.at("key").str);
  }
  // The played strategy is the normalized row (review 15 item 7): a row of finite, non-negative probabilities whose
  // sum is off 1 by more than float32 normalization rounding (kSlRowSumTol) but at most kSlRowRenormTol is divided
  // by its sum in double; every other row stays bit for bit (rows off by more are refused where they are used).
  for (const auto& [key, e] : p.nodes) {
    const size_t A = e.actions.size();
    for (int h = 0; h < kNumHands; ++h) {
      double sum = 0;
      bool ok = true;
      for (size_t a = 0; a < A; ++a) {
        const float x = p.data[e.offset + a * kNumHands + h];
        ok = ok && std::isfinite(x) && x >= 0;
        sum += x;
      }
      const double dev = std::fabs(sum - 1);
      if (!ok || dev <= kSlRowSumTol || dev > kSlRowRenormTol) continue;
      if (p.raw.empty()) p.raw = p.data;
      for (size_t a = 0; a < A; ++a) {
        float& x = p.data[e.offset + a * kNumHands + h];
        x = static_cast<float>(static_cast<double>(x) / sum);
      }
      ++p.rows_renormalized;
      p.max_renormalized_dev = std::max(p.max_renormalized_dev, dev);
    }
  }
  return p;
}

std::string profile_key(const Tree& t, int node, const std::vector<int>& dealt, const std::string& prefix) {
  std::vector<int> board = t.root().board;
  board.insert(board.end(), dealt.begin(), dealt.end());
  return cards_str(board) + "|" + join_history(prefix, t.history(node, dealt));
}

std::vector<int> lock_nodes(const Tree& t, int player, int subtree) {
  std::vector<char> in(t.nodes().size(), 0);
  std::vector<int> stack = {subtree};
  while (!stack.empty()) {
    const int i = stack.back();
    stack.pop_back();
    const Node& nd = t.node(i);
    if (nd.type != NodeType::kDecision || nd.chance_depth != 0) continue;
    in[i] = 1;
    for (int a = 0; a < nd.num_children; ++a) stack.push_back(nd.first_child + a);
  }
  std::vector<int> out;
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i)
    if (in[i] && t.node(i).player == player) out.push_back(i);
  return out;
}

namespace {

// Streaming SHA-256 (FIPS 180-4): update() any number of times, then hex().
class Sha256 {
 public:
  void update(const char* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      buf_[len_++] = static_cast<unsigned char>(p[i]);
      if (len_ == 64) {
        block(buf_);
        len_ = 0;
      }
    }
    bits_ += static_cast<uint64_t>(n) * 8;
  }
  std::string hex() {
    const uint64_t bits = bits_;
    const char pad = static_cast<char>(0x80), zero = 0;
    update(&pad, 1);
    while (len_ != 56) update(&zero, 1);
    for (int i = 7; i >= 0; --i) {
      const char b = static_cast<char>(bits >> (8 * i) & 0xff);
      update(&b, 1);
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
    return std::string(out, 64);
  }

 private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const unsigned char* m) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = static_cast<uint32_t>(m[4 * i]) << 24 | static_cast<uint32_t>(m[4 * i + 1]) << 16 |
             static_cast<uint32_t>(m[4 * i + 2]) << 8 | static_cast<uint32_t>(m[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h_[0] += a, h_[1] += b, h_[2] += c, h_[3] += d, h_[4] += e, h_[5] += f, h_[6] += g, h_[7] += h;
  }
  uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  unsigned char buf_[64];
  size_t len_ = 0;
  uint64_t bits_ = 0;
};

}  // namespace

std::string sha256_hex(const std::string& bytes) {
  Sha256 s;
  s.update(bytes.data(), bytes.size());
  return s.hex();
}

std::string sha256_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path + " for sha256");
  Sha256 s;
  std::vector<char> buf(1 << 20);
  while (in) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    s.update(buf.data(), static_cast<size_t>(in.gcount()));
  }
  return s.hex();
}

uint64_t fnv_floats(uint64_t h, const float* x, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t b;
    std::memcpy(&b, x + i, sizeof(b));
    h = (h ^ b) * 1099511628211ull;
  }
  return h;
}

namespace {

// The profile's table at tree node i (dealt cards), checked against the node's player and actions: as played
// (default) or as written (raw: for the digest that ties a profile to its product run).
const float* checked_table(const Tree& t, int i, const std::vector<int>& dealt, const ExchangeProfile& prof,
                           const std::string& prefix, bool raw = false) {
  const std::string key = profile_key(t, i, dealt, prefix);
  const ExchangeProfile::Entry* e = prof.entry(key);
  if (!e) throw std::runtime_error("profile has no node \"" + key + "\"");
  const Node& nd = t.node(i);
  bool ok = e->player == nd.player && static_cast<int>(e->actions.size()) == nd.num_children;
  for (int a = 0; ok && a < nd.num_children; ++a) ok = e->actions[a] == t.node(nd.first_child + a).token;
  if (!ok) throw std::runtime_error("profile node \"" + key + "\": player or actions differ from the tree");
  return (raw && !prof.raw.empty() ? prof.raw : prof.data).data() + e->offset;
}

// Throws unless `tab` ([A][1326]) is a strategy on every hand of `hands` that holds no card of `dead`: each
// probability finite and >= 0, each row sum within kSlRowSumTol of 1 (float32 normalization rounding; rows off by
// up to kSlRowRenormTol are renormalized by read_exchange_profile).
void check_strategy_rows(const float* tab, int A, const std::vector<int>& hands_in, uint64_t dead,
                         const std::string& where) {
  for (int h : hands_in) {
    const auto& hc = hands().cards[h];
    if ((dead >> hc[0] & 1) || (dead >> hc[1] & 1)) continue;
    double sum = 0;
    for (int a = 0; a < A; ++a) {
      const float x = tab[static_cast<size_t>(a) * kNumHands + h];
      if (!std::isfinite(x) || x < 0)
        throw std::runtime_error("profile node \"" + where + "\": probability " + std::to_string(x) + " of hand " +
                                 std::to_string(h) + " is not a probability");
      sum += x;
    }
    if (std::fabs(sum - 1) > kSlRowSumTol)
      throw std::runtime_error("profile node \"" + where + "\": row of hand " + std::to_string(h) + " sums to " +
                               std::to_string(sum));
  }
}

// The largest |row sum - 1| (in double) over a profile's accepted rows as played: finite, >= 0 and within
// kSlRowSumTol of 1. Hands the key's board blocks and all-zero rows are skipped (never played); a row off by more is
// refused wherever it is used on a hand the solver holds (check_strategy_rows), so it never enters a value.
double profile_row_dev(const ExchangeProfile& p) {
  double worst = 0;
  for (const auto& [key, e] : p.nodes) {
    const size_t bar = key.find('|');
    const uint64_t board = bar == std::string::npos || bar == 0 ? 0 : card_mask(parse_cards(key.substr(0, bar)));
    const size_t A = e.actions.size();
    for (int h = 0; h < kNumHands; ++h) {
      const auto& hc = hands().cards[h];
      if ((board >> hc[0] & 1) || (board >> hc[1] & 1)) continue;
      double sum = 0;
      bool ok = true;
      for (size_t a = 0; a < A; ++a) {
        const float x = p.data[e.offset + a * kNumHands + h];
        ok = ok && std::isfinite(x) && x >= 0;
        sum += x;
      }
      const double dev = std::fabs(sum - 1);
      if (ok && sum != 0 && dev <= kSlRowSumTol) worst = std::max(worst, dev);
    }
  }
  return worst;
}

// The most decisions of one player on a root-to-leaf path of t (either player) and the largest pot at a node of t.
void row_bound_inputs(const Tree& t, int* depth, double* pot) {
  struct Item {
    int node, count[2];
  };
  std::vector<Item> stack = {{0, {0, 0}}};
  *depth = 0;
  *pot = 0;
  while (!stack.empty()) {
    Item it = stack.back();
    stack.pop_back();
    const Node& nd = t.node(it.node);
    *pot = std::max(*pot, static_cast<double>(nd.pot));
    if (nd.type == NodeType::kDecision) ++it.count[nd.player];
    *depth = std::max(*depth, std::max(it.count[0], it.count[1]));
    for (int a = 0; a < nd.num_children; ++a) stack.push_back({nd.first_child + a, {it.count[0], it.count[1]}});
  }
}

}  // namespace

LockReport lock_from_profile(Solver& s, const Tree& t, const ExchangeProfile& prof, const std::vector<int>& nodes,
                             int player, const std::string& prefix) {
  LockReport r;
  r.player = player;
  r.nodes = static_cast<int>(nodes.size());
  r.supplied_digest = r.lock_digest = kFnvBasis;
  r.identical = true;
  for (int i : nodes) {
    if (t.node(i).player != player) throw std::runtime_error("lock_from_profile: node of the other player");
    const float* lam = checked_table(t, i, {}, prof, prefix);
    check_strategy_rows(lam, t.node(i).num_children, s.hand_ids(), 0, profile_key(t, i, {}, prefix));
    s.set_lock(i, lam);
  }
  for (int i : nodes) {
    const float* lam = checked_table(t, i, {}, prof, prefix);
    const size_t n = static_cast<size_t>(t.node(i).num_children) * kNumHands;
    const std::vector<float> avg = s.average_strategy(i, {});
    r.supplied_digest = fnv_floats(r.supplied_digest, lam, n);
    r.lock_digest = fnv_floats(r.lock_digest, avg.data(), avg.size());
    r.identical = r.identical && avg.size() == n && std::memcmp(avg.data(), lam, n * sizeof(float)) == 0;
  }
  return r;
}

uint64_t profile_street_digest(const Tree& t, const ExchangeProfile& prof, const std::string& prefix) {
  uint64_t h = kFnvBasis;
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i) {
    const Node& nd = t.node(i);
    if (nd.type != NodeType::kDecision || nd.chance_depth != 0) continue;
    h = fnv_floats(h, checked_table(t, i, {}, prof, prefix, true), static_cast<size_t>(nd.num_children) * kNumHands);
  }
  return h;
}

void import_profile(Solver& s, const Tree& t, const ExchangeProfile& prof, const std::string& prefix, uint64_t deck) {
  if (prof.scope == "current_street")
    throw std::runtime_error("import_profile: the profile holds the current street only (export_street_only); it "
                             "can be lambda, not a completion or a reference");
  std::vector<int> cand;
  const uint64_t bm = card_mask(t.root().board);
  for (int c = 0; c < kNumCards; ++c)
    if ((deck >> c & 1) && !(bm >> c & 1)) cand.push_back(c);
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i) {
    const Node& nd = t.node(i);
    if (nd.type != NodeType::kDecision) continue;
    std::vector<std::vector<int>> deals;
    if (nd.chance_depth == 0) deals.push_back({});
    else if (nd.chance_depth == 1)
      for (int c : cand) deals.push_back({c});
    else
      for (int c1 : cand)
        for (int c2 : cand)
          if (c1 != c2) deals.push_back({c1, c2});
    for (const auto& dealt : deals) {
      const float* tab = checked_table(t, i, dealt, prof, prefix);
      check_strategy_rows(tab, nd.num_children, s.hand_ids(), card_mask(dealt),
                          profile_key(t, i, dealt, prefix));
      s.set_average_strategy(i, dealt, tab);
    }
  }
}

ProfileNode profile_node(const ExchangeProfile& prof, const std::array<std::vector<double>, 2>& ranges,
                         const std::string& history) {
  Tree t(prof.root, prof.abs);
  ProfileNode out;
  out.ranges = ranges;
  std::vector<int> dealt;
  int node = 0;
  for (const std::string& tok : split_tokens(history)) {
    const Node& nd = t.node(node);
    if (tok[0] == '/') {
      if (nd.type != NodeType::kChance) throw std::runtime_error("profile_node: chance token " + tok + " at a non-chance node");
      for (int c : parse_cards(tok.substr(1))) dealt.push_back(c);
      node = nd.first_child;
      continue;
    }
    if (nd.type != NodeType::kDecision) throw std::runtime_error("profile_node: action " + tok + " at a non-decision node");
    int a = 0;
    while (a < nd.num_children && t.node(nd.first_child + a).token != tok) ++a;
    if (a == nd.num_children) throw std::runtime_error("profile_node: no action " + tok + " at \"" + t.history(node, dealt) + "\"");
    const float* tab = checked_table(t, node, dealt, prof, "");
    std::vector<int> held;
    const uint64_t dead = card_mask(t.root().board) | card_mask(dealt);
    for (int h = 0; h < kNumHands; ++h)
      if (out.ranges[nd.player][h] > 0) held.push_back(h);
    check_strategy_rows(tab, nd.num_children, held, dead, profile_key(t, node, dealt, ""));
    // Only hands of nonzero weight are multiplied: a zero stays 0 whatever its (unvalidated) row holds.
    for (int h = 0; h < kNumHands; ++h)
      if (out.ranges[nd.player][h] != 0) out.ranges[nd.player][h] *= tab[static_cast<size_t>(a) * kNumHands + h];
    node = nd.first_child + a;
  }
  if (t.node(node).type != NodeType::kDecision) throw std::runtime_error("profile_node: \"" + history + "\" is not a decision node");
  out.state = t.state_at(node, dealt);
  const uint64_t dm = card_mask(dealt);
  for (int h = 0; h < kNumHands; ++h) {
    const auto& hc = hands().cards[h];
    if ((dm >> hc[0] & 1) || (dm >> hc[1] & 1)) out.ranges[0][h] = out.ranges[1][h] = 0;
  }
  out.prefix = t.history(node, dealt);
  return out;
}

// The mass by the formula of Solver::compat_mass, whose subtractions can leave a rounding residue where no pair counts
// (review 2026-09-30 item 10), so the pairs are also counted, by the same inclusion-exclusion: r0's hand h paired with
// itself is subtracted twice, once per card, hence + 1 when r1[h] != 0.
double pair_mass_1326(const std::vector<double>& r0, const std::vector<double>& r1, long* num_pairs) {
  double tot = 0, cs[kNumCards] = {0};
  long n1 = 0, c1[kNumCards] = {0};
  for (int h = 0; h < kNumHands; ++h) {
    if (r1[h] == 0) continue;
    const auto& hc = hands().cards[h];
    tot += r1[h];
    cs[hc[0]] += r1[h];
    cs[hc[1]] += r1[h];
    ++n1;
    ++c1[hc[0]];
    ++c1[hc[1]];
  }
  double z = 0;
  long pairs = 0;
  for (int h = 0; h < kNumHands; ++h) {
    if (r0[h] == 0) continue;
    const auto& hc = hands().cards[h];
    const long count = n1 - c1[hc[0]] - c1[hc[1]] + (r1[h] != 0);
    pairs += count;
    if (!count) continue;
    double mass = tot - cs[hc[0]] - cs[hc[1]] + r1[h];
    if (mass <= 1.e-6 * tot) {
      // These diagnostic reaches are doubles, including earlier action
      // probabilities. Re-sum just the compatible terms in a near-zero row.
      mass = 0;
      for (int j = 0; j < kNumHands; ++j) {
        const auto& oc = hands().cards[j];
        if (hc[0] != oc[0] && hc[0] != oc[1] && hc[1] != oc[0] && hc[1] != oc[1]) mass += r1[j];
      }
    }
    z += r0[h] * mass;
  }
  if (num_pairs) *num_pairs = pairs;
  return pairs > 0 ? z : 0.0;
}

StreetReach street_reach(const Tree& t, const ExchangeProfile& prof, const std::string& prefix,
                         const std::array<std::vector<double>, 2>& ranges, uint64_t deck) {
  const uint64_t bm = card_mask(t.root().board);
  std::array<std::vector<double>, 2> root;
  for (int q = 0; q < 2; ++q) {
    if (ranges[q].size() != static_cast<size_t>(kNumHands)) throw std::runtime_error("street_reach: expected 1326 weights");
    root[q].assign(kNumHands, 0.0);
    for (int h = 0; h < kNumHands; ++h) {
      const auto& hc = hands().cards[h];
      const uint64_t m = (1ull << hc[0]) | (1ull << hc[1]);
      if ((m & bm) || (m & ~deck)) continue;
      root[q][h] = ranges[q][h];
    }
  }
  // Breadth-first from the root, expanding decision nodes only (a chance node ends the street); then node order.
  std::vector<int> order = {0};
  std::array<std::vector<std::vector<double>>, 2> reach;
  reach[0].push_back(root[0]);
  reach[1].push_back(root[1]);
  for (size_t k = 0; k < order.size(); ++k) {
    const Node& nd = t.node(order[k]);
    if (nd.type != NodeType::kDecision) continue;
    const int q = nd.player;
    const float* tab = checked_table(t, order[k], {}, prof, prefix);
    std::vector<int> held;
    for (int h = 0; h < kNumHands; ++h)
      if (reach[q][k][h] > 0) held.push_back(h);
    check_strategy_rows(tab, nd.num_children, held, bm, profile_key(t, order[k], {}, prefix));
    for (int a = 0; a < nd.num_children; ++a) {
      std::array<std::vector<double>, 2> r = {reach[0][k], reach[1][k]};
      // Only reached hands are multiplied: an unreached, board-blocked or out-of-deck hand stays 0 whatever its
      // (unvalidated) row holds (review 2026-09-30 item 4).
      for (int h = 0; h < kNumHands; ++h)
        if (r[q][h] != 0) r[q][h] *= tab[static_cast<size_t>(a) * kNumHands + h];
      order.push_back(nd.first_child + a);
      reach[0].push_back(std::move(r[0]));
      reach[1].push_back(std::move(r[1]));
    }
  }
  std::vector<size_t> perm(order.size());
  for (size_t k = 0; k < perm.size(); ++k) perm[k] = k;
  std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return order[a] < order[b]; });
  StreetReach sr;
  sr.index.assign(t.nodes().size(), -1);
  const double w0 = pair_mass_1326(root[0], root[1]);
  if (!(w0 > 0)) throw std::runtime_error("street_reach: no compatible pair of hands with positive weight");
  double m0[2] = {0, 0};
  for (int q = 0; q < 2; ++q)
    for (double x : root[q]) m0[q] += x;
  for (size_t k : perm) {
    sr.index[order[k]] = static_cast<int>(sr.nodes.size());
    sr.nodes.push_back(order[k]);
    sr.joint.push_back(pair_mass_1326(reach[0][k], reach[1][k]) / w0);
    for (int q = 0; q < 2; ++q) {
      double m = 0;
      for (double x : reach[q][k]) m += x;
      sr.marginal[q].push_back(m / m0[q]);
      sr.reach[q].push_back(std::move(reach[q][k]));
    }
  }
  return sr;
}

bool same_on_valid(const std::array<std::vector<double>, 2>& a, const std::array<std::vector<double>, 2>& b,
                   uint64_t board_mask, uint64_t deck) {
  for (int h = 0; h < kNumHands; ++h) {
    const auto& hc = hands().cards[h];
    const uint64_t m = (1ull << hc[0]) | (1ull << hc[1]);
    if ((m & board_mask) || (m & ~deck)) {
      if (b[0][h] != 0 || b[1][h] != 0) return false;  // b (the cell) is 0 on invalid hands
      continue;
    }
    if (a[0][h] != b[0][h] || a[1][h] != b[1][h]) return false;
  }
  return true;
}

std::vector<NextStreetCell> next_street_cells(const Tree& t, const ExchangeProfile& prof,
                                              const std::array<std::vector<double>, 2>& ranges, uint64_t deck,
                                              bool keep_ranges) {
  if (t.root().street == kRiver) throw std::runtime_error("next_street: a river root has no next street");
  const StreetReach sr = street_reach(t, prof, "", ranges, deck);
  const uint64_t bm = card_mask(t.root().board);
  std::vector<int> cards;
  for (int c = 0; c < kNumCards; ++c)
    if ((deck >> c & 1) && !(bm >> c & 1)) cards.push_back(c);
  std::vector<NextStreetCell> out;
  for (size_t k = 0; k < sr.nodes.size(); ++k) {
    const int n = sr.nodes[k];
    const Node& nd = t.node(n);
    if (nd.type != NodeType::kChance) continue;
    const std::string hist = t.history(n, {});
    const bool decision = t.node(nd.first_child).type == NodeType::kDecision;
    for (int c : cards) {
      NextStreetCell cell;
      cell.chance_node = n;
      cell.card = c;
      cell.history = hist;
      cell.node = t.history(nd.first_child, {c});  // "<history> /<card>": an nlhe_sl `node` value
      cell.decision = decision;
      // profile_node's ranges at the node: the street reach (only reached hands multiplied, root board and
      // out-of-deck hands 0), then the hands holding the dealt card set to 0.
      std::array<std::vector<double>, 2> r = {sr.reach[0][k], sr.reach[1][k]};
      for (int h = 0; h < kNumHands; ++h) {
        const auto& hc = hands().cards[h];
        if (hc[0] == c || hc[1] == c) r[0][h] = r[1][h] = 0;
      }
      for (int q = 0; q < 2; ++q)
        for (double x : r[q]) cell.mass[q] += x;
      cell.pair_mass = pair_mass_1326(r[0], r[1], &cell.pairs);
      if (decision) cell.state = t.state_at(nd.first_child, {c});
      if (keep_ranges) cell.ranges = std::move(r);
      out.push_back(std::move(cell));
    }
  }
  return out;
}

namespace {

// The reach split of lock A (SLReachSplit) in `s`, the A-locked restricted solve at its last checkpoint. Leaves s
// with A's lock only, as it found it.
SLReachSplit reach_split(Solver& s, const Tree& t, const ExchangeProfile& lambda, const std::string& prefix,
                         uint64_t deck, int A, const std::vector<double>& thresholds) {
  const int B = 1 - A;
  SLReachSplit out;
  out.computed = true;
  out.iteration = s.iteration();
  out.low_gain.assign(thresholds.size(), 0.0);
  std::vector<std::vector<float>> cv;
  out.br = s.br_value_children(B, &cv);
  // The solver's own root ranges (float weights, hands outside the solver 0): the weights and normalizer Z of br.
  const StreetReach sr = street_reach(t, lambda, prefix, s.node_ranges(0, {}), deck);
  const double z = pair_mass_1326(sr.reach[0][0], sr.reach[1][0]);
  const std::vector<int>& ids = s.hand_ids();
  const int n = s.num_hands();
  for (size_t k = 0; k < sr.nodes.size(); ++k) {
    const int i = sr.nodes[k];
    const Node& nd = t.node(i);
    if (nd.type != NodeType::kDecision || nd.player != B || cv[i].empty()) continue;
    const float* lam = checked_table(t, i, {}, lambda, prefix);
    const std::vector<float>& c = cv[i];
    for (int h = 0; h < n; ++h) {
      const double w = sr.reach[B][k][ids[h]];
      if (w <= 0) continue;
      int best = 0;
      float v = c[h];
      double mix = 0;
      for (int a = 0; a < nd.num_children; ++a) {
        const float x = c[static_cast<size_t>(a) * n + h];
        if (x > v) v = x, best = a;
        mix += static_cast<double>(lam[static_cast<size_t>(a) * kNumHands + ids[h]]) * x;
      }
      const double term = w * (static_cast<double>(v) - mix) / z;
      out.gain += term;
      const double rho = sr.joint[sr.index[nd.first_child + best]];
      for (size_t j = 0; j < thresholds.size(); ++j)
        if (rho < thresholds[j]) out.low_gain[j] += term;
    }
  }
  // The baseline V_B(x_A, lambda_B o beta): B's street held at lambda_B as well, B best-responding below.
  lock_from_profile(s, t, lambda, lock_nodes(t, B), B, prefix);
  out.baseline = s.br_value(B);
  s.clear_locks();
  lock_from_profile(s, t, lambda, lock_nodes(t, A), A, prefix);
  return out;
}

}  // namespace

NodeSample sample_internal_nodes(const Tree& t, const StreetReach& sr, const std::string& prefix,
                                 const std::string& seed, int k, double epsilon) {
  if (k < 0 || !(epsilon >= 0) || !std::isfinite(epsilon))
    throw std::runtime_error("sample_internal_nodes: k >= 0 and a finite epsilon >= 0 are required");
  NodeSample out;
  std::vector<SampledNode> el;
  for (size_t j = 0; j < sr.nodes.size(); ++j) {
    const int i = sr.nodes[j];
    const Node& nd = t.node(i);
    if (i == 0 || nd.type != NodeType::kDecision) continue;
    ++out.candidates;
    if (!(sr.marginal[0][j] > epsilon && sr.marginal[1][j] > epsilon && sr.joint[j] > 0)) continue;
    SampledNode x;
    x.node = i;
    x.history = t.history(i, {});
    x.joint = sr.joint[j];
    x.marginal[0] = sr.marginal[0][j];
    x.marginal[1] = sr.marginal[1][j];
    x.pot = nd.pot;
    const std::string h = sha256_hex(seed + "|" + profile_key(t, i, {}, prefix));
    x.u = (static_cast<double>(std::stoull(h.substr(0, 16), nullptr, 16)) + 0.5) / 18446744073709551616.0;
    x.key = std::log(x.u) / x.joint;
    el.push_back(x);
  }
  out.eligible = static_cast<int>(el.size());
  std::sort(el.begin(), el.end(), [](const SampledNode& a, const SampledNode& b) {
    return a.key > b.key || (a.key == b.key && a.node < b.node);
  });
  if (el.size() > static_cast<size_t>(k)) el.resize(k);
  out.nodes = std::move(el);
  return out;
}

std::map<int, std::vector<float>> read_dl_strategy_dump(const std::string& path, int iterations) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  for (;;) {
    int32_t head[2];
    if (!in.read(reinterpret_cast<char*>(head), sizeof(head))) break;
    if (head[1] < 0 || head[1] > (1 << 20)) throw std::runtime_error(path + ": malformed record header");
    std::map<int, std::vector<float>> rec;
    bool complete = true;
    for (int k = 0; k < head[1]; ++k) {
      int32_t h[2];
      if (!in.read(reinterpret_cast<char*>(h), sizeof(h))) {
        complete = false;
        break;
      }
      if (h[0] < 0 || h[1] < 1 || h[1] > 64) throw std::runtime_error(path + ": malformed node header");
      const size_t n = static_cast<size_t>(h[1]) * kNumHands;
      std::vector<float> avg(n), sums(n);
      if (!in.read(reinterpret_cast<char*>(avg.data()), static_cast<std::streamsize>(n * sizeof(float))) ||
          !in.read(reinterpret_cast<char*>(sums.data()), static_cast<std::streamsize>(n * sizeof(float)))) {
        complete = false;
        break;
      }
      if (!rec.emplace(h[0], std::move(avg)).second) throw std::runtime_error(path + ": duplicate node in a record");
    }
    if (!complete) break;  // a truncated last record
    if (head[0] == iterations) return rec;
  }
  throw std::runtime_error(path + ": no complete strategy record at " + std::to_string(iterations) + " iterations");
}

void write_street_profile(const std::string& path, const Tree& t, const std::array<std::vector<double>, 2>& ranges,
                          const std::map<int, std::vector<float>>& tables) {
  std::ostringstream js;
  js << "{\"version\": 1, \"root\": " << state_to_json(t.root()) << ", \"ranges\": " << ranges_to_json(ranges)
     << ", \"abstraction\": " << abstraction_to_json(t.abstraction()) << ", \"nodes\": [";
  std::string data;
  size_t offset = 0;
  bool first = true;
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i) {
    const Node& nd = t.node(i);
    if (nd.type != NodeType::kDecision || nd.chance_depth != 0) continue;
    const auto it = tables.find(i);
    const size_t n = static_cast<size_t>(nd.num_children) * kNumHands;
    if (it == tables.end() || it->second.size() != n)
      throw std::runtime_error("write_street_profile: node " + std::to_string(i) + " missing or of another size");
    data.append(reinterpret_cast<const char*>(it->second.data()), n * sizeof(float));
    js << (first ? "" : ", ") << "{\"key\": " << json_escape(profile_key(t, i, {}, "")) << ", \"player\": "
       << int(nd.player) << ", \"actions\": [";
    for (int a = 0; a < nd.num_children; ++a) js << (a ? ", " : "") << json_escape(t.node(nd.first_child + a).token);
    js << "], \"offset\": " << offset << "}";
    offset += n;
    first = false;
  }
  js << "]}\n";
  std::ofstream bin(path + ".bin", std::ios::binary), jf(path + ".json");
  bin.write(data.data(), static_cast<std::streamsize>(data.size()));
  jf << js.str();
  if (!bin || !jf) throw std::runtime_error("write_street_profile: cannot write " + path + ".json / .bin");
}

SLResult sl_evaluate(const Tree& t, const std::array<std::vector<double>, 2>& ranges, uint64_t deck,
                     const ExchangeProfile& lambda, const std::string& prefix,
                     const std::vector<std::pair<std::string, const ExchangeProfile*>>& completions,
                     const SLOptions& opt) {
  SLResult R;
  R.river = t.root().street == kRiver;
  R.pot = t.node(0).pot;
  R.pot_start = t.root().pot_start;
  R.street_digest = profile_street_digest(t, lambda, prefix);
  R.reach_split_thresholds = opt.reach_split_thresholds;
  // A current-street profile has no later-street tables: refuse it as a completion or reference before any solve
  // (import_profile refuses it too, but only after the locks' solves have run).
  for (const auto& [name, prof] : completions)
    if (prof->scope == "current_street")
      throw std::runtime_error("sl_evaluate: completion " + name + " holds the current street only "
                               "(export_street_only); it can be lambda, not a completion");
  if (opt.reference_profile && opt.reference_profile->scope == "current_street")
    throw std::runtime_error("sl_evaluate: reference_profile holds the current street only (export_street_only); it "
                             "can be lambda, not a reference");
  const double P = R.pot;
  SolverParams prm = opt.params;
  prm.deck = deck;
  auto log = [&](const std::string& s) { if (opt.log) opt.log(s); };
  auto stop_requested = [&] {
    if (!R.stopped_by_file && !opt.stop_file.empty()) {
      // The non-throwing overload: a stat error (EACCES, EIO, ...) counts as present, so a long lock ends here
      // with its witnesses instead of throwing them away.
      std::error_code ec;
      const bool present = std::filesystem::exists(opt.stop_file, ec);
      if (ec) {
        R.stopped_by_file = true;
        log("stop file " + opt.stop_file + " cannot be checked (" + ec.message() +
            "): counted as present, ending at this checkpoint");
      } else if (present) {
        R.stopped_by_file = true;
        log("stop file " + opt.stop_file + " present: ending at this checkpoint");
      }
    }
    return R.stopped_by_file;
  };
  auto set_min = [](double* v, std::string* src, double x, const std::string& name) {
    if (x < *v) {
      *v = x;
      *src = name;
    }
  };
  if (opt.paired_policy_losses &&
      (t.root().street != kFlop || opt.players.size() != 2 ||
       std::count(opt.players.begin(), opt.players.end(), 0) != 1 ||
       std::count(opt.players.begin(), opt.players.end(), 1) != 1))
    throw std::runtime_error("paired_policy_losses requires both seats on a flop");
  auto evaluate_reference = [&] {
    if (!(opt.reference || opt.reference_profile) || stop_requested()) return;
    R.has_reference = true;
    R.paired_policy_losses = opt.paired_policy_losses;
    SLReference& ref = R.ref;
    for (int q = 0; q < 2; ++q) {
      ref.vstar_lo[q] = -std::numeric_limits<double>::infinity();
      ref.vstar_hi[q] = std::numeric_limits<double>::infinity();
    }
    auto bound = [&](const EvalResult& e, int iteration, double seconds) {
      ref.checks.push_back({iteration, e.br[1], e.br[0], seconds});
      for (int q = 0; q < 2; ++q) {
        ref.vstar_hi[q] = std::min(ref.vstar_hi[q], e.br[q]);          // v*_q <= BR_q(sigma^u_-q)
        ref.vstar_lo[q] = std::max(ref.vstar_lo[q], P - e.br[1 - q]);  // v*_q >= P - BR_-q(sigma^u_q)
      }
      log("reference it " + std::to_string(iteration) + ": expl " + std::to_string(e.expl_pct()) + "%");
    };
    std::unique_ptr<Solver> sp;
    if (opt.reference_profile) {
      ref.source = "profile";
      SolverParams cp = prm;
      cp.compact = false;  // exact float32 import
      sp = std::make_unique<Solver>(t, ranges, cp);
      import_profile(*sp, t, *opt.reference_profile, "", deck);
      const auto t1 = std::chrono::steady_clock::now();
      const EvalResult e = sp->evaluate_br();
      bound(e, 0, seconds_since(t1));
    } else {
      ref.source = "solve";
      sp = std::make_unique<Solver>(t, ranges, prm);
      const int cap = opt.reference_iterations ? opt.reference_iterations : opt.iterations;
      int next = std::max(0, std::min(opt.first_check, cap));
      for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        sp->run(next - sp->iteration());
        ref.solve_s += seconds_since(t0);
        const auto t1 = std::chrono::steady_clock::now();
        const EvalResult e = sp->evaluate_br();
        bound(e, sp->iteration(), seconds_since(t1));
        const bool target_met = opt.reference_target_pct > 0 && e.expl_pct() <= opt.reference_target_pct;
        if (sp->iteration() >= cap || target_met || stop_requested()) break;
        next = std::min(cap, sp->iteration() + std::max(1, opt.check_every));
      }
    }
    Solver& s = *sp;
    // A reference solve the stop file ended early is not written for reuse: a later reference_profile run could not
    // tell it from a finished one (its bounds below stay valid, from exact BRs of what was solved).
    if (!opt.reference_export.empty()) {
      if (R.stopped_by_file)
        log("reference_export " + opt.reference_export + " not written: the stop file ended the reference solve at "
            "iteration " + std::to_string(s.iteration()));
      else
        s.export_profile(opt.reference_export);
    }
    ref.iterations = s.iteration();
    const EvalResult e = s.evaluate();
    ref.final_gap_pct = e.expl_pct();
    ref.ev[0] = e.ev[0];
    ref.ev[1] = e.ev[1];
    for (int A : opt.players) {
      // sigma^u_B is a B profile (an upper bound on v_A^lock by BR^lambda) and lambda_A o sigma^u_A a candidate.
      const auto locked = lock_from_profile(s, t, lambda, lock_nodes(t, A), A, prefix);
      if (!locked.identical) throw std::runtime_error("reference lock differs from candidate flop policy");
      const EvalResult f = opt.paired_policy_losses ? s.evaluate() : s.evaluate_br();
      if (opt.paired_policy_losses) ref.fixed_ev[A] = f.ev[A];
      s.clear_locks();
      ref.br_lambda[A] = f.br[A];
      set_min(&R.lock[A].m, &R.lock[A].m_source, f.br[1 - A], "reference");
      if (!R.river) set_min(&R.lock[A].br_lambda, &R.lock[A].br_lambda_source, f.br[A], "reference");
    }
  };
  if (opt.paired_policy_losses) evaluate_reference();
  bool started = false;
  for (int A : opt.players) {
    if (A < 0 || A > 1) throw std::runtime_error("sl_evaluate: players are 0 and 1");
    if (started && stop_requested()) break;  // the first lock always reaches one checkpoint
    started = true;
    const int B = 1 - A;
    SLLock& lk = R.lock[A];
    R.evaluated[A] = true;
    lk.player = A;
    Solver s(t, ranges, prm);
    lk.lock = lock_from_profile(s, t, lambda, lock_nodes(t, A), A, prefix);
    if (!lk.lock.identical) throw std::runtime_error("sl_evaluate: the lock is not bit-identical to lambda");
    lk.storage_bytes = s.storage_bytes();
    if (R.river) {
      // Every decision of A is locked: v_A^lock = P - BR_B(lambda_A) exactly.
      const auto t0 = std::chrono::steady_clock::now();
      const double c0 = process_cpu_s();
      const EvalResult e = s.evaluate_br();
      lk.br_s = seconds_since(t0);
      lk.br_cpu_s = process_cpu_s() - c0;
      lk.stop = "river";
      lk.checks.push_back({0, e.br[B], P - e.br[B], lk.br_s});
      set_min(&lk.m, &lk.m_source, e.br[B], "lambda");
      set_min(&lk.br_lambda, &lk.br_lambda_source, P - e.br[B], "exact");
    } else {
      int next = std::max(0, std::min(opt.first_check, opt.iterations));
      for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        const double c0 = process_cpu_s();
        s.run(next - s.iteration());
        lk.solve_s += seconds_since(t0);
        const double c1 = process_cpu_s();
        lk.solve_cpu_s += c1 - c0;
        const auto t1 = std::chrono::steady_clock::now();
        const EvalResult e = s.evaluate_br();
        const double bs = seconds_since(t1);
        lk.br_s += bs;
        lk.br_cpu_s += process_cpu_s() - c1;
        lk.checks.push_back({s.iteration(), e.br[B], e.br[A], bs});
        const std::string name = "it" + std::to_string(s.iteration());
        set_min(&lk.m, &lk.m_source, e.br[B], name);
        set_min(&lk.br_lambda, &lk.br_lambda_source, e.br[A], name);
        lk.gap = lk.br_lambda - (P - lk.m);
        char line[320];
        std::snprintf(line, sizeof(line),
                      "lock %d it %d: BR_B %.6f BR^lambda_A %.6f gap %.5f%% (%.1f s solve, %.1f s BR; cpu %.1f s "
                      "solve, %.1f s BR; this BR %.3f s)",
                      A, s.iteration(), e.br[B], e.br[A], 100 * lk.gap / P, lk.solve_s, lk.br_s, lk.solve_cpu_s,
                      lk.br_cpu_s, bs);
        log(line);
        if (s.iteration() >= opt.iterations) {
          lk.stop = "cap";
          break;
        }
        if (opt.stop_gap_pct > 0 && 100 * lk.gap / P <= opt.stop_gap_pct) {
          lk.stop = "gap";
          break;
        }
        if (stop_requested()) {
          lk.stop = "file";
          break;
        }
        next = std::min(opt.iterations, s.iteration() + std::max(1, opt.check_every));
      }
    }
    if (opt.paired_policy_losses) lk.resolved_ev = s.evaluate().ev[A];
    if (!opt.reach_split_thresholds.empty()) {
      const auto t0 = std::chrono::steady_clock::now();
      lk.split = reach_split(s, t, lambda, prefix, deck, A, opt.reach_split_thresholds);
      lk.split_s = seconds_since(t0);
      char line[256];
      std::snprintf(line, sizeof(line), "lock %d reach split at it %d: gain %.6f chips (BR_B %.6f, baseline %.6f), "
                    "share below %g: %.4f", A, lk.split.iteration, lk.split.gain, lk.split.br, lk.split.baseline,
                    opt.reach_split_thresholds[0], lk.split.gain > 0 ? lk.split.low_gain[0] / lk.split.gain : 0.0);
      log(line);
    }
  }
  for (const auto& [name, prof] : completions) {
    if (stop_requested()) break;
    SLCandidate c;
    c.name = name;
    SolverParams cp = prm;
    cp.compact = false;  // exact float32 import
    Solver s(t, ranges, cp);
    import_profile(s, t, *prof, prefix, deck);
    const EvalResult full = s.evaluate_br();
    c.br_full[0] = full.br[0];
    c.br_full[1] = full.br[1];
    c.e_full_pct = full.expl_pct();
    for (int A : opt.players) {
      const auto nodes = lock_nodes(t, A);
      c.lambda_identical[A] = true;
      c.lambda_max_abs_diff[A] = 0;
      for (int i : nodes) {
        const size_t n = static_cast<size_t>(t.node(i).num_children) * kNumHands;
        const float* ct = checked_table(t, i, {}, *prof, prefix);
        const float* lt = checked_table(t, i, {}, lambda, prefix);
        c.lambda_identical[A] = c.lambda_identical[A] && std::memcmp(ct, lt, n * sizeof(float)) == 0;
        for (size_t j = 0; j < n; ++j) {  // every hand, as the memcmp; a non-finite difference counts as the largest
          const double d = std::fabs(static_cast<double>(ct[j]) - static_cast<double>(lt[j]));  // double (JSON-safe)
          if (!(d <= c.lambda_max_abs_diff[A]))
            c.lambda_max_abs_diff[A] = std::isfinite(d) ? d : std::numeric_limits<double>::max();
        }
      }
      lock_from_profile(s, t, lambda, nodes, A, prefix);
      const EvalResult e = s.evaluate_br();
      s.clear_locks();
      c.br_free[A] = e.br[1 - A];
      c.br_lambda[A] = e.br[A];
      set_min(&R.lock[A].m, &R.lock[A].m_source, e.br[1 - A], name);
      if (!R.river) set_min(&R.lock[A].br_lambda, &R.lock[A].br_lambda_source, e.br[A], name);
    }
    log("completion " + name + ": e_full " + std::to_string(c.e_full_pct) + "%");
    R.candidates.push_back(c);
  }
  if (!opt.paired_policy_losses) evaluate_reference();
  for (int A : opt.players) R.lock[A].gap = R.lock[A].br_lambda - (P - R.lock[A].m);
  // The derived row-sum term of the margin (SLResult::row_margin_chips).
  R.row_dev = profile_row_dev(lambda);
  for (const auto& c : completions) R.row_dev = std::max(R.row_dev, profile_row_dev(*c.second));
  if (opt.reference_profile) R.row_dev = std::max(R.row_dev, profile_row_dev(*opt.reference_profile));
  row_bound_inputs(t, &R.row_depth, &R.payoff_bound);
  R.row_margin_chips = std::expm1(R.row_depth * std::log1p(R.row_dev)) * R.payoff_bound;
  if (R.evaluated[0] && R.evaluated[1]) {
    const SLLock &l0 = R.lock[0], &l1 = R.lock[1];
    R.U = 100 * (l0.m + l1.m - P) / (2 * P);
    R.L = 100 * std::max(0.0, P - l0.br_lambda - l1.br_lambda) / (2 * P);
    R.gap_pct = 100 * (l0.gap + l1.gap) / (2 * P);
    if (R.river) R.L = R.U;  // v_A^lock = P - BR_B(lambda_A) exactly: U = L = e_full(lambda)
    for (int A = 0; A < 2; ++A) {
      if (R.has_reference) {
        R.loss_lo[A] = std::max(0.0, R.ref.vstar_lo[A] - R.lock[A].br_lambda);
        R.loss_hi[A] = R.ref.vstar_hi[A] - (P - R.lock[A].m);
        R.lfg[A] = R.ref.ev[A] - R.ref.br_lambda[A];
      } else {
        R.loss_lo[A] = 0;
        R.loss_hi[A] = l0.m + l1.m - P;  // loose: l_A <= l_0 + l_1 <= 2 P U / 100
      }
    }
  }
  return R;
}

std::string sl_interval_decision(double L, double U, double margin, double threshold) {
  if (L - margin >= threshold) return "above";
  if (U + margin < threshold) return "below";
  return "undetermined";
}

double sl_margin_chips(const SLResult& r) { return kSlMarginChips + r.row_margin_chips; }

double sl_margin_pct(const SLResult& r) { return 100 * sl_margin_chips(r) / r.pot; }

double sl_row_margin_chips(const Tree& t, double row_dev) {
  int depth = 0;
  double pot = 0;
  row_bound_inputs(t, &depth, &pot);
  return std::expm1(depth * std::log1p(row_dev)) * pot;
}

double sl_U_padded(const SLResult& r) { return std::ceil((r.U + sl_margin_pct(r)) * 1e4) / 1e4; }

double sl_L_padded(const SLResult& r) { return std::floor(std::max(0.0, r.L - sl_margin_pct(r)) * 1e4) / 1e4; }

std::string sl_verdict(const SLResult& r, double threshold_pct) {
  if (!(r.evaluated[0] && r.evaluated[1])) return "UNDETERMINED (one lock)";
  const std::string d = sl_interval_decision(r.L, r.U, sl_margin_pct(r), threshold_pct);
  return d == "below" ? "PASS" : d == "above" ? "FAIL" : "UNDETERMINED";
}

double sl_pooled_share(const SLResult& r, size_t i) {
  const SLReachSplit &a = r.lock[0].split, &b = r.lock[1].split;
  if (!(a.computed && b.computed) || i >= a.low_gain.size() || i >= b.low_gain.size()) return std::nan("");
  const double g = a.gain + b.gain;
  return g > 1e-9 * r.pot ? (a.low_gain[i] + b.low_gain[i]) / g : std::nan("");
}

std::string sl_label(const SLResult& r, int street, const std::string& menu) {
  char u[64], g[128];
  std::snprintf(u, sizeof(u), "%.4f", sl_U_padded(r));
  std::snprintf(g, sizeof(g), "%.4f%%, %.4f%%", 100 * r.lock[0].gap / r.pot, 100 * r.lock[1].gap / r.pot);
  return std::string("e_SL <= ") + u + "% of P_n (street-local, GTO Wizard-style Loss vs. Best Counter-strategy; " +
         street_name(street) + " locked for each player in turn, later streets free; mean of both players; within " +
         menu + "; certified upper bound, margin included, rounded up; restricted gaps g = (" + g + ") of P_n)";
}

std::string sl_json(const SLResult& r, int street, const SLReportOptions& ro) {
  std::ostringstream o;
  o.precision(12);
  const double P = r.pot;
  const bool both = r.evaluated[0] && r.evaluated[1];
  const bool flop = street == kFlop;
  const double margin_chips = sl_margin_chips(r), margin_pct = sl_margin_pct(r);
  auto up = [](double x) { return std::ceil(x * 1e4) / 1e4; };
  auto down = [](double x) { return std::floor(std::max(0.0, x) * 1e4) / 1e4; };
  o << "{\"street\": " << json_escape(street_name(street)) << ", \"pot\": " << P << ", \"pot_start\": " << r.pot_start
    << ", \"river\": " << (r.river ? "true" : "false") << ", \"street_digest\": \"" << digest_hex(r.street_digest)
    << "\", \"margin_chips\": " << margin_chips << ", \"margin_terms\": {\"declared_chips\": " << kSlMarginChips
    << ", \"row_sum_chips\": " << r.row_margin_chips << ", \"row_dev\": " << r.row_dev << ", \"row_depth\": "
    << r.row_depth << ", \"payoff_bound_chips\": " << r.payoff_bound
    << ", \"note\": \"margin = declared engine margin + ((1 + row_dev)^row_depth - 1) payoff_bound: accepted rows may "
       "sum to 1 +- row_dev (SPEC 'Numerical convention')\"}";
  auto player_entry = [&](int A, double lo, double hi, const char* basis, bool lfg) {
    const double lo_p = std::max(0.0, lo - 2 * margin_chips), hi_p = hi + 2 * margin_chips;
    o << (A ? ", " : "") << "{\"player\": " << A << ", \"loss_chips\": [" << lo << ", " << hi << "], \"e_SL_pct\": ["
      << 100 * lo / P << ", " << 100 * hi / P << "], \"loss_chips_padded\": [" << lo_p << ", " << hi_p
      << "], \"e_SL_pct_padded\": [" << down(100 * lo_p / P) << ", " << up(100 * hi_p / P) << "], \"basis\": \""
      << basis << "\"";
    if (lfg)
      o << ", \"loss_vs_fixed_gto_chips\": " << r.lfg[A] << ", \"loss_vs_fixed_gto_pct\": " << 100 * r.lfg[A] / P;
    else
      o << ", \"loss_vs_fixed_gto\": \"not computed\"";
    o << "}";
  };
  const char* loose = "loose (no reference solve: l_A <= l_0 + l_1 = 2 P U / 100)";
  if (both) {
    o << ", \"U_pct\": " << r.U << ", \"L_pct\": " << r.L << ", \"gap_pct\": " << r.gap_pct
      << ", \"margin_pct\": " << margin_pct << ", \"U_pct_padded\": " << sl_U_padded(r)
      << ", \"L_pct_padded\": " << sl_L_padded(r)
      << ", \"U_pct_street_start\": " << r.U * P / r.pot_start << ", \"L_pct_street_start\": " << r.L * P / r.pot_start
      << ", \"U_pct_street_start_padded\": " << up((r.U + margin_pct) * P / r.pot_start)
      << ", \"L_pct_street_start_padded\": " << down((r.L - margin_pct) * P / r.pot_start)
      << ", \"label\": " << json_escape(sl_label(r, street, ro.menu))
      << ", \"decision_rule\": \"interval decision (SPEC 'Interval decisions'): below (PASS) iff U + margin < t; above "
         "(FAIL) iff L - margin >= t; else undetermined. U_pct_padded = U + margin rounded up, L_pct_padded = max(0, "
         "L - margin) rounded down (4 decimals; the street-start numbers alike; per-player bounds padded by twice "
         "margin_chips); margin = margin_pct (margin_terms); U_pct / L_pct are the unpadded bounds\""
      << ", \"verdicts\": {";
    for (size_t i = 0; i < ro.thresholds.size(); ++i) {
      std::ostringstream k;
      k << ro.thresholds[i];
      o << (i ? ", " : "") << json_escape(k.str()) << ": " << json_escape(sl_verdict(r, ro.thresholds[i]));
    }
    o << "}, \"aim_comparisons\": {\"note\": \"GTO Wizard-comparable accuracy is an aim (owner, 2026-09-29 late "
         "night), not a verdict\"";
    for (double aim : ro.aims) {
      std::ostringstream k;
      k << aim;
      const std::string d = sl_interval_decision(r.L, r.U, margin_pct, aim);
      const char* w = d == "below" ? "below the aim (U + margin < aim)"
                      : d == "above" ? "above the aim (L - margin >= aim)"
                                     : "undetermined (L - margin < aim <= U + margin)";
      o << ", " << json_escape(k.str()) << ": \"" << w << "\"";
    }
    o << "}, \"gap_budget\": {\"budget_pct\": " << ro.gap_budget_pct << ", \"gap_pct\": " << r.gap_pct
      << ", \"within\": " << (r.gap_pct <= ro.gap_budget_pct ? "true" : "false")
      << ", \"note\": \"design 1.5: a U compared with ~0.1% is meaningful only with 100 (g_0 + g_1) / (2P) <= "
         "0.02-0.04 pp; report mean L and mean gap beside mean U\"}, \"per_player\": [";
    const bool use_ref = r.has_reference && !flop;
    for (int A = 0; A < 2; ++A) {
      if (use_ref) player_entry(A, r.loss_lo[A], r.loss_hi[A], "reference solve", true);
      else player_entry(A, 0.0, r.lock[0].m + r.lock[1].m - P, loose, false);
    }
    o << "]";
    if (flop && r.has_reference) {
      o << ", \"flop_diagnostic_reference\": {\"note\": \"diagnostic only: per-player intervals and Loss vs. Fixed GTO "
           "are not reported for flop nodes (the GTO Wizard metric only; lead's reading of owner Q4, pending the "
           "owner's correction)\", \"per_player\": [";
      for (int A = 0; A < 2; ++A) player_entry(A, r.loss_lo[A], r.loss_hi[A], "reference solve", true);
      o << "]}";
    }
  } else {
    o << ", \"U_pct\": null, \"L_pct\": null, \"gap_pct\": null, \"label\": null, \"verdicts\": {";
    for (size_t i = 0; i < ro.thresholds.size(); ++i) {
      std::ostringstream k;
      k << ro.thresholds[i];
      o << (i ? ", " : "") << json_escape(k.str()) << ": " << json_escape(sl_verdict(r, ro.thresholds[i]));
    }
    o << "}, \"per_player\": \"not computed (one lock: U, L and the per-player values need both locks)\"";
  }
  o << ", \"locks\": [";
  bool first = true;
  for (int A = 0; A < 2; ++A) {
    if (!r.evaluated[A]) continue;
    const SLLock& l = r.lock[A];
    o << (first ? "" : ", ") << "{\"player\": " << A << ", \"locked_nodes\": " << l.lock.nodes
      << ", \"lock_digest\": \"" << digest_hex(l.lock.lock_digest) << "\", \"supplied_digest\": \""
      << digest_hex(l.lock.supplied_digest) << "\", \"lock_identical\": " << (l.lock.identical ? "true" : "false")
      << ", \"m_chips\": " << l.m << ", \"m_source\": " << json_escape(l.m_source)
      << ", \"br_lambda_chips\": " << l.br_lambda << ", \"br_lambda_source\": " << json_escape(l.br_lambda_source)
      << ", \"gap_chips\": " << l.gap << ", \"gap_pct\": " << 100 * l.gap / P << ", \"solve_s\": " << l.solve_s
      << ", \"br_s\": " << l.br_s << ", \"split_s\": " << l.split_s << ", \"solve_cpu_s\": " << l.solve_cpu_s
      << ", \"br_cpu_s\": " << l.br_cpu_s << ", \"stop\": " << json_escape(l.stop)
      << ", \"storage_bytes\": " << l.storage_bytes
      << ", \"checks_fields\": [\"iteration\", \"br_free\", \"br_lambda\", \"br_seconds\"], \"checks\": [";
    for (size_t i = 0; i < l.checks.size(); ++i)
      o << (i ? ", " : "") << "[" << l.checks[i].iteration << ", " << l.checks[i].br_free << ", "
        << l.checks[i].br_lambda << ", " << l.checks[i].seconds << "]";
    o << "]}";
    first = false;
  }
  o << "]";
  // The reach split (SLReachSplit), when computed for an evaluated lock.
  std::vector<double> thr;
  for (int A = 0; A < 2; ++A)
    if (r.evaluated[A] && r.lock[A].split.computed) thr = r.reach_split_thresholds;
  if (!thr.empty()) {
    auto num = [](double x) {
      std::ostringstream s;
      s.precision(12);
      if (std::isfinite(x)) s << x;
      else s << "null";
      return s.str();
    };
    o << ", \"reach_split\": {\"definition\": \"per lock A: gain G_A = BR_B(x_A) - V_B(x_A, lambda_B o beta) (B's "
         "best-response gain from deviating from the evaluated profile's B strategy on this street, x_A the restricted "
         "solve's last checkpoint), telescoped into per-(node, hand) terms credited to the line the best response "
         "takes; low_gain = the terms on lines whose joint reach under the evaluated profile is below the threshold; "
         "share = low_gain / G_A; pooled = (low_0 + low_1) / (G_0 + G_1), null when G_0 + G_1 <= 1e-9 P\", "
         "\"thresholds\": [";
    for (size_t j = 0; j < thr.size(); ++j) o << (j ? ", " : "") << thr[j];
    o << "], \"locks\": [";
    bool f2 = true;
    for (int A = 0; A < 2; ++A) {
      const SLReachSplit& sp = r.lock[A].split;
      if (!r.evaluated[A] || !sp.computed) continue;
      o << (f2 ? "" : ", ") << "{\"locked_player\": " << A << ", \"br_player\": " << 1 - A << ", \"iteration\": "
        << sp.iteration << ", \"br_chips\": " << num(sp.br) << ", \"baseline_chips\": " << num(sp.baseline)
        << ", \"gain_chips\": " << num(sp.gain) << ", \"gain_pct\": " << num(100 * sp.gain / P)
        << ", \"identity_residual_chips\": " << num(sp.gain - (sp.br - sp.baseline)) << ", \"low_gain_chips\": [";
      for (size_t j = 0; j < sp.low_gain.size(); ++j) o << (j ? ", " : "") << num(sp.low_gain[j]);
      o << "], \"share\": [";
      for (size_t j = 0; j < sp.low_gain.size(); ++j)
        o << (j ? ", " : "") << num(sp.gain > 1e-9 * P ? sp.low_gain[j] / sp.gain : std::nan(""));
      o << "]}";
      f2 = false;
    }
    o << "], \"pooled_share\": [";
    for (size_t j = 0; j < thr.size(); ++j) o << (j ? ", " : "") << num(sl_pooled_share(r, j));
    o << "]}";
  }
  o << ", \"candidates\": [";
  for (size_t i = 0; i < r.candidates.size(); ++i) {
    const SLCandidate& c = r.candidates[i];
    o << (i ? ", " : "") << "{\"name\": " << json_escape(c.name) << ", \"class\": " << json_escape(c.cls)
      << ", \"e_full_pct\": " << c.e_full_pct << ", \"br_full\": [" << c.br_full[0] << ", " << c.br_full[1]
      << "], \"lambda_identical\": [" << (c.lambda_identical[0] ? "true" : "false") << ", "
      << (c.lambda_identical[1] ? "true" : "false") << "], \"lambda_max_abs_diff\": [" << c.lambda_max_abs_diff[0]
      << ", " << c.lambda_max_abs_diff[1] << "], \"br_free\": [" << c.br_free[0] << ", " << c.br_free[1]
      << "], \"br_lambda\": [" << c.br_lambda[0] << ", " << c.br_lambda[1] << "]}";
  }
  o << "]";
  if (r.paired_policy_losses && r.has_reference && r.evaluated[0] && r.evaluated[1]) {
    o << ", \"paired_policy_losses\": {\"reference_gap_pct\": " << r.ref.final_gap_pct << ", \"seats\": [";
    for (int A = 0; A < 2; ++A) {
      const double baseline = r.ref.ev[A];
      o << (A ? ", " : "") << "{\"player\": " << A << ", \"baseline_ev_chips\": " << baseline
        << ", \"fixed_ev_chips\": " << r.ref.fixed_ev[A] << ", \"resolved_ev_chips\": " << r.lock[A].resolved_ev
        << ", \"fixed_loss_pct\": " << 100 * (baseline - r.ref.fixed_ev[A]) / P
        << ", \"resolved_loss_pct\": " << 100 * (baseline - r.lock[A].resolved_ev) / P << "}";
    }
    o << "]}";
  }
  if (r.has_reference) {
    o << ", \"reference\": {\"source\": " << json_escape(r.ref.source) << ", \"reported\": " << (flop ? "false" : "true")
      << ", \"iterations\": " << r.ref.iterations << ", \"solve_s\": " << r.ref.solve_s << ", \"ev\": [" << r.ref.ev[0]
      << ", " << r.ref.ev[1] << "], \"vstar_chips\": [[" << r.ref.vstar_lo[0] << ", " << r.ref.vstar_hi[0] << "], ["
      << r.ref.vstar_lo[1] << ", " << r.ref.vstar_hi[1] << "]], \"br_lambda\": [" << r.ref.br_lambda[0] << ", "
      << r.ref.br_lambda[1] << "], \"checks\": [";
    for (size_t i = 0; i < r.ref.checks.size(); ++i)
      o << (i ? ", " : "") << "[" << r.ref.checks[i].iteration << ", " << r.ref.checks[i].br_free << ", "
        << r.ref.checks[i].br_lambda << ", " << r.ref.checks[i].seconds << "]";
    o << "]}";
  }
  o << "}";
  return o.str();
}

namespace {

// Compact JSON text of a parsed value (numbers with 17 significant digits).
std::string json_text(const Json& j) {
  std::ostringstream o;
  o.precision(17);
  switch (j.type) {
    case Json::kNull: return "null";
    case Json::kBool: return j.b ? "true" : "false";
    case Json::kNumber: o << j.num; return o.str();
    case Json::kString: return json_escape(j.str);
    case Json::kArray:
      o << "[";
      for (size_t i = 0; i < j.arr.size(); ++i) o << (i ? ", " : "") << json_text(j.arr[i]);
      o << "]";
      return o.str();
    case Json::kObject: {
      o << "{";
      bool first = true;
      for (const auto& [k, v] : j.obj) {
        o << (first ? "" : ", ") << json_escape(k) << ": " << json_text(v);
        first = false;
      }
      o << "}";
      return o.str();
    }
  }
  return "null";
}

// ranges_source of ranges read from a profile (review 2026-09-30 item 11): an nlhe_node export prints 6 significant
// digits; convert_dl_strategy (write_street_profile) prints 17, which read back exactly. A weight that 6 significant
// digits do not reproduce marks the latter (a profile whose every weight they reproduce is labelled 6 digits).
std::string profile_ranges_source(const ExchangeProfile& p) {
  for (int q = 0; q < 2; ++q)
    for (double x : p.ranges[q]) {
      char b[32];
      std::snprintf(b, sizeof(b), "%.6g", x);
      if (std::strtod(b, nullptr) != x) return "profile (17 significant digits, as convert_dl_strategy writes)";
    }
  return "profile (6 significant digits)";
}

// {"path", "json_sha256", "bin_sha256", "rows_renormalized", "max_renormalized_dev"} of an exchange-format profile.
std::string profile_files_json(const std::string& path, const ExchangeProfile& p) {
  const std::string base = strip_ext(path);
  std::ostringstream o;
  o.precision(6);
  o << "{\"path\": " << json_escape(path) << ", \"json_sha256\": \"" << sha256_file(base + ".json")
    << "\", \"bin_sha256\": \"" << sha256_file(base + ".bin") << "\", \"rows_renormalized\": " << p.rows_renormalized
    << ", \"max_renormalized_dev\": " << p.max_renormalized_dev;
  if (!p.scope.empty()) o << ", \"scope\": " << json_escape(p.scope);  // only a declared scope (SL-F0)
  o << "}";
  return o.str();
}

}  // namespace

std::string sl_run_config(const Json& cfg, const std::string& binary_path) {
  const auto t0 = std::chrono::steady_clock::now();
  omp_set_max_active_levels(1);
  const std::string profile_path = cfg.at("profile").str;
  const ExchangeProfile prof = read_exchange_profile(profile_path);
  if (cfg.has("root") && state_to_json(state_from_json(cfg.at("root"))) != state_to_json(prof.root))
    throw std::runtime_error("config root differs from the profile root");
  if (cfg.has("abstraction") &&
      abstraction_to_json(abstraction_from_json(cfg.at("abstraction"))) != abstraction_to_json(prof.abs))
    throw std::runtime_error("config abstraction differs from the profile's");
  // A street-only lock can be evaluated in a different continuation game.
  // Keep the original exchange profile and tables intact for provenance.
  Abstraction eval_abs = prof.abs;
  if (cfg.has("evaluation_abstraction")) {
    if (prof.scope != "current_street" || cfg.has("node"))
      throw std::runtime_error("evaluation_abstraction requires a street-only export at its root");
    for (const char* key : {"NLHE_CARD_SUBSET", "NLHE_CARD_SAMPLE", "NLHE_FAST"}) {
      const char* value = std::getenv(key);
      if (value && *value)
        throw std::runtime_error(std::string("evaluation_abstraction requires an unmodified reference judge; unset ") + key);
    }
    const Json& target = cfg.at("evaluation_abstraction");
    for (int st = prof.root.street; st <= kRiver; ++st)
      if (!target.has(street_name(st)))
        throw std::runtime_error("evaluation_abstraction must specify the locked street and all later streets");
    const Abstraction requested = abstraction_from_json(target);
    for (int st = prof.root.street + 1; st <= kRiver; ++st) eval_abs.street[st] = requested.street[st];
    Abstraction check = eval_abs;
    check.street[prof.root.street] = requested.street[prof.root.street];
    if (abstraction_to_json(check) != abstraction_to_json(eval_abs))
      throw std::runtime_error("evaluation_abstraction changes the locked street's actions");
  }
  const uint64_t deck = deck_from_config(cfg);
  const bool config_ranges = cfg.has("ranges");
  Json prof_ranges;  // the profile's ranges through the shared parser (finite, >= 0, Z > 0)
  prof_ranges.type = Json::kObject;
  prof_ranges.obj["ranges"] = prof.ranges_json;
  const auto root_ranges = parse_ranges(config_ranges ? cfg : prof_ranges, card_mask(prof.root.board), deck, false);
  State root = prof.root;
  auto ranges = root_ranges;
  std::string prefix, node_history;
  const ExchangeProfile* lambda = &prof;
  ExchangeProfile lambda_store;
  std::string source = "root: the returned strategy";
  bool diagnostic_source = false;
  if (cfg.has("node")) {
    node_history = cfg.at("node").str;
    const ProfileNode pn = profile_node(prof, root_ranges, node_history);
    root = pn.state;
    ranges = pn.ranges;
    prefix = pn.prefix;
    if (cfg.has("lambda_profile")) {
      lambda_store = read_exchange_profile(cfg.at("lambda_profile").str);
      if (state_to_json(lambda_store.root) != state_to_json(root))
        throw std::runtime_error("lambda_profile: its root is not the node's state " + state_to_json(root));
      Abstraction merged = lambda_store.abs;  // streets before the node's are not in a re-solve's tree
      for (int st = 0; st < root.street; ++st) merged.street[st] = prof.abs.street[st];
      if (abstraction_to_json(merged) != abstraction_to_json(prof.abs))
        throw std::runtime_error("lambda_profile: its abstraction differs from the profile's from the node's street on");
      lambda = &lambda_store;
      prefix.clear();
      source = "lambda_profile: the supplied strategy at the node (e.g. the product's re-solve output), at the "
               "ranges implied by the parent profile's play";
    } else if (node_history.find('/') != std::string::npos) {
      source = "parent-read slice (diagnostic; not the contract's played strategy: the learned product re-solves "
               "every river reached after its turn search (owner 2026-10-01: a plain certified 0.05% river solve at "
               "the average strategy's ranges); pass the river query's export as lambda_profile)";
      diagnostic_source = true;
    } else {
      source = "parent slice within the solved street (the contract: follow the parent within a solved street)";
    }
  } else if (cfg.has("lambda_profile")) {
    throw std::runtime_error("lambda_profile needs node (the node the supplied strategy is rooted at)");
  }
  static const std::vector<std::string> kClasses = {"own", "contract_played", "diagnostic_assembly", "other"};
  std::vector<ExchangeProfile> comp_store;
  std::vector<std::pair<std::string, const ExchangeProfile*>> completions;
  std::vector<std::string> comp_class, comp_path;
  if (cfg.has("completions")) {
    comp_store.reserve(cfg.at("completions").arr.size());
    for (const Json& c : cfg.at("completions").arr) {
      const std::string cls = c.get_str("class", "");
      if (std::find(kClasses.begin(), kClasses.end(), cls) == kClasses.end())
        throw std::runtime_error("completions: \"class\" must be own, contract_played, diagnostic_assembly or other");
      comp_store.push_back(read_exchange_profile(c.at("profile").str));
      comp_class.push_back(cls);
      comp_path.push_back(c.at("profile").str);
    }
    for (size_t i = 0; i < comp_store.size(); ++i)
      completions.push_back({cfg.at("completions")[i].at("name").str, &comp_store[i]});
  }
  SLOptions opt;
  set_product_exact_params(&opt.params);
  opt.params.threads = cfg.get_int("threads", 8);
  opt.params.alpha = cfg.get_num("alpha", opt.params.alpha);
  opt.params.beta = cfg.get_num("beta", opt.params.beta);
  opt.params.gamma = cfg.get_num("gamma", opt.params.gamma);
  opt.params.reset_average_pow4 = cfg.get_bool("reset_pow4", opt.params.reset_average_pow4);
  opt.params.compact = cfg.get_bool("compact", opt.params.compact);
  opt.params.recompute_river_policy = cfg.get_bool("recompute_river_policy", false);
  opt.iterations = cfg.get_int("iterations", opt.iterations);
  opt.first_check = cfg.get_int("first_check", opt.first_check);
  opt.check_every = cfg.get_int("check_every", opt.check_every);
  opt.stop_gap_pct = cfg.get_num("stop_gap_pct", 0);
  opt.stop_file = cfg.get_str("stop_file", "");
  opt.reference_iterations = cfg.get_int("reference_iterations", 0);
  opt.reference_target_pct = cfg.get_num("reference_target_pct", 0.0);
  if (opt.reference_iterations < 0 || !std::isfinite(opt.reference_target_pct) || opt.reference_target_pct < 0)
    throw std::runtime_error("invalid unrestricted reference cap or target");
  opt.paired_policy_losses = cfg.get_bool("paired_policy_losses", false);
  opt.reference = opt.paired_policy_losses || cfg.get_bool("reference", false);
  opt.reference_export = cfg.get_str("reference_export", "");
  if (cfg.has("reach_split_thresholds")) {
    if (cfg.at("reach_split_thresholds").type != Json::kArray)  // a scalar would read as [] (the split off)
      throw std::runtime_error("reach_split_thresholds: an array of finite numbers > 0 is required ([] disables)");
    opt.reach_split_thresholds.clear();
    for (const Json& x : cfg.at("reach_split_thresholds").arr) {
      if (x.type != Json::kNumber || !(x.num > 0) || !std::isfinite(x.num))
        throw std::runtime_error("reach_split_thresholds: finite numbers > 0 are required");
      opt.reach_split_thresholds.push_back(x.num);
    }
  }
  if (cfg.has("players")) {
    opt.players.clear();
    for (const Json& p : cfg.at("players").arr) opt.players.push_back(p.as_int());
  }
  SLReportOptions ro;
  if (cfg.has("thresholds")) {
    ro.thresholds.clear();
    for (const Json& x : cfg.at("thresholds").arr) ro.thresholds.push_back(x.num);
  }
  if (cfg.has("aims")) {
    ro.aims.clear();
    for (const Json& x : cfg.at("aims").arr) ro.aims.push_back(x.num);
  }
  ro.gap_budget_pct = cfg.get_num("gap_budget_pct", ro.gap_budget_pct);
  ro.menu = cfg.has("menu") ? "menu " + cfg.at("menu").str
                            : "abstraction " + sha256_hex(abstraction_to_json(eval_abs)).substr(0, 12);
  if (cfg.get_bool("log", true)) opt.log = [](const std::string& s) { std::fprintf(stderr, "%s\n", s.c_str()); };
  Tree tree(root, eval_abs);
  ExchangeProfile ref_prof;
  if (cfg.has("reference_profile")) {
    ref_prof = read_exchange_profile(cfg.at("reference_profile").str);
    if (state_to_json(ref_prof.root) != state_to_json(root) ||
        abstraction_to_json(ref_prof.abs) != abstraction_to_json(eval_abs))
      throw std::runtime_error("reference_profile: root or abstraction differs from the evaluated node's");
    opt.reference_profile = &ref_prof;
  }
  const uint64_t street_digest = profile_street_digest(tree, *lambda, prefix);
  if (cfg.has("expect_street_digest") && digest_hex(street_digest) != cfg.at("expect_street_digest").str)
    throw std::runtime_error("profile street digest " + digest_hex(street_digest) + " != expect_street_digest " +
                             cfg.at("expect_street_digest").str);
  const double setup_s = seconds_since(t0);
  SLResult r = sl_evaluate(tree, ranges, deck, *lambda, prefix, completions, opt);
  for (size_t i = 0; i < r.candidates.size(); ++i) r.candidates[i].cls = comp_class[i];
  std::string js = sl_json(r, root.street, ro);

  // The gate-input fingerprint: the evaluated game (node state, menu, deck, exact ranges at the node) and the
  // strategy (street digest, source).
  std::string range_bytes;
  for (int q = 0; q < 2; ++q)
    range_bytes.append(reinterpret_cast<const char*>(ranges[q].data()), ranges[q].size() * sizeof(double));
  char deck_hex[32];
  std::snprintf(deck_hex, sizeof(deck_hex), "%016llx", static_cast<unsigned long long>(deck));
  const std::string source_tag = cfg.has("lambda_profile") ? "lambda_profile" : cfg.has("node") ? "node" : "root";
  const std::string fp_text = "sl-gate-input-v1|root=" + state_to_json(root) + "|abstraction=" +
                              abstraction_to_json(eval_abs) + "|menu=" + ro.menu + "|deck=" + deck_hex +
                              "|ranges_sha256=" + sha256_hex(range_bytes) + "|node=" + node_history +
                              "|source=" + source_tag + "|street_digest=" + digest_hex(street_digest);
  // Evaluable: a certified [L, U] for the evaluated (game, strategy) pair. Gate-eligible (review 15 item 5): that
  // pair is the product's contract play at a gated node, tied to the registered product run.
  std::vector<std::string> ev_reasons, reasons;
  if (!(r.evaluated[0] && r.evaluated[1])) ev_reasons.push_back("one lock evaluated (U and L need both)");
  const bool evaluable = ev_reasons.empty();
  if (!evaluable) reasons.push_back("not evaluable (evaluable_reasons)");
  if (!config_ranges)
    reasons.push_back("ranges read from the profile export (6 significant digits): pass the query's exact ranges");
  if (diagnostic_source) reasons.push_back("parent-read slice at a next-street node (diagnostic)");
  if (cfg.has("evaluation_abstraction") && abstraction_to_json(eval_abs) != abstraction_to_json(prof.abs))
    reasons.push_back("continuation game differs from the registered product export");
  const std::vector<std::string> node_tokens = split_tokens(node_history);
  const bool resolve_point = !node_tokens.empty() && node_tokens.back()[0] == '/';
  if (cfg.has("lambda_profile") && !resolve_point)
    reasons.push_back("lambda_profile at a node that is not a declared re-solve point (the first decision after a "
                      "chance token): within a solved street the contract follows the parent's strategy");
  if (!cfg.has("menu")) reasons.push_back("the query menu is not named (menu)");
  // The parent's root street digest (for a root: the evaluated street digest), over the tables as written: what the
  // product run printed (nlhe_node digest=true: dl_digest / strategy_digest).
  const uint64_t root_digest =
      cfg.has("node") ? profile_street_digest(Tree(prof.root, prof.abs), prof, "") : profile_street_digest(tree, prof, "");
  const std::string prof_base = strip_ext(profile_path);
  const std::string prof_json_sha = sha256_file(prof_base + ".json"), prof_bin_sha = sha256_file(prof_base + ".bin");
  // registered_run (review 15 item 5; verifier finding 1; alignment review 17 item 2 and its review): every provenance
  // value is read from a file nlhe_sl does not write -- the registration (its sha256 pinned; it names the frozen
  // product: binary, build, product_tree, build flags, net, settings and the freeze's rebuild receipt), the rebuild
  // receipt (pinned by the registration; it binds product_tree and build_flags to the frozen binary), the frozen
  // product binary (hashed), the timed run's bench_nodes rows (bin_sha256, build, net_sha256, settings_sha256, export
  // sha256s, printed digest, idle precondition, overrides; one gate row per node) and the node config it solved
  // (hashed; its ranges must be the config's exact ranges) -- never typed into the config. Provenance mismatches
  // refuse; the run's outcomes (deadline_hit, certified, timing) never do.
  const char* reg_keys =
      "registered_run: registration, registration_sha256, rebuild_receipt, binary, bench_rows, node, node_config";
  Json resolve_row;  // the matched re-solve row (river_by_construction), kNull when none matched
  bool resolve_matched = false;
  std::string resolve_cfg_path;
  Json run_row;  // the registered run's matched row (its outcome fields are printed, never read for eligibility)
  if (!cfg.has("registered_run")) {
    reasons.push_back(std::string("no registered product run (") + reg_keys + ")");
  } else {
    const Json& reg = cfg.at("registered_run");
    auto get = [&](const char* k) -> std::string {
      if (!reg.has(k) || reg.at(k).type != Json::kString || reg.at(k).str.empty()) {
        reasons.push_back(std::string("registered_run lacks ") + k + " (" + reg_keys + ")");
        return "";
      }
      return reg.at(k).str;
    };
    auto file_sha = [](const std::string& path) {
      try {
        return sha256_file(path);
      } catch (const std::exception&) {
        return std::string("unreadable");
      }
    };
    const std::string reg_path = get("registration"), reg_sha = get("registration_sha256"), bin_path = get("binary");
    const std::string rows_path = get("bench_rows"), node_name = get("node"), ncfg_path = get("node_config");
    // The registration: pinned by its sha256; it names the frozen product (SPEC "The learned product, frozen").
    std::string frozen, frozen_build, net_sha, settings_sha, river_settings_sha;
    if (!reg_path.empty() && !reg_sha.empty()) {
      if (file_sha(reg_path) != reg_sha) {
        reasons.push_back("registered_run.registration's sha256 is not registration_sha256");
      } else {
        const Json rj = load_json_file(reg_path);
        auto is_hex64 = [](const std::string& s) {
          return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
        };
        auto field = [&](const char* k, bool hex64) -> std::string {
          if (rj.type == Json::kObject && rj.has(k) && rj.at(k).type == Json::kString && !rj.at(k).str.empty() &&
              (!hex64 || is_hex64(rj.at(k).str)))
            return rj.at(k).str;
          reasons.push_back(std::string("the registration names no ") + k +
                            (hex64 ? " (64 lowercase hex digits)" : " (a non-empty string)"));
          return "";
        };
        frozen = field("frozen_binary_sha256", true);
        frozen_build = field("frozen_build", false);
        // tools/product_tree.py at the frozen commit (not recomputable from a binary) and the registered flags: bound
        // to the frozen binary by the rebuild receipt below.
        const std::string tree_digest = field("product_tree", true), flags = field("build_flags", false);
        net_sha = field("net_sha256", true);
        settings_sha = field("settings_sha256", true);
        if (cfg.has("lambda_profile")) river_settings_sha = field("river_settings_sha256", true);
        const std::string receipt_sha = field("rebuild_receipt_sha256", true);
        // The build string is nlhe_build_rev + nlhe_build_options (build_info.h): an "unknown" revision, with or
        // without an options suffix such as "+scalar_allin", or a "-dirty" one is not a clean build.
        if (!frozen_build.empty() &&
            (frozen_build.rfind("unknown", 0) == 0 || frozen_build.find("-dirty") != std::string::npos))
          reasons.push_back("the registration's frozen_build " + frozen_build +
                            " is not a clean build (a \"-dirty\" or unknown revision)");
        // The freeze's rebuild receipt (SPEC "The learned product, frozen"): the frozen commit rebuilt from scratch
        // with build_flags gives the frozen binary, whose sources have the registered product_tree. Pinned by the
        // registration; every field must agree with it.
        const std::string receipt_path = get("rebuild_receipt");
        if (!receipt_path.empty() && !receipt_sha.empty()) {
          if (file_sha(receipt_path) != receipt_sha) {
            reasons.push_back("registered_run.rebuild_receipt's sha256 is not the registration's rebuild_receipt_sha256");
          } else {
            const Json rc = load_json_file(receipt_path);
            auto rfield = [&](const char* k, size_t hex_len) -> std::string {
              if (rc.type == Json::kObject && rc.has(k) && rc.at(k).type == Json::kString && !rc.at(k).str.empty() &&
                  (!hex_len || (rc.at(k).str.size() == hex_len &&
                                rc.at(k).str.find_first_not_of("0123456789abcdef") == std::string::npos)))
                return rc.at(k).str;
              reasons.push_back(std::string("the rebuild receipt names no ") + k +
                                (hex_len ? " (" + std::to_string(hex_len) + " lowercase hex digits)" : " (a string)"));
              return "";
            };
            const std::string commit = rfield("commit", 40), r_flags = rfield("build_flags", 0);
            const std::string r_tree = rfield("product_tree", 64), r_bin = rfield("binary_sha256", 64);
            if (!r_tree.empty() && r_tree != tree_digest)
              reasons.push_back("the rebuild receipt's product_tree is not the registration's product_tree");
            if (!r_flags.empty() && r_flags != flags)
              reasons.push_back("the rebuild receipt's build_flags are not the registration's build_flags");
            if (!r_bin.empty() && r_bin != frozen)
              reasons.push_back("the rebuild receipt's binary_sha256 is not the registration's frozen_binary_sha256");
            const std::string rev = frozen_build.substr(0, frozen_build.find('+'));
            if (!commit.empty() && !rev.empty() && commit.rfind(rev, 0) != 0)
              reasons.push_back("the rebuild receipt's commit " + commit + " is not the frozen_build revision " + rev);
          }
        }
      }
    }
    if (!frozen.empty() && !bin_path.empty() && file_sha(bin_path) != frozen)
      reasons.push_back("registered_run.binary's sha256 is not the registration's frozen_binary_sha256");
    // The node config the timed run solved: hashed (the row pins it); its ranges are the query's exact ranges.
    const std::string ncfg_sha = ncfg_path.empty() ? "" : file_sha(ncfg_path);
    if (!ncfg_path.empty() && ncfg_sha != "unreadable") {
      const Json nc = load_json_file(ncfg_path);
      bool same = config_ranges && deck_from_config(nc) == deck;
      if (same && nc.has("root")) same = state_to_json(state_from_json(nc.at("root"))) == state_to_json(prof.root);
      if (same) same = parse_ranges(nc, card_mask(prof.root.board), deck, true) == root_ranges;
      if (!same)
        reasons.push_back("the config's ranges / deck / root are not the registered node config's (node_config)");
    }
    // The timed run's rows (bench_nodes jsonl).
    std::vector<Json> rows;
    if (!rows_path.empty()) {
      std::ifstream in(rows_path);
      if (!in) reasons.push_back("registered_run.bench_rows is unreadable");
      std::string line;
      while (std::getline(in, line))
        if (line.find_first_not_of(" \t\r") != std::string::npos) rows.push_back(Json::parse(line));
    }
    auto str_field = [](const Json& r, const char* k) {
      return r.has(k) && r.at(k).type == Json::kString ? r.at(k).str : std::string();
    };
    auto flag_is = [](const Json& r, const char* k, bool v) {
      return r.has(k) && r.at(k).type == Json::kBool && r.at(k).b == v;
    };
    // A gate row (bench_nodes' gate protocol): no error, the idle precondition met, not diagnostic, and not a solve
    // that started above the cooling target (cooled_ok false; bench_nodes --retry-uncooled appends a new attempt).
    auto gate_row = [&](const Json& r) {
      if (flag_is(r, "cooled_ok", false)) return false;
      return !r.has("error") && flag_is(r, "precondition_ok", true) && !flag_is(r, "diagnostic", true);
    };
    // Mismatches of one row against the expected files, digest, build, net and settings (empty: the row matches).
    // Provenance only: deadline_hit, certified and timing are outcomes and are never read here.
    auto row_issues = [&](const Json& r, const std::string& json_sha, const std::string& bin_sha, uint64_t digest,
                          bool with_config, bool with_net, const std::string& want_settings, const char* settings_key) {
      std::vector<std::string> v;
      if (r.has("error")) v.push_back("the row is an error");
      if (!flag_is(r, "precondition_ok", true) || flag_is(r, "diagnostic", true) || flag_is(r, "cooled_ok", false))
        v.push_back("not a gate row (idle precondition not met, diagnostic, or cooled_ok false)");
      // bench_nodes --set overrides are applied to the solved config but not to the node config on disk, whose
      // sha256 the row pins: a per-node override would make the pinned file not the solved node.
      if (r.has("overrides") && r.at("overrides").type == Json::kObject)
        for (const char* k : {"root", "ranges", "deck_ranks", "deck_suits"})
          if (r.at("overrides").has(k))
            v.push_back(std::string("its overrides set ") + k + " (the pinned node config is not the solved one)");
      if (frozen.empty() || str_field(r, "bin_sha256") != frozen)
        v.push_back("its bin_sha256 is not the frozen product binary");
      if (frozen_build.empty() || str_field(r, "build") != frozen_build)
        v.push_back("its build " + (str_field(r, "build").empty() ? "(none)" : str_field(r, "build")) +
                    " is not the registration's frozen_build");
      if (with_net && (net_sha.empty() || str_field(r, "net_sha256") != net_sha))
        v.push_back("its net_sha256 is not the registration's net_sha256");
      if (want_settings.empty() || str_field(r, "settings_sha256") != want_settings)
        v.push_back(std::string("its settings_sha256 is not the registration's ") + settings_key);
      if (str_field(r, "export_json_sha256") != json_sha || str_field(r, "export_bin_sha256") != bin_sha)
        v.push_back("its export (export_json_sha256 / export_bin_sha256) is not the evaluated profile");
      const std::string d = !str_field(r, "dl_digest").empty() ? str_field(r, "dl_digest") : str_field(r, "strategy_digest");
      if (d != digest_hex(digest)) v.push_back("its printed digest " + (d.empty() ? "(none)" : d) + " is not " + digest_hex(digest));
      if (with_config && str_field(r, "node_config_sha256") != ncfg_sha)
        v.push_back("its node_config_sha256 is not registered_run.node_config's");
      return v;
    };
    // The node's one gate row (returned when it has no issue, else its issues are reasons and nullptr is returned).
    // One timed run per node: a node with more than one gate row is refused, so a re-run chosen after its outcome is
    // never selected; with no gate row the last row's issues are the reasons.
    auto match_row = [&](const std::string& name, const std::string& what, const std::string& json_sha,
                         const std::string& bin_sha, uint64_t digest, bool with_config, bool with_net,
                         const std::string& want_settings, const char* settings_key) -> const Json* {
      if (name.empty() || rows_path.empty()) return nullptr;
      const Json* last = nullptr;
      std::vector<const Json*> gate;
      for (const Json& r : rows) {
        if (str_field(r, "node") != name) continue;
        last = &r;
        if (gate_row(r)) gate.push_back(&r);
      }
      if (!last) {
        reasons.push_back("bench_rows has no row for " + what + " \"" + name + "\"");
        return nullptr;
      }
      if (gate.size() > 1) {
        reasons.push_back("bench_rows holds " + std::to_string(gate.size()) + " gate rows for " + what + " \"" + name +
                          "\" (one timed run per node: a re-run is never selected)");
        return nullptr;
      }
      const Json& r = gate.empty() ? *last : *gate.front();
      const std::vector<std::string> issues =
          row_issues(r, json_sha, bin_sha, digest, with_config, with_net, want_settings, settings_key);
      if (issues.empty()) return &r;
      for (const std::string& m : issues) reasons.push_back(what + " row \"" + name + "\": " + m);
      return nullptr;
    };
    if (const Json* rr = match_row(node_name, "the registered run's", prof_json_sha, prof_bin_sha, root_digest, true,
                                   true, settings_sha, "settings_sha256"))
      run_row = *rr;
    if (cfg.has("lambda_profile")) {
      // The river query (the contract's plain certified river re-solve at the average strategy's ranges): its row's
      // export is lambda_profile's files and its digest lambda's street digest, at the frozen build with the
      // registered river settings (a river query uses no net).
      const std::string lb = strip_ext(cfg.at("lambda_profile").str);
      const Json* rr = match_row(get("resolve_node"), "the re-solve's", file_sha(lb + ".json"), file_sha(lb + ".bin"),
                                 street_digest, false, false, river_settings_sha, "river_settings_sha256");
      if (rr) {
        resolve_row = *rr;
        resolve_matched = true;
      }
      if (reg.has("resolve_node_config") && reg.at("resolve_node_config").type == Json::kString)
        resolve_cfg_path = reg.at("resolve_node_config").str;
    }
  }
  // The played companion (turn and river nodes): the contract_played completion, whose current-street tables follow
  // lambda within kSlPlayedLambdaTol for both players (the learned product's plain-river assembly re-normalizes the
  // turn average: max |diff| ~1.2e-7), its max difference printed. Its e_full is the played e_full, reported beside
  // the gate number, never gated.
  // A contract_played completion supplied but not evaluated: the stop file ended the run before it (the candidates
  // are the completions evaluated, in order).
  const bool played_skipped =
      std::find(comp_class.begin(), comp_class.end(), "contract_played") != comp_class.end() &&
      std::none_of(r.candidates.begin(), r.candidates.end(),
                   [](const SLCandidate& c) { return c.cls == "contract_played"; });
  const bool needs_played = root.street == kTurn || root.street == kRiver;
  auto follows_lambda = [&](const SLCandidate& c) {
    return c.lambda_max_abs_diff[0] <= kSlPlayedLambdaTol && c.lambda_max_abs_diff[1] <= kSlPlayedLambdaTol;
  };
  if (needs_played) {
    const SLCandidate* pc = nullptr;
    for (const SLCandidate& c : r.candidates)
      if (!pc && c.cls == "contract_played") pc = &c;
    if (!pc && played_skipped)
      reasons.push_back("the contract_played completion was supplied but skipped by stop_file: the played profile's "
                        "e_full is required beside the gate number on turn and river nodes");
    else if (!pc)
      reasons.push_back("no contract_played completion: the played profile's e_full is required beside the gate "
                        "number on turn and river nodes");
    else if (!follows_lambda(*pc)) {
      char b[200];
      std::snprintf(b, sizeof(b), "the contract_played completion does not follow lambda on the current street "
                    "(max |diff| %.3g / %.3g > tolerance %g)", pc->lambda_max_abs_diff[0], pc->lambda_max_abs_diff[1],
                    kSlPlayedLambdaTol);
      reasons.push_back(b);
    }
  }
  // River by construction (alignment review 17 item 2; a cross-check since its review): at a declared re-solve point
  // `applies` iff the gate-eligible run's matched river row is certified at the product's river target
  // (product_target_pct, 0.05% of the river pot) and that query solved this node at the parent-implied ranges
  // (registered_run.resolve_node_config: pinned by the row's node_config_sha256; its root and deck are the node's, its
  // ranges the parent-implied ones per player after normalizing each player's weights over the hands valid at the
  // node, within kSlRangesRelTol of that player's largest weight: a river game is invariant to scaling one player's
  // range). `certified` is read only here. The measured U governs (it always exists when `applies` holds, since
  // eligibility needs both locks); `certificate_consistent` flags a measured U - m above the row's certificate (the
  // certificate and the evaluated object then differ).
  std::string by_construction = "null";
  if (resolve_point && cfg.has("lambda_profile")) {
    constexpr double kSlRangesRelTol = 1e-9;
    std::ostringstream bc;
    bc.precision(12);
    bool cert = false, ranges_ok = false;
    double cert_pct = -1, rel_diff = -1;
    if (resolve_matched) {
      cert = resolve_row.has("certified") && resolve_row.at("certified").type == Json::kBool && resolve_row.at("certified").b;
      if (resolve_row.has("certified_expl_pct") && resolve_row.at("certified_expl_pct").type == Json::kNumber)
        cert_pct = resolve_row.at("certified_expl_pct").num;
      if (!resolve_cfg_path.empty() && resolve_row.has("node_config_sha256") &&
          resolve_row.at("node_config_sha256").type == Json::kString) {
        std::string got = "unreadable";
        try {
          got = sha256_file(resolve_cfg_path);
        } catch (const std::exception&) {
        }
        if (got == resolve_row.at("node_config_sha256").str) {
          const Json nc = load_json_file(resolve_cfg_path);
          if (nc.has("root") && deck_from_config(nc) == deck &&
              state_to_json(state_from_json(nc.at("root"))) == state_to_json(root)) {
            const auto qr = parse_ranges(nc, card_mask(root.board), deck, true);
            const uint64_t dead = card_mask(root.board);
            std::vector<int> valid;
            for (int h = 0; h < kNumHands; ++h) {
              const auto& hc = hands().cards[h];
              const uint64_t hm = 1ull << hc[0] | 1ull << hc[1];
              if ((hm & deck) == hm && !(hm & dead)) valid.push_back(h);
            }
            rel_diff = 0;
            for (int q = 0; q < 2; ++q) {
              double sq = 0, sn = 0;
              for (int h : valid) {
                sq += qr[q][h];
                sn += ranges[q][h];
              }
              if (!(sq > 0 && sn > 0)) {
                rel_diff = std::numeric_limits<double>::infinity();
                continue;
              }
              double dmax = 0, wmax = 0;
              for (int h : valid) {
                dmax = std::max(dmax, std::fabs(qr[q][h] / sq - ranges[q][h] / sn));
                wmax = std::max(wmax, ranges[q][h] / sn);
              }
              rel_diff = std::max(rel_diff, dmax / wmax);
            }
            ranges_ok = rel_diff <= kSlRangesRelTol;
          }
        }
      }
    }
    const bool applies = resolve_matched && reasons.empty() && cert && cert_pct >= -1e-9 &&
                         cert_pct <= product_target_pct(kRiver) && ranges_ok;
    // The cross-check: the measured U (river nodes: U = L = e_full) minus the margin is not above the certificate by
    // more than kSlCertificateSlackPct, float noise between the solver's certificate and the evaluated export at the
    // config's ranges (S2's 52 gated plain rivers: U above the certificate by <= 1.47e-6 pp); a different object
    // differs by orders of magnitude more.
    constexpr double kSlCertificateSlackPct = 1e-4;
    std::string consistent = "null";
    if (resolve_matched && cert_pct >= -1e-9 && evaluable)
      consistent = r.U - sl_margin_pct(r) <= cert_pct + kSlCertificateSlackPct ? "true" : "false";
    bc << "{\"row_matched\": " << (resolve_matched ? "true" : "false") << ", \"row_certified\": "
       << (cert ? "true" : "false") << ", \"row_certified_expl_pct\": " << cert_pct << ", \"row_deadline_hit\": "
       << (resolve_matched && resolve_row.has("deadline_hit") && resolve_row.at("deadline_hit").type == Json::kBool &&
                   resolve_row.at("deadline_hit").b
               ? "true"
               : "false")
       << ", \"target_pct\": " << product_target_pct(kRiver) << ", \"query_config_at_node\": "
       << (ranges_ok ? "true" : "false") << ", \"query_ranges_max_rel_diff\": ";
    if (std::isfinite(rel_diff)) bc << rel_diff;
    else bc << "null";
    bc << ", \"applies\": " << (applies ? "true" : "false") << ", \"certificate_consistent\": " << consistent << "}";
    by_construction = bc.str();
  }
  std::string binary_sha = "unavailable";
  try {
    binary_sha = sha256_file(binary_path);
  } catch (const std::exception&) {
  }
  std::ostringstream x;
  x.precision(12);
  x << ", \"node\": " << json_escape(node_history) << ", \"root\": " << state_to_json(root)
    << ", \"strategy_source\": " << json_escape(source)
    << ", \"strategy_source_diagnostic\": " << (diagnostic_source ? "true" : "false") << ", \"ranges_source\": \""
    << (config_ranges ? std::string("config") : profile_ranges_source(prof)) << "\", \"menu\": " << json_escape(ro.menu)
    << ", \"played_contract\": ";
  bool played = false;
  for (const SLCandidate& c : r.candidates)
    if (!played && c.cls == "contract_played") {
      x << "{\"name\": " << json_escape(c.name) << ", \"e_full_pct\": " << c.e_full_pct
        << ", \"lambda_identical\": [" << (c.lambda_identical[0] ? "true" : "false") << ", "
        << (c.lambda_identical[1] ? "true" : "false") << "], \"lambda_max_abs_diff\": [" << c.lambda_max_abs_diff[0]
        << ", " << c.lambda_max_abs_diff[1] << "], \"lambda_tolerance\": " << kSlPlayedLambdaTol
        << ", \"follows_lambda\": " << (follows_lambda(c) ? "true" : "false") << "}";
      played = true;
    }
  if (!played && played_skipped)
    x << "\"supplied, skipped by stop_file (not evaluated)\"";
  else if (!played)
    x << (root.street == kFlop ? "\"not supplied (flop: the played profile's e_full is reported beside e_SL, never "
                                 "gated (owner 2026-09-30); unavailable while no flop product exists)\""
                               : "\"not supplied\"");
  x << ", \"river_by_construction\": " << by_construction;
  // The registered run's matched gate row: its outcomes, printed for the registration's checks (e.g. that every
  // deadline-cut decision's played companion follows lambda; SPEC "Gate inputs"), never read for eligibility.
  x << ", \"registered_row\": ";
  if (run_row.type == Json::kObject) {
    x << "{";
    bool first = true;
    for (const char* k : {"node", "iterations", "deadline_hit", "decision_s", "wall_s", "maxrss_bytes", "certified"}) {
      x << (first ? "" : ", ") << "\"" << k << "\": " << (run_row.has(k) ? json_text(run_row.at(k)) : "null");
      first = false;
    }
    x << "}";
  } else {
    x << "null";
  }
  x << ", \"root_street_digest\": \"" << digest_hex(root_digest) << "\", \"gate_input_fingerprint\": \""
    << sha256_hex(fp_text) << "\", \"evaluable\": " << (evaluable ? "true" : "false") << ", \"evaluable_reasons\": [";
  for (size_t i = 0; i < ev_reasons.size(); ++i) x << (i ? ", " : "") << json_escape(ev_reasons[i]);
  x << "], \"gate_eligible\": " << (reasons.empty() ? "true" : "false") << ", \"gate_ineligible_reasons\": [";
  for (size_t i = 0; i < reasons.size(); ++i) x << (i ? ", " : "") << json_escape(reasons[i]);
  x << "], \"provenance\": {\"evaluator_build\": " << json_escape(std::string(nlhe_build_rev) + nlhe_build_options)
    << ", \"evaluator_binary_sha256\": \"" << binary_sha << "\", \"product\": "
    << (cfg.has("product") ? json_text(cfg.at("product")) : std::string("\"not supplied\""))
    << ", \"registered_run\": "
    << (cfg.has("registered_run") ? json_text(cfg.at("registered_run")) : std::string("\"not supplied\""))
    << ", \"inputs\": {\"profile\": " << profile_files_json(profile_path, prof);
  if (cfg.has("lambda_profile"))
    x << ", \"lambda_profile\": " << profile_files_json(cfg.at("lambda_profile").str, lambda_store);
  if (cfg.has("reference_profile"))
    x << ", \"reference_profile\": " << profile_files_json(cfg.at("reference_profile").str, ref_prof);
  x << ", \"completions\": [";
  for (size_t i = 0; i < comp_path.size(); ++i)
    x << (i ? ", " : "") << "{\"name\": " << json_escape(completions[i].first) << ", \"class\": "
      << json_escape(comp_class[i]) << ", \"files\": " << profile_files_json(comp_path[i], comp_store[i]) << "}";
  x << "]}}, \"iterations\": " << opt.iterations << ", \"first_check\": " << opt.first_check
    << ", \"check_every\": " << opt.check_every << ", \"stop_gap_pct\": " << opt.stop_gap_pct
    << ", \"reference_iterations\": " << opt.reference_iterations
    << ", \"reference_target_pct\": " << opt.reference_target_pct
    << ", \"threads\": " << opt.params.threads
    << ", \"params\": {\"alpha\": " << opt.params.alpha << ", \"beta\": " << opt.params.beta
    << ", \"gamma\": " << opt.params.gamma << ", \"reset_pow4\": "
    << (opt.params.reset_average_pow4 ? "true" : "false") << ", \"compact\": "
    << (opt.params.compact ? "true" : "false") << ", \"recompute_river_policy\": "
    << (opt.params.recompute_river_policy ? "true" : "false") << "}, \"stop_file\": " << json_escape(opt.stop_file)
    << ", \"stopped_by_file\": " << (r.stopped_by_file ? "true" : "false") << ", \"setup_s\": " << setup_s
    << ", \"total_s\": " << seconds_since(t0) << ", \"peak_rss_bytes\": " << peak_rss_bytes();
  // The evaluated profiles' labels (contract-r9q; query_contract.h): a labelled query's export carries its
  // "query_scope", and the report repeats it (profile, lambda_profile), so a number read from this line carries the
  // query's scope; nothing for a gated query's export.
  if (cfg.has("evaluation_abstraction"))
    x << ", \"evaluation_abstraction\": " << abstraction_to_json(eval_abs);
  if (!prof.query_scope.empty()) x << ", \"query_scope\": " << prof.query_scope;
  if (cfg.has("lambda_profile") && !lambda_store.query_scope.empty())
    x << ", \"lambda_query_scope\": " << lambda_store.query_scope;
  x << "}";
  js.pop_back();  // the closing brace of sl_json
  return js + x.str();
}

std::string sl_sample_config(const Json& cfg, const std::string& binary_path) {
  const std::string profile_path = cfg.at("profile").str;
  const ExchangeProfile prof = read_exchange_profile(profile_path);
  if (cfg.has("root") && state_to_json(state_from_json(cfg.at("root"))) != state_to_json(prof.root))
    throw std::runtime_error("config root differs from the profile root");
  if (cfg.has("abstraction") &&
      abstraction_to_json(abstraction_from_json(cfg.at("abstraction"))) != abstraction_to_json(prof.abs))
    throw std::runtime_error("config abstraction differs from the profile's");
  const uint64_t deck = deck_from_config(cfg);
  const bool config_ranges = cfg.has("ranges");
  Json prof_ranges;
  prof_ranges.type = Json::kObject;
  prof_ranges.obj["ranges"] = prof.ranges_json;
  const auto ranges = parse_ranges(config_ranges ? cfg : prof_ranges, card_mask(prof.root.board), deck, false);
  const Json& sc = cfg.at("sample");
  if (sc.at("seed").type != Json::kString || sc.at("seed").str.empty())
    throw std::runtime_error("sample.seed: a non-empty string is required");
  const std::string seed = sc.at("seed").str;
  const int k = sc.at("k").as_int();
  const double eps = sc.at("epsilon").num;
  const Tree tree(prof.root, prof.abs);
  const uint64_t street_digest = profile_street_digest(tree, prof, "");
  if (cfg.has("expect_street_digest") && digest_hex(street_digest) != cfg.at("expect_street_digest").str)
    throw std::runtime_error("profile street digest " + digest_hex(street_digest) + " != expect_street_digest " +
                             cfg.at("expect_street_digest").str);
  const StreetReach sr = street_reach(tree, prof, "", ranges, deck);
  const NodeSample ns = sample_internal_nodes(tree, sr, "", seed, k, eps);
  std::string binary_sha = "unavailable";
  try {
    binary_sha = sha256_file(binary_path);
  } catch (const std::exception&) {
  }
  std::ostringstream o;
  o.precision(12);
  o << "{\"mode\": \"sample\", \"rule\": \"sl.h sample_internal_nodes: the current street's decision nodes other than "
       "the root with both players' marginal reach > epsilon and joint reach > 0 under the profile at the config's "
       "ranges; k drawn without replacement with probability proportional to the joint reach (Efraimidis-Spirakis "
       "keys ln(u) / rho, u from sha256(seed | node key))\", \"seed\": "
    << json_escape(seed) << ", \"k\": " << k << ", \"epsilon\": " << eps << ", \"candidates\": " << ns.candidates
    << ", \"eligible\": " << ns.eligible << ", \"root\": " << state_to_json(prof.root) << ", \"street_digest\": \""
    << digest_hex(street_digest) << "\", \"ranges_source\": \""
    << (config_ranges ? std::string("config") : profile_ranges_source(prof)) << "\", \"nodes\": [";
  for (size_t i = 0; i < ns.nodes.size(); ++i) {
    const SampledNode& x = ns.nodes[i];
    o << (i ? ", " : "") << "{\"history\": " << json_escape(x.history) << ", \"node\": " << x.node
      << ", \"joint_reach\": " << x.joint << ", \"marginal_reach\": [" << x.marginal[0] << ", " << x.marginal[1]
      << "], \"u\": " << x.u << ", \"sort_key\": " << x.key << ", \"pot\": " << x.pot << "}";
  }
  o << "], \"provenance\": {\"evaluator_build\": " << json_escape(std::string(nlhe_build_rev) + nlhe_build_options)
    << ", \"evaluator_binary_sha256\": \"" << binary_sha << "\", \"profile\": " << profile_files_json(profile_path, prof)
    << "}";
  if (!prof.query_scope.empty()) o << ", \"query_scope\": " << prof.query_scope;  // the profile's label (contract-r9q)
  o << "}";
  return o.str();
}

std::string sl_next_street_config(const Json& cfg, const std::string& binary_path) {
  const std::string profile_path = cfg.at("profile").str;
  const ExchangeProfile prof = read_exchange_profile(profile_path);
  if (cfg.has("root") && state_to_json(state_from_json(cfg.at("root"))) != state_to_json(prof.root))
    throw std::runtime_error("config root differs from the profile root");
  if (cfg.has("abstraction") &&
      abstraction_to_json(abstraction_from_json(cfg.at("abstraction"))) != abstraction_to_json(prof.abs))
    throw std::runtime_error("config abstraction differs from the profile's");
  const uint64_t deck = deck_from_config(cfg);
  const bool config_ranges = cfg.has("ranges");
  Json prof_ranges;
  prof_ranges.type = Json::kObject;
  prof_ranges.obj["ranges"] = prof.ranges_json;
  const auto ranges = parse_ranges(config_ranges ? cfg : prof_ranges, card_mask(prof.root.board), deck, false);
  const Json& nc = cfg.at("next_street");
  if (nc.at("out").type != Json::kString || nc.at("out").str.empty())
    throw std::runtime_error("next_street.out: a non-empty directory path is required");
  const std::string out = nc.at("out").str;
  // The parent label the written queries carry (contract-r9q; SPEC "Query contract", "Provenance"): the export's
  // "query_scope" (a labelled query's export), else next_street.parent_query_scope (the profile's query's label as
  // nlhe_node gives it, e.g. its scope_only line's: the gated form for a gated query; tools/handoff), else none: an
  // export without a label may be a gated query's or one written by a build before the labels, so its next-street
  // queries carry no parent label and nlhe_node answers them with parent_unscoped (fail closed). A given label must be
  // the export's when the export has one, and its own reasons other than the provenance ones those of the profile's
  // root, menus and deck; its spr the profile root's (contract-r9small, as read_lrebel_state checks a state's); and,
  // for an export without a label, its provenance reasons those v1's generator gives the export's root and ranges as a
  // root query's (contract-r9small, 2026-10-29; the contract-r9q review's RECOMMENDED 1 and 4): board_off_generator /
  // ranges_off_generator exactly when the check gives them (with config ranges, ranges_off_generator also when those
  // fit no family), at a v1 root only, and never parent_labelled / parent_unscoped, which an unlabelled export cannot
  // show (this build labels every next-street query's export whose label is not the gated form). So the gated form is
  // taken for an unlabelled export only when its ranges and board are on the generator: an export of an off-generator
  // range by a build before the labels is refused it, and so is a gated written next-street query's export (its ranges
  // are its parent's line's; it hands off through nlhe_node's river_log, or with the label the check gives).
  std::string parent_label = prof.query_scope;
  if (nc.has("parent_query_scope")) {
    const QueryScope given = parse_query_scope(nc.at("parent_query_scope"), "next_street.parent_query_scope", 0, true);
    const std::string text = query_scope_label(given);
    if (!prof.query_scope.empty() && text != prof.query_scope)
      throw std::runtime_error("next_street.parent_query_scope differs from the profile's query_scope " +
                               prof.query_scope);
    const QueryScope own = query_scope(prof.root, prof.abs, deck, LeafMenu::kNone);
    std::vector<std::string> kept, prov;
    for (const std::string& r : given.reasons) {
      if (r == "board_off_generator" || r == "ranges_off_generator" || r == "parent_labelled" || r == "parent_unscoped")
        prov.push_back(r);
      else if (r != "leaf_menu_mismatch")
        kept.push_back(r);
    }
    if (kept != own.reasons)
      throw std::runtime_error("next_street.parent_query_scope is not a label of the profile's query (its root, menus "
                               "and deck give " + query_scope_label(own) + ")");
    if (spr_label_text(given.spr) != spr_label_text(own.spr))
      throw std::runtime_error("next_street.parent_query_scope.spr " + spr_label_text(given.spr) +
                               " is not the profile root's SPR " + spr_label_text(own.spr));
    if (prof.query_scope.empty()) {
      std::vector<std::string> want;
      std::string why = "not a v1 root: no provenance reason applies";
      if (at_v1_root(prof.root, own)) {
        const V1GeneratorCheck g = v1_generator_check(prof.root, prof.ranges);
        const V1GeneratorCheck c = config_ranges ? v1_generator_check(prof.root, ranges) : g;
        if (!g.board.empty()) want.push_back("board_off_generator");
        if (g.family.empty() || c.family.empty()) want.push_back("ranges_off_generator");
        why = "the profile's ranges: " + (g.family.empty() ? g.why : g.family) +
              (config_ranges ? "; the config's: " + (c.family.empty() ? c.why : c.family) : std::string()) +
              (g.board.empty() ? std::string() : "; the board: " + g.board);
      }
      if (prov != want) {
        std::string w;
        for (const std::string& r : want) w += (w.empty() ? "" : ", ") + r;
        throw std::runtime_error("next_street.parent_query_scope: the profile carries no label, so the given label's "
                                 "provenance reasons must be those v1's generator gives its root and ranges as a root "
                                 "query's, [" + w + "] (" + why + "); parent_labelled / parent_unscoped cannot be shown "
                                 "from an unlabelled export");
      }
    }
    parent_label = text;
  }
  const Tree tree(prof.root, prof.abs);
  const uint64_t street_digest = profile_street_digest(tree, prof, "");
  if (cfg.has("expect_street_digest") && digest_hex(street_digest) != cfg.at("expect_street_digest").str)
    throw std::runtime_error("profile street digest " + digest_hex(street_digest) + " != expect_street_digest " +
                             cfg.at("expect_street_digest").str);
  const bool configs = nc.has("nodes");
  std::vector<std::string> want;
  if (configs) {
    if (nc.at("nodes").type != Json::kArray || nc.at("nodes").arr.empty())
      throw std::runtime_error("next_street.nodes: a non-empty array of next-street root histories");
    for (const Json& x : nc.at("nodes").arr) {
      if (x.type != Json::kString) throw std::runtime_error("next_street.nodes: strings only");
      want.push_back(x.str);
    }
  }
  const std::vector<NextStreetCell> cells = next_street_cells(tree, prof, ranges, deck, configs);
  std::filesystem::create_directories(out);
  // The root's masses and compatible pair mass (street_reach's root: board and out-of-deck hands 0).
  std::array<std::vector<double>, 2> root = ranges;
  const uint64_t bm = card_mask(prof.root.board);
  for (int h = 0; h < kNumHands; ++h) {
    const auto& hc = hands().cards[h];
    const uint64_t m = (1ull << hc[0]) | (1ull << hc[1]);
    if ((m & bm) || (m & ~deck)) root[0][h] = root[1][h] = 0;
  }
  double root_mass[2] = {0, 0};
  for (int q = 0; q < 2; ++q)
    for (double x : root[q]) root_mass[q] += x;
  long root_pairs = 0;
  const double root_w = pair_mass_1326(root[0], root[1], &root_pairs);
  int decision_cells = 0, chance_nodes = 0, last = -1;
  for (const NextStreetCell& c : cells) {
    decision_cells += c.decision;
    if (c.chance_node != last) ++chance_nodes, last = c.chance_node;
  }
  std::ostringstream files;
  if (!configs) {
    std::ofstream s(out + "/stats.jsonl");
    s.precision(17);
    for (const NextStreetCell& c : cells) {
      s << "{\"node\": " << json_escape(c.node) << ", \"leaf\": " << json_escape(c.history) << ", \"card\": \""
        << card_str(c.card) << "\", \"decision\": " << (c.decision ? "true" : "false") << ", \"mass\": [" << c.mass[0]
        << ", " << c.mass[1] << "], \"pair_mass\": " << c.pair_mass << ", \"pairs\": " << c.pairs;
      if (c.decision) s << ", \"root\": " << state_to_json(c.state);
      s << "}\n";
    }
    if (!s) throw std::runtime_error("next_street: cannot write " + out + "/stats.jsonl");
    files << "[" << json_escape(out + "/stats.jsonl") << "]";
  } else {
    files << "[";
    for (size_t i = 0; i < want.size(); ++i) {
      const auto it = std::find_if(cells.begin(), cells.end(), [&](const NextStreetCell& c) { return c.node == want[i]; });
      if (it == cells.end()) throw std::runtime_error("next_street.nodes: \"" + want[i] + "\" is not a next-street root");
      if (!it->decision) throw std::runtime_error("next_street.nodes: \"" + want[i] + "\" has no next-street decision");
      // The config's ranges are the cell's: profile_node's (nlhe_sl's parent-implied ranges at `node`) on the hands
      // valid there (in the deck, off the next street's board), bit for bit, and 0 elsewhere (profile_node keeps the
      // config's weight on invalid hands, which no solver reads); its root is profile_node's state.
      const ProfileNode pn = profile_node(prof, ranges, want[i]);
      if (!same_on_valid(pn.ranges, it->ranges, card_mask(it->state.board), deck) ||
          state_to_json(pn.state) != state_to_json(it->state))
        throw std::runtime_error("next_street: profile_node and the street reach differ at \"" + want[i] + "\"");
      const std::string path = out + "/next_" + std::to_string(i) + ".json";
      std::ofstream c(path);
      c << "{\"root\": " << state_to_json(it->state) << ", \"abstraction\": " << abstraction_to_json(prof.abs)
        << ", \"ranges\": " << ranges_to_json(it->ranges);
      for (const char* key : {"deck_ranks", "deck_suits"})
        if (cfg.has(key)) c << ", \"" << key << "\": " << json_escape(cfg.at(key).str);
      c << ", \"source\": {\"node\": " << json_escape(want[i]) << ", \"profile_street_digest\": \""
        << digest_hex(street_digest) << "\"";
      // The parent's label (above): the written next-street query takes its stratum (query_contract.h).
      if (!parent_label.empty()) c << ", \"parent_query_scope\": " << parent_label;
      c << "}}\n";
      if (!c) throw std::runtime_error("next_street: cannot write " + path);
      files << (i ? ", " : "") << json_escape(path);
    }
    files << "]";
  }
  std::string binary_sha = "unavailable";
  try {
    binary_sha = sha256_file(binary_path);
  } catch (const std::exception&) {
  }
  std::ostringstream o;
  o.precision(17);
  o << "{\"mode\": \"next_street\", \"rule\": \"sl.h next_street_cells: every street-end chance node reached from the "
       "root without a chance node, every deck card off the board; ranges = profile_node's (the street reach, the "
       "card's hands 0)\", \"cells\": " << cells.size() << ", \"decision_cells\": " << decision_cells
    << ", \"chance_nodes\": " << chance_nodes << ", \"root\": " << state_to_json(prof.root) << ", \"root_mass\": ["
    << root_mass[0] << ", " << root_mass[1] << "], \"root_pair_mass\": " << root_w << ", \"root_pairs\": " << root_pairs
    << ", \"street_digest\": \"" << digest_hex(street_digest) << "\", \"ranges_source\": \""
    << (config_ranges ? std::string("config") : profile_ranges_source(prof)) << "\", \"files\": " << files.str()
    << ", \"provenance\": {\"evaluator_build\": " << json_escape(std::string(nlhe_build_rev) + nlhe_build_options)
    << ", \"evaluator_binary_sha256\": \"" << binary_sha << "\", \"profile\": " << profile_files_json(profile_path, prof)
    << "}";
  // The parent label the written queries carry (contract-r9q), when there is one.
  if (!parent_label.empty()) o << ", \"parent_query_scope\": " << parent_label;
  o << "}";
  return o.str();
}

std::string sl_convert_config(const Json& cfg) {
  const Json& c = cfg.at("convert_dl_strategy");
  const State root = state_from_json(cfg.at("root"));
  const Abstraction abs = abstraction_from_json(cfg.at("abstraction"));
  const uint64_t deck = deck_from_config(cfg);
  const auto ranges = parse_ranges(cfg, card_mask(root.board), deck, false);
  const int iterations = c.at("iterations").as_int();
  const std::string in = c.at("strategy").str, out = c.at("out").str;
  const Tree dl(root, abs, TreeOptions{root.street});
  const auto tables = read_dl_strategy_dump(in, iterations);
  size_t street_nodes = 0;
  uint64_t dl_digest = kFnvBasis;  // dl.h strategy_digest's order: the depth-limited tree's street nodes
  for (int i = 0; i < static_cast<int>(dl.nodes().size()); ++i) {
    const Node& nd = dl.node(i);
    if (nd.type != NodeType::kDecision || nd.chance_depth != 0) continue;
    ++street_nodes;
    const auto it = tables.find(i);
    if (it == tables.end() || it->second.size() != static_cast<size_t>(nd.num_children) * kNumHands)
      throw std::runtime_error(in + ": node " + std::to_string(i) + " missing or of another size than the tree's");
    dl_digest = fnv_floats(dl_digest, it->second.data(), it->second.size());
  }
  if (tables.size() != street_nodes)
    throw std::runtime_error(in + ": the record has " + std::to_string(tables.size()) + " nodes, the tree " +
                             std::to_string(street_nodes));
  // A refused conversion leaves OUT as it was (review 2026-09-30 item 9): the expected digest is checked against the
  // dump's before anything is written (the converted profile's must equal the dump's, checked below), and the profile
  // is written under temporary names (OUT.tmp.json / .bin), renamed to OUT only after every check.
  if (c.has("expect_street_digest") && digest_hex(dl_digest) != c.at("expect_street_digest").str)
    throw std::runtime_error("converted profile: street digest " + digest_hex(dl_digest) +
                             " != expect_street_digest " + c.at("expect_street_digest").str);
  const std::string tmp = out + ".tmp";
  ExchangeProfile prof;
  uint64_t street_digest = 0;
  try {
    write_street_profile(tmp, dl, ranges, tables);
    // Read back and digest in the full tree's order (what nlhe_sl locks): equal to the dump's order digest.
    prof = read_exchange_profile(tmp);
    street_digest = profile_street_digest(Tree(root, abs), prof, "");
    if (street_digest != dl_digest)
      throw std::runtime_error("converted profile: full-tree street digest " + digest_hex(street_digest) +
                               " != the dump's " + digest_hex(dl_digest));
    // Publish. OUT.json is what a reader opens first, and nothing in it pins OUT.bin (read_exchange_profile checks only
    // that the offsets fit), so a new .bin under the old .json of the same tree would read silently. The old OUT.json
    // is therefore removed before OUT.bin is replaced, and the new one renamed last: a failure or crash in between
    // leaves OUT without a .json (refused: "cannot read profile"), never a mixed pair.
    std::error_code ec;
    std::filesystem::remove(out + ".json", ec);  // false without error when there is none
    if (ec) throw std::runtime_error("convert_dl_strategy: cannot remove the old " + out + ".json: " + ec.message());
    for (const char* ext : {".bin", ".json"})
      if (std::rename((tmp + ext).c_str(), (out + ext).c_str()) != 0)
        throw std::runtime_error("convert_dl_strategy: cannot rename " + tmp + ext + " to " + out + ext);
  } catch (...) {
    std::remove((tmp + ".json").c_str());
    std::remove((tmp + ".bin").c_str());
    throw;
  }
  std::ostringstream o;
  o << "{\"mode\": \"convert_dl_strategy\", \"strategy\": " << json_escape(in) << ", \"strategy_sha256\": \""
    << sha256_file(in) << "\", \"iterations\": " << iterations << ", \"nodes\": " << street_nodes
    << ", \"street_digest\": \"" << digest_hex(street_digest) << "\", \"out\": " << profile_files_json(out, prof)
    << ", \"build\": " << json_escape(std::string(nlhe_build_rev) + nlhe_build_options) << "}";
  return o.str();
}

}  // namespace nlhe
