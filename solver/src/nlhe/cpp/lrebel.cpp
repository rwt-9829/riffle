#include "lrebel.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "config.h"
#include "json.h"
#include "query_contract.h"

namespace nlhe {

BeliefRule belief_rule_from_name(const std::string& s) {
  if (s == "pibar") return BeliefRule::kAverage;
  if (s == "pi") return BeliefRule::kIterate;
  if (s == "refresh") return BeliefRule::kRefresh;
  throw std::runtime_error("belief rule must be \"pibar\", \"pi\" or \"refresh\" (got \"" + s + "\")");
}

const char* belief_rule_name(BeliefRule r) {
  switch (r) {
    case BeliefRule::kAverage: return "pibar";
    case BeliefRule::kIterate: return "pi";
    case BeliefRule::kRefresh: return "refresh";
  }
  return "?";
}

DLTape::DLTape(const Tree& dl_tree, Solver& solver, const SolverParams& params, TapeOptions opt)
    : tree_(dl_tree), solver_(solver), opt_(opt), gamma_(params.gamma) {
  // The average weighs update u by u^gamma under every Algo (Solver::update_player: dstrat_ = ((u - 1) / u)^gamma for DCFR,
  // PCFR+ and PDCFR+ alike; probe-cfrvar, 2026-10-28, admits the predictive ones), so only resets break the window.
  if (params.reset_average_pow4)
    throw std::runtime_error("DLTape: no power-of-4 average resets (the averaging window must be every update)");
  if (solver.iteration() != 0) throw std::runtime_error("DLTape: the solver must not have run");
  if (opt.policy_player < -2 || opt.policy_player > 1) throw std::runtime_error("DLTape: policy_player -2, -1, 0 or 1");
  ids_ = solver.hand_ids();
  n_ = static_cast<int>(ids_.size());
  leaf_of_node_.assign(tree_.nodes().size(), -1);
  pnode_slot_.assign(tree_.nodes().size(), -1);
  for (int i = 0; i < static_cast<int>(tree_.nodes().size()); ++i) {
    const Node& nd = tree_.node(i);
    if (nd.chance_depth != 0 || nd.type == NodeType::kChance)
      throw std::runtime_error("DLTape: a depth-limited tree without chance nodes is required");
    if (nd.type == NodeType::kLeaf) {
      leaf_of_node_[i] = static_cast<int>(leaves_.size());
      leaves_.push_back(i);
    } else if (nd.type == NodeType::kDecision && opt.policy_player >= -1 &&
               (opt.policy_player == -1 || opt.policy_player == nd.player)) {
      pnode_slot_[i] = static_cast<int>(pnodes_.size());
      pnodes_.push_back(i);
      poff_.push_back(pblock_);
      pblock_ += static_cast<size_t>(nd.num_children) * n_;
    }
  }
  if (leaves_.empty()) throw std::runtime_error("DLTape: the tree has no depth-limit leaves");
  refresh_of_u_.push_back(-1);  // index 0 unused
}

int DLTape::leaf_index(int node) const {
  return node >= 0 && node < static_cast<int>(leaf_of_node_.size()) ? leaf_of_node_[node] : -1;
}

LeafBatchFn DLTape::wrap(LeafBatchFn inner) {
  return [this, inner](const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
    inner(items, v0, v1);
    if (!in_iteration_ || !opt_.refresh_beliefs) return;
    if (++calls_this_iteration_ > 1)
      throw std::runtime_error("DLTape: two leaf calls in one iteration (refresh beliefs need leaf_share)");
    if (items.size() != leaves_.size()) throw std::runtime_error("DLTape: a leaf call without every leaf");
    const size_t block = leaves_.size() * 2 * static_cast<size_t>(n_);
    std::vector<float>& dst = opt_.reservoir ? latest_refresh_ : refresh_;
    const size_t base = opt_.reservoir ? 0 : refresh_.size();
    dst.resize(base + block);
    for (const LeafItem& it : items) {
      const int li = leaf_index(it.node);
      if (li < 0) throw std::runtime_error("DLTape: a leaf call at an unknown node");
      for (int p = 0; p < 2; ++p)
        std::memcpy(dst.data() + base + (static_cast<size_t>(li) * 2 + p) * n_, it.reach[p], sizeof(float) * n_);
    }
    if (opt_.reservoir) latest_refresh_iter_ = T_ + 1;
    else refresh_iter_.push_back(T_ + 1);
  };
}

void DLTape::snapshot_leaves(std::vector<float>* dst, size_t at) {
  const size_t block = leaves_.size() * 2 * static_cast<size_t>(n_);
  if (dst->size() < (at + 1) * block) dst->resize((at + 1) * block);
  float* out = dst->data() + at * block;
  for (size_t li = 0; li < leaves_.size(); ++li)
    for (int p = 0; p < 2; ++p) {
      const std::vector<double> r = solver_.leaf_range(leaves_[li], p);
      float* o = out + (li * 2 + p) * n_;
      for (int h = 0; h < n_; ++h) o[h] = static_cast<float>(r[ids_[h]]);  // exact: leaf reaches are float
    }
}

double lrebel_unit(uint64_t seed, int u) {
  uint64_t z = (seed ^ (static_cast<uint64_t>(u) * 0x9E3779B97F4A7C15ull)) + 0x9E3779B97F4A7C15ull;  // splitmix64
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return static_cast<double>(z >> 11) * 0x1.0p-53;
}

int DLTape::run(int iterations, const std::function<bool()>& stop) {
  const size_t block = leaves_.size() * 2 * static_cast<size_t>(n_);
  if (!opt_.reservoir && iterations > 0) {  // no reallocation while recording
    const size_t upd = static_cast<size_t>(T_) + iterations;
    if (opt_.iterate_beliefs) x_.reserve(upd * block);
    if (opt_.average_beliefs) xbar_.reserve(upd * block);
    if (!pnodes_.empty()) policies_.reserve(upd * pblock_);
  }
  int done = 0;
  using Clock = std::chrono::steady_clock;
  for (int it = 0; it < iterations; ++it) {
    if (stop && stop()) break;
    const auto o0 = Clock::now();
    const int u = T_ + 1;
    bool keep = true;
    if (opt_.reservoir) {
      const double w = std::pow(static_cast<double>(u), gamma_);
      wsum_ += w;
      keep = lrebel_reservoir_keep(opt_.reservoir_seed, u, w, wsum_);  // always at u = 1
    }
    const size_t at = opt_.reservoir ? 0 : static_cast<size_t>(u - 1);
    if (keep && opt_.iterate_beliefs) {
      solver_.forward_reaches(false);  // pi^u: both players' policies at the start of iteration u
      snapshot_leaves(&x_, at);
    }
    if (keep && !pnodes_.empty()) {
      if (policies_.size() < (at + 1) * pblock_) policies_.resize((at + 1) * pblock_);
      for (size_t k = 0; k < pnodes_.size(); ++k) {
        const std::vector<float> pol = solver_.current_policy(pnodes_[k]);
        std::memcpy(policies_.data() + at * pblock_ + poff_[k], pol.data(), sizeof(float) * pol.size());
      }
    }
    in_iteration_ = true;
    calls_this_iteration_ = 0;
    const auto o1 = Clock::now();
    try {
      solver_.run(1);
    } catch (...) {
      in_iteration_ = false;
      throw;
    }
    const auto o2 = Clock::now();
    in_iteration_ = false;
    ++T_;
    if (keep && opt_.average_beliefs) {
      solver_.forward_reaches(true);  // pibar^u: the running average after update u
      snapshot_leaves(&xbar_, at);
    }
    if (opt_.refresh_beliefs) {
      if (opt_.reservoir) {
        if (latest_refresh_iter_ == 0) throw std::runtime_error("DLTape: no leaf call at iteration 1");
        if (keep) {
          refresh_ = latest_refresh_;
          refresh_iter_.assign(1, latest_refresh_iter_);
        }
      } else {
        if (refresh_iter_.empty()) throw std::runtime_error("DLTape: no leaf call at iteration 1");
        refresh_of_u_.push_back(num_refresh() - 1);
      }
    }
    if (keep && opt_.reservoir) {
      drawn_ = u;
      ++replacements_;
    }
    overhead_s_ += std::chrono::duration<double>(o1 - o0).count() +
                   std::chrono::duration<double>(Clock::now() - o2).count();
    ++done;
  }
  return done;
}

size_t DLTape::slot(int u) const {
  if (u < 1 || u > T_) throw std::runtime_error("DLTape: update index out of range");
  if (!opt_.reservoir) return static_cast<size_t>(u - 1);
  if (u != drawn_) throw std::runtime_error("DLTape: a reservoir tape holds only its draw");
  return 0;
}

double DLTape::weight(int u) const {
  if (u < 1 || u > T_) throw std::runtime_error("DLTape: update index out of range");
  return std::pow(static_cast<double>(u), gamma_);
}

std::vector<double> DLTape::q() const {
  std::vector<double> q(T_ + 1, 0.0);
  double W = 0;
  for (int u = 1; u <= T_; ++u) W += (q[u] = weight(u));
  for (int u = 1; u <= T_; ++u) q[u] /= W;
  return q;
}

const float* DLTape::x(int u, int li, int p) const {
  if (!opt_.iterate_beliefs) throw std::runtime_error("DLTape: iterate beliefs were not recorded");
  if (li < 0 || li >= static_cast<int>(leaves_.size()) || p < 0 || p > 1) throw std::runtime_error("DLTape::x: index");
  return x_.data() + ((slot(u) * leaves_.size() + li) * 2 + p) * n_;
}

const float* DLTape::xbar(int u, int li, int p) const {
  if (!opt_.average_beliefs) throw std::runtime_error("DLTape: average beliefs were not recorded");
  if (li < 0 || li >= static_cast<int>(leaves_.size()) || p < 0 || p > 1) throw std::runtime_error("DLTape::xbar: index");
  return xbar_.data() + ((slot(u) * leaves_.size() + li) * 2 + p) * n_;
}

int DLTape::refresh_index(int u) const {
  if (!opt_.refresh_beliefs) throw std::runtime_error("DLTape: refresh beliefs were not recorded");
  if (opt_.reservoir) {
    slot(u);  // throws unless u is the draw
    return 0;
  }
  if (u < 1 || u > T_) throw std::runtime_error("DLTape::refresh_index: update index out of range");
  return refresh_of_u_[u];
}

const float* DLTape::refresh(int k, int li, int p) const {
  if (!opt_.refresh_beliefs) throw std::runtime_error("DLTape: refresh beliefs were not recorded");
  if (k < 0 || k >= num_refresh() || li < 0 || li >= static_cast<int>(leaves_.size()) || p < 0 || p > 1)
    throw std::runtime_error("DLTape::refresh: index out of range");
  return refresh_.data() + ((static_cast<size_t>(k) * leaves_.size() + li) * 2 + p) * n_;
}

const float* DLTape::policy(int u, int node) const {
  if (node < 0 || node >= static_cast<int>(pnode_slot_.size()) || pnode_slot_[node] < 0)
    throw std::runtime_error("DLTape::policy: node not recorded");
  return policies_.data() + slot(u) * pblock_ + poff_[pnode_slot_[node]];
}

const float* DLTape::belief(BeliefRule rule, int u, int li, int p) const {
  switch (rule) {
    case BeliefRule::kAverage: return xbar(u, li, p);
    case BeliefRule::kIterate: return x(u, li, p);
    case BeliefRule::kRefresh: return refresh(refresh_index(u), li, p);
  }
  throw std::runtime_error("DLTape::belief: unknown rule");
}

size_t DLTape::bytes() const {
  return sizeof(float) * (x_.capacity() + xbar_.capacity() + refresh_.capacity() + policies_.capacity() +
                          latest_refresh_.capacity()) +
         sizeof(int) * (refresh_iter_.capacity() + refresh_of_u_.capacity());
}

uint64_t lrebel_seat_seed(const std::string& seed, int seat) {
  const std::string s = seed + "|" + std::to_string(seat);
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

int lrebel_reservoir_draw(int T, double gamma, uint64_t seed) {
  double wsum = 0;
  int held = 0;
  for (int u = 1; u <= T; ++u) {
    const double w = std::pow(static_cast<double>(u), gamma);
    wsum += w;
    if (lrebel_reservoir_keep(seed, u, w, wsum)) held = u;
  }
  return held;
}

int lrebel_draw(const std::vector<double>& q, uint64_t seed_hash) {
  if (q.size() < 2) throw std::runtime_error("lrebel_draw: empty support");
  uint64_t z = seed_hash + 0x9E3779B97F4A7C15ull;  // splitmix64
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  const double U = static_cast<double>(z >> 11) * 0x1.0p-53;  // [0, 1)
  double cum = 0;
  int last = -1;
  for (size_t u = 1; u < q.size(); ++u) {
    if (!(q[u] >= 0)) throw std::runtime_error("lrebel_draw: negative weight");
    if (q[u] > 0) last = static_cast<int>(u);
    cum += q[u];
    if (U < cum && q[u] > 0) return static_cast<int>(u);
  }
  if (last < 0) throw std::runtime_error("lrebel_draw: no positive weight");
  return last;  // rounding: U at or beyond the accumulated total
}

double lrebel_pair_mass(const std::vector<double>& r0, const std::vector<double>& r1, long* pairs) {
  const auto& H = hands();
  double T1 = 0, CS[kNumCards] = {0};
  long N1 = 0, NC[kNumCards] = {0};
  for (int h = 0; h < kNumHands; ++h) {
    if (!(r1[h] > 0)) continue;
    T1 += r1[h];
    CS[H.cards[h][0]] += r1[h];
    CS[H.cards[h][1]] += r1[h];
    ++N1, ++NC[H.cards[h][0]], ++NC[H.cards[h][1]];
  }
  double m = 0;
  long cnt = 0;
  for (int h = 0; h < kNumHands; ++h) {
    if (!(r0[h] > 0)) continue;
    const int a = H.cards[h][0], b = H.cards[h][1];
    const long c = N1 - NC[a] - NC[b] + (r1[h] > 0);
    if (c <= 0) continue;
    cnt += c;
    m += r0[h] * (T1 - CS[a] - CS[b] + (r1[h] > 0 ? r1[h] : 0.0));
  }
  if (pairs) *pairs = cnt;
  return cnt > 0 ? m : 0.0;
}

RiverBelief river_belief(const std::array<std::vector<double>, 2>& leaf_belief, const std::vector<int>& river_board,
                         uint64_t deck) {
  RiverBelief rb;
  const uint64_t bm = card_mask(river_board);
  std::vector<uint8_t> valid(kNumHands);
  for (int h = 0; h < kNumHands; ++h) {
    const auto& hc = hands().cards[h];
    valid[h] = (deck >> hc[0] & 1) && (deck >> hc[1] & 1) && !(bm >> hc[0] & 1) && !(bm >> hc[1] & 1);
  }
  for (int q = 0; q < 2; ++q) {
    if (leaf_belief[q].size() != static_cast<size_t>(kNumHands)) throw std::runtime_error("river_belief: 1326 layout");
    rb.ranges[q].assign(kNumHands, 0.0);
    for (int h = 0; h < kNumHands; ++h)
      if (valid[h] && leaf_belief[q][h] > 0) rb.ranges[q][h] = leaf_belief[q][h], rb.mass[q] += leaf_belief[q][h];
  }
  for (int q = 0; q < 2; ++q)
    if (rb.mass[q] <= 1e-12) {
      rb.fell_back[q] = true;
      for (int h = 0; h < kNumHands; ++h) rb.ranges[q][h] = valid[h] ? 1.0 : 0.0;
    }
  if (!rb.fell_back[0] && !rb.fell_back[1]) {
    long pairs = 0;
    lrebel_pair_mass(rb.ranges[0], rb.ranges[1], &pairs);
    if (pairs == 0) {
      rb.incompatible = true;
      for (int q = 0; q < 2; ++q)
        for (int h = 0; h < kNumHands; ++h) rb.ranges[q][h] = valid[h] ? 1.0 : 0.0;
    }
  }
  return rb;
}

State lrebel_river_state(const Tree& dl_tree, int leaf_node, int card) {
  const Node& leaf = dl_tree.node(leaf_node);
  if (leaf.type != NodeType::kLeaf) throw std::runtime_error("lrebel_river_state: not a depth-limit leaf");
  const State& root = dl_tree.root();
  if (root.board.size() != 4) throw std::runtime_error("lrebel_river_state: turn roots only");
  State s;
  s.street = kRiver;
  s.board = root.board;
  s.board.push_back(card);
  s.pot_start = leaf.pot;
  s.stack[0] = leaf.stack[0];
  s.stack[1] = leaf.stack[1];
  return s;
}

namespace {

uint64_t fnv_bytes(uint64_t h, const float* x, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t b;
    std::memcpy(&b, &x[i], sizeof(b));
    h = (h ^ b) * 1099511628211ull;
  }
  return h;
}

std::string hex64(uint64_t d) {
  char b[17];
  std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(d));
  return b;
}

}  // namespace

LRebelState lrebel_make_state(const Tree& dl_tree, const DLTape& tape, const State& root, const Abstraction& abs,
                              uint64_t deck, BeliefRule rule, int seat, const std::string& seed,
                              const std::string& dl_digest, int u) {
  if (seat != 0 && seat != 1) throw std::runtime_error("lrebel: seat must be 0 or 1");
  if (tape.T() < 1) throw std::runtime_error("lrebel: the tape holds no iteration");
  LRebelState st;
  st.root = root;
  st.abs = abs;
  st.deck = deck;
  st.rule = rule;
  st.seat = seat;
  st.seed = seed;
  st.dl_digest = dl_digest;
  st.T = tape.T();
  const std::vector<double> q = tape.q();
  if (u < 0 || u > tape.T()) throw std::runtime_error("lrebel: draw u outside 1..T");
  if (tape.reservoir()) {
    if (tape.options().reservoir_seed != lrebel_seat_seed(seed, seat))
      throw std::runtime_error("lrebel: the reservoir tape was not seeded with this seat's seed");
    if (u != 0 && u != tape.drawn_u()) throw std::runtime_error("lrebel: a reservoir tape holds only its own draw");
    st.u = tape.drawn_u();
  } else {
    st.u = u > 0 ? u : lrebel_draw(q, lrebel_seat_seed(seed, seat));
  }
  st.q_u = q[st.u];
  const std::vector<int>& ids = tape.hand_ids();
  for (int node : tape.leaves()) {
    const int li = tape.leaf_index(node);
    st.leaf_history.push_back(dl_tree.history(node, {}));
    std::array<std::vector<float>, 2> b;
    for (int p = 0; p < 2; ++p) {
      b[p].assign(kNumHands, 0.0f);
      const float* src = tape.belief(rule, st.u, li, p);
      for (size_t h = 0; h < ids.size(); ++h) b[p][ids[h]] = src[h];
    }
    st.belief.push_back(std::move(b));
  }
  for (int i = 0; i < static_cast<int>(dl_tree.nodes().size()); ++i) {
    const Node& nd = dl_tree.node(i);
    if (nd.type != NodeType::kDecision || nd.player != seat) continue;
    const float* pol = tape.policy(st.u, i);  // throws when the seat's policies were not recorded
    const int A = nd.num_children;
    // Hands outside the solver (never held by either player at the root) play the uniform row, as average_strategy.
    std::vector<float> full(static_cast<size_t>(A) * kNumHands, 1.0f / A);
    for (int a = 0; a < A; ++a)
      for (size_t h = 0; h < ids.size(); ++h) full[static_cast<size_t>(a) * kNumHands + ids[h]] = pol[a * ids.size() + h];
    st.node_history.push_back(dl_tree.history(i, {}));
    st.policy.push_back(std::move(full));
  }
  return st;
}

namespace {

// The state's float payload (layout: LRebelState) and, optionally, its header's leaf and node lists.
std::vector<float> state_payload(const LRebelState& st, std::ostringstream* leaves, std::ostringstream* nodes) {
  std::vector<float> payload;
  for (size_t i = 0; i < st.belief.size(); ++i) {
    if (leaves)
      *leaves << (i ? ", " : "") << "{\"history\": " << json_escape(st.leaf_history[i]) << ", \"offset\": "
              << payload.size() << "}";
    for (int p = 0; p < 2; ++p) payload.insert(payload.end(), st.belief[i][p].begin(), st.belief[i][p].end());
  }
  for (size_t i = 0; i < st.policy.size(); ++i) {
    if (nodes)
      *nodes << (i ? ", " : "") << "{\"history\": " << json_escape(st.node_history[i]) << ", \"actions\": "
             << st.policy[i].size() / kNumHands << ", \"offset\": " << payload.size() << "}";
    payload.insert(payload.end(), st.policy[i].begin(), st.policy[i].end());
  }
  return payload;
}

}  // namespace

std::string lrebel_state_payload_digest(const LRebelState& st) {
  const std::vector<float> payload = state_payload(st, nullptr, nullptr);
  return hex64(fnv_bytes(1469598103934665603ull, payload.data(), payload.size()));
}

std::string lrebel_table_digest(const std::vector<float>& table) {
  return hex64(fnv_bytes(1469598103934665603ull, table.data(), table.size()));
}

std::string write_lrebel_state(const std::string& path, const LRebelState& st) {
  std::ostringstream leaves, nodes;
  const std::vector<float> payload = state_payload(st, &leaves, &nodes);
  const std::string digest = hex64(fnv_bytes(1469598103934665603ull, payload.data(), payload.size()));
  std::ostringstream h;
  h.precision(17);
  h << "{\"format\": \"nlhe-lrebel-state-1\", \"root\": " << state_to_json(st.root)
    << ", \"abstraction\": " << abstraction_to_json(st.abs) << ", \"deck\": \"" << hex64(st.deck)
    << "\", \"rule\": \"" << belief_rule_name(st.rule) << "\", \"seat\": " << st.seat << ", \"seed\": "
    << json_escape(st.seed) << ", \"u\": " << st.u << ", \"T\": " << st.T << ", \"q_u\": " << st.q_u
    << ", \"dl_digest\": " << json_escape(st.dl_digest);
  // The turn query's label (query_contract.h query_scope_label), always: a state's later queries take it from here.
  if (st.query_scope.empty()) throw std::runtime_error("lrebel state: the turn query's label is required");
  h << ", \"query_scope\": " << st.query_scope;
  h << ", \"floats\": " << payload.size()
    << ", \"payload_fnv\": \"" << digest << "\", \"leaves\": [" << leaves.str() << "], \"nodes\": [" << nodes.str()
    << "]}\n";
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const std::string hs = h.str();
    f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
    f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size() * sizeof(float)));
    if (!f) throw std::runtime_error("cannot write " + tmp);
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + tmp);
  return digest;
}

LRebelState read_lrebel_state(const std::string& path, std::string* payload_digest) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open lrebel state " + path);
  std::string line;
  std::getline(f, line);
  const Json h = Json::parse(line);
  if (h.get_str("format", "") != "nlhe-lrebel-state-1") throw std::runtime_error(path + " is not an lrebel state");
  LRebelState st;
  st.root = state_from_json(h.at("root"));
  st.abs = abstraction_from_json(h.at("abstraction"));
  st.deck = std::stoull(h.at("deck").str, nullptr, 16);
  st.rule = belief_rule_from_name(h.at("rule").str);
  st.seat = h.at("seat").as_int();
  st.seed = h.at("seed").str;
  st.u = h.at("u").as_int();
  st.T = h.at("T").as_int();
  st.q_u = h.at("q_u").num;
  st.dl_digest = h.at("dl_digest").str;
  // The turn query's label (contract-r9q): required (a state written before it holds a labelled parent at most, and
  // not whether its turn query's ranges were on v1's generator: refused, fail closed), parsed, and checked against
  // what the state's root, abstraction and deck give (lrebel.h LRebelState::query_scope); kept in
  // query_scope_label's text.
  if (h.has("parent_query_scope") || !h.has("query_scope"))
    throw std::runtime_error(path + ": an L-rebel state without its turn query's label (\"query_scope\"; written by "
                             "a build before contract-r9q): re-run the turn query");
  {
    const QueryScope got = parse_query_scope(h.at("query_scope"), path + ": query_scope", 0, true);
    const QueryScope own = query_scope(st.root, st.abs, st.deck, LeafMenu::kTurnNet);
    std::vector<std::string> kept, prov;
    for (const std::string& r : got.reasons)
      (r == "board_off_generator" || r == "ranges_off_generator" || r == "parent_labelled" || r == "parent_unscoped"
           ? prov
           : kept)
          .push_back(r);
    auto spr_text = [](double x) {  // as query_scope_object prints it
      std::ostringstream o;
      o.precision(12);
      o << x;
      return o.str();
    };
    bool ok = kept == own.reasons && spr_text(got.spr) == spr_text(own.spr);
    for (const std::string& r : prov) ok = ok && (r == "parent_labelled" || at_v1_root(st.root, own));
    if (!ok)
      throw std::runtime_error(path + ": query_scope is not the label of this state's turn query (its root, menus and "
                               "deck give " + query_scope_label(own) + ")");
    st.query_scope = query_scope_label(got);
  }
  const size_t nf = static_cast<size_t>(h.at("floats").num);
  std::vector<float> payload(nf);
  if (!f.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(nf * sizeof(float))))
    throw std::runtime_error(path + ": truncated payload");
  const std::string digest = hex64(fnv_bytes(1469598103934665603ull, payload.data(), payload.size()));
  if (digest != h.at("payload_fnv").str) throw std::runtime_error(path + ": payload digest mismatch");
  if (payload_digest) *payload_digest = digest;
  auto slice = [&](size_t off, size_t len) {
    if (off + len > nf) throw std::runtime_error(path + ": offset outside the payload");
    return std::vector<float>(payload.begin() + off, payload.begin() + off + len);
  };
  for (const Json& l : h.at("leaves").arr) {
    const size_t off = static_cast<size_t>(l.at("offset").num);
    st.leaf_history.push_back(l.at("history").str);
    st.belief.push_back({slice(off, kNumHands), slice(off + kNumHands, kNumHands)});
  }
  for (const Json& n : h.at("nodes").arr) {
    st.node_history.push_back(n.at("history").str);
    st.policy.push_back(slice(static_cast<size_t>(n.at("offset").num),
                              static_cast<size_t>(n.at("actions").num) * kNumHands));
  }
  return st;
}

}  // namespace nlhe
