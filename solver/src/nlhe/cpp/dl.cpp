#include "dl.h"
#ifdef _WIN32
#include <windows.h>
#endif

#include "json.h"
#include "net.h"
#include "product.h"

#include <omp.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>

namespace nlhe {

LeafRecorder::LeafRecorder(const std::string& path, std::vector<int> deck_hands, double prob, uint64_t seed)
    : deck_hands_(std::move(deck_hands)), pos_(kNumHands, -1), prob_(prob), rng_(seed) {
  f_ = std::fopen(path.c_str(), "wb");
  if (!f_) throw std::runtime_error("cannot open " + path);
  std::string hdr = "{\"hands\": [";
  for (size_t i = 0; i < deck_hands_.size(); ++i) {
    hdr += (i ? "," : "") + std::to_string(deck_hands_[i]);
    pos_[deck_hands_[i]] = static_cast<int>(i);
  }
  hdr += "]}\n";
  std::fwrite(hdr.data(), 1, hdr.size(), f_);
}

LeafRecorder::~LeafRecorder() {
  if (f_) std::fclose(f_);
}

void LeafRecorder::record(const LeafItem& it, const std::vector<int>& local_ids, const std::vector<float>& v0,
                          const std::vector<float>& v1) {
  if (prob_ < 1.0 && std::uniform_real_distribution<double>(0, 1)(rng_) >= prob_) return;
  const size_t m = deck_hands_.size();
  int32_t head[8] = {-1, -1, -1, -1, -1, it.pot, it.stack[0], it.stack[1]};
  for (size_t i = 0; i < it.board.size() && i < 5; ++i) head[i] = it.board[i];
  std::vector<float> buf(4 * m, 0.0f);
  for (size_t h = 0; h < local_ids.size(); ++h) {
    const int p = pos_[local_ids[h]];
    if (p < 0) continue;
    buf[p] = it.reach[0][h];
    buf[m + p] = it.reach[1][h];
    buf[2 * m + p] = v0[h];
    buf[3 * m + p] = v1[h];
  }
  std::fwrite(head, sizeof(head), 1, f_);
  std::fwrite(buf.data(), sizeof(float), buf.size(), f_);
  ++written_;
}

LeafReplay::LeafReplay(const std::string& path, const std::vector<int>& hand_ids, LeafBatchFn live, LeafRecorder* rec)
    : path_(path), ids_(hand_ids), live_(std::move(live)), rec_(rec) {
  f_ = std::fopen(path.c_str(), "rb");
  if (!f_) throw std::runtime_error("flop_oracle_replay: cannot open " + path);
  std::string line;
  for (int c; (c = std::fgetc(f_)) != EOF && c != '\n';) line.push_back(static_cast<char>(c));
  const Json h = Json::parse(line);
  if (!h.has("hands")) throw std::runtime_error("flop_oracle_replay: " + path + " is not a leaf-record file");
  std::vector<int> hs;
  for (const Json& v : h.at("hands").arr) hs.push_back(v.as_int());
  if (hs != ids_)
    throw std::runtime_error("flop_oracle_replay: the record's hand list differs from the solve's (" +
                             std::to_string(hs.size()) + " against " + std::to_string(ids_.size()) + " hands)");
  start_ = std::ftell(f_);
  std::fseek(f_, 0, SEEK_END);
  const long bytes = std::ftell(f_) - start_;
  const long rec_bytes = static_cast<long>(sizeof(int32_t) * 8 + 4 * ids_.size() * sizeof(float));
  file_records_ = bytes / rec_bytes;
  std::fseek(f_, start_, SEEK_SET);
  buf_.resize(4 * ids_.size());
}

LeafReplay::~LeafReplay() {
  if (f_) std::fclose(f_);
}

void LeafReplay::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  const long m = static_cast<long>(items.size());
  if (!exhausted_ && next_ + m > file_records_) exhausted_ = true;
  if (exhausted_) {
    if (!live_)
      throw std::runtime_error("flop_oracle_replay: the record ends at call " + std::to_string(calls() + 1) + " (" +
                               std::to_string(file_records_ - next_) + " complete records left, " +
                               std::to_string(m) + " items asked) and flop_oracle_replay_live is false");
    ++live_calls_;
    live_(items, v0, v1);
    return;
  }
  const size_t n = ids_.size();
  for (long i = 0; i < m; ++i) {
    const LeafItem& it = items[i];
    int32_t head[8];
    if (std::fread(head, sizeof(head), 1, f_) != 1 || std::fread(buf_.data(), sizeof(float), buf_.size(), f_) != buf_.size())
      throw std::runtime_error("flop_oracle_replay: read error at record " + std::to_string(next_ + 1));
    int32_t want[8] = {-1, -1, -1, -1, -1, it.pot, it.stack[0], it.stack[1]};
    for (size_t c = 0; c < it.board.size() && c < 5; ++c) want[c] = it.board[c];
    const char* bad = std::memcmp(head, want, sizeof(head)) != 0 ? "board / pot / stacks"
                      : std::memcmp(buf_.data(), it.reach[0], n * sizeof(float)) != 0 ? "player 0's reach"
                      : std::memcmp(buf_.data() + n, it.reach[1], n * sizeof(float)) != 0 ? "player 1's reach"
                                                                                           : nullptr;
    if (bad)
      throw std::runtime_error("flop_oracle_replay: call " + std::to_string(calls() + 1) + " item " +
                               std::to_string(i) + " (record " + std::to_string(next_ + 1) + ") differs from " + path_ +
                               " in " + bad + ": the solve is not the recorded one");
    v0[i].assign(buf_.begin() + 2 * n, buf_.begin() + 3 * n);
    v1[i].assign(buf_.begin() + 3 * n, buf_.begin() + 4 * n);
    ++next_;
  }
  ++replayed_calls_;
  if (rec_)
    for (long i = 0; i < m; ++i) rec_->record(items[i], ids_, v0[i], v1[i]);
}

std::string LeafReplay::json() const {
  return "{\"path\": " + json_escape(path_) + ", \"file_records\": " + std::to_string(file_records_) +
         ", \"replayed_calls\": " + std::to_string(replayed_calls_) + ", \"replayed_records\": " +
         std::to_string(next_) + ", \"live_calls\": " + std::to_string(live_calls_) +
         ", \"live\": " + (live_ ? "true" : "false") + "}";
}

long live_compatible_pairs(const std::vector<double>& r0, const std::vector<double>& r1, uint64_t dead, uint64_t deck) {
  if (r0.size() != static_cast<size_t>(kNumHands) || r1.size() != static_cast<size_t>(kNumHands))
    throw std::runtime_error("live_compatible_pairs: expected 1326 weights");
  auto live = [&](int h) {
    const auto& hc = hands().cards[h];
    const uint64_t m = (1ull << hc[0]) | (1ull << hc[1]);
    return !(m & dead) && (m & deck) == m;
  };
  long n1 = 0, c1[kNumCards] = {0};
  for (int h = 0; h < kNumHands; ++h) {
    if (!live(h) || !(r1[h] > 0)) continue;
    ++n1;
    ++c1[hands().cards[h][0]];
    ++c1[hands().cards[h][1]];
  }
  long pairs = 0;
  for (int h = 0; h < kNumHands; ++h) {
    if (!live(h) || !(r0[h] > 0)) continue;
    pairs += n1 - c1[hands().cards[h][0]] - c1[hands().cards[h][1]] + (r1[h] > 0);
  }
  return pairs;
}

std::vector<LeafRecord> read_leaf_records(const std::string& path, std::vector<int>* hands, long* skip,
                                          long* left) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line;
  std::getline(in, line);
  const Json h = Json::parse(line);
  if (!h.has("hands")) throw std::runtime_error(path + " is not a leaf-record file");
  std::vector<int> hs;
  for (const Json& v : h.at("hands").arr) hs.push_back(v.as_int());
  if (hands->empty()) *hands = hs;
  else if (*hands != hs) throw std::runtime_error("mixed decks");
  const size_t m = hs.size();
  const std::streamoff rec_bytes = static_cast<std::streamoff>(sizeof(LeafRecord::head) + 4 * m * sizeof(float));
  const std::streamoff start = in.tellg();
  in.seekg(0, std::ios::end);
  const long n = static_cast<long>((in.tellg() - start) / rec_bytes);
  const long skipped = std::min(*skip, n);
  *skip -= skipped;
  in.seekg(start + skipped * rec_bytes);
  std::vector<LeafRecord> out;
  std::vector<float> buf(4 * m);
  while (*left > 0) {
    LeafRecord rec;
    if (!in.read(reinterpret_cast<char*>(rec.head), sizeof(rec.head))) break;
    if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)))) break;
    rec.r[0].assign(buf.begin(), buf.begin() + m);
    rec.r[1].assign(buf.begin() + m, buf.begin() + 2 * m);
    out.push_back(std::move(rec));
    --*left;
  }
  return out;
}

double belief_pick_prob(double label_prob, int t, int T, double pow) {
  const double x = T > 0 ? std::min(1.0, std::max(0.0, static_cast<double>(t) / T)) : 1.0;
  return std::min(1.0, std::max(0.0, label_prob * (pow == 0 ? 1.0 : std::pow(x, pow))));
}

long record_final_beliefs(const Tree& tree, const Solver& solver, const State& root, LeafRecorder* rec) {
  const std::vector<int>& ids = solver.hand_ids();
  const std::vector<float> zero(ids.size(), 0.0f);
  std::vector<float> reach[2] = {std::vector<float>(ids.size()), std::vector<float>(ids.size())};
  long n = 0;
  for (int i = 0; i < static_cast<int>(tree.nodes().size()); ++i) {
    const Node& nd = tree.node(i);
    if (!(nd.type == NodeType::kLeaf || (nd.type == NodeType::kChance && nd.chance_depth == 0))) continue;
    const auto rr = solver.node_ranges(i, {});
    LeafItem it;
    it.node = i;
    it.board = root.board;
    it.pot = nd.pot;
    it.stack[0] = nd.stack[0];
    it.stack[1] = nd.stack[1];
    for (int q = 0; q < 2; ++q) {
      for (size_t h = 0; h < ids.size(); ++h) reach[q][h] = static_cast<float>(rr[q][ids[h]]);
      it.reach[q] = reach[q].data();
    }
    rec->record(it, ids, zero, zero);
    ++n;
  }
  return n;
}

// ---- probe-foa: the kept continuation evaluated at other beliefs ----

namespace {

// The item's reaches as the kept solver's root reaches (local hand order), with OracleLeaf's uniform fallback for a
// player without reach; installed by set_root_reach. Returns the local reaches.
std::array<std::vector<float>, 2> kept_set_reach(KeptLeaf& k, const LeafItem& it, const std::vector<int>& ids) {
  if (!k.solver) throw std::runtime_error("kept leaf: no kept solve");
  if (it.node != k.node || it.board != k.board || it.pot != k.pot || it.stack[0] != k.stack[0] ||
      it.stack[1] != k.stack[1])
    throw std::runtime_error("kept leaf: the item is not the kept leaf's public state");
  const std::vector<int>& lid = k.solver->hand_ids();
  std::vector<int> pos(kNumHands, -1);
  for (size_t h = 0; h < ids.size(); ++h) pos[ids[h]] = static_cast<int>(h);
  std::array<std::vector<float>, 2> loc;
  for (int q = 0; q < 2; ++q) {
    loc[q].assign(lid.size(), 0.0f);
    double tot = 0;
    for (size_t j = 0; j < lid.size(); ++j) {
      const int hp = pos[lid[j]];
      if (hp >= 0) tot += loc[q][j] = it.reach[q][hp];
    }
    if (!(tot > 0)) std::fill(loc[q].begin(), loc[q].end(), 1.0f);
  }
  k.solver->set_root_reach(loc[0].data(), loc[1].data());
  return loc;
}

// m(j) = the opponent's reach (local order) over local hands disjoint from local hand j (root_values' sums, in double)
std::vector<double> kept_mass(const std::vector<int>& lid, const std::vector<float>& ro) {
  const auto& H = hands();
  double tot = 0, cs[kNumCards] = {0};
  for (size_t j = 0; j < lid.size(); ++j) {
    tot += ro[j];
    cs[H.cards[lid[j]][0]] += ro[j];
    cs[H.cards[lid[j]][1]] += ro[j];
  }
  std::vector<double> m(lid.size());
  for (size_t j = 0; j < lid.size(); ++j)
    m[j] = tot - cs[H.cards[lid[j]][0]] - cs[H.cards[lid[j]][1]] + ro[j];
  return m;
}

}  // namespace

void kept_leaf_values(KeptLeaf& k, const LeafItem& it, const std::vector<int>& ids, std::vector<float>* v0,
                      std::vector<float>* v1) {
  kept_set_reach(k, it, ids);
  std::vector<double> vals(kNumHands);
  const int n = static_cast<int>(ids.size());
  for (int q = 0; q < 2; ++q) {
    k.solver->policy_values(q, vals.data(), nullptr);
    std::vector<float>& dst = q == 0 ? *v0 : *v1;
    dst.assign(n, 0.0f);
    for (int h = 0; h < n; ++h) dst[h] = static_cast<float>(vals[ids[h]]);
  }
}

KeptEval kept_leaf_eval(KeptLeaf& k, const LeafItem& it, const std::vector<int>& ids, bool best) {
  const auto loc = kept_set_reach(k, it, ids);
  const std::vector<int>& lid = k.solver->hand_ids();
  std::vector<int> lpos(kNumHands, -1);
  for (size_t j = 0; j < lid.size(); ++j) lpos[lid[j]] = static_cast<int>(j);
  const size_t n = ids.size();
  KeptEval e;
  std::vector<double> vals(kNumHands), vbr(kNumHands);
  std::vector<uint8_t> ok(kNumHands), okb(kNumHands);
  for (int p = 0; p < 2; ++p) {
    const std::vector<double> mj = kept_mass(lid, loc[1 - p]);
    k.solver->policy_values(p, vals.data(), ok.data());
    if (best) k.solver->root_values(p, true, vbr.data(), okb.data());
    e.q[p].assign(n, 0.0);
    e.m[p].assign(n, 0.0);
    if (best) e.qbr[p].assign(n, 0.0);
    for (size_t h = 0; h < n; ++h) {
      const int j = lpos[ids[h]];
      if (j < 0) continue;
      e.m[p][h] = mj[j];
      if (ok[ids[h]]) e.q[p][h] = vals[ids[h]] * mj[j];
      if (best && okb[ids[h]]) e.qbr[p][h] = vbr[ids[h]] * mj[j];
    }
    double g = 0, jm = 0;
    for (size_t j = 0; j < lid.size(); ++j) {
      jm += static_cast<double>(loc[p][j]) * mj[j];
      if (best && loc[p][j] > 0) {
        const int id = lid[j];
        const double qb = okb[id] ? vbr[id] * mj[j] : 0.0, qp = ok[id] ? vals[id] * mj[j] : 0.0;
        g += static_cast<double>(loc[p][j]) * (qb - qp);
      }
    }
    if (p == 0) e.joint = jm;
    e.gain[p] = g;
  }
  return e;
}

OracleLeaf::OracleLeaf(OracleOptions opt, std::vector<int> hand_ids)
    : opt_(std::move(opt)), hand_ids_(std::move(hand_ids)), rng_(opt_.seed) {}

void OracleLeaf::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  const int n = static_cast<int>(hand_ids_.size());
  const int m = static_cast<int>(items.size());
  if (keep_ && (opt_.noise_sigma > 0 || opt_.bias_sigma > 0))
    throw std::runtime_error("OracleLeaf: keep (probe-foa) is refused with noise / bias injection");
  if (keep_) {
    // A uniform fallback loses the original zero mask before freeze_unreached_br.
    // Refuse the entire frozen anchor before constructing any solver (and outside
    // OpenMP), rather than keeping uniform-belief policies for off-path hands.
    kept_.clear();
    for (int i = 0; i < m; ++i)
      for (int q = 0; q < 2; ++q) {
        double tot = 0;
        for (int h = 0; h < n; ++h) tot += items[i].reach[q][h];
        if (tot <= 0)
          throw std::runtime_error("OracleLeaf: frozen anchor refused: uniform fallback for entirely zero range at leaf " +
                                   std::to_string(items[i].node) + ", player " + std::to_string(q));
      }
  }
  ++calls_;
  solves_ += m;
  long fallbacks = 0;
  if (keep_) {
    kept_.clear();
    kept_.resize(m);
  }  // probe-foa: one kept solve per item (set_keep)
  // sequential_leaves: no parallel region here, so each leaf solve's own parallel regions use opt_.threads.
  const int outer = opt_.sequential_leaves ? 1 : opt_.threads;
#pragma omp parallel for schedule(dynamic) num_threads(outer) reduction(+ : fallbacks) if (outer > 1)
  for (int i = 0; i < m; ++i) {
    const LeafItem& it = items[i];
    v0[i].assign(n, 0.0f);
    v1[i].assign(n, 0.0f);
    std::array<std::vector<double>, 2> r = {std::vector<double>(kNumHands, 0.0), std::vector<double>(kNumHands, 0.0)};
    double tot[2] = {0, 0};
    for (int q = 0; q < 2; ++q)
      for (int h = 0; h < n; ++h) {
        r[q][hand_ids_[h]] = it.reach[q][h];
        tot[q] += it.reach[q][h];
      }
    // A player who never reaches the leaf still needs values for their hands
    // (the regret of the actions leading here): solve against a uniform
    // fallback belief for that player. The other player's values are then
    // multiplied by zero reach in the caller and do not matter.
    bool fallback = false;
    for (int q = 0; q < 2; ++q)
      if (tot[q] <= 0) {
        std::fill(r[q].begin(), r[q].end(), 1.0);
        fallback = true;
      }
    if (fallback) ++fallbacks;
    State s;
    s.street = static_cast<int>(it.board.size()) == 3 ? kFlop : kTurn;
    s.board = it.board;
    s.pot_start = it.pot;
    s.stack[0] = it.stack[0];
    s.stack[1] = it.stack[1];
    TreeOptions to;
    to.chance_root = true;
    // On the heap (probe-foa's set_keep moves them out; the arithmetic is the same as on the stack)
    auto tp = std::make_unique<Tree>(s, opt_.abs, to);
    const Tree& t = *tp;
    SolverParams prm;
    prm.threads = opt_.sequential_leaves ? opt_.threads : 1;
    prm.deck = opt_.deck;
    prm.keep_all_hands = true;  // values for hands with zero reach for both players
    // node_hands: the caller's hands only (the uniform fallback above covers every deck hand, so a fallback leaf
    // keeps them all).
    if (opt_.node_hands && !fallback) prm.hand_list = hand_ids_;
    auto svp = std::make_unique<Solver>(t, r, prm);
    Solver& sv = *svp;
    sv.run(opt_.iterations);
    std::vector<double> vals(kNumHands);
    for (int q = 0; q < 2; ++q) {
      sv.root_values(q, opt_.best_response_values, vals.data(), nullptr);
      std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
      for (int h = 0; h < n; ++h) dst[h] = static_cast<float>(vals[hand_ids_[h]]);
    }
    if (keep_) {
      // probe-foa: the complete continuation policies, the zero-reach hands' best responses fixed first
      KeptLeaf& k = kept_[i];
      k.frozen[0] = sv.freeze_unreached_br(0);
      k.frozen[1] = sv.freeze_unreached_br(1);
      k.node = it.node;
      k.board = it.board;
      k.pot = it.pot;
      k.stack[0] = it.stack[0];
      k.stack[1] = it.stack[1];
      for (int q = 0; q < 2; ++q) k.reach[q].assign(it.reach[q], it.reach[q] + n);
      k.fallback = fallback;
      k.inner_threads = opt_.sequential_leaves;
      k.tree = std::move(tp);
      k.solver = std::move(svp);
    }
  }
  fallback_solves_ += fallbacks;
  if (recorder_)
    for (int i = 0; i < m; ++i) recorder_->record(items[i], hand_ids_, v0[i], v1[i]);
  if (opt_.noise_sigma > 0 || opt_.bias_sigma > 0) {
    std::normal_distribution<double> N(0.0, 1.0);
    for (int i = 0; i < m; ++i)
      for (int q = 0; q < 2; ++q) {
        std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
        const double scale = opt_.noise_leaf_pot ? items[i].pot : opt_.noise_scale;
        std::vector<float>& b = bias_[static_cast<long>(items[i].node) * 2 + q];
        if (b.empty()) {
          b.resize(n);
          for (int h = 0; h < n; ++h) b[h] = static_cast<float>(opt_.bias_sigma * N(rng_));
        }
        for (int h = 0; h < n; ++h)
          dst[h] += static_cast<float>(scale * (b[h] + opt_.noise_sigma * N(rng_)));
      }
  }
}

EquityLeaf::EquityLeaf(const std::vector<int>& board, uint64_t deck, std::vector<int> ids, int threads)
    : board_(board), eqm_(board, deck, ids, threads) {
  for (int h : ids) hc_.push_back({hands().cards[h][0], hands().cards[h][1]});
}

void EquityLeaf::operator()(const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
  const int n = eqm_.n(), B = static_cast<int>(items.size());
  if (B == 0) return;
  // out[q][i] = sum_j W[h][j] r_o(j): q's wins (ties 1/2) over the runouts against the opponent's leaf reach.
  std::vector<float> x[2], out[2];
  for (int q = 0; q < 2; ++q) {
    x[q].resize(static_cast<size_t>(B) * n);
    out[q].resize(static_cast<size_t>(B) * n);
    for (int i = 0; i < B; ++i) {
      if (items[i].board != board_) throw std::runtime_error("EquityLeaf: leaf board differs from the matrix board");
      std::copy(items[i].reach[1 - q], items[i].reach[1 - q] + n, x[q].begin() + static_cast<size_t>(i) * n);
    }
    eqm_.apply(x[q].data(), out[q].data(), B);
  }
  const double rpp = eqm_.rivers_per_pair();
  for (int i = 0; i < B; ++i)
    for (int q = 0; q < 2; ++q) {
      const float* ro = x[q].data() + static_cast<size_t>(i) * n;
      double tot = 0, cs[kNumCards] = {0};
      for (int h = 0; h < n; ++h) {
        tot += ro[h];
        cs[hc_[h][0]] += ro[h];
        cs[hc_[h][1]] += ro[h];
      }
      std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
      dst.assign(n, 0.5f * items[i].pot);
      for (int h = 0; h < n; ++h) {
        const double m = tot - cs[hc_[h][0]] - cs[hc_[h][1]] + ro[h];
        if (m > 0) dst[h] = static_cast<float>(items[i].pot * out[q][static_cast<size_t>(i) * n + h] / (rpp * m));
      }
    }
}

namespace {

// Seconds of CPU time used by the calling thread.
double thread_cpu_seconds() {
#ifdef _WIN32
  FILETIME created, exited, kernel, user;
  if (!GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) return 0;
  auto ticks = [](FILETIME t) { return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
  return 1e-7 * (ticks(kernel) + ticks(user));
#else
  timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
#endif
}

// A copy of re-solve `rs` (tree rt, beliefs r) in a solver that keeps every hand valid on its board: hands no player
// reaches are dropped by the re-solve, but a best response (or a value for an unheld hand) needs them. Their own
// strategy is uniform (it never matters: they are unreached, and a best response replaces its own player's strategy).
// next_cards: the cards of rt's chance level, if any.
std::unique_ptr<Solver> all_hands_copy(const Tree& rt, const std::array<std::vector<double>, 2>& r, const Solver& rs,
                                       uint64_t deck, const std::vector<int>& next_cards) {
  SolverParams ep;
  ep.threads = 1;
  ep.deck = deck;
  ep.keep_all_hands = true;
  auto all = std::make_unique<Solver>(rt, r, ep);
  for (int i = 0; i < static_cast<int>(rt.nodes().size()); ++i) {
    const Node& nd = rt.node(i);
    if (nd.type != NodeType::kDecision) continue;
    if (nd.chance_depth == 0) all->set_average_strategy(i, {}, rs.average_strategy(i, {}).data());
    else
      for (int x : next_cards) all->set_average_strategy(i, {x}, rs.average_strategy(i, {x}).data());
  }
  return all;
}

// LeafValueMap (dl.h) from per-job root values vals[leaf index x cards.size() + card index][q] (1326 layout, NaN =
// no value): the average over `cards` with RiverAvgLeaf's weights, the opponent's leaf reach compatible with the hand
// and the card (uniform over the solver's hands when the opponent never reaches the leaf). Needs
// dl_solver.forward_reaches(true).
LeafValueMap chance_average(const Solver& dl_solver, const std::vector<int>& leaves, const std::vector<int>& cards,
                            const std::vector<std::array<std::vector<double>, 2>>& vals) {
  LeafValueMap out;
  const std::vector<int>& ids = dl_solver.hand_ids();
  const auto& H = hands();
  const size_t nc = cards.size();
  for (size_t li = 0; li < leaves.size(); ++li) {
    std::array<std::vector<double>, 2>& dst = out[leaves[li]];
    for (int q = 0; q < 2; ++q) {
      std::vector<double> ro = dl_solver.leaf_range(leaves[li], 1 - q);
      double tot = 0;
      for (int h : ids) tot += ro[h];
      if (!(tot > 0))
        for (int h : ids) ro[h] = 1.0;
      double T = 0, CS[kNumCards] = {0};
      int NT = 0, NC[kNumCards] = {0};
      for (int h : ids) {
        if (!(ro[h] > 0)) continue;
        const int a = H.cards[h][0], b = H.cards[h][1];
        T += ro[h];
        CS[a] += ro[h];
        CS[b] += ro[h];
        ++NT, ++NC[a], ++NC[b];
      }
      dst[q].assign(kNumHands, std::numeric_limits<double>::quiet_NaN());
      for (int h : ids) {
        const int a = H.cards[h][0], b = H.cards[h][1];
        double num = 0, den = 0;
        for (size_t k = 0; k < nc; ++k) {
          const int c = cards[k];
          if (c == a || c == b) continue;
          // Opponent mass avoiding a, b and c (inclusion-exclusion; exact zeros by count).
          const double rac = ro[H.index[a][c]], rbc = ro[H.index[b][c]];
          const double w = T - CS[a] - CS[b] - CS[c] + ro[h] + rac + rbc;
          const int cnt = NT - NC[a] - NC[b] - NC[c] + (ro[h] > 0) + (rac > 0) + (rbc > 0);
          if (cnt <= 0 || !(w > 0)) continue;
          const double v = vals[li * nc + k][q][h];
          if (!std::isfinite(v)) throw std::runtime_error("assemble: re-solve value missing for a weighted hand");
          num += w * v;
          den += w;
        }
        if (den > 0) dst[q][h] = num / den;
      }
    }
  }
  return out;
}

// Decision-node histories (chance cards omitted) -> node index.
std::map<std::string, int> history_index(const Tree& t) {
  std::map<std::string, int> m;
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i)
    if (t.node(i).type == NodeType::kDecision || t.node(i).type == NodeType::kLeaf) m[t.history(i, {})] = i;
  return m;
}

}  // namespace

uint64_t strategy_digest(const Tree& t, const Solver& s) {
  uint64_t h = 1469598103934665603ull;
  for (int i = 0; i < static_cast<int>(t.nodes().size()); ++i) {
    if (t.node(i).type != NodeType::kDecision || t.node(i).chance_depth != 0) continue;
    for (float x : s.average_strategy(i, {})) {
      uint32_t b;
      std::memcpy(&b, &x, sizeof(b));
      h = (h ^ b) * 1099511628211ull;
    }
  }
  return h;
}

std::vector<ShadowAverageSpec> shadow_average_specs(const Json& cfg) {
  std::vector<ShadowAverageSpec> out;
  if (!cfg.has("shadow_averages")) return out;
  const Json& list = cfg.at("shadow_averages");
  if (list.type != Json::kArray || list.arr.empty())
    throw std::runtime_error("shadow_averages: a non-empty list of {name, gamma, reset}");
  for (const Json& e : list.arr) {
    if (e.type != Json::kObject) throw std::runtime_error("shadow_averages: each entry is an object");
    for (const auto& kv : e.obj)
      if (kv.first != "name" && kv.first != "gamma" && kv.first != "reset")
        throw std::runtime_error("shadow_averages: unknown key " + kv.first);
    ShadowAverageSpec s;
    s.name = e.at("name").str;
    if (e.at("name").type != Json::kString || s.name.empty() || s.name.size() > 32 ||
        s.name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos)
      throw std::runtime_error("shadow_averages: a name is 1-32 characters of [A-Za-z0-9_]");
    for (const ShadowAverageSpec& o : out)
      if (o.name == s.name) throw std::runtime_error("shadow_averages: duplicate name " + s.name);
    s.gamma = e.get_num("gamma", s.gamma);
    if (e.has("reset")) {
      const double r = e.at("reset").num;
      if (e.at("reset").type != Json::kNumber || !(r == 0 || r == 4))
        throw std::runtime_error("shadow_averages: reset must be 0 or 4");
      s.reset = static_cast<int>(r);
    }
    if (!std::isfinite(s.gamma) || s.gamma < 0) throw std::runtime_error("shadow_averages: gamma must be finite, >= 0");
    out.push_back(s);
  }
  return out;
}

void add_shadow_averages(Solver* s, const std::vector<ShadowAverageSpec>& specs) {
  for (size_t i = 0; i < specs.size(); ++i)
    if (s->add_shadow_average(specs[i].gamma, specs[i].reset) != static_cast<int>(i))
      throw std::logic_error("add_shadow_averages: the solver already had shadows");
}

std::string shadow_export_json(Solver& s, const Tree& t, int i, const std::string& path, bool street_only,
                               bool leaf_game_expl) {
  s.swap_shadow(i);
  std::ostringstream o;
  o.precision(12);
  try {
    o << "{\"iterations\": " << s.iteration() << ", \"digest\": \"" << digest_hex(strategy_digest(t, s)) << "\"";
    if (!path.empty()) {
      s.export_profile(path, street_only);
      o << ", \"export\": " << json_escape(path);
    }
    if (leaf_game_expl) o << ", \"leaf_game_expl_pct\": " << s.evaluate().expl_pct();
    o << "}";
  } catch (...) {
    s.swap_shadow(i);
    throw;
  }
  s.swap_shadow(i);
  return o.str();
}

std::string shadow_spec_json_open(const ShadowAverageSpec& spec) {
  std::ostringstream o;
  o.precision(12);
  o << "{\"name\": " << json_escape(spec.name) << ", \"gamma\": " << spec.gamma << ", \"reset\": " << spec.reset;
  return o.str();
}

NextStreetNode next_street_node(const Tree& dl_tree, const Solver& dl_solver, const State& root, uint64_t deck,
                                int leaf_node, int card, double range_floor) {
  NextStreetNode ns;
  const Node& leaf = dl_tree.node(leaf_node);
  auto& r = ns.ranges;
  r = {dl_solver.leaf_range(leaf_node, 0), dl_solver.leaf_range(leaf_node, 1)};
  for (int q = 0; q < 2; ++q)
    for (double x : r[q]) ns.leaf_mass[q] += x;
  std::vector<int> nboard = root.board;
  nboard.push_back(card);
  const uint64_t nbm = card_mask(nboard);
  auto valid = [&](int h) {
    const auto& hc = hands().cards[h];
    return (deck >> hc[0] & 1) && (deck >> hc[1] & 1) && !(nbm >> hc[0] & 1) && !(nbm >> hc[1] & 1);
  };
  for (int q = 0; q < 2; ++q) {
    double tot = 0;
    for (int h = 0; h < kNumHands; ++h) {
      const auto& hc = hands().cards[h];
      if (hc[0] == card || hc[1] == card) r[q][h] = 0;
      tot += r[q][h];
    }
    ns.entering[q] = r[q];
    ns.entering_mass[q] = tot;
    if (tot <= 1e-12) {
      // Never reached by q: re-solve against a uniform belief over q's
      // valid hands (the same fallback as OracleLeaf and NetLeaf).
      ns.fell_back[q] = true;
      for (int h = 0; h < kNumHands; ++h) r[q][h] = valid(h) ? 1.0 : 0.0;
    }
  }
  if (range_floor > 0)
    for (int q = 0; q < 2; ++q) {
      if (ns.fell_back[q]) continue;
      double tot = 0;
      int nv = 0;
      for (int h = 0; h < kNumHands; ++h)
        if (valid(h)) tot += r[q][h], ++nv;
      const double fl = range_floor * tot / std::max(1, nv);
      for (int h = 0; h < kNumHands; ++h)
        if (valid(h)) r[q][h] = std::max(r[q][h], fl);
    }
  // Next-street subgame: river (turn roots) or turn+river (flop roots).
  State& s = ns.state;
  s.street = root.board.size() == 3 ? kTurn : kRiver;
  s.board = nboard;
  s.pot_start = leaf.pot;
  s.stack[0] = leaf.stack[0];
  s.stack[1] = leaf.stack[1];
  return ns;
}

AssembleResult assemble_and_evaluate(const Tree& dl_tree, Solver& dl_solver, const State& root,
                                     const Abstraction& abs, const std::array<std::vector<double>, 2>& ranges,
                                     uint64_t deck, const AssembleOptions& opt) {
  using Clock = std::chrono::steady_clock;
  auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
  AssembleResult res;
  const bool in_memory = opt.br != AssembleBR::kStreamed;
  const bool streamed = opt.br != AssembleBR::kInMemory;
  if (!in_memory && !opt.export_path.empty()) throw std::runtime_error("assemble: export needs the in-memory profile");
  if (root.board.size() != 4 && root.board.size() != 3)
    throw std::runtime_error("assemble: turn or flop roots only");
  const bool flop = root.board.size() == 3;
  if (opt.river_net && flop) throw std::runtime_error("assemble: river_net diagnostic needs a turn root");
  if (opt.leaf_values && flop) throw std::runtime_error("assemble: leaf_values needs a turn root");
  if (opt.river_supply && (flop || opt.river_range_floor > 0 || opt.river_net))
    throw std::runtime_error("assemble: river_supply needs a turn root, no river_range_floor and no river_net");
  const bool rec_on = !opt.river_record.empty();
  if (rec_on && (flop || opt.river_supply))
    throw std::runtime_error("assemble: river_record needs a turn root and no river_supply");
  const auto dl_idx = history_index(dl_tree);

  // In-memory profile: the full-depth tree and one Solver holding every later-street slot for every hand.
  std::unique_ptr<Tree> full;
  std::unique_ptr<Solver> fs;
  std::map<std::string, int> full_idx;
  if (in_memory) {
    const auto t0 = Clock::now();
    full = std::make_unique<Tree>(root, abs);
    SolverParams fp;
    fp.threads = opt.threads;
    fp.deck = deck;
    fs = std::make_unique<Solver>(*full, ranges, fp);
    full_idx = history_index(*full);
    res.inmemory_bytes = fs->storage_bytes();
    // 1. Depth-limited street strategy.
    for (const auto& kv : dl_idx) {
      const Node& nd = dl_tree.node(kv.second);
      if (nd.type != NodeType::kDecision) continue;
      auto it = full_idx.find(kv.first);
      if (it == full_idx.end()) throw std::runtime_error("assemble: missing node " + kv.first);
      std::vector<float> probs = dl_solver.average_strategy(kv.second, {});
      fs->set_average_strategy(it->second, {}, probs.data());
    }
    res.inmemory_s += since(t0);
  }

  // 2. Next-street re-solves under every leaf and card.
  dl_solver.forward_reaches(true);
  std::vector<int> leaves;
  for (const auto& kv : dl_idx)
    if (dl_tree.node(kv.second).type == NodeType::kLeaf) leaves.push_back(kv.second);
  std::vector<int> cards;
  const uint64_t bm = card_mask(root.board);
  for (int c = 0; c < kNumCards; ++c)
    if ((deck >> c & 1) && !(bm >> c & 1)) cards.push_back(c);

  struct Job {
    int leaf;
    int card;
  };
  std::vector<Job> jobs;
  for (int l : leaves)
    for (int c : cards) jobs.push_back({l, c});
  int fallbacks = 0, uncertified = 0;
  double max_pct = 0;
  if (opt.resolve_stats) opt.resolve_stats->assign(jobs.size(), ResolveStat{});
  // leaf_values: per job, both players' re-solve root values (1326 layout, NaN = no value).
  std::vector<std::array<std::vector<double>, 2>> card_vals(opt.leaf_values || rec_on ? jobs.size() : 0);
  // streamed: per job, both players' best-response root values (1326 layout, NaN = no value).
  std::vector<std::array<std::vector<double>, 2>> br_vals(streamed ? jobs.size() : 0);
  // river_record: per job, the record's fields (1326 layout), written in job order after the loop.
  struct RecBuf {
    std::vector<int> board;
    int pot = 0, stack[2] = {0, 0};
    std::array<std::vector<float>, 2> reach, value;
    bool fell_back[2] = {false, false};
    double leaf_mass[2] = {0, 0};
    int hands = 0, iterations = 0;
    double certified_pct = 0;
  };
  std::vector<RecBuf> rec_buf(rec_on ? jobs.size() : 0);
  // The net is evaluated over its own hands (a reduced-deck net has only in-deck hands); a net that
  // does not cover the game's hands is rejected here, outside the parallel region.
  if (opt.river_net) NetLeaf probe(*opt.river_net, dl_solver.hand_ids());
  const std::vector<int>* nh = opt.river_net ? &opt.river_net->hands() : nullptr;
  double ne_w = 0, ne_wsum = 0, ne_u = 0, ne_n = 0;
  // An exception may not leave an OpenMP region: the first one is stored, the jobs not yet
  // started are skipped, and it is rethrown after the loop.
  std::exception_ptr err;
  std::atomic<bool> failed{false};
  const auto t_loop = Clock::now();
#pragma omp parallel for schedule(dynamic) num_threads(opt.threads) reduction(+ : fallbacks, ne_w, ne_wsum, ne_u, ne_n)
  for (int j = 0; j < static_cast<int>(jobs.size()); ++j) {
    if (failed.load(std::memory_order_relaxed)) continue;
    try {
      const auto t_job = Clock::now();
      const double cpu0 = thread_cpu_seconds();
      const Node& leaf = dl_tree.node(jobs[j].leaf);
      const int c = jobs[j].card;
      const NextStreetNode ns = next_street_node(dl_tree, dl_solver, root, deck, jobs[j].leaf, c, opt.river_range_floor);
      const std::array<std::vector<double>, 2>& r = ns.ranges;
      const bool* fell_back = ns.fell_back;
      const double* leaf_mass = ns.leaf_mass;
      fallbacks += fell_back[0] + fell_back[1];
      const State& s = ns.state;
      const uint64_t nbm = card_mask(s.board);
      Tree rt(s, abs);
      SolverParams rp;
      if (opt.product_rivers && !opt.river_supply) set_product_exact_params(&rp);
      rp.threads = 1;
      rp.deck = deck;
      if (opt.river_supply) {
        rp.keep_all_hands = true;  // the supplied strategy is kept for every valid hand
      } else if (!opt.product_rivers) {
        rp.gamma = opt.gamma;
        rp.reset_average_pow4 = opt.reset_pow4;
      }
      Solver rs(rt, r, rp);
      ResolveStat st;
      st.leaf = jobs[j].leaf;
      st.card = c;
      st.decision_nodes = rt.num_decision_nodes();
      st.hands = rs.num_hands();
      st.fell_back[0] = fell_back[0];
      st.fell_back[1] = fell_back[1];
      if (opt.river_supply) {
        const SuppliedStrategy sup = opt.river_supply(jobs[j].leaf, c, ns, rt);
        if (sup.tables.size() != rt.nodes().size()) throw std::runtime_error("assemble: river_supply table count");
        for (int i = 0; i < static_cast<int>(rt.nodes().size()); ++i) {
          const Node& nd = rt.node(i);
          if (nd.type != NodeType::kDecision) continue;
          if (sup.tables[i].size() != static_cast<size_t>(nd.num_children) * kNumHands)
            throw std::runtime_error("assemble: river_supply table size at " + rt.history(i, {}));
          rs.set_average_strategy(i, {}, sup.tables[i].data());
        }
#pragma omp critical(assemble_stats)
        {
          uncertified += sup.uncertified;
          max_pct = std::max(max_pct, sup.max_pct);
        }
        st.certified_pct = sup.max_pct;
      } else if (opt.product_rivers) {
        const double target = product_target_pct(s.street);
        const double spr = double(std::min(s.stack[0], s.stack[1])) / std::max(1, rt.node(0).pot);
        const NodeSchedule sch = node_schedule(s.street == kTurn, spr, rs.num_hands(), rt.num_decision_nodes());
        const CertifyResult cr = certified_solve(rs, target, 0.0, sch.first, sch.step, kProductMaxIterations,
                                                 [] { return 0.0; });
#pragma omp critical(assemble_stats)
        {
          if (!(cr.certified_pct < target)) ++uncertified;
          max_pct = std::max(max_pct, cr.certified_pct);
        }
        st.certified_pct = cr.certified_pct;
      } else {
        rs.run(opt.river_iterations);
      }
      st.iterations = rs.iteration();
      std::vector<int> next_cards;  // river cards below a re-solved turn
      if (flop)
        for (int x = 0; x < kNumCards; ++x)
          if ((deck >> x & 1) && !(nbm >> x & 1)) next_cards.push_back(x);
      int nvalid = 0;  // hands valid on the next-street board
      for (int h = 0; h < kNumHands; ++h) {
        const auto& hc = hands().cards[h];
        nvalid += (deck >> hc[0] & 1) && (deck >> hc[1] & 1) && !(nbm >> hc[0] & 1) && !(nbm >> hc[1] & 1);
      }
      // Root values for every hand valid on the next-street board (a re-solve that dropped hands no player
      // reaches is copied into a solver that keeps them; their own values are best-response values).
      std::unique_ptr<Solver> all_hands;
      auto every_hand = [&]() -> Solver& {
        if (rs.num_hands() >= nvalid) return rs;
        if (!all_hands) all_hands = all_hands_copy(rt, r, rs, deck, next_cards);
        return *all_hands;
      };
      if (opt.leaf_values || rec_on) {
        Solver& src = every_hand();
        std::vector<double> vals(kNumHands);
        std::vector<uint8_t> ok(kNumHands);
        for (int q = 0; q < 2; ++q) {
          src.root_values(q, fell_back[q], vals.data(), ok.data());
          std::vector<double>& dst = card_vals[j][q];
          dst.assign(kNumHands, std::numeric_limits<double>::quiet_NaN());
          for (int h = 0; h < kNumHands; ++h)
            if (ok[h]) dst[h] = vals[h];
        }
      }
      if (rec_on) {
        Solver& src = every_hand();
        RecBuf& b = rec_buf[j];
        b.board = s.board;
        b.pot = leaf.pot;
        b.stack[0] = leaf.stack[0];
        b.stack[1] = leaf.stack[1];
        std::vector<double> vals(kNumHands);
        std::vector<uint8_t> ok(kNumHands);
        for (int q = 0; q < 2; ++q) {
          src.root_values(q, fell_back[q], vals.data(), ok.data());
          b.reach[q].assign(kNumHands, 0.0f);
          b.value[q].assign(kNumHands, 0.0f);
          for (int h = 0; h < kNumHands; ++h) {
            b.reach[q][h] = static_cast<float>(r[q][h]);
            if (ok[h]) b.value[q][h] = static_cast<float>(vals[h]);
          }
          b.fell_back[q] = fell_back[q];
          b.leaf_mass[q] = leaf_mass[q];
        }
        b.hands = rs.num_hands();
        b.iterations = st.iterations;
        b.certified_pct = st.certified_pct;
      }
      if (streamed) {
        const auto t_br = Clock::now();
        // Best-response values against the reach that enters the subgame. Where the re-solve was given other ranges
        // (a uniform fallback for a tiny positive mass, or river_range_floor), its strategy is copied into a solver
        // built with the entering reach; a player whose entering mass is exactly 0 keeps the re-solve's range (the
        // other player's values there get zero weight in chance_average).
        std::unique_ptr<Solver> entering_copy;
        const bool differs = opt.river_range_floor > 0 || fell_back[0] || fell_back[1];
        if (differs) {
          std::array<std::vector<double>, 2> er = ns.entering;
          for (int q = 0; q < 2; ++q)
            if (!(ns.entering_mass[q] > 0)) er[q] = r[q];
          entering_copy = all_hands_copy(rt, er, rs, deck, next_cards);
        }
        Solver& src = differs ? *entering_copy : every_hand();
        std::vector<double> vals(kNumHands);
        std::vector<uint8_t> ok(kNumHands);
        for (int q = 0; q < 2; ++q) {
          src.root_values(q, true, vals.data(), ok.data());
          std::vector<double>& dst = br_vals[j][q];
          dst.assign(kNumHands, std::numeric_limits<double>::quiet_NaN());
          for (int h = 0; h < kNumHands; ++h)
            if (ok[h]) dst[h] = vals[h];
        }
        st.br_values_s = since(t_br);
      }
      all_hands.reset();
      if (opt.river_net) {
        // Net vs exact river-start values on these beliefs (both in chips; the net was trained on
        // root_values of such solves, divided by the pot).
        const int nm = static_cast<int>(nh->size());
        std::vector<float> rf[2] = {std::vector<float>(nm), std::vector<float>(nm)};
        for (int q = 0; q < 2; ++q)
          for (int k = 0; k < nm; ++k) rf[q][k] = static_cast<float>(r[q][(*nh)[k]]);
        LeafItem it;
        it.node = 0;
        it.board = s.board;
        it.pot = leaf.pot;
        it.stack[0] = leaf.stack[0];
        it.stack[1] = leaf.stack[1];
        it.reach[0] = rf[0].data();
        it.reach[1] = rf[1].data();
        NetLeaf nl(*opt.river_net, *nh);
        std::vector<float> nv[2];
        nl({it}, &nv[0], &nv[1]);
        std::vector<double> ex(kNumHands);
        for (int q = 0; q < 2; ++q) {
          if (fell_back[q]) continue;
          rs.root_values(q, false, ex.data(), nullptr);
          double tot = 0;
          for (int h = 0; h < kNumHands; ++h) tot += r[q][h];
          if (tot <= 0) continue;
          // Weight: own reach of the hand at the leaf x opponent reach mass at the leaf (how often
          // this error is met; the leaf's own reach probability is included).
          const double opp_mass = leaf_mass[1 - q];
          for (int k = 0; k < nm; ++k) {
            const int h = (*nh)[k];
            if (r[q][h] <= 0) continue;
            const double d = (nv[q][k] - ex[h]) / leaf.pot;
            ne_w += opp_mass * r[q][h] * d * d;
            ne_wsum += opp_mass * r[q][h];
            ne_u += d * d;
            ne_n += 1;
          }
        }
      }
      if (in_memory) {
        const auto t_copy = Clock::now();
        const std::string prefix = dl_tree.history(jobs[j].leaf, {}) + " /";
        for (int i = 0; i < static_cast<int>(rt.nodes().size()); ++i) {
          if (rt.node(i).type != NodeType::kDecision) continue;
          const std::string h = rt.history(i, {});
          const std::string key = h.empty() ? prefix : prefix + " " + h;
          auto it = full_idx.find(key);
          if (it == full_idx.end()) throw std::runtime_error("assemble: missing re-solved node " + key);
          if (rt.node(i).chance_depth == 0) {
            std::vector<float> probs = rs.average_strategy(i, {});
            fs->set_average_strategy(it->second, {c}, probs.data());
          } else {
            for (int x : next_cards) {
              std::vector<float> probs = rs.average_strategy(i, {x});
              fs->set_average_strategy(it->second, {c, x}, probs.data());
            }
          }
        }
        st.profile_copy_s = since(t_copy);
      }
      st.seconds = since(t_job);
      st.cpu_s = thread_cpu_seconds() - cpu0;
      if (opt.resolve_stats) (*opt.resolve_stats)[j] = st;
      if (opt.on_resolve) {
#pragma omp critical(assemble_log)
        opt.on_resolve(st);
      }
    } catch (...) {
#pragma omp critical(assemble_err)
      if (!err) err = std::current_exception();
      failed.store(true, std::memory_order_relaxed);
    }
  }
  if (err) std::rethrow_exception(err);
  res.resolve_s = since(t_loop);
  if (rec_on) {
    std::vector<int> deck_hands;
    for (int h = 0; h < kNumHands; ++h)
      if ((deck >> hands().cards[h][0] & 1) && (deck >> hands().cards[h][1] & 1)) deck_hands.push_back(h);
    {
      LeafRecorder rec(opt.river_record, deck_hands, 1.0, 0);
      std::vector<float> rf[2], vf[2];
      for (int q = 0; q < 2; ++q) rf[q].resize(deck_hands.size()), vf[q].resize(deck_hands.size());
      for (size_t j = 0; j < jobs.size(); ++j) {
        const RecBuf& b = rec_buf[j];
        for (int q = 0; q < 2; ++q)
          for (size_t k = 0; k < deck_hands.size(); ++k) {
            rf[q][k] = b.reach[q][deck_hands[k]];
            vf[q][k] = b.value[q][deck_hands[k]];
          }
        LeafItem it;
        it.node = jobs[j].leaf;
        it.board = b.board;
        it.pot = b.pot;
        it.stack[0] = b.stack[0];
        it.stack[1] = b.stack[1];
        it.reach[0] = rf[0].data();
        it.reach[1] = rf[1].data();
        rec.record(it, deck_hands, vf[0], vf[1]);
      }
    }
    FILE* f = std::fopen((opt.river_record + ".jobs.tsv").c_str(), "w");
    if (!f) throw std::runtime_error("assemble: cannot open " + opt.river_record + ".jobs.tsv");
    std::fprintf(f, "job\tleaf\tcard\tfell_back0\tfell_back1\tleaf_mass0\tleaf_mass1\thands\titerations"
                    "\tcertified_pct\n");
    for (size_t j = 0; j < jobs.size(); ++j) {
      const RecBuf& b = rec_buf[j];
      std::fprintf(f, "%zu\t%d\t%d\t%d\t%d\t%.17g\t%.17g\t%d\t%d\t%.17g\n", j, jobs[j].leaf, jobs[j].card,
                   int(b.fell_back[0]), int(b.fell_back[1]), b.leaf_mass[0], b.leaf_mass[1], b.hands, b.iterations,
                   b.certified_pct);
    }
    std::fclose(f);
    rec_buf.clear();
    // <path>.leaves: per leaf (the jobs' leaf order), the turn-end item as the depth-limited solve's leaf sees it: the
    // 4-card board, the leaf's pot and stacks, both players' leaf reaches (Solver::leaf_range) and the chance-averaged
    // re-solve values (chance_average, as leaf_values; 0 where a hand has none), with <path>.leaves.tsv naming them.
    const LeafValueMap lv = chance_average(dl_solver, leaves, cards, card_vals);
    {
      LeafRecorder rec(opt.river_record + ".leaves", deck_hands, 1.0, 0);
      std::vector<float> rf[2], vf[2];
      for (int q = 0; q < 2; ++q) rf[q].resize(deck_hands.size()), vf[q].resize(deck_hands.size());
      for (int L : leaves) {
        const Node& nd = dl_tree.node(L);
        for (int q = 0; q < 2; ++q) {
          const std::vector<double> lr = dl_solver.leaf_range(L, q);
          const std::vector<double>& v = lv.at(L)[q];
          for (size_t k = 0; k < deck_hands.size(); ++k) {
            const int h = deck_hands[k];
            rf[q][k] = static_cast<float>(lr[h]);
            vf[q][k] = std::isfinite(v[h]) ? static_cast<float>(v[h]) : 0.0f;
          }
        }
        LeafItem it;
        it.node = L;
        it.board = root.board;
        it.pot = nd.pot;
        it.stack[0] = nd.stack[0];
        it.stack[1] = nd.stack[1];
        it.reach[0] = rf[0].data();
        it.reach[1] = rf[1].data();
        rec.record(it, deck_hands, vf[0], vf[1]);
      }
    }
    FILE* g = std::fopen((opt.river_record + ".leaves.tsv").c_str(), "w");
    if (!g) throw std::runtime_error("assemble: cannot open " + opt.river_record + ".leaves.tsv");
    std::fprintf(g, "index\tleaf\n");
    for (size_t i = 0; i < leaves.size(); ++i) std::fprintf(g, "%zu\t%d\n", i, leaves[i]);
    std::fclose(g);
  }
  if (opt.leaf_values) *opt.leaf_values = chance_average(dl_solver, leaves, cards, card_vals);
  res.resolves = static_cast<int>(jobs.size());
  res.zero_range_fallbacks = fallbacks;
  res.uncertified_resolves = uncertified;
  res.max_resolve_pct = max_pct;
  res.dl_digest = strategy_digest(dl_tree, dl_solver);
  if (opt.river_net && ne_n > 0) {
    res.net_rmse_w = std::sqrt(ne_w / std::max(ne_wsum, 1e-300));
    res.net_rmse_u = std::sqrt(ne_u / ne_n);
  }
  if (streamed) {
    // 3s. The depth-limited street best-responded with the chance-averaged best-response values at its leaves, in
    // a fresh solver holding the depth-limited strategy (the caller's solver keeps its own leaf function).
    const auto t0 = Clock::now();
    const LeafValueMap brv = chance_average(dl_solver, leaves, cards, br_vals);
    br_vals.clear();
    SolverParams ep;
    ep.threads = opt.threads;
    ep.deck = deck;
    Solver ev(dl_tree, ranges, ep);
    for (int i = 0; i < static_cast<int>(dl_tree.nodes().size()); ++i)
      if (dl_tree.node(i).type == NodeType::kDecision)
        ev.set_average_strategy(i, {}, dl_solver.average_strategy(i, {}).data());
    const std::vector<int> ids = ev.hand_ids();
    ev.set_leaf_fn([&](const std::vector<LeafItem>& items, std::vector<float>* v0, std::vector<float>* v1) {
      for (size_t i = 0; i < items.size(); ++i) {
        const auto& lv = brv.at(items[i].node);
        for (int q = 0; q < 2; ++q) {
          std::vector<float>& dst = q == 0 ? v0[i] : v1[i];
          dst.assign(ids.size(), 0.0f);
          // NaN: no compatible opponent mass for this hand at this leaf (its value is multiplied by 0).
          for (size_t h = 0; h < ids.size(); ++h)
            if (std::isfinite(lv[q][ids[h]])) dst[h] = static_cast<float>(lv[q][ids[h]]);
        }
      }
    });
    const EvalResult e = ev.evaluate_br();
    res.streamed_s = since(t0);
    if (in_memory) res.streamed = e;
    else res.eval = e;
  }
  if (in_memory) {
    if (!opt.export_path.empty()) {
      fs->set_export_extra(opt.export_extra);
      fs->export_profile(opt.export_path);
    }
    const auto t0 = Clock::now();
    res.eval = fs->evaluate();
    res.inmemory_s += since(t0);
  }
  return res;
}

LeafCorrection anchor_correction(const LeafCorrection& measured, const LeafCorrection& used, double lambda,
                                 bool cumulative, const std::map<int, std::array<std::vector<uint8_t>, 2>>* only) {
  if (cumulative && only) throw std::runtime_error("anchor_correction: a cumulative correction covers every hand");
  LeafCorrection out;
  for (const auto& kv : measured) {
    const auto u = used.find(kv.first);
    for (int q = 0; q < 2; ++q) {
      const std::vector<float>& d = kv.second[q];
      const std::vector<float>* prev = cumulative && u != used.end() ? &u->second[q] : nullptr;
      if (prev && prev->size() != d.size()) throw std::runtime_error("anchor_correction: hand counts differ");
      const std::vector<uint8_t>* flag = only ? &only->at(kv.first)[q] : nullptr;
      std::vector<float>& o = out[kv.first][q];
      o.assign(d.size(), 0.0f);
      for (size_t h = 0; h < d.size(); ++h) {
        const double c = prev ? (*prev)[h] : 0.0;
        if (!std::isfinite(d[h])) {
          o[h] = static_cast<float>(c);
          continue;
        }
        if (flag && !(*flag)[h]) continue;
        o[h] = static_cast<float>(c + lambda * (d[h] - c));
      }
    }
  }
  return out;
}

}  // namespace nlhe
