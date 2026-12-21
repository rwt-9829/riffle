// Included inside fullcfr.cpp after the definition of Game.
// In an all-in pot, the price paid and the final pot are independent of the
// betting history. Build exact terminal payoffs once for every live hand pair.
// Lay out a contiguous row of hero values per opponent hand, so a traversal
// can skip entire rows when regret matching made that opponent reach zero.
struct AllIn {
  std::vector<int> slots[2];
  std::vector<float> payoff[2][50];  // 0..48 turn board, 49 flop
  static constexpr int flop = 49;
  int cost[2]{}, pot = 0;

  // A suit seen at most once on a turn board cannot make a flush. For
  // disjoint hands we can independently permute such suits within each
  // rank, preserving the distribution of river payoffs. Keep all cards
  // of flush-capable suits distinct. This groups payoffs, never policies.
#if defined(__AVX2__)
  static constexpr int lanes = 8;
#else
  static constexpr int lanes = 4;
#endif
  static int padded(int n) { return (n+lanes-1)&~(lanes-1); }
  struct Groups {
    uint16_t compact[NS]{};  // physical slot -> input range index
    int cls[NS]{}, count = 0;
    int pos[13][NS]{}, offset[13]{}, len = 1;
    std::vector<int> ranks[13];  // classes containing an interchangeable card of each rank

    void build(const std::vector<int>& slots, int turn, const int* active) {
      const auto& g = grid();
      int id[NP * 25]{};
      auto code = [&](int c) { return active[c % 4] ? c % 4 + 1 : 0; };
      uint16_t k=0;
      for (int s : slots) {
        compact[s]=k++;
        const int a = g.c1[s], b = g.c2[s];
        if (a == turn || b == turn) continue;
        int& i = id[25 * (s / 16) + 5 * code(a) + code(b)];
        if (!i) {
          i = ++count;
          for (int c : {a, b}) {
            const int r = c / 4;
            if (!code(c) && !pos[r][i]) {
              ranks[r].push_back(i);
              pos[r][i] = ranks[r].size();
            }
          }
        }
        cls[s] = i;
      }
      len = padded(count) + 1;
      for (int r = 0; r < 13; ++r) {
        offset[r] = len;
        len += 4 * padded(ranks[r].size());
      }
    }

    int card_slot(int c, int i) const {
      const int r = c / 4;
      return offset[r] + (c % 4) * padded(ranks[r].size()) + pos[r][i] - 1;
    }
  };

  struct Factored {
    // at and other locate this exact holding in each compact range.
    // Missing opposite holdings have a zero same-hand coefficient.
    struct Hand { uint16_t s,cls,a,b,at,other; float same; };
    struct Row { uint16_t dst,n; uint32_t offset; };
    std::vector<Hand> hand;
    std::vector<Row> rows;
    std::vector<float> mat;
    int len = 1;

    void compile(const Groups& hero, const Groups& op, const std::vector<int>& slots,
                 const std::vector<float>& dense, const int* active) {
      const auto& g = grid();
      len = hero.len;
      const int pitch = hero.count + 1;
      auto block = [&](int c, int i) { return active[c % 4] ? 0 : hero.card_slot(c, i); };
      for (int s : slots) {
        const int j = hero.cls[s];
        if (!j) continue;
        const int a = block(g.c1[s], j), b = block(g.c2[s], j);
        hand.push_back({uint16_t(s),uint16_t(j),uint16_t(a),uint16_t(b),hero.compact[s],op.compact[s],
                        (a && b) ? dense[op.cls[s] * pitch + j] : 0.f});
      }
      // One instruction per possible nonzero opponent mass. Padding is
      // local to each destination, including each rank and suit correction.
      rows.resize(op.len);
      for (int i = 1; i <= op.count; ++i) {
        rows[i]={1,uint16_t(padded(hero.count)),uint32_t(mat.size())};
        for (int j = 1; j <= hero.count; ++j) mat.push_back(dense[i * pitch + j]);
        mat.resize(rows[i].offset+rows[i].n);
      }
      // Each blocker correction uses only classes with that rank. Share
      // the corresponding submatrix across interchangeable suits.
      for (int r = 0; r < 13; ++r) {
        const int n = hero.ranks[r].size();
        if (!n) continue;
        for (int i : op.ranks[r]) {
          const int width = padded(n), start = int(mat.size());
          for (int s = 0; s < 4; ++s)
            if (!active[s])
              rows[op.card_slot(r*4+s,i)] = {uint16_t(hero.offset[r]+width*s),uint16_t(width),uint32_t(start)};
          for (int j : hero.ranks[r]) mat.push_back(dense[i * pitch + j]);
          mat.resize(start+width);
        }
      }
    }

    template<bool compact>
    void sweep(const Factored& op, const float* opp, float* out, int n, float* mass, float* val) const {
      // Every class appears at most once in each of two rank lists.
      // With 1,326 hands and 14 padded groups, len remains below 9*NS.
      uint64_t live[(9*NS+63)/64];
      std::fill_n(live,(op.len+63)/64,0ull);
      std::fill_n(mass,op.len,0.f);
      std::fill_n(val,len,0.f);
      const auto& g=grid();
      double total=0., held[52]{};
      for (auto h : op.hand) {
        const float x=opp[compact?h.at:h.s];
        if (x==0.f) continue;
        total+=x;
        held[g.c1[h.s]]+=x;
        held[g.c2[h.s]]+=x;
        mass[h.cls]+=x;
        mass[h.a]+=x;
        mass[h.b]+=x;
        live[h.cls>>6]|=1ull<<(h.cls&63);
        live[h.a>>6]|=1ull<<(h.a&63);
        live[h.b>>6]|=1ull<<(h.b&63);
      }
      // Slot zero is a sentinel. Enumerating live sources in ascending
      // order preserves the exact sum within every destination. Different
      // suits have disjoint outputs and never contribute to one another.
      live[0]&=~1ull;
      using Vec = float __attribute__((vector_size(4*lanes), aligned(4), may_alias));
      for (int i=0; i<op.len; i+=64) for (uint64_t bits=live[i>>6]; bits; bits&=bits-1) {
        const int j=i+__builtin_ctzll(bits);
        const auto row=rows[j];
        if (!row.n) continue;
        const float x=mass[j];
        if (!(x>0)) continue;
        auto* d=reinterpret_cast<Vec*>(val+row.dst);
        auto* m=reinterpret_cast<const Vec*>(mat.data()+row.offset);
        for (int k=0; k<row.n/lanes; ++k) d[k] += x*m[k];
      }
      std::fill_n(out,n,0.f);
      if (!(total>0.)) return;
      for (auto h : hand) {
        const int a=g.c1[h.s], b=g.c2[h.s];
        float& result=out[compact ? h.at : h.s];
        // The blocked value is subtracted in float. When the compatible
        // support is small, price only disjoint holdings in the same matrix.
        if ((h.a || h.b) && total-held[a]-held[b]<.01*total) {
          double v=0.;
          for (auto k:op.hand) {
            if (!disjoint(a,b,g.c1[k.s],g.c2[k.s])) continue;
            v+=double(opp[compact?k.at:k.s])*mat[rows[k.cls].offset+h.cls-1];
          }
          result=float(v);
        } else {
          result=val[h.cls]-val[h.a]-val[h.b]+h.same*opp[compact ? h.other : h.s];
        }
      }
    }

    void eval(const Factored& op, const float* opp, float* out) const {
      alignas(64) float mass[9*NS], val[9*NS];
      sweep<false>(op,opp,out,NS,mass,val);
    }
  };
  Factored fact[2][49];
  bool factor_turn = false;
#include "equity80.h"

  void build(const Game& game, int threads, bool factor = false) {
    factor_turn = factor;
    const auto& g = grid();
    const auto& root = game.tree->root();
    // A root commitment is sunk. Both players can reach only the
    // smaller stack plus commitment, even if one is facing a raise.
    const int cap = std::min(root.commit[0] + root.stack[0], root.commit[1] + root.stack[1]);
    for (int p = 0; p < 2; ++p) cost[p] = cap - root.commit[p];
    pot = root.pot() + cost[0] + cost[1];
    std::vector<int> ids;
    int local[NS]{};
    for (int s = 0; s < NS; ++s) {
      if (!game.range[0][s] && !game.range[1][s]) continue;
      local[s] = static_cast<int>(ids.size());
      ids.push_back(hands().index[g.c1[s]][g.c2[s]]);
      for (int p = 0; p < 2; ++p)
        if (game.range[p][s] > 0) slots[p].push_back(s);
    }
    if (factor_turn) {
#ifdef VERIFY_ALLIN80
      AllIn fresh;
      fresh.pot=pot;
      for (int p=0;p<2;++p) {
        fresh.cost[p]=cost[p];
        fresh.slots[p]=slots[p];
      }
      const double begin=now_s();
      fresh.exact_prices(game,threads);
      const double mid=now_s();
      legacy_prices(game,threads,ids,local);
      const double end=now_s();
      fresh.compare_prices(*this);
      std::printf("{\"exact80\":true,\"new_s\":%.6f,\"old_s\":%.6f}\n",mid-begin,end-mid);
#else
      exact_prices(game,threads);
#endif
      return;
    }
    legacy_prices(game,threads,ids,local);
  }

  void legacy_prices(const Game& game, int threads, const std::vector<int>& ids, const int* local) {
    const auto& g = grid();
    const auto& root = game.tree->root();
    const size_t n = slots[0].size(), m = slots[1].size();
    // A zero count can also mean an overlapping pair. Exclude blocked hands
    // before subtracting the cost. Both seats use the same showdown count.
#pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int t = 0; t < 49; ++t) {
      std::vector<int> live_ids;
      std::vector<int> index(ids.size(), -1);
      const int c = game.card[t];
      for (size_t k = 0; k < ids.size(); ++k) {
        const auto& h = hands().cards[ids[k]];
        if (h[0] == c || h[1] == c) continue;
        index[k] = static_cast<int>(live_ids.size());
        live_ids.push_back(ids[k]);
      }
      for (auto& side : payoff) side[t].resize(n*m);
      if (live_ids.empty()) continue;
      auto board = root.board;
      board.push_back(c);
      EquityMatrix eq(board, (1ULL << 52) - 1, live_ids, 1);
      Groups side[2];
      int active[4]{};
      std::vector<float> dense[2];
      if (factor_turn) {
        for (int x : board) ++active[x % 4];
        for (int& x : active) x = x >= 2;
        for (int p = 0; p < 2; ++p) side[p].build(slots[p], c, active);
        for (auto& d : dense) d.resize((side[0].count + 1) * (side[1].count + 1));
      }
      for (size_t j = 0; j < m; ++j) {
        const int b = slots[1][j], y = index[local[b]];
        if (y < 0) continue;
        for (size_t i = 0; i < n; ++i) {
          const int a = slots[0][i], x = index[local[a]];
          if (x < 0 || g.c1[a] == g.c1[b] || g.c1[a] == g.c2[b] ||
                       g.c2[a] == g.c1[b] || g.c2[a] == g.c2[b]) continue;
          const double win = pot * double(eq.entry(x,y)) / eq.rivers_per_pair();
          payoff[0][t][j*n+i] = float(win - cost[0]);
          payoff[1][t][i*m+j] = float(pot - win - cost[1]);
          if (factor_turn) {
            const int k = side[0].cls[a], l = side[1].cls[b];
            dense[0][l * (side[0].count + 1) + k] = payoff[0][t][j*n+i];
            dense[1][k * (side[1].count + 1) + l] = payoff[1][t][i*m+j];
          }
        }
      }
      if (factor_turn)
        for (int p = 0; p < 2; ++p) fact[p][t].compile(side[p], side[1-p], slots[p], dense[p], active);
    }
    // 45 possible turns after removing the four private cards. Blocked turns
    // already contribute zero, as do all pairs sharing a card.
    for (auto& side : payoff) {
      side[flop].resize(n*m);
#pragma omp parallel for schedule(static) num_threads(threads)
      for (size_t k = 0; k < n*m; ++k) {
        double sum = 0;
        for (int t = 0; t < 49; ++t) sum += side[t][k];
        side[flop][k] = float(sum/45);
      }
      if (factor_turn)
        for (int t = 0; t < flop; ++t) std::vector<float>().swap(side[t]);
    }
  }

  void apply(int p, int t, const float* opp, float* out) const {
    if (factor_turn && t < flop) return fact[p][t].eval(fact[1-p][t], opp, out);
    const int n = static_cast<int>(slots[p].size());
    alignas(64) float sums[NS] = {};
    const float* row = payoff[p][t].data();
    for (int s : slots[1-p]) {
      const float reach = opp[s];
      if (reach > 0) {
#pragma omp simd
        for (int i = 0; i < n; ++i) sums[i] += row[i] * reach;
      }
      row += n;
    }
    std::fill_n(out, NS, 0.0f);
    for (int i = 0; i < n; ++i) out[slots[p][i]] = sums[i];
  }
};
