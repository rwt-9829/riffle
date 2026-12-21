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
  struct Groups {
    int cls[NS]{}, count = 0;
    int pos[13][NS]{}, offset[13]{}, len = 1;
    std::vector<int> ranks[13];  // classes containing an interchangeable card of each rank

    void build(const std::vector<int>& slots, int turn, const int* active) {
      const auto& g = grid();
      int id[NP * 25]{};
      auto code = [&](int c) { return active[c % 4] ? c % 4 + 1 : 0; };
      for (int s : slots) {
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
      len = count + 1;
      for (int r = 0; r < 13; ++r) {
        offset[r] = len;
        len += 4 * ranks[r].size();
      }
    }

    int card_slot(int c, int i) const {
      const int r = c / 4;
      return offset[r] + (c % 4) * ranks[r].size() + pos[r][i] - 1;
    }
  };

  struct Factored {
    struct Hand { int s, cls, a, b; float same; };
    struct Row { int src, dst, offset, n; };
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
        hand.push_back({s, j, a, b, (a && b) ? dense[op.cls[s] * pitch + j] : 0.f});
      }
      for (int i = 1; i <= op.count; ++i) {
        rows.push_back({i, 1, int(mat.size()), hero.count});
        for (int j = 1; j <= hero.count; ++j) mat.push_back(dense[i * pitch + j]);
      }
      // Each blocker correction uses only classes with that rank. Share
      // the corresponding submatrix across interchangeable suits.
      for (int r = 0; r < 13; ++r) {
        const int n = hero.ranks[r].size();
        if (!n) continue;
        for (int i : op.ranks[r]) {
          for (int s = 0; s < 4; ++s)
            if (!active[s]) rows.push_back({op.card_slot(r*4+s, i), hero.offset[r]+n*s, int(mat.size()), n});
          for (int j : hero.ranks[r]) mat.push_back(dense[i * pitch + j]);
        }
      }
    }

    void eval(const Factored& op, const float* opp, float* out) const {
      // One total per class plus at most two ranks times four suits.
      // Slot zero is unused and val[0] always stays zero.
      alignas(64) float mass[9 * NS], val[9 * NS];
      std::fill_n(mass, op.len, 0.f);
      std::fill_n(val, len, 0.f);
      for (const auto& h : op.hand) {
        const float x = opp[h.s];
        mass[h.cls] += x;
        mass[h.a] += x;
        mass[h.b] += x;
      }
      for (const auto& r : rows) {
        const float x = mass[r.src];
        if (x > 0) {
          const float* m = mat.data() + r.offset;
          float* d = val + r.dst;
#pragma omp simd
          for (int k = 0; k < r.n; ++k) d[k] += x * m[k];
        }
      }
      // Fixed-card collisions already give zero in the class matrix.
      // Subtract each other blocker, adding back the double subtraction.
      std::fill_n(out, NS, 0.f);
      for (const auto& h : hand)
        out[h.s] = val[h.cls] - val[h.a] - val[h.b] + h.same * opp[h.s];
    }
  };
  Factored fact[2][49];
  bool factor_turn = false;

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
