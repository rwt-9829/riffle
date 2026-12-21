// Included in AllIn. Construct the same turn payoff tables directly in
// the lossless suit classes used by Factored::eval. No strategy is grouped.
struct TurnPrices {
  std::vector<int> row, column;
  std::vector<uint8_t> index;  // zero for blocked, 1 + twice the wins otherwise
};

struct ShowdownClass {
  std::vector<uint64_t> hands;
  int strength[40]{}, held[40]{};

  bool disjoint_pair(const ShowdownClass& other) const {
    for (auto a : hands)
      for (auto b : other.hands)
        if (!(a & b)) return true;
    return false;
  }
};

void exact_turn_prices(const Game& game, int t, TurnPrices& table, const float price[2][90]) {
  // After the turn, a suit occurring fewer than twice on the board can
  // never make a flush. Such cards are interchangeable within their rank.
  // A river is either an active-suit card or the other cards of one rank.
  const auto& g = grid();
  const int c = game.card[t];
  int seven[] = {game.flop[0], game.flop[1], game.flop[2], c, 0, 0, 0};
  int active[4]{};
  for (int i = 0; i < 4; ++i) ++active[seven[i] % 4];
  for (int& x : active) x = x >= 2;
  const uint64_t board = game.flopmask | (uint64_t(1) << c);
  int count[40]{}, nr = 0;
  uint64_t rivers[40]{};
  for (int rank = 0; rank < 13; ++rank) {
    uint64_t rest = 0;
    for (int suit = 0; suit < 4; ++suit) {
      const uint64_t bit = uint64_t(1) << (4 * rank + suit);
      if (board & bit) continue;
      if (active[suit]) rivers[nr++] = bit;
      else rest |= bit;
    }
    if (rest) rivers[nr++] = rest;
  }
  // A four-card board has at most two active suits, hence at most
  // thirteen groups of three units. Before hole cards their sum is 48.
  for (int r = 0; r < nr; ++r) count[r] = __builtin_popcountll(rivers[r]);

  Groups side[2];
  std::vector<ShowdownClass> group[2];
  for (int p = 0; p < 2; ++p) {
    side[p].build(slots[p], c, active);
    group[p].resize(1 + side[p].count);
    for (int s : slots[p]) {
      const int i = side[p].cls[s];
      if (!i) continue;
      const int a = g.c1[s], b = g.c2[s];
      const uint64_t h = (uint64_t(1) << a) | (uint64_t(1) << b);
      ShowdownClass& x = group[p][i];
      x.hands.push_back(h);
      if (x.hands.size() != 1) continue;
      seven[5] = a;
      seven[6] = b;
      for (int r = 0; r < nr; ++r) {
        x.held[r] = __builtin_popcountll(rivers[r] & h);
        const uint64_t legal = rivers[r] & ~h;
        if (!legal) continue;
        seven[4] = __builtin_ctzll(legal);
        x.strength[r] = int(eval7(seven, 7));
      }
    }
  }
  const int n = side[0].count + 1, m = side[1].count + 1;
  for (int s : slots[0]) table.column.push_back(side[0].cls[s]);
  for (int s : slots[1]) table.row.push_back(n * side[1].cls[s]);
  std::vector<float> dense[2];
  for (auto& v : dense) v.resize(n*m);
  table.index.resize(n*m);
  for (int j = 1; j < m; ++j) {
    const auto& b = group[1][j];
    for (int i = 1; i < n; ++i) {
      const auto& a = group[0][i];
      if (!a.disjoint_pair(b)) continue;
      // For a compatible physical pair the two hands remove disjoint
      // cards. The remaining multiplicities sum to exactly 44. Inactive
      // river suits may be represented independently for the two hands.
      int twice = 0;
#pragma omp simd reduction(+ : twice)
      for (int r = 0; r < nr; ++r) {
        const int w = count[r] - a.held[r] - b.held[r];
        twice += w * (2*(a.strength[r] > b.strength[r]) + (a.strength[r] == b.strength[r]));
      }
      table.index[j*n+i] = uint8_t(twice+1);
      dense[0][j*n+i] = price[0][twice+1];
      dense[1][i*m+j] = price[1][twice+1];
    }
  }
  for (int p = 0; p < 2; ++p) fact[p][t].compile(side[p], side[1-p], slots[p], dense[p], active);
}

void exact_prices(const Game& game, int threads) {
  float price[2][90]{};
  for (int i = 0; i <= 88; ++i) {
    const double win = pot * (0.5*i) / 44;
    price[0][i+1] = float(win - cost[0]);
    price[1][i+1] = float(pot - win - cost[1]);
  }
  TurnPrices turn[49];
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int t = 0; t < 49; ++t) exact_turn_prices(game,t,turn[t],price);
  const auto& g = grid();
  auto mask = [&](int s) { return (uint64_t(1)<<g.c1[s]) | (uint64_t(1)<<g.c2[s]); };
  const int n = int(slots[0].size()), m = int(slots[1].size());
  for (auto& side : payoff) side[flop].resize(n*m);
  // Sum in physical turn order using the original rounded floats.
  // Keep physical flop payoffs and the existing reduction exactly.
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int j = 0; j < m; ++j) {
    alignas(64) double a[NS]{}, b[NS]{};
    for (const auto& t : turn) {
      const auto* row = t.index.data() + t.row[j];
#pragma omp simd
      for (int i = 0; i < n; ++i) {
        const int k = row[t.column[i]];
        a[i] += price[0][k];
        b[i] += price[1][k];
      }
    }
    const uint64_t used = mask(slots[1][j]);
    for (int i = 0; i < n; ++i) if (!(mask(slots[0][i]) & used)) {
      payoff[0][flop][j*n+i] = float(a[i]/45);
      payoff[1][flop][i*m+j] = float(b[i]/45);
    }
  }
}

#ifdef VERIFY_ALLIN80
void compare_prices(const AllIn& old) const {
  auto equal = [](const auto& a,const auto& b) {
    return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0])));
  };
  for (int p=0;p<2;++p) {
    if (!equal(payoff[p][flop],old.payoff[p][flop])) throw std::runtime_error("flop payoff mismatch");
    for (int t=0;t<49;++t) {
      const auto& a=fact[p][t];
      const auto& b=old.fact[p][t];
      if (a.len!=b.len || !equal(a.hand,b.hand) || !equal(a.rows,b.rows) || !equal(a.mat,b.mat))
        throw std::runtime_error("turn payoff mismatch at card "+std::to_string(t));
    }
  }
}
#endif

