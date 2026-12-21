// Included in Solver. A flop prior only. The later streets always use CFR.
// The offline table has one observation per live private hand. Each contains
// the seat, the features below, and that hand's realization plan on the flop.
using Features = std::array<float, 7>;
std::vector<std::vector<float>> opening;

std::vector<Features> describe(int seat) const {
  const auto& live = ai.slots[seat];
  const float* opp = G.range[1-seat];
  const float cost = std::min(G.tree->root().stack[0], G.tree->root().stack[1]);
  const float pot = G.pot0 + 2 * cost;
  std::vector<Features> x(NS);
  float v[NS], mass[NS], r[NS];
  auto equity = [&](int p, int t, const float* other) {
    fold_grid(other, 1, mass);
    ai.apply(p, t, other, v);
    for (int h : ai.slots[p]) v[h] = mass[h] > 0 ? (v[h] / mass[h] + cost) / pot : 0;
  };
  equity(seat, AllIn::flop, opp);
  double weight = 0;
  for (int h : live) weight += G.range[seat][h];
  for (int h : live) {
    x[h][0] = v[h];
    double rank = 0;
    for (int k : live) if (v[k] < v[h]) rank += G.range[seat][k];
    x[h][1] = rank / weight;
  }

  // Equity vs the top decile of the other player's range and the share
  // of that decile blocked by this hand. Include ties at the boundary.
  equity(1-seat, AllIn::flop, G.range[seat]);
  auto order = ai.slots[1-seat];
  std::sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; });
  double total = 0, top = 0;
  for (int h : order) total += opp[h];
  float cutoff = 1;
  std::fill_n(r, NS, 0);
  for (int h : order) {
    if (top >= total * 0.1 && v[h] < cutoff) break;
    cutoff = v[h];
    r[h] = opp[h];
    top += r[h];
  }
  equity(seat, AllIn::flop, r);
  for (int h : live) {
    x[h][2] = v[h];
    x[h][3] = 1 - mass[h] / top;
  }

  // Opponent reach conditioned on each legal turn. Measure downside,
  // upside, and how often this hand will have at least 90% equity.
  std::vector<double> den(NS), down(NS), up(NS), nuts(NS);
  for (int t = 0; t < 49; ++t) {
    std::copy_n(opp, NS, r);
    for (int h : G.withc[G.card[t]]) r[h] = 0;
    equity(seat, t, r);
    for (int h : live) {
      if (g.c1[h] == G.card[t] || g.c2[h] == G.card[t] || mass[h] <= 0) continue;
      const double d = v[h] - x[h][0];
      (d < 0 ? down : up)[h] += d*d * mass[h];
      if (v[h] >= 0.90f) nuts[h] += mass[h];
      den[h] += mass[h];
    }
  }
  for (int h : live) if (den[h] > 0) {
    x[h][4] = std::sqrt(down[h] / den[h]);
    x[h][5] = std::sqrt(up[h] / den[h]);
    x[h][6] = nuts[h] / den[h];
  }
  return x;
}

#include "inference.h"

// Tilt a diffuse forest opening towards the range's frequent actions.
// u is the fraction of pooled Gini impurity left after conditioning on a hand.
void consensus_prior() {
  for (size_t i = 0; i < opening.size(); ++i) if (!opening[i].empty()) {
    const int p = G.nd[i].player, A = G.nd[i].num_children;
    const auto& live = ai.slots[p];
    auto& q = opening[i];
    std::vector<double> m(A);
    double mass = 0, residual = 0;
    for (int h : live) {
      const double w = G.range[p][h];
      mass += w;
      for (int a = 0; a < A; ++a) {
        const double x = q[a*NS+h];
        m[a] += w*x;
        residual += w*x*(1-x);
      }
    }
    if (mass <= 0) continue;
    double pooled = 0;
    for (double& v : m) {
      v /= mass;
      pooled += v*(1-v);
    }
    if (pooled <= 1e-12) continue;
    const double u = std::clamp(residual/(mass*pooled), 0., 1.);
    for (double& v : m) v = std::exp(u*u*v);
    for (int h : live) {
      double z = 0;
      for (int a = 0; a < A; ++a) z += m[a]*q[a*NS+h];
      for (int a = 0; a < A; ++a) q[a*NS+h] = m[a]*q[a*NS+h]/z;
    }
  }
}

void prior_table(const std::string& path, bool training, bool rich) {
  if (!o.exact_ai || o.lock >= 0 || o.flop_delay != 1 || G.rows[0][0] != G.rows[0][1])
    throw std::runtime_error("flop prior requires the unlocked matrix search on its training menu");
  const int width = G.rows[0][0], dim = Features{}.size(), stride = 1 + dim + width;
  std::vector<float> data;
  FILE* f = std::fopen(path.c_str(), training ? "wb" : "rb");
  if (!f) throw std::runtime_error("cannot open flop prior");
  char header[8]{};
  const bool forest=!training && std::fread(header,1,8,f)==8 && !std::memcmp(header,"R24TREE1",8);
  if (o.transfer && !forest) throw std::runtime_error("opening transfer requires an action forest");
  if (forest) forest_prior(f);
  else if (!training) {
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::rewind(f);
    if (size <= 0 || size % (stride * sizeof(float))) throw std::runtime_error("bad prior size");
    data.resize(size / sizeof(float));
    if (std::fread(data.data(), sizeof(float), data.size(), f) != data.size())
      throw std::runtime_error("short prior");
    opening.resize(G.nd.size());
    for (size_t i = 0; i < G.nd.size(); ++i) if (SF[i])
      opening[i].resize(G.nd[i].num_children * NS);
  }
  if (!forest) for (int p = 0; p < 2; ++p) {
    const auto x = describe(p);
    const auto& live = ai.slots[p];
    if (training) {
      std::vector<float> row(stride), reach(G.nd.size());
      row[0] = p;
      for (int h : live) {
        std::copy(x[h].begin(), x[h].end(), row.begin()+1);
        reach[0] = G.range[p][h];
        for (size_t i = 0; i < G.nd.size(); ++i) if (SF[i]) {
          const Node& nd = G.nd[i];
          for (int a = 0; a < nd.num_children; ++a) {
            float w = reach[i];
            if (nd.player == p) {
              w *= SF[i][a*NS+h];
              row[1+dim+G.rowoff[i]+a] = w;
            }
            reach[nd.first_child+a] = w;
          }
        }
        if (std::fwrite(row.data(), sizeof(float), stride, f) != size_t(stride))
          throw std::runtime_error("incomplete training row");
      }
      continue;
    }
    // Inverse training variances give all features the same scale.
    std::vector<const float*> examples;
    for (size_t i = 0; i < data.size(); i += stride)
      if (data[i] == p) examples.push_back(&data[i+1]);
    constexpr int K = 32;
    if (examples.size() <= K) throw std::runtime_error("not enough prior examples");
    Features scale{};
    const int count = rich ? dim : 1;
    for (int j = 0; j < count; ++j) {
      double s = 0, ss = 0, n = examples.size();
      for (auto e : examples) { s += e[j]; ss += double(e[j])*e[j]; }
      scale[j] = 1 / std::max(1e-12, ss/n - (s/n)*(s/n));
    }
#pragma omp parallel num_threads(o.threads)
    {
      std::vector<std::pair<float,int>> distance(examples.size());
      std::vector<float> sum(width);
#pragma omp for schedule(static)
      for (int k = 0; k < int(live.size()); ++k) {
        int h = live[k];
        for (int i = 0; i < int(examples.size()); ++i) {
          float d = 0;
          for (int j = 0; j < count; ++j) {
            const float v = examples[i][j] - x[h][j];
            d += v*v * scale[j];
          }
          distance[i] = {d, i};
        }
        std::nth_element(distance.begin(), distance.begin()+K, distance.end());
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (int i = 0; i < K; ++i) {
          const float* y = examples[distance[i].second]+dim;
          for (int j = 0; j < width; ++j) sum[j] += y[j];
        }
        // Normalize only after pooling, to condition on our own preceding actions.
        for (size_t i = 0; i < G.nd.size(); ++i) if (SF[i] && G.nd[i].player == p) {
          const int A = G.nd[i].num_children;
          const float* y = sum.data() + G.rowoff[i];
          float s = 0;
          for (int a = 0; a < A; ++a) s += y[a];
          for (int a = 0; a < A; ++a) opening[i][a*NS+h] = s > 0 ? y[a]/s : 1.0f/A;
        }
      }
    }
  }
  std::fclose(f);
  // Fill slots outside each range too. Counterfactual queries and exported
  // policies expect a normalized action distribution for every hand.
  if (!training)
    for (size_t i = 0; i < G.nd.size(); ++i) if (!opening[i].empty()) {
      const int A = G.nd[i].num_children;
      for (int h = 0; h < NS; ++h) if (G.range[G.nd[i].player][h] == 0)
        for (int a = 0; a < A; ++a) opening[i][a*NS+h] = 1.0f/A;
      // Keep exact suit symmetry even if two near-tied equity values
      // round in opposite directions at the nearest-neighbor cutoff.
      for (const auto& group : sorb) for (int a = 0; a < A; ++a) {
        float mean = 0;
        for (int h : group) mean += opening[i][a*NS+h];
        for (int h : group) opening[i][a*NS+h] = mean / group.size();
      }
    }
  if (forest && o.consensus) consensus_prior();
}
