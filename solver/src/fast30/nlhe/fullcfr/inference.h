#include "traits.h"
void forest_prior(FILE* f) {
  struct Split {
    int col, left, right;
    float val;
  };
  auto read = [&](void* dst, size_t bytes) {
    if (std::fread(dst, 1, bytes, f) != bytes) throw std::runtime_error("truncated action prior");
  };
  // In both single-raised games the first four nodes per player are
  // check/bet and the replies to each of the three first bets.
  const size_t used = o.transfer ? 4 : 13;
  opening.resize(G.nd.size());
  for (int p = 0; p < 2; ++p) {
    std::vector<int> nodes;
    for (int i = 0; i < int(G.nd.size()); ++i)
      if (SF[i] && G.nd[i].player == p) {
        if (o.transfer && nodes.size() == used) break;
        if (nodes.size() >= used || widths[p][nodes.size()] != G.nd[i].num_children)
          throw std::runtime_error("incompatible action prior");
        nodes.push_back(i);
        opening[i].resize(G.nd[i].num_children * NS);
      }
    if (nodes.size() != used) throw std::runtime_error("incomplete prior menu");
    int n[3];
    read(n, sizeof n);
    for (int m : n)
      if (m < 1 || m > 1000000) throw std::runtime_error("invalid action prior counts");
    std::vector<int> roots(n[0]);
    std::vector<Split> splits(n[1]);
    std::vector<std::array<float, 37>> leaves(n[2]);
    read(roots.data(), sizeof(int) * roots.size());
    read(splits.data(), sizeof(Split) * splits.size());
    read(leaves.data(), sizeof(leaves[0]) * leaves.size());
    for (int root : roots)
      if (root < 0 || root >= n[1]) throw std::runtime_error("invalid tree");
    for (int i = 0; i < n[1]; ++i) {
      const auto& s = splits[i];
      if (s.col < 0 || s.col >= D) throw std::runtime_error("invalid feature");
      for (int c : {s.left, s.right})
        if (c < -n[2] || (c >= 0 && c <= i) || c >= n[1]) throw std::runtime_error("invalid subtree");
    }
    const auto descriptor = describe(p);
    // Export the already-computed IP equity features. Column 8 is a
    // representative for exact suit symmetry or -1 for an absent hand.
    if (p == 1 && !o.ip_features.empty()) {
      std::vector<std::array<float,8>> rows(NS);
      for (int h = 0; h < NS; ++h) {
        std::copy(descriptor[h].begin(), descriptor[h].end(), rows[h].begin());
        rows[h][7] = G.range[p][h] > 0 ? h : -1;
      }
      for (const auto& group : sorb)
        for (int h : group) if (rows[h][7] >= 0) rows[h][7] = group.front();
      FILE* out = std::fopen(o.ip_features.c_str(), "wb");
      if (!out) throw std::runtime_error("cannot open IP feature file");
      size_t written = std::fwrite(rows.data(), sizeof(rows[0]), rows.size(), out);
      if (std::fclose(out) || written != rows.size()) throw std::runtime_error("short IP feature file");
    }
    for (int h : ai.slots[p]) {
      auto x = traits(descriptor[h].data(), G.flop[0], G.flop[1], G.flop[2], g.c1[h], g.c2[h]);
      std::array<float, 37> probs{};
      for (int k : roots) {
        while (k >= 0) {
          const auto& s = splits[k];
          k = x[s.col] < s.val ? s.left : s.right;
        }
        const auto& leaf = leaves[~k];
        int offset = 0;
        for (int width : widths[p]) {
          float mass = 0;
          for (int a = 0; a < width; ++a) mass += leaf[offset + a];
          if (mass > 0)
            for (int a = 0; a < width; ++a) probs[offset + a] += leaf[offset + a] / mass;
          offset += width;
        }
      }
      int offset = 0;
      for (int i : nodes) {
        int width = G.nd[i].num_children;
        float mass = 0;
        for (int a = 0; a < width; ++a) mass += probs[offset + a];
        for (int a = 0; a < width; ++a)
          opening[i][a * NS + h] = mass > 0 ? probs[offset + a] / mass : 1.f / width;
        offset += width;
      }
    }
  }
}
