// Postprocess a grouped average profile. The flop and turn stay fixed.
//
// Each physical river is a separate two-player game. Holding player p at the
// grouped policy, let d = payoff(action) - payoff(grouped policy) at a decision
// and hand of p, against the other player's current realization weights. These
// local advantages are linear in those weights. We try to minimize a weighted
// sum of max(0,d)^2. This surrogate is cheap to differentiate with the same
// payoff kernel as training. Only a separate unrestricted best response measures
// exploitability.
//
// We take a few preconditioned conjugate gradient steps in the tangent space
// at the grouped policy. At each step we recompute advantages against a legal
// policy, with negative probabilities clipped and action rows renormalized.
// This is an approximate training update. The exported profile has a distinct
// column for every physical hand on every legal board.
struct RiverRefinement {
  using PG = Solver::RiverProg;
  using Reach = std::array<float, NS>;
  Solver& src;
  Solver& dst;
  Game& G;
  int steps;
  std::vector<Reach> entry;  // reach at the start of a river, before removing the river card

  RiverRefinement(Solver& source, Solver& target, int n)
      : src(source), dst(target), G(src.G), steps(n), entry(2 * 49 * dst.progs.size()) {}

  float* reach(int pg, int t, int p) { return entry[(pg * 49 + t) * 2 + p].data(); }

  // Propagate average realization weights, using the same normalization
  // as the evaluator. The physical board will select only its legal slots.
  void propagate(int u, int t, const float* x, const float* y, Arena& ar) {
    const Node& d = G.nd[u];
    if (d.type == NodeType::kChance) {
      if (d.chance_depth == 0) return propagate(d.first_child, t, x, y, ar);
      const int pg = dst.prog_of[d.first_child];
      std::copy_n(x, NS, reach(pg, t, 0));
      std::copy_n(y, NS, reach(pg, t, 1));
      return;
    }
    if (d.type != NodeType::kDecision) return;
    Mark m(ar);
    const int p = d.player, A = d.num_children;
    const float* row = d.chance_depth ? dst.ST[p] + (t * G.rows[1][p] + G.rowoff[u]) * NS : dst.SF[u];
    float* sg = ar.get(A * NS);
    float* moved = ar.get(NS);
    average_rows(row, sg, A, NS, ar.get(NS));
    for (int a = 0; a < A; ++a) {
      const float* r = p ? y : x;
      for (int k = 0; k < NS; ++k) moved[k] = r[k] * sg[a * NS + k];
      propagate(d.first_child + a, t, p ? x : moved, p ? moved : y, ar);
    }
  }

  void prepare() {
    for (size_t i = 0; i < G.nd.size(); ++i)
      if (src.SF[i]) std::copy_n(src.SF[i], NS * G.nd[i].num_children, dst.SF[i]);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < 49; ++t) {
      const int own = src.scp[t] < 0 ? t : src.scp[t];
      for (int p = 0; p < 2; ++p) {
        const int n = G.rows[1][p];
        const float* x = src.ST[p] + own * n * NS;
        float* y = dst.ST[p] + t * n * NS;
        if (own == t) std::copy_n(x, n * NS, y);
        else for (int a = 0; a < n; ++a)
          for (int h = 0; h < NS; ++h) {
            const int k = src.sperm[t][h];
            y[a * NS + h] = k < 0 ? 0 : x[a * NS + k];
          }
      }
      if (own == t) propagate(0, t, G.range[0], G.range[1], dst.arena[omp_get_thread_num()]);
    }
  }

  struct Worker {
    RiverRefinement& r;
    Game& G;
    Arena& ar;
    const Side *full[2], *group[2];
    int tr;
    // One compact set of physical hands per seat, reused across subgames.
    // The mapping back to the exported table is pos. Hands omitted from
    // the update retain their grouped strategy at all actions.
    Side side[2];
    uint16_t label[2][NS], pos[2][NS], prefix[2][NS + 1];
    struct Row {
      float *base, *policy, *force, *gradient, *direction, *raw;
      float *prior[2], *current[2];
      float mass[2], scale;
      float *active;
    };
    Row row[1024];
    float* v[1024];
    explicit Worker(RiverRefinement& x) : r(x), G(x.G), ar(x.dst.arena[omp_get_thread_num()]) {}

    void board(int t, int b) {
      tr = t * 49 + b;
      for (int p = 0; p < 2; ++p) {
        full[p] = &r.dst.side(t, b, p);
        group[p] = &r.src.side(t, b, p);
        for (int i = 0; i < full[p]->B; ++i) label[p][i] = group[p]->cls[full[p]->hand[i]];
      }
      for (int j = 0; j < int(r.dst.progs.size()); ++j) subgame(t, j, r.dst.progs[j]);
    }

    // Re-index the showdown boundaries and identical-hand correction.
    void compact(int p) {
      Side& s = side[p];
      const Side& f = *full[p];
      const auto* opp = prefix[1 - p];
      s.g1.resize(s.B); s.g2.resize(s.B); s.same.resize(s.B);
      for (int i = 0; i < s.B; ++i) {
        const int h = pos[p][i], j = f.same[h];
        s.g1[i] = f.g1[h]; s.g2[i] = f.g2[h];
        s.same[i] = j < 0 || opp[j] == opp[j + 1] ? -1 : opp[j];
      }
      s.spans.clear();
      uint16_t used = 0;
      for (auto z : f.spans) {
        const uint16_t end = prefix[p][z.end];
        if (end > used) s.spans.push_back({end, opp[z.lo], opp[z.hi]});
        used = end;
      }
    }

    // The derivative of a player's realization weights is propagated
    // with the product rule. A signed change at a decision sums to zero.
    // Pass 0 builds the fixed source reaches and current policy, 1 visits
    // the current policy, 2 and 3 propagate signed actions.
    template<int Pass>
    void forward(const PG& pg) {
      for (int p = 0; p < 2; ++p) {
        row[0].current[p] = row[0].prior[p];
        if (Pass >= 2) {
          row[0].current[p] = ar.get(side[p].B);
          std::fill_n(row[0].current[p], side[p].B, 0.f);
        }
      }
      for (int i = 0; i < int(pg.id.size()); ++i) {
        const Node& d = G.nd[pg.id[i]];
        if (d.type != NodeType::kDecision) continue;
        Row& h = row[i];
        const int p = d.player, q = 1 - p, b = side[p].B;
        const int* kids = pg.kids.data() + pg.kid[i];
        if (Pass == 0) {
          // Normalize by the size of the local game. A small share of the
          // root reach limits the step on unlikely opponent actions.
          const float m = (0.2f * row[0].mass[q] + 0.8f * h.mass[q]) * d.pot;
          h.scale = m > 1e-16f ? 1.f / m : 0;
        }
        for (int a = 0; a < d.num_children; ++a) {
          Row& child = row[kids[a]];
          child.current[q] = h.current[q];
          const int off = a * b;
          float* x = child.current[p] = ar.get(b);
          if (Pass >= 2) {
            const float* z = (Pass == 2 ? h.force : h.direction) + off;
            for (int k = 0; k < b; ++k) x[k] = h.current[p][k] * h.base[off + k] + h.prior[p][k] * z[k];
          } else if (Pass == 1) {
            for (int k = 0; k < b; ++k) x[k] = h.current[p][k] * h.policy[off + k];
          } else {
            float m = 0;
#pragma omp simd reduction(+ : m)
            for (int k = 0; k < b; ++k) {
              x[k] = h.current[p][k] * h.base[off + k];
              m += x[k];
            }
            child.prior[p] = x;
            child.prior[q] = h.prior[q];
            child.mass[p] = m;
            child.mass[q] = h.mass[q];
          }
        }
      }
    }

    // Fixed source policy for the traverser. This makes every action
    // advantage a linear function of the other player's realization weights.
    // 1. Positive advantages give the derivative of the squared hinge loss.
    // 2. The same zero-sum payoff map applied to that signed derivative is
    //    the descent direction for the other player's policy.
    // 3. Price the proposed movement for a one-dimensional quadratic step.
    template<int Pass>
    double backward(const PG& pg, int p) {
      Mark m(ar);
      const int b = side[p].B;
      const float* x[1024];
      for (size_t i = 0; i < pg.id.size(); ++i) x[i] = row[i].current[1 - p];
      r.dst.packed_terminals(pg, p, side[p], side[1 - p], x, v, b, ar);
      double norm = 0;
      for (int i = int(pg.id.size()) - 1; i >= 0; --i) {
        const Node& d = G.nd[pg.id[i]];
        if (d.type != NodeType::kDecision) continue;
        const int* kids = pg.kids.data() + pg.kid[i];
        Row& h = row[i];
        float* u = v[i] = ar.get(b);
        std::fill_n(u, b, 0.f);
        for (int a = 0; a < d.num_children; ++a) {
          const float* y = v[kids[a]];
          if (d.player != p) for (int k = 0; k < b; ++k) u[k] += y[k];
          else {
            const float* s = h.base + a * b;
            for (int k = 0; k < b; ++k) u[k] += s[k] * y[k];
          }
        }
        if (d.player != p) continue;
        float sum[NS];
        if (Pass == 1) std::fill_n(sum, b, 0.f);
        for (int a = 0; a < d.num_children; ++a) {
          const int off = a * b;
          const float* y = v[kids[a]];
          if (Pass == 1) {
#pragma omp simd
            for (int k = 0; k < b; ++k) {
              // More weight on actions the source actually mixes. Keep a
              // positive floor so any profitable alternative can contribute.
              const float w = y[k] > u[k] ? 0.25f + 0.75f * h.base[off + k] : 0;
              h.active[off + k] = w;
              h.force[off + k] = w * (y[k] - u[k]) * h.scale;
              sum[k] += h.force[off + k];
            }
          } else if (Pass == 2) {
#pragma omp simd
            for (int k = 0; k < b; ++k) {
              const float d = y[k] - u[k];
              h.raw[off + k] = d * h.prior[p][k];
              h.gradient[off + k] = h.base[off + k] * (d * h.scale);
            }
          } else {
            float n = 0;
#pragma omp simd reduction(+ : n)
            for (int k = 0; k < b; ++k) {
              const float z = y[k] - u[k];
              n += h.active[off + k] * z * z * h.prior[p][k];
            }
            norm += n * h.scale;
          }
        }
        if (Pass == 2) {
          // A common change to an action frequency affects every opponent
          // hand. Exchanging the same actions between similar hands is less
          // visible. Dampen the common mode of each action pair in four
          // contiguous blocks of the showdown order. The pairwise form
          // preserves the sum of the action probabilities for every hand.
          for (int a = 0; a < d.num_children - 1; ++a)
            for (int l = a + 1; l < d.num_children; ++l) {
              const float *pa = h.base + a * b, *pl = h.base + l * b;
              const float *ya = v[kids[a]], *yl = v[kids[l]];
              for (int z = 0; z < 4; ++z) {
                const int first = b * z / 4, last = b * (z + 1) / 4;
                float w = 0, x = 0;
#pragma omp simd reduction(+ : w, x)
                for (int k = first; k < last; ++k) {
                  const float m = pa[k] * pl[k] * h.prior[p][k];
                  x += m * (ya[k] - yl[k]);
                  w += m;
                }
                const float mean = w > 1e-20f ? 0.95f * h.scale * (x / w) : 0;
#pragma omp simd
                for (int k = first; k < last; ++k) {
                  const float change = pa[k] * pl[k] * mean;
                  h.gradient[a * b + k] -= change;
                  h.gradient[l * b + k] += change;
                }
              }
            }
          float z = 0;
#pragma omp simd reduction(+ : z)
          for (int j = 0; j < b * d.num_children; ++j) z += h.gradient[j] * h.raw[j];
          norm += z;
        }
        if (Pass == 1)
          for (int a = 0; a < d.num_children; ++a)
            for (int k = 0; k < b; ++k) h.force[a * b + k] -= h.base[a * b + k] * sum[k];
      }
      return norm;
    }

    void improve(const PG& pg, int n) {
      forward<0>(pg);
      double last[2]{};
      for (int it = 0; it < n; ++it) {
        Mark mk(ar);
        if (it) forward<1>(pg);
        for (int p = 0; p < 2; ++p) backward<1>(pg, p);
        forward<2>(pg);
        double slope[2]{}, beta[2], curvature[2];
        for (int p = 0; p < 2; ++p) {
          const double norm = backward<2>(pg, p);
          beta[p] = last[p] > 1e-25 ? std::clamp(norm / last[p], 0., 1.) : 0.;
          last[p] = norm;
        }
        // Fletcher-Reeves recurrence with a cap on the old direction.
        for (int i = 0; i < int(pg.id.size()); ++i) {
          const Node& d = G.nd[pg.id[i]];
          if (d.type != NodeType::kDecision) continue;
          const int p = d.player, size = d.num_children * side[p].B;
          Row& h = row[i];
          float z = 0;
#pragma omp simd reduction(+ : z)
          for (int j = 0; j < size; ++j) {
            h.direction[j] = h.gradient[j] + float(beta[p]) * h.direction[j];
            z += h.direction[j] * h.raw[j];
          }
          slope[p] += z;
        }
        // The active quadratic terms give a step length. A change by p
        // affects the opponent's regrets, hence the seat reversal.
        forward<3>(pg);
        for (int p = 0; p < 2; ++p) curvature[1 - p] = backward<3>(pg, p);
        for (int i = 0; i < int(pg.id.size()); ++i) {
          const Node& d = G.nd[pg.id[i]];
          if (d.type != NodeType::kDecision) continue;
          const int p = d.player, b = side[p].B;
          const float step = curvature[p] > 1e-25 ? std::clamp(slope[p] / curvature[p], 0., 5000.) : 0.;
          Row& h = row[i];
          float sum[NS];
          std::fill_n(sum, b, 0.f);
          for (int a = 0; a < d.num_children; ++a) {
#pragma omp simd
            for (int k = 0; k < b; ++k) {
              const int j = a * b + k;
              h.policy[j] = std::max(0.f, h.policy[j] + step * h.direction[j]);
              sum[k] += h.policy[j];
            }
          }
          for (int a = 0; a < d.num_children; ++a) {
#pragma omp simd
            for (int k = 0; k < b; ++k) {
              const int j = a * b + k;
              h.policy[j] = sum[k] > 1e-20f ? h.policy[j] / sum[k] : h.base[j];
            }
          }
        }
      }
    }

    void subgame(int t, int j, const PG& pg) {
      Mark m(ar);
      for (int p = 0; p < 2; ++p) {
        const auto& f = *full[p];
        const float* a = r.reach(j, t, p);
        float* y = row[0].prior[p] = ar.get(f.B);
        float mass = 0;
        for (int k = 0; k < f.B; ++k) mass += a[f.hand[k]];
        // Retain hands reaching this line at >3% of the mean frequency.
        const float cut = mass * 0.03f / std::max(1, f.B);
        int b = 0;
        mass = 0;
        for (int k = 0; k < f.B; ++k) {
          prefix[p][k] = b;
          const float w = a[f.hand[k]];
          if (w <= cut) continue;
          pos[p][b] = k;
          y[b++] = w;
          mass += w;
        }
        prefix[p][f.B] = side[p].B = b;
        row[0].mass[p] = mass;
      }
      // Give more passes to lines with more joint reach and chips at
      // stake. The grouped strategy remains legal even on skipped lines.
      const double w = row[0].mass[0] * row[0].mass[1] * G.nd[pg.id[0]].pot / (G.Z * G.pot0);
      const int n = int(r.steps * std::sqrt(std::min(1., w / 0.08)) + 0.5);
      if (n) for (int p = 0; p < 2; ++p) compact(p);
      for (int i = 0; i < int(pg.id.size()); ++i) {
        const int u = pg.id[i];
        const Node& d = G.nd[u];
        if (d.type != NodeType::kDecision) continue;
        const int p = d.player, A = d.num_children, c = group[p]->B, b = side[p].B;
        const int width = full[p]->B, off = G.rowoff[u];
        const float* table = r.src.SR[p] + r.src.roff[p][tr] + off * c;
        float* target = r.dst.SR[p] + r.dst.roff[p][tr] + off * width;
        Row& h = row[i];
        if (n) {
          const int size = A * b;
          h.policy = ar.get(size); h.base = ar.get(size);
          h.force = ar.get(size); h.active = ar.get(size);
          h.gradient = ar.get(size); h.raw = ar.get(size);
          h.direction = ar.get(size);
          std::fill_n(h.direction, size, 0.f);
        }
        Mark tmp(ar);
        float* sigma = ar.get(A * c);
        average_rows(table, sigma, A, c, ar.get(c));
        for (int a = 0; a < A; ++a) {
          for (int k = 0; k < width; ++k) target[a * width + k] = sigma[a * c + label[p][k]];
          if (n)
            for (int k = 0; k < b; ++k)
              h.policy[a * b + k] = h.base[a * b + k] = target[a * width + pos[p][k]];
        }
      }
      if (!n) return;
      improve(pg, n);
      for (int i = 0; i < int(pg.id.size()); ++i) {
        const int u = pg.id[i];
        const Node& d = G.nd[u];
        if (d.type != NodeType::kDecision) continue;
        const int p = d.player, b = side[p].B, width = full[p]->B;
        float* target = r.dst.SR[p] + r.dst.roff[p][tr] + G.rowoff[u] * width;
        for (int a = 0; a < d.num_children; ++a)
          for (int k = 0; k < b; ++k) target[a * width + pos[p][k]] = row[i].policy[a * b + k];
      }
    }
  };

  void run() {
    for (const auto& pg : dst.progs)
      if (pg.id.size() > 1024) throw std::runtime_error("river subtree too large for refinement");
    prepare();
#pragma omp parallel
    {
      Worker worker(*this);
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < 49 * 49; ++i)
        if (i / 49 != i % 49 && src.scp[i / 49] < 0) worker.board(i / 49, i % 49);
      // A shared turn is exactly suit-symmetric. After the barrier expand
      // the refined physical profile onto each of its own physical boards.
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < 49 * 49; ++i) {
        const int t = i / 49, b = i % 49, u = src.scp[t];
        if (t == b || u < 0) continue;
        const int v = G.cidx[4 * card_rank(G.card[b]) + src.sq[t][card_suit(G.card[b])]];
        for (int p = 0; p < 2; ++p) {
          const Side& a = dst.side(u, v, p);
          const Side& z = dst.side(t, b, p);
          uint16_t index[NS];
          for (int k = 0; k < z.B; ++k) index[k] = a.cls[src.sperm[t][z.hand[k]]];
          const float* x = dst.SR[p] + dst.roff[p][u * 49 + v];
          float* y = dst.SR[p] + dst.roff[p][i];
          for (int j = 0; j < G.rows[2][p]; ++j)
            for (int k = 0; k < z.B; ++k) y[j * z.B + k] = x[j * a.B + index[k]];
        }
      }
    }
  }
};

void refine_profile(Solver& source, int steps, const std::string& path) {
  const double start = now_s();
  Opts o;
  o.threads = source.o.threads;
  o.groups = 0;
  o.direct = 1;
  o.packed = true;
  {
    // The fresh solver supplies the physical board layout and the normal
    // float exporter. Never touch its large demand-zero regret mappings.
    Solver full(source.G, o);
    RiverRefinement(source, full, steps).run();
    full.save_state(path);
  }
  std::printf("{\"refinement\":{\"steps\":%d,\"wall_s\":%.6f}}\n", steps, now_s() - start);
}
