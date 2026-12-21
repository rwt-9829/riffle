// Included inside Solver. The fast engine retains only the flop average.
// Evaluate its published grid with the final turn/river strategies, once.
bool local_br63 = false;
std::vector<float> root_actions63;

void display63() {
  if (!o.batch || o.lock != -1 || !o.exact_ai || o.kt != 49 || o.groups > 1 || o.half ||
      o.ttie || o.rtie || o.prune || o.turncls || o.trainsub || o.inner || o.usage ||
      o.turn_baseline || o.river_rate || o.opponent_mix || o.mixk || o.eval_every >= 0 ||
      o.save_flop.empty() || o.siso != 1 || (o.groups == 0) != bool(o.direct) ||
      G.nd[0].type != NodeType::kDecision)
    throw std::runtime_error("EV display requires a standard automatic flop search");
  const double start = now_s();
  // Reload after forecasting and all other export transformations.
  for (int p = 0; p < 2; ++p) load_flop(o.save_flop, p);
  const double asym = std::max(flop_asymmetry(0), flop_asymmetry(1));
  if (asym > 2e-6) throw std::runtime_error("incompatible suit copies in exported flop policy");
  opening.clear();
  o.lock = 3;
  frzT = frzR = true;
  o.lazy = o.checkdown = 0;
  o.kr = o.kf = 48;
  draw();
  if (o.groups) {
    // Keep shared strategy columns but deal each physical river separately.
    // Independent per-hand fractions in a merged rank do not account for
    // a pair of disjoint hands blocking two different cards of that rank.
    for (int t=0; t<49; ++t) {
      sC[t].clear();
      sR[t].clear();
      wR[t].assign(48, 1.f / 44);
      tRv[t].assign(48, 0);
      for (int r=0; r<49; ++r) if (r!=t) sR[t].push_back(r);
    }
  }
  // Four rows per player: own prior, compatible opponent mass, CFV,
  // CFV when optimizing just the flop. Append the root actor's actions.
  std::vector<float> rows(8*NS, 0.f);
  for (int p = 0; p < 2; ++p) {
    auto dst = rows.data() + 4*p*NS;
    for (int i = 0; i < NS; ++i) if (G.range[p][i] > 0) {
      double mass = 0;
      for (int j = 0; j < NS; ++j) if (G.range[1-p][j] > 0 &&
          disjoint(g.c1[i], g.c2[i], g.c1[j], g.c2[j])) mass += G.range[1-p][j];
      dst[i] = G.range[p][i];
      dst[NS+i] = float(mass);
    }
    local_br63 = false;
    batch_turns(p);
    flop_cfr(0, p, G.range[p], G.range[1-p], dst+2*NS);
    // The deal rows already integrate the other player's flop reach.
    // My own flop actions never enter these per-hand counterfactual values.
    local_br63 = true;
    flop_cfr(0, p, G.range[p], G.range[1-p], dst+3*NS);
  }
  rows.insert(rows.end(),root_actions63.begin(),root_actions63.end());
  FILE* f = std::fopen("ev.bin", "wb");
  if (!f || std::fwrite(rows.data(), sizeof(float), rows.size(), f) != rows.size() ||
      std::fclose(f)) throw std::runtime_error("could not write ev.bin");
  std::printf("{\"flop_ev\":{\"wall_s\":%.8f,\"pot\":%.0f,\"pair_mass\":%.17g,"
              "\"max_asymmetry\":%.8g,\"narrowed\":%s}}\n",
              now_s()-start,G.pot0,G.Z,asym,(o.pick_turn && done>=o.pick_at)?"true":"false");
}
