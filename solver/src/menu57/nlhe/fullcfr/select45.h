// Included inside Solver. Only the sampled search may select turn bets.
// One task owns a public flop line and physical turn (or its suit orbit).
struct Choice45 {
  std::vector<float> sum;
  uint32_t closed = 0;
};
std::vector<int> bet_node45;
std::vector<Choice45> table45;

void init45() {
  if (!o.pick_turn) return;
  if (o.pick_turn<1 || o.pick_turn>2 || o.pick_at<2 || o.groups!=1 || !o.batch || o.avg_river ||
      o.kt!=49 || o.ttie || o.turncls || o.trainsub || o.inner || o.adapt_it || !o.mask_cfg.empty() ||
      !o.mask_cfg2.empty() || o.lock>=0 || o.eval_every>=0 || !o.load_regrets.empty() ||
      !o.save_regrets.empty() || !o.save_state.empty() || !o.cut_in.empty() || !o.cut_out.empty())
    throw std::runtime_error("turn bet selection requires an unlocked sampled flop search");
  bet_node45.assign(G.nd.size(), -1);
  for (size_t i=0; i<G.nd.size(); ++i) {
    const Node& nd = G.nd[i];
    if (nd.type!=NodeType::kDecision || nd.chance_depth!=1 || nd.num_children<3 ||
        nd.commit[0]!=nd.commit[1]) continue;
    if (G.nd[nd.first_child].token!="x") throw std::runtime_error("expected check before bets");
    bet_node45[i]=int(table45.size());
    table45.resize(table45.size()+49);
  }
}

void collect45(Choice45& b, int A, const float* reach, const float* sg, const float* cv, int n=NS) {
  // The first half is burn-in. The scores cover only the later samples.
  if (done<o.pick_at/2 || done>=o.pick_at) return;
  if (b.sum.empty()) b.sum.assign((A-1)*n,0.f);
  for (int a=1; a<A; ++a) {
    float* sum=b.sum.data()+(a-1)*n;
    if (o.pick_turn==1) {
      // cv contains chance, card removal and the opponent's reach.
      const float* v=cv+a*n;
#pragma omp simd
      for (int h=0; h<n; ++h) sum[h]+=reach[h]*(v[h]-cv[h]);
    } else {
      const float* prob=sg+a*n;
#pragma omp simd
      for (int h=0; h<n; ++h) sum[h]+=reach[h]*prob[h];
    }
  }
}

void narrow45() {
  int how_many[2][32]={};
  int empty=0;
  for (size_t i=0; i<bet_node45.size(); ++i) {
    if (bet_node45[i]<0) continue;
    const Node& nd=G.nd[i];
    for (int t=0; t<49; ++t) {
      auto& b=table45[bet_node45[i]+t];
      if (b.sum.empty()) continue; // this turn is covered by its suit representative
      // Live slots retain grid order. The skipped slots always score zero.
      const int n=int(b.sum.size())/(nd.num_children-1);
      double best=-1;
      int keep=1;
      for (int a=1; a<nd.num_children; ++a) {
        b.closed |= uint32_t(1)<<a;
        // Commit to one public sizing. A player can still check individual
        // hands. Take the positive part AFTER summing updates for each hand.
        double score=0.;
        const float* s=b.sum.data()+(a-1)*n;
        for (int h=0; h<n; ++h) score+=std::max(0.f,s[h]);
        if (score>best) { best=score; keep=a; }
      }
      if (best==0) ++empty;
      b.closed &= ~(uint32_t(1)<<keep);
      ++how_many[nd.player][keep];
      std::vector<float>().swap(b.sum);
    }
  }
  std::printf("{\"picked_turn\":{\"step\":%d,\"criterion\":%d,\"empty\":%d,\"by_seat\":[", done, o.pick_turn,empty);
  for (int p=0; p<2; ++p) {
    std::printf("%s[",p?",":"");
    for (int a=1; a<32; ++a) std::printf("%s%d",a>1?",":"",how_many[p][a]);
    std::printf("]");
  }
  std::printf("]}}\n");
}
