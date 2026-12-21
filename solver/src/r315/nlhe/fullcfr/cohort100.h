// R100. Compress continuation state while still pricing each physical deal.
// The fixed-support experiment is a separate training-only comparison.
struct Cohort {
  int group[49]{}, primary[49]{}, second[49]{}, copies[49]{};
  std::vector<int> special[2][49], members[49], support;
  size_t next=0;

  void make(Solver& s) {
    const auto& o=s.o;
    if (o.cohort<1 || o.cohort>4 || !s.turn_slots[0].n || !o.factor_ai || !o.river75 ||
        !o.rmerge || o.dsplit || o.avg_river || o.eval_every>=0 || o.siso || o.adapt_it ||
        (o.turn_blocks.empty() && !o.pace_s))
      throw std::runtime_error("cohort needs a grouped sampled flop-only training run");
    const Game& g=s.G;
    int freq[4]{};
    for(int i=0;i<3;++i) ++freq[g.flop[i]%4];
    // A third or fourth suited board card is always a singleton. On
    // other turns merge equal ranks, conserving draws as special cases.
    int first[13];
    std::fill_n(first,13,-1);
    int count=0;
    for(int t=0;t<49;++t) {
      const int c=g.card[t];
      int& f=first[c/4];
      if(freq[c%4]<2 && f<0)f=t;
      group[t]=freq[c%4]>=2?t:f;
      members[group[t]].push_back(t);
      primary[t]=(o.cohort&1)?group[t]:t;
      count+=group[t]==t;
    }
    if(o.cohort&1)for(int t=0;t<49;++t) {
      const auto& m=members[group[t]];
      if(m.size()<=1)continue;
      second[t]=m[1];
      const int card=g.card[t], suit=card%4;
      for(int p=0;p<2;++p) {
        for(int h=0;h<g.nlive[p];++h) {
          const auto& a=s.turn_slots[p].hands[h];
          // A legal backdoor draw can happen on only one card of the
          // group for a fixed private hand. A blocked hand cannot have
          // that draw on any other card of the group. Its throwaway
          // regrets must never be written into the normal shared state.
          if(a.a==card || a.b==card ||
             (freq[suit]==1 && a.a%4==suit && a.b%4==suit))
            special[p][t].push_back(h);
        }
      }
    }
    if(o.cohort&2) {
      // Share only states with matching class identities and payoff
      // order. Always aggregate and scatter through the actual board.
      auto same=[](const Side& a,const Side& b) {
        return a.B==b.B && a.g1==b.g1 && a.g2==b.g2 && a.lo==b.lo &&
               a.hi==b.hi && a.same==b.same && a.cpair==b.cpair && a.pcls==b.pcls;
      };
      for(int t=0;t<49;++t)for(int r=0;r<49;++r) {
        int u=49*t+r;
        if(t==r || s.rrep[u]!=u)continue;
        const auto& a=s.bcs(t,r);
        for(int k:members[group[t]]) {
          if(k>=t)break;
          for(int v=0;v<49;++v) {
            const int y=49*k+v;
            if(v==k || s.trep[y]!=y || g.card[r]/4!=g.card[v]/4)continue;
            const auto& b=s.bcs(k,v);
            if(a.X!=b.X || !same(a.s[0],b.s[0]) || !same(a.s[1],b.s[1]))continue;
            s.trep[u]=y;
            ++s.ntied;
            break;
          }
          if(s.trep[u]!=u)break;
        }
      }
      for(int u=0;u<49*49;++u)s.trep[u]=s.trep[s.rrep[u]];
    }
    if(o.cohort==4)select(s);
    std::printf("{\"cohort\":{\"mode\":%d,\"turn_classes\":%d,\"river_ties\":%d,\"support\":[",o.cohort,count,s.ntied);
    for(size_t i=0;i<support.size();++i)std::printf("%s%d",i?",":"",g.card[support[i]]);
    std::printf("]}}\n");
  }

  // At a node with A actions bring only the separate states into the
  // contiguous fast path. Swap them back after using the node. Turn
  // cards in a group are always processed serially within a flop exit.
  void exchange(float* base,int a,int t,int p,int width,int rows) const {
    const auto& ix=special[p][t];
    if(ix.empty())return;
    const ptrdiff_t offset=ptrdiff_t(second[t]-primary[t])*width*rows;
    for(int j=0;j<a;++j,base+=width)
      for(int i:ix)std::swap(base[i],base[offset+i]);
  }

  // Select one physical turn per group. Minimize the squared error
  // in mass and centered distributed pot shares, per seat and hand.
  void select(Solver& s) {
    int n=std::max(s.turn_slots[0].n,s.turn_slots[1].n);
    std::vector<std::vector<float>> x(49,std::vector<float>(4*n));
    for(int p=0;p<2;++p) {
      TurnControl81 c;
      c.init(s.G,s.ai,s.turn_slots,p,n,1,s.o.threads);
      for(int t=0;t<49;++t)for(int h=0;h<s.G.nlive[p];++h) {
        const float* d=c.delta.data()+2*n*t;
        float w=std::sqrt(s.G.range[p][s.ai.slots[p][h]]);
        x[t][2*p*n+h]=w*(d[h]-.5f*d[n+h]);
        x[t][2*p*n+n+h]=.5f*w*d[n+h];
      }
    }
    std::vector<float> err(4*n);
    auto add=[&](int t,int k){for(int h=0;h<4*n;++h)err[h]+=k*x[t][h];};
    for(const auto& m:members)if(!m.empty()) {
      support.push_back(m[0]);
      add(m[0],int(m.size()));
    }
    for(int it=0;it<4;++it)for(int& j:support) {
      const auto& m=members[group[j]];
      int mult=int(m.size());
      if(mult<=1)continue;
      add(j,-mult);
      double best=1e100;
      for(int u:m) {
        double d=0;
        for(int h=0;h<4*n;++h) {
          double e=err[h]+mult*x[u][h];
          d+=e*e;
        }
        if(d<best){j=u;best=d;}
      }
      add(j,mult);
    }
    for(int j:support)copies[j]=int(members[group[j]].size());
    next=support.size();
  }

  void sample(Solver& s) {
    const int k=s.o.kt;
    if(k>int(support.size()))throw std::runtime_error("too many turns for fixed support");
    uint64_t used=0;
    for(int i=0;i<k;++i) {
      if(next==support.size()) {
        std::shuffle(support.begin(),support.end(),s.rng);
        next=0;
      }
      size_t j=next;
      while(j<support.size() && ((used>>support[j])&1))++j;
      if(j==support.size())throw std::runtime_error("incomplete cohort draw");
      std::swap(support[next],support[j]);
      const int t=support[next++];
      s.sT.push_back(t);
      used|=uint64_t(1)<<t;
      s.wTv[t]=float(copies[t]*support.size())/k;
    }
    std::sort(s.sT.begin(),s.sT.end());
  }
} cohort;
