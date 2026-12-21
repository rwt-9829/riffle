// Literal river coresets. Preserve the grouped sampler's two strata.
// Each merged unit is a sum of physical cards, never a single card.
float support_price[49][2]{};
void select_river() {
  if(o.river_core<=0 || o.river_core>48 || int(o.kr)!=o.kr || int(o.kf)!=o.kf || o.kr<1 || o.kf<1 ||
      o.lock>=0 || o.avg_river || o.eval_every>=0 || !o.exact_ai || !turn_slots[0].n ||
      !o.river75 || !o.rmerge || o.dsplit || o.siso || o.ttie || o.rtie || !o.factor_ai ||
      (o.turn_blocks.empty() && !o.pace_s))
    throw std::runtime_error("river_core needs an ordinary grouped sampled flop-only training run");
  const auto begin=now_s();
  int before=0,after=0;
  double max_delta=0;
  const int width=G.nlive[0]+G.nlive[1],dim=3*width;
  double total[2]{};
  for(int p=0;p<2;++p)for(int h:ai.slots[p])total[p]+=G.range[p][h];
  for(int t=0;t<49;++t) {
    if(o.cohort==4 && !cohort.copies[t])continue;
    const int nc=int(rcls[t].size()), nf=int(single[t].size());
    std::vector<std::vector<float>> x(nc+nf,std::vector<float>(dim));
    int unit[49]{};
    for(int j=0;j<nc;++j)for(int r:rcls[t][j].krs)unit[r]=j;
    for(int j=0;j<nf;++j)unit[single[t][j]]=nc+j;
    // Showdown order comes from the existing solver. Keep exact blocker
    // counts in this feature pass, including ties and the identical hand.
    struct Mass {
      double all=0,by[52]{};
      void add(int a,int b,double v){all+=v;by[a]+=v;by[b]+=v;}
      double net(int a,int b) const{return all-by[a]-by[b];}
    };
    for(int p=0;p<2;++p) {
      const int q=1-p,base=p*G.nlive[0];
      const auto* opp=G.range[q];
      int position[NS]{};
      float weights[NS]{};
      for(int i=0;i<G.nlive[p];++i) {
        const int h=ai.slots[p][i];
        position[h]=i+base;
        weights[h]=std::sqrt(G.range[p][h]/total[p])/total[q];
      }
      for(int r=0;r<49;++r) {
        if(r==t)continue;
        const auto& board=bcs(t,r);
        const Side& me=board.s[p];
        int first[2][NS],next[2][NS];
        Mass all,lower,upper;
        for(int i=0;i<2;++i) {
          const auto& side=board.s[p^i];
          std::fill_n(first[i],side.B,-1);
          for(int h:ai.slots[p^i]) {
            const int c=side.cls[h];
            if(c==0xffff)continue;
            next[i][h]=first[i][c];first[i][c]=h;
            if(i)all.add(g.c1[h],g.c2[h],opp[h]);
          }
        }
        auto step=[&](Mass& m,int& from,int to){
          while(from<to)for(int h=first[1][from++];h>=0;h=next[1][h])
            m.add(g.c1[h],g.c2[h],opp[h]);
        };
        int lo=0,hi=0;
        auto& v=x[unit[r]];
        for(int c=0;c<me.B;++c) {
          step(lower,lo,me.lo[c]);step(upper,hi,me.hi[c]);
          for(int h=first[0][c];h>=0;h=next[0][h]) {
            const int a=g.c1[h],b=g.c2[h],j=position[h];
            const double mass=all.net(a,b)+opp[h];
            const double win=.5*(lower.net(a,b)+upper.net(a,b)+opp[h]);
            v[j]+=float(weights[h]*(win-.5*mass));
            v[j+width]+=float(weights[h]*.5*mass);
            v[j+2*width]+=float(weights[h]*std::abs(win-.5*mass));
          }
        }
      }
      // Cross-check the new features against the exact all-in evaluator.
      float live[NS],mass[NS],ev[NS];
      std::copy_n(opp,NS,live);
      for(int h:G.withc[G.card[t]])live[h]=0;
      fold_grid(live,1,mass,G.nlive[q]);
      ai.apply(p,t,live,ev);
      for(int h:ai.slots[p]) {
        if(g.c1[h]==G.card[t] || g.c2[h]==G.card[t] || mass[h]<1.e-5 || weights[h]<=0)continue;
        double wins=0,both=0;
        for(const auto& y:x) {
          int j=position[h];
          wins+=y[j]+y[j+width];
          both+=2*y[j+width];
        }
        double want=(ev[h]+double(ai.cost[p])*mass[h])/ai.pot;
        max_delta=std::max({max_delta,std::abs(wins/(44*weights[h])-want)/mass[h],
                          std::abs(both/(44*weights[h])-mass[h])/mass[h]});
      }
    }
    // Choose k distinct unit feature vectors closest in mean to the
    // full stratum. Seed greedily, then improve by two exchange sweeps.
    auto choose=[&](int col,int start,int per,auto& units,auto& pi,auto& cr) {
      const int n=int(units.size()),k=std::min(n,per*o.river_core);
      before+=n;after+=k;
      support_price[t][col]=1;
      if(n==k)return;
      std::vector<double> err(dim);
      std::vector<int> which(k,-1);
      std::vector<bool> used(n,false);
      for(int j=0;j<n;++j)for(int h=0;h<dim;++h)err[h]-=double(k)*x[start+j][h]/n;
      for(int it=0;it<3;++it)for(int& old:which) {
        if(old>=0) {
          used[old]=false;
          for(int h=0;h<dim;++h)err[h]-=x[start+old][h];
        }
        double best=1.e100;
        for(int j=0;j<n;++j)if(!used[j]) {
          double d=0;
          for(int h=0;h<dim;++h){double a=err[h]+x[start+j][h];d+=a*a;}
          if(d<best){best=d;old=j;}
        }
        used[old]=true;
        for(int h=0;h<dim;++h)err[h]+=x[start+old][h];
      }
      int dest=0;
      for(int j=0;j<n;++j)if(used[j]) {
        if(j!=dest)units[dest]=std::move(units[j]);
        cr[dest++]=cr[j];
      }
      units.resize(k);cr.resize(k);pi.assign(k,float(per)/k);
      support_price[t][col]=float(n)/k;
    };
    choose(0,0,int(o.kr),rcls[t],piC[t],crC[t]);
    choose(1,nc,int(o.kf),single[t],piR[t],crR[t]);
  }
  if(max_delta>2.e-5)throw std::runtime_error("river coreset feature mismatch");
  std::printf("{\"river_core\":{\"passes\":%d,\"units\":%d,\"selected\":%d,\"error\":%.9g,\"setup_s\":%.6f}}\n",
              o.river_core,before,after,max_delta,now_s()-begin);
}
