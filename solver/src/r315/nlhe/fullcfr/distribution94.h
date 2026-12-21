// One feature row per physical private hand. All runouts are weighted by
// compatible opposing reach. No learned table is used for these features.
static constexpr int bins94=11;
using Distribution94=std::array<float,7+2*bins94>;

struct EquityHistogram94 {
  double weight=0, sum=0;
  double bins[bins94]{};
  void add(double equity,double mass) {
    if (mass<=0) return;
    weight+=mass;
    sum+=mass*equity;
    const double t=std::clamp(equity,0.,1.)*(bins94-1);
    const int k=std::min(int(t),bins94-2);
    bins[k]+=(1-(t-k))*mass;
    bins[k+1]+=(t-k)*mass;
  }
  void export_to(float* dest) const {
    for(int j=0;j<bins94;++j) dest[j]=float(weight?bins[j]/weight:0.);
  }
};

// At showdown classes are in strength order. Keep a prefix sum for
// each blocker so all tied hands and both private cards are exact.
void river_hist94(int p,int t,EquityHistogram94* hist) const {
  const Grid& cards=grid();
  const float* opp=G.range[1-p];
  struct Mass {
    double all=0, by[52]{};
    void add(int a,int b,double w){all+=w;by[a]+=w;by[b]+=w;}
    double net(int a,int b)const{return all-by[a]-by[b];}
  };
  for(int r=t+1;r<49;++r){
    const auto& board=bcs(t,r);
    const auto& me=board.s[p];
    int front[2][NS],next[2][NS];
    Mass total,lower,upper;
    for(int i=0;i<2;++i){
      int q=i?1-p:p;
      const auto& side=board.s[q];
      std::fill_n(front[i],side.B,-1);
      for(int h:ai.slots[q]){
        int c=side.cls[h];if(c==0xffff)continue;
        next[i][h]=front[i][c];front[i][c]=h;
        if(i)total.add(cards.c1[h],cards.c2[h],opp[h]);
      }
    }
    auto step=[&](Mass& m,int& from,int to){
      while(from<to)for(int h=front[1][from++];h>=0;h=next[1][h])
        m.add(cards.c1[h],cards.c2[h],opp[h]);
    };
    int lo=0,hi=0;
    for(int c=0;c<me.B;++c){
      step(lower,lo,me.lo[c]);step(upper,hi,me.hi[c]);
      for(int h=front[0][c];h>=0;h=next[0][h]){
        int a=cards.c1[h],b=cards.c2[h];
        double mass=total.net(a,b)+opp[h];
        double twice=lower.net(a,b)+upper.net(a,b)+opp[h];
        if(mass<1.e-7*total.all) {
          // The whole legal tail can be lost in the blocker subtraction.
          mass=twice=0.;
          for(int k:ai.slots[1-p]) {
            int z=board.s[1-p].cls[k];
            if(z==0xffff || !disjoint(a,b,cards.c1[k],cards.c2[k]))continue;
            mass+=opp[k];
            twice+=double(opp[k])*((z<me.lo[c])+(z<me.hi[c]));
          }
        }
        if(mass>0)hist[h].add(.5*twice/mass,mass);
      }
    }
  }
}

std::vector<Distribution94> distribution94(double& err) const {
  if(!o.exact_ai || o.groups!=1 || o.dsplit || o.ttie || o.rtie)
    throw std::runtime_error("Distributions require physical all-in payoffs and rank-ordered showdown");
  std::vector<Distribution94> result(2*NS);
  std::vector<EquityHistogram94> runs(2*49*NS);
  const Grid& cards=grid();
#pragma omp parallel for schedule(dynamic,1)
  for(int j=0;j<98;++j)
    river_hist94(j%2,j/2,runs.data()+j*NS);
  for(int p=0;p<2;++p){
    auto base=describe(p);
    std::vector<EquityHistogram94> turns(NS);
    for(int t=0;t<49;++t){
      alignas(64) float r[NS],mass[NS],v[NS];
      std::copy_n(G.range[1-p],NS,r);
      for(int h:G.withc[G.card[t]]) r[h]=0;
      prior_mass(p,r,mass);
      ai.apply(p,t,r,v);
      for(int h:ai.slots[p]){
        if(cards.c1[h]==G.card[t] || cards.c2[h]==G.card[t] || mass[h]<=0)continue;
        turns[h].add((double(v[h])/mass[h]+ai.cost[p])/ai.pot,mass[h]);
      }
    }
    for(int h:ai.slots[p]){
      auto& dest=result[p*NS+h];
      std::copy(base[h].begin(),base[h].end(),dest.begin());
      turns[h].export_to(dest.data()+7);
      EquityHistogram94 combined;
      for(int t=0;t<49;++t){
        const auto& x=runs[(2*t+p)*NS+h];
        for(int i=0;i<bins94;++i)combined.bins[i]+=x.bins[i];
        combined.weight+=x.weight;combined.sum+=x.sum;
      }
      combined.export_to(dest.data()+7+bins94);
      if(combined.weight>1.e-4 && turns[h].weight>1.e-4)
        err=std::max(err,std::abs(combined.sum/combined.weight-turns[h].sum/turns[h].weight));
    }
  }
  return result;
}
void dump94(const std::string& path) const {
  const double beg=now_s();
  double error=0;
  const auto rows=distribution94(error);
  FILE* f=std::fopen(path.c_str(),"wb");
  if(!f || std::fwrite(rows.data(),sizeof(Distribution94),rows.size(),f)!=rows.size() || std::fclose(f))
    throw std::runtime_error("Unable to write hand distributions");
  std::printf("{\"equity94_s\":%.6f,\"max_delta\":%.9g}\n",now_s()-beg,error);
}
