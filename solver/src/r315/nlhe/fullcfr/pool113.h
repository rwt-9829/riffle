// A common river regret table per betting history, shared across runouts.
// State is local to each flop exit. Physical payoffs and blocker calculations
// still use every hand in the sampled runout, including the hands in a tie.
// Each betting history sees two distributions of equity percentiles.
// CDF coordinates put more similar histograms closer to each other.
// A single thread owns all visits to this history on each traversal.
static constexpr int nc=8;
struct Profiles {
  float mean[nc][64]{};
  uint32_t ticks[nc][2]{}, count[nc]{};
  int size=0;
  int choose(float* z) {
    // Keep both prefix chains in registers. Each uses its original order.
    float c0=z[0], c1=z[32];
    for (int j=1;j<32;++j) {
      z[j]=c0+=z[j];
      z[32+j]=c1+=z[32+j];
    }
    int best=0;
    if(c0<=1.e-20f || c1<=1.e-20f) {
      // A zero-reach player has no distribution. Borrow a common table,
      // without moving its centroid.
      for(int i=1;i<size;++i)if(count[i]>count[best])best=i;
      return best;
    }
    float sx=1.f/c0, sy=1.f/c1;
    for (int j=0;j<32;++j) {
      z[j]*=sx; z[32+j]*=sy;
    }
    float nearest=1.e30f;
    for(int i=0;i<size;++i) {
      float distance=0.f;
#pragma omp simd reduction(+:distance)
      for(int j=0;j<64;++j) {
        float diff=z[j]-mean[i][j];
        distance+=diff*diff;
      }
      if(distance<nearest) {nearest=distance; best=i;}
    }
    if(size<nc && nearest>1.e-10f)best=size++;
    float step=1.f/float(++count[best]);
    for(int j=0;j<64;++j)mean[best][j]+=step*(z[j]-mean[best][j]);
    return best;
  }
};
std::vector<Profiles> profiles;


// The distribution stack requires own113=1 and pool113=32 at setup.
static void map_percentiles(const Side& hands,const float* self,const float* opp,
                            float total,uint16_t* ids,const float* reach,float* cdf,
                            const float* weights=nullptr,float* mass=nullptr) {
  auto store=[&](int i,uint16_t bin) {
    ids[i]=bin;
    cdf[bin]+=reach[i];
    if (weights) mass[bin]+=weights[i];
  };
  if (total>1.e-20f) {
    const float scale=.5f/total;
    for (int i=0;i<hands.B;++i) {
      const float v=(opp[hands.lo[i]]+opp[hands.hi[i]])*scale;
      store(i,static_cast<uint16_t>(std::clamp(int(v*32),0,31)));
    }
    return;
  }
  // No opposing reach. Reuse our prefix at the ends of a strength tie.
  const float scale=self[hands.B]>1.e-20f?.5f/self[hands.B]:0.f;
  for (int i=0;i<hands.B;) {
    int end=i+1;
    while(end<hands.B&&hands.lo[end]==hands.lo[i]&&hands.hi[end]==hands.hi[i])++end;
    const float v=(self[i]+self[end])*scale;
    auto bin=static_cast<uint16_t>(std::clamp(int(v*32),0,31));
    while(i<end)store(i++,bin);
  }
}

void shared_river(int node,RCtx& c,const float* vs,const float* pi,
                  const float* weights,float* values,Arena& ar) {
  const int width=o.pool113*o.own113;
  const int p=c.p,q=1-p;
  if(c.noupd || c.mapm || c.mapo || c.Sme)
    throw std::runtime_error("pool113 incompatible training mode");
  c.Tm=c.To=width;
  auto* m=reinterpret_cast<uint16_t*>(ar.get((c.Bm+1)/2));
  auto* n=reinterpret_cast<uint16_t*>(ar.get((c.Bo+1)/2));
  // Interleave the two left-to-right scans. Reuse own for the eventual update weights.
  float* own=ar.get(c.Bm+1);
  float* opp=ar.get(c.Bo+1);
  const int common=std::min(c.Bm,c.Bo);
  float a=0.f,b=0.f;
  own[0]=opp[0]=0.f;
  for(int i=0;i<common;++i) {
    own[i+1]=a+=pi[i];
    opp[i+1]=b+=vs[i];
  }
  for(int i=common;i<c.Bm;++i)own[i+1]=a+=pi[i];
  for(int i=common;i<c.Bo;++i)opp[i+1]=b+=vs[i];
  float cdf[64]{}, sums[32]{};
  map_percentiles(*c.me,own,opp,b,m,pi,cdf+32*p,weights,sums);
  map_percentiles(*c.op,opp,own,a,n,vs,cdf+32*q);
  float* w=own;
  auto& history=profiles[node];
  const int group=history.choose(cdf);
  auto& ticks=history.ticks[group][p];
  c.d=worker_discount(ar,ticks++,o,2);
  c.Rme=RR[p]+size_t(group)*width*G.rows[2][p];
  c.Rop=RR[q]+size_t(group)*width*G.rows[2][q];
#pragma omp simd
  for(int k=0;k<c.Bm;++k)w[k]=sums[m[k]]>1.e-20f?weights[k]/sums[m[k]]:0.f;
  c.mapm=m; c.mapo=n; c.wn=w;
  if (o.pay115) pay115(node,c,vs,pi,values,ar);
  else river_run(progs[prog_of[node]],c,vs,pi,values,ar);
}
