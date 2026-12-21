// Evaluate a small river game at each visit, keeping one shared regret
// table per betting history. Approximate the betting premium only. The
// checkdown value and blocker mass receive the physical showdown sweep.
void pay115(int node,RCtx& c,const float* vs,const float* pi,
            float* values,Arena& ar) {
  const RiverProg& pg=progs[prog_of[node]];
  const Node& root=G.nd[node];
  const int K=c.Tm,B=c.Bm,Bo=c.Bo,p=c.p;
  const Side& me=*c.me;
  const int n=int(pg.id.size());
  if(n>1024 || K>128 || K%8 || c.To!=K || o.checkdown)
    throw std::runtime_error("bad pay115 subgame");
  // Collapse the opponent's incoming class weights by quantile. The
  // assignment is monotone in showdown rank on this training path.
  float* pre=ar.get(Bo+1);
  float* pdf=ar.get(K);
  std::fill_n(pdf,K,0.f);
  pre[0]=0.f;
  for(int j=0;j<Bo;++j) {
    pre[j+1]=pre[j]+vs[j];
    pdf[c.mapo[j]]+=vs[j];
  }
  const float mass=pre[Bo];
  if(mass<1.e-18f) {
    show_one(c,root.pot,root.added[p],vs,values,ar);
    return;
  }
  // For each hero group use the weighted mean physical showdown cutoff
  // before blockers. Locate it in the opponent's ordered buckets once.
  float *cut=ar.get(K),*frac=ar.get(K),*valid=ar.get(K);
  std::fill_n(cut,K,0.f);
  std::fill_n(valid,K,0.f);
  for(int i=0;i<B;++i) {
    const int k=c.mapm[i];
    cut[k]+=(pre[me.lo[i]]+pre[me.hi[i]])*(.5f*c.wn[i]);
    if(c.wn[i]>0)valid[k]=1.f;
  }
  int index[128];
  int j=0;
  float lower=0.f;
  for(int k=0;k<K;++k) {
    if(!valid[k])cut[k]=(k+.5f)*(mass/K);
    while(j+1<K && lower+pdf[j]<=cut[k])lower+=pdf[j++];
    index[k]=j;
    frac[k]=pdf[j]>0?std::clamp((cut[k]-lower)/pdf[j],0.f,1.f):0.f;
  }
  const float* x[1024];
  float* strategy[1024];
  float* u=ar.get(size_t(K)*n);
  float* tmp=ar.get(K+1);
  x[0]=pdf;
  for(int i=0;i<n;++i) {
    const int id=pg.id[i];
    const Node& nd=G.nd[id];
    float* v=u+size_t(i)*K;
    if(nd.type==NodeType::kDecision) {
      if(pg.msk[i])throw std::runtime_error("pay115 needs open river actions");
      const bool own=nd.player==p;
      const int A=nd.num_children;
      float* s=strategy[i]=ar.get(size_t(K)*A);
      const float* r=(own?c.Rme:c.Rop)+size_t(G.rowoff[id])*K;
      regret_match(r,s,A,K,tmp);
      for(int a=0;a<A;++a) {
        const int child=pg.kids[pg.kid[i]+a];
        if(own)x[child]=x[i];
        else {
          float* reach=ar.get(K);
          x[child]=reach;
          for(int k=0;k<K;++k)reach[k]=x[i][k]*s[a*K+k];
        }
      }
    } else if(nd.type==NodeType::kShowdown) {
      tmp[0]=0.f;
      for(int r=0;r<K;++r)tmp[r+1]=tmp[r]+x[i][r];
      const float stake=nd.added[p]*tmp[K];
      for(int k=0;k<K;++k)
        v[k]=nd.pot*(tmp[index[k]]+frac[k]*x[i][index[k]])-stake;
    } else {
      float total=0.f;
      for(int r=0;r<K;++r)total+=x[i][r];
      const float chips=nd.player==p?-float(nd.added[p]):float(nd.pot-nd.added[p]);
      std::fill_n(v,K,total*chips);
    }
  }
  for(int i=n-1;i>=0;--i) {
    const int id=pg.id[i];
    const Node& nd=G.nd[id];
    if(nd.type!=NodeType::kDecision)continue;
    const bool own=nd.player==p;
    const int A=nd.num_children;
    float* v=u+size_t(i)*K;
    std::fill_n(v,K,0.f);
    for(int a=0;a<A;++a) {
      const float* next=u+size_t(pg.kids[pg.kid[i]+a])*K;
      const float* s=strategy[i]+size_t(a)*K;
      if(own)for(int k=0;k<K;++k)v[k]+=next[k]*s[k];
      else for(int k=0;k<K;++k)v[k]+=next[k];
    }
    if(!own)continue;
    for(int a=0;a<A;++a) {
      const float* next=u+size_t(pg.kids[pg.kid[i]+a])*K;
      float* r=c.Rme+size_t(G.rowoff[id]+a)*K;
#pragma omp simd
      for(int k=0;k<K;++k)
        r[k]=r[k]*(r[k]>0?c.d.dp:c.d.dn)+valid[k]*(next[k]-v[k]);
    }
  }
  // The payoff adjustment at each live strength is in chips, not a
  // counterfactual value. show_one multiplies it by compatible mass.
  const float inv=1.f/mass;
  for(int k=0;k<K;++k)
    tmp[k]=valid[k]*((u[k]-float(root.pot)*cut[k])*inv+float(root.added[p]));
  show_one(c,root.pot,root.added[p],vs,values,ar,tmp);
}
