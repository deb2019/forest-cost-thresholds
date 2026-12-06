from inputs import *
import multiprocessing as mp,os
def heating(seed,kind):
 g=np.random.default_rng((40000 if kind=='Original' else 62000)+seed);n=12000
 I=g.uniform(1,9,n);R=g.uniform(.5,2,n);T=g.uniform(15,40,n);P=I**2*R;h=(T+.55*P-65)/10
 if kind!='Original':h=2*np.sin(I*1.4)+1.2*(T>31)+2.3*(R>1.5)*(I<5)+.008*P
 p=expit(h+brentq(lambda b:expit(h+b).mean()-1/51,-30,30));y=g.binomial(1,p)
 return kind,np.c_[I,R,T,P],y,P,None,p
def tilt(x,k):return k*x/(1+(k-1)*x)
def job(arg):
 ds,seed,leaf,mode=arg
 name,X,y,s,G,p=heating(seed,ds) if isinstance(ds,str) else ds
 if p is not None:a,v,t=np.split(np.arange(len(y)),[7200,9600])
 else:
  def split(ix,f):
   if G is None:return train_test_split(ix,test_size=f,random_state=seed,stratify=y[ix])
   i,j=next(GroupShuffleSplit(1,test_size=f,random_state=seed).split(ix,groups=G[ix]));return ix[i],ix[j]
  z,t=split(np.arange(len(y)),.2);a,v=split(z,.25)
 l,h=np.quantile(s[a],[.05,.95]);r=np.clip((s-l)/(h-l),0,1);K={'aligned':1+8*r,'constant':np.full(len(r),5.),'reverse':9-8*r}[mode]
 z=StandardScaler().fit(X[a]).transform(X);j=np.r_[v,t];nv=len(v);k=K[j];cut=1/(1+k)
 def fit(w):return RandomForestClassifier(80,leaf,seed).fit(z[a],y[a],sample_weight=w/w.mean())
 base=fit(np.ones(len(a))).predict_proba(z[j])[:,1];forest=fit(np.where(y[a],K[a],1.))
 raw=forest.predict_proba(z[j])[:,1];freq=[];weighted=[]
 for tree,ss in zip(forest.trees,forest.seeds):
  boot=np.random.RandomState(ss).randint(len(a),size=len(a),dtype=np.int32);ix=a[boot];node=tree.apply(z[ix]);dest=tree.apply(z[j]);n=tree.tree_.node_count
  def count(w):return np.bincount(node,weights=w,minlength=n)[dest]
  pos=count(y[ix]);neg=count(1-y[ix]);wp=count(y[ix]*K[ix]);freq.append(pos/(pos+neg));weighted.append(wp/(wp+neg))
 F=np.array(freq);m=F.mean(0);Q=np.mean(weighted,0);assert np.allclose(raw,Q,atol=1e-11)
 V=tilt(F,k).mean(0);B=tilt(m,k);J=B-V;M=Q-V
 exact=(k*(k-1)/(1+(k-1)*m)**2)*np.mean((F-m)**2/(1+(k-1)*F),axis=0)
 assert np.max(abs(J-exact))<1e-12 and J.min()>-1e-12
 if mode=='constant':assert np.max(abs(M))<1e-12
 def log(x):return logit(np.clip(x,1e-8,1-1e-8))
 def cal(*x):
  Z=np.column_stack(x);return LogisticRegression(max_iter=1000).fit(Z[:nv],y[v]).predict_proba(Z)[:,1]
 vals=np.unique(np.r_[0,raw[:nv],1.01]);c=vals[np.argmin([np.where(y[v],K[v]*(raw[:nv]<b),raw[:nv]>=b).sum() for b in vals])]
 D={'T':base>=cut,'W':raw>=.5,'D':raw>=cut,'R':m>=cut,'V':V>=.5,'G':raw>=c,'C':cal(log(base))>=cut,'H':cal(log(raw),np.log(k))>=cut,'RC':cal(log(m))>=cut,'B':B>=.5}
 if name in ['Credit','Spam']:
  # pre-specified choices on validation only. Freeze all actions before revaluation.
  def loss(m,scale):
   return np.mean(np.where(y[v],(1+scale*(K[v]-1))*(~D[m][:nv]),D[m][:nv]))
  best=min(['W','D'],key=lambda m:loss(m,1))
  safe='D' if max(loss('D',u)-loss('W',u) for u in [.5,1])<0 else 'W'
  tri=min(['W','D','R'],key=lambda m:loss(m,1))
  D.update(Select=D[best],Robust=D[safe],Three=D[tri])
 # B and R agree mathematically. Machine ties are reported, not silently changed.
 mask=slice(nv,None);y0=y[t];kt=K[t];rows=[]
 for method,d in D.items():
  A=d[mask];cost=np.where(y0,kt*(~A),A);reg=np.nan if p is None else np.mean(abs((1+kt)*p[t]-1)*(A!=(p[t]>=1/(1+kt))))
  rows.append([name,mode,seed,leaf,method,cost.mean(),reg,A.mean(),A[y0==1].mean(),A[y0==0].mean()])
 def diff(x,y):return np.mean(D[x][mask]!=D[y][mask])
 added=(D['D']&~D['W'])[mask];sel=added
 diag=[name,mode,seed,leaf,np.mean((F[:,mask]==0)|(F[:,mask]==1)),np.max(abs(Q[mask]-m[mask])),np.mean(J[mask]),np.mean(abs(M[mask])),np.mean(J[mask][sel]) if sel.any() else np.nan,np.mean(abs(M[mask][sel])) if sel.any() else np.nan,diff('R','T'),diff('D','R'),diff('W','V'),diff('V','R'),diff('B','R'),np.mean(added),np.mean((D['D']&~D['W']&D['R'])[mask])]
 # Partial identification using the mean alone or with counts of pure votes.
 # Continuous relaxation, no assumption of integer-realizable fitted leaves.
 lo,hi=(5.,5.) if mode=='constant' else (1.,9.)
 def bounds(total,n,ones):
  mass=np.clip(total-ones,0,n);h=np.floor(mass);frac=mass-h
  return ((ones+n*tilt(mass/np.maximum(1,n),1/hi))/80,(ones+h+tilt(frac,1/lo))/80)
 lower,upper=bounds(Q*80,80,0)
 pl,pu=bounds(Q*80,((F>0)&(F<1)).sum(0),(F==1).sum(0))
 eps=1e-10
 assert np.all(lower<=pl+eps) and np.all(pu<=upper+eps) and np.all(pl<=m+eps) and np.all(m<=pu+eps)
 def ambiguous(l,u):return ((l<cut-eps)&(u>=cut-eps))[mask]
 amb=ambiguous(lower,upper);pa=ambiguous(pl,pu)
 # Extra alerts grouped by whether the reference recount agrees.
 change=np.where(y0,-kt,1);ex=change if p is None else 1-(1+kt)*p[t]
 yes=added&D['R'][mask];no=added&~D['R'][mask]
 diag.extend([amb.mean(),pa.mean(),np.mean(upper[mask]-lower[mask]),np.mean(pu[mask]-pl[mask]),np.mean(amb&(~pa)),np.mean(yes*ex),np.mean(no*ex),np.mean(yes*change),np.mean(no*change),np.mean((D['W']&~D['R'])[mask]),np.mean((abs(lower-cut)<=eps)[mask]|(abs(upper-cut)<=eps)[mask]),np.mean((abs(pl-cut)<=eps)[mask]|(abs(pu-cut)<=eps)[mask])])
 return rows,diag
if __name__=='__main__':
 real=list(data())[:2]
 jobs=[(ds,i,l,mode) for ds,mode,n in [('Original','aligned',30),('Nonlinear','aligned',20),('Nonlinear','constant',20),('Nonlinear','reverse',20)]+[(x,'aligned',10) for x in real] for i in range(n) for l in (1,4,20)]
 with mp.Pool(int(os.getenv('WORKERS','3'))) as pool:
  res=[]
  for q in pool.imap_unordered(job,jobs,chunksize=1):
   res.append(q)
   if len(res)%10==0:
    print(len(res),flush=True)
    pd.DataFrame([x for a,b in res for x in a],columns='task mode seed leaf method cost regret alerts recall fpr'.split()).sort_values(['task','mode','seed','leaf','method']).to_csv('policies.csv',index=False)
    pd.DataFrame([b for a,b in res],columns='task mode seed leaf pure max_vote_effect J absM added_J added_absM RT DR WV VR BR added added_R ambiguous count_amb width count_width resolved yes_ex no_ex yes_obs no_obs W_not_R boundary count_boundary'.split()).sort_values(['task','mode','seed','leaf']).to_csv('diagnostics.csv',index=False)
