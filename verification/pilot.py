from experiment import *
def run(arg):
 task,seed=arg
 X,y,K,a,v,t,ratio=get(task,seed);j=np.r_[v,t];nv=len(v);k=K[j];n=len(a);N=32 if task=='APS' else 64
 out=[]
 for leaf in ([1,20] if task=='APS' else [1,4,10,20]):
  Q=[];F=[];T=[]
  for ss in np.random.RandomState(seed+710).randint(2**31-1,size=N):
   ix=np.random.RandomState(ss).randint(n,size=n);b=np.bincount(ix,minlength=n)
   def fit(w):return DecisionTreeClassifier(min_samples_leaf=leaf,max_features='sqrt',random_state=ss).fit(X[a],y[a],sample_weight=w)
   T.append(fit(b).predict_proba(X[j])[:,1]);tr=fit(b*np.where(y[a],K[a],1))
   Q.append(tr.predict_proba(X[j])[:,1]);nodes=tr.apply(X[a[ix]]);dest=tr.apply(X[j]);size=tr.tree_.node_count
   F.append(np.bincount(nodes,weights=y[a[ix]],minlength=size)[dest]/np.bincount(nodes,minlength=size)[dest])
  q=np.mean(Q,0);f=np.array(F);m=f.mean(0);u=np.mean(T,0);W=q>=.5-1e-12;D=q>=1/(1+k)-1e-12;S=D&~W
  def tune(z):
   x=z[:nv];vals=np.unique(np.r_[0,x,1.01]);o=np.argsort(x);g=np.where(y[v],K[v],-1)
   return z>=vals[np.argmin(np.r_[0,np.cumsum(g[o])][np.searchsorted(x[o],vals)])]
  neg=sum(S[:nv]&(y[v]==0));miss=sum(S[:nv]*y[v]*K[v])
  def cost(d):return 1000*np.mean(np.where(y[t],K[t]*~d[nv:],d[nv:]))
  g=lambda x:k*x/(1+(k-1)*x)
  J=(g(m)-g(f).mean(0))[:nv].mean();pure=np.mean((f[:,:nv]==0)|(f[:,:nv]==1))
  out.append([task,seed,leaf,pure,J,neg,miss,neg/miss if miss else np.nan,cost(D if miss>neg else W),cost(tune(u)),cost(tune(q)),cost(W),cost(D)])
 return out
if __name__=='__main__':
 jobs=[(t,s) for t in ['APS','German','Sat','Page','Magic'] for s in range(1 if t=='APS' else 3)]
 with mp.Pool(int(os.getenv('WORKERS','3'))) as p:rows=sum(p.map(run,jobs),[])
 z=pd.DataFrame(rows,columns='task seed leaf purity J extra_FP avoided_miss_cost break_even Select TunedT G W D'.split())
 b=pd.read_csv('decision.csv',keep_default_na=False).query('forest=="RF" and trees>=32').pivot(index=['task','seed','leaf'],columns='policy',values='cost1000').reset_index()
 z=z.merge(b,on=['task','seed','leaf'],suffixes=('','_old'))
 assert len(z)==50 and all(np.allclose(z[c],z[c+'_old']) for c in ['W','D','G'])
 z['best_pair']=z[['W','D']].min(axis=1);z['regret']=z.Select-z.best_pair
 z.to_csv('pilot.csv',index=False)
 print(z.groupby('task')[['regret','Select','TunedT','G','T','Iso']].mean(),sum(z.regret<1e-9))
