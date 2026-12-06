from experiment import *
def g(x,k):return k*x/(1+(k-1)*x)
def phase(seed):
 X,Y,K,a,v,t,ratio=get('APS',0)
 N=102;n=len(a);q=[];f=[];rows=[]
 for i,ss in enumerate(np.random.RandomState(710+seed).randint(2**31-1,size=N),1):
  idx=np.random.RandomState(ss).randint(n,size=n);bag=np.bincount(idx,minlength=n)
  tree=DecisionTreeClassifier(min_samples_leaf=20,max_features='sqrt',random_state=ss).fit(X[a],Y[a],sample_weight=bag*np.where(Y[a],50.,1.))
  q.append(tree.predict_proba(X[t])[:,1]);nodes=tree.apply(X[a[idx]]);test=tree.apply(X[t]);size=tree.tree_.node_count
  f.append(np.bincount(nodes,weights=Y[a[idx]],minlength=size)[test]/np.bincount(nodes,minlength=size)[test])
  if i not in [8,16,24,32,40,48,49,50,51,52,56,64,80,96,100,101,102]:continue
  Q=np.mean(q,0);m=np.mean(f,0);k=50.;c=1/51;h=i//51;u=(i%51)/51
  lower=(h+g(u,k))/i;upper=.5;eps=1e-10
  for prec in [-1,2]:
   z=Q if prec<0 else np.round(Q,prec);e=0 if prec<0 else .005
   pos=z-e>upper+eps;neg=z+e<lower-eps;loose=z+e<c-eps
   assert not np.any((pos&(m<c-eps))|(neg&(m>c+eps)))
   # direct inversion and closed form agree away from numerical boundary
   S=np.minimum(1,z+e)*i;j=np.floor(S);bound=(j+inv(S-j,k))/i
   assert np.all(((bound<c)==(z+e<lower))|(abs(bound-c)<1e-9))
   rows.append([seed,i,prec,lower,upper,100*np.mean(~(pos|loose)),100*np.mean(~(pos|neg)),100*np.mean(neg&~loose)])
 return rows
if __name__=='__main__':
 with mp.Pool(int(os.getenv('WORKERS','3'))) as pool:r=pool.map(phase,range(5))
 pd.DataFrame(sum(r,[]),columns='seed trees precision lower upper loose finite gain_pp'.split()).to_csv('phase.csv',index=False)
