from experiment import *
def run(arg):
 task,seed=arg
 X,y,K,a,v,t,ratio=get(task,0 if task=="APS" else seed);N=32 if task=='APS' else 64;n=len(a);F=[];Q=[]
 for ss in np.random.RandomState(seed+710).randint(2**31-1,size=N):
  ix=np.random.RandomState(ss).randint(n,size=n);bag=np.bincount(ix,minlength=n)
  tr=DecisionTreeClassifier(min_samples_leaf=20,max_features='sqrt',random_state=ss).fit(X[a],y[a],sample_weight=bag*np.where(y[a],K[a],1.))
  Q.append(tr.predict_proba(X[t])[:,1]);node=tr.apply(X[a[ix]]);dest=tr.apply(X[t]);size=tr.tree_.node_count
  F.append(np.bincount(node,weights=y[a[ix]],minlength=size)[dest]/np.bincount(node,minlength=size)[dest])
 q=np.array(Q);m=np.mean(F,axis=0);z=q.mean(0);k=K[t];c=1/(1+k);Y=y[t];L,U=(ratio,ratio) if ratio else (1,9);rows=[]
 def loss(d):return np.where(Y,k*(~d),d).astype(float)
 D=z>=c-1e-12;R=m>=c-1e-12;actual=loss(R)-loss(D)
 for prec in [-1,2]:
  def lim(x):
   if prec<0:return x,x
   j=np.round(x,2);return np.maximum(j-.005,0),np.minimum(j+.005,1)
  l,h=lim(z);u,w=lim(q)
  def finite(pure,b):
   s=np.clip(N*l-pure,0,b);r=np.clip(N*h-pure,0,b);f=np.floor(r)
   return (pure+b*inv(s/np.maximum(b,1),U))/N,(pure+f+inv(r-f,L))/N
  for method,(lo,hi) in dict(Simple=(inv(l,U),h),Finite=finite(0,N),Counts=finite((q==1).sum(0),((q>0)&(q<1)).sum(0)),Trees=(inv(u,U).mean(0),inv(w,L).mean(0)),Direct=lim(m)).items():
   # logged D known. R cannot alert outside D since m<=Q. Conservative equality handling.
   pos=(lo>c+1e-10)&D;neg=(hi<c-1e-10)|~D
   assert not np.any((pos&~R)|(neg&R))
   amb=~(pos|neg);base=loss(pos)-loss(D);alt=loss(~neg)-loss(D)
   low=np.minimum(base,alt);high=np.maximum(base,alt)
   assert np.all(low<=actual) and np.all(actual<=high)
   rows.append([task,seed,prec,method,len(t),sum(amb),sum(amb&Y.astype(bool)),1000*low.mean(),1000*actual.mean(),1000*high.mean()])
 return rows
if __name__=='__main__':
 jobs=[(task,s) for task in ['APS','German','Sat','Page','Magic'] for s in range(5 if task=='APS' else 3)]
 with mp.Pool(int(os.getenv('WORKERS','4'))) as pool:rows=sum(pool.map(run,jobs),[])
 pd.DataFrame(rows,columns='task seed precision method n ambiguous ambiguous_positive lower actual upper'.split()).to_csv('loss.csv',index=False)
