import numpy as np,pandas as pd,zipfile,urllib.request,pathlib,subprocess,os,multiprocessing as mp
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from scipy.special import logit,expit
from scipy.optimize import brentq
urls={421:'aps+failure+at+scania+trucks',144:'statlog+german+credit+data',146:'statlog+landsat+satellite',159:'magic+gamma+telescope',78:'page+blocks+classification'}
def archive(i):
 f=pathlib.Path(str(i)+'.zip')
 if not f.exists():urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/%d/%s.zip'%(i,urls[i]),f)
 return zipfile.ZipFile(f)
def get(task,seed):
 fixed=None
 if task=='APS':
  z=archive(421)
  x,y=[pd.read_csv(z.open('aps_failure_'+s+'_set.csv'),skiprows=20,na_values='na') for s in ['training','test']]
  fixed=len(x);df=pd.concat([x,y]);X=df.iloc[:,1:].values;Y=df.iloc[:,0].values=='pos';ratio=50
 elif task=='German':
  a=np.loadtxt(archive(144).open('german.data-numeric'));X=a[:,:-1];Y=a[:,-1]==2;ratio=5
 elif task=='Sat':
  z=archive(146);a,b=[np.loadtxt(z.open('sat.'+s)) for s in ['trn','tst']];fixed=len(a);a=np.vstack([a,b]);X=a[:,:-1];Y=a[:,-1]==4;ratio=0
 elif task=='Page':
  import io
  a=np.loadtxt(io.BytesIO(subprocess.check_output(['gzip','-dc'],input=archive(78).read('page-blocks.data.Z'))));X=a[:,:-1];Y=a[:,-1]!=1;ratio=0
 elif task=='Magic':
  a=pd.read_csv(archive(159).open('magic04.data'),header=None);X=a.iloc[:,:-1].values;Y=a.iloc[:,-1].values=='h';ratio=0
 else:
  ir=int(task[3:]);rng=np.random.default_rng(89000+seed);X=rng.normal(size=(6000,6));h=1.7*X[:,0]+1.4*X[:,1]*X[:,2]+np.sin(2*X[:,3]);p=expit(h+brentq(lambda b:expit(h+b).mean()-1/(1+ir),-40,40));Y=rng.random(len(X))<p;ratio=0
 ix=np.arange(len(Y))
 if fixed:u,t=ix[:fixed],ix[fixed:]
 else:u,t=train_test_split(ix,test_size=.2,stratify=Y,random_state=seed)
 a,v=train_test_split(u,test_size=.2 if fixed else .25,stratify=Y[u],random_state=seed+100)
 if task=='APS':X=SimpleImputer(strategy='median').fit(X[a]).transform(X)
 l,h=np.quantile(X[a,0],[.05,.95]);K=np.full(len(Y),float(ratio)) if ratio else 1+8*np.clip((X[:,0]-l)/(h-l),0,1)
 return X,Y.astype(int),K,a,v,t,ratio
def inv(x,k):return x/(k-(k-1)*x)
def audit(q,m,k,L,U):
 N,n=q.shape;Q=q.mean(0);threshold=1/(1+k);target=m>=threshold-1e-12
 ones=(q==1).sum(0);mixed=((q>0)&(q<1)).sum(0);rows=[]
 def record(code,prec,lo,hi):
  assert np.all(lo<=m+1e-10) and np.all(hi>=m-1e-10)
  # With floating point data, keep near-boundary actions unresolved on both sides.
  pos=lo>threshold+1e-10;neg=hi<threshold-1e-10;amb=~(pos|neg)
  err=np.sum((pos&~target)|(neg&target));assert err==0
  rows.append([prec,code,n,amb.sum(),err,np.mean(hi-lo)])
 for prec in [-1,3,2,1]:
  def interval(x):
   if prec<0:return x,x
   y=np.round(x,prec);e=.5*10**(-prec);return np.maximum(0,y-e),np.minimum(1,y+e)
  l,h=interval(Q)
  record('Jensen',prec,inv(l,U),h)
  def finite(z,b):
   s=np.clip(N*l-z,0,b);r=np.clip(N*h-z,0,b);j=np.floor(r)
   return (z+b*inv(s/np.maximum(b,1),U))/N,(z+j+inv(r-j,L))/N
  record('Finite',prec,*finite(0,N));record('Counts',prec,*finite(ones,mixed))
  record('Direct',prec,*interval(m))
  x,y=interval(q);record('TreeScores',prec,inv(x,U).mean(0),inv(y,L).mean(0))
 return rows
def job(arg):
 task,seed,leaf,kind=arg
 X,y,K,a,v,t,ratio=get(task,seed);j=np.r_[v,t];nv=len(v);k=K[j];y0=y[t];n=len(a);w=np.where(y[a],K[a],1.);N=32 if task=='APS' else 64
 F=[];Q=[];T=[]
 for ss in np.random.RandomState(seed+710).randint(2**31-1,size=N):
  rng=np.random.RandomState(ss);idx=rng.randint(n,size=n);bag=np.bincount(idx,minlength=n)
  def fit(weights):
   tree=(ExtraTreeClassifier if kind=='ET' else DecisionTreeClassifier)(min_samples_leaf=leaf,max_features='sqrt',random_state=ss)
   return tree.fit(X[a],y[a],sample_weight=weights)
  T.append(fit(bag).predict_proba(X[j])[:,1])
  if kind=='WB':
   idx=rng.choice(n,size=n,p=w/w.sum());bag=np.bincount(idx,minlength=n);tree=fit(bag)
  else:tree=fit(bag*w)
  q=tree.predict_proba(X[j])[:,1];Q.append(q)
  tr=tree.apply(X[a[idx]]);te=tree.apply(X[j]);count=np.bincount(tr,minlength=tree.tree_.node_count)[te]
  f=np.bincount(tr,weights=y[a[idx]],minlength=tree.tree_.node_count)[te]/count;F.append(f)
  if kind=='WB':assert np.allclose(q,f)
 out=[];stats=[]
 for size in [16,N]:
  key=[task,seed,leaf,kind,size];q=np.array(Q[:size]);m=np.mean(F[:size],0);z=q.mean(0);b=np.mean(T[:size],0);cut=1/(1+k)
  L,U=(1,1) if kind=='WB' else ((ratio,ratio) if ratio else (1,9))
  out.extend([key+r for r in audit(q[:,nv:],m[nv:],k[nv:],L,U)])
  def cal(x,extra=False):
   h=logit(np.clip(x,1e-8,1-1e-8));Z=np.c_[h,np.log(k)] if extra else h[:,None]
   return LogisticRegression(max_iter=1000).fit(Z[:nv],y[v]).predict_proba(Z)[:,1]
  iso=IsotonicRegression(out_of_bounds='clip').fit(z[:nv],y[v]).predict(z)
  vals=np.unique(np.r_[0,z[:nv],1.01]);o=np.argsort(z[:nv]);gain=np.where(y[v],K[v],-1)
  g=vals[np.argmin(np.r_[0,np.cumsum(gain[o])][np.searchsorted(z[:nv][o],vals)])]
  policies={'W':z>=.5-1e-12,'D':z>=cut-1e-12,'R':m>=cut-1e-12,'T':b>=cut-1e-12,'G':z>=g,'H':cal(z,True)>=cut,'Iso':iso>=cut,'C':cal(b)>=cut,'None':np.zeros(len(z),bool),'All':np.ones(len(z),bool)}
  for name,d in policies.items():
   A=d[nv:];fp=sum(A&(y0==0));fn=sum(~A&(y0==1));cost=fp+sum(K[t][~A&(y0==1)])
   stats.append(key+[name,len(a),len(v),len(t),sum(y0),fp,fn,A.mean(),1000*cost/len(t)])
 return out,stats
if __name__=='__main__':
 for i in urls:archive(i)
 jobs=[(task,s,l,k) for task in ['APS','German','Sat','Magic','Page','Sim10','Sim50','Sim100'] for s in range(1 if task=='APS' else 5 if task.startswith('Sim') else 3) for l in ([1,20] if task=='APS' else [1,4,10,20]) for k in (['RF','ET'] if task.startswith('Sim') else ['RF','ET','WB'])]
 key='task seed leaf forest trees '.split()
 with mp.Pool(int(os.getenv('WORKERS','3'))) as pool:
  A=[];B=[]
  for i,(a,b) in enumerate(pool.imap_unordered(job,jobs),1):
   A.extend(a);B.extend(b)
   if i%10==0 or i==len(jobs):
    print(i,len(jobs),flush=True)
    for f,rows,cols in [('coverage',A,'precision method n unresolved errors width'),('decision',B,'policy train validation test positives fp fn alert_rate cost1000')]:
     pd.DataFrame(rows,columns=key+cols.split()).sort_values(key+cols.split()[:1]).to_csv(f+'.csv',index=False)
