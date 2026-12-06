import sys,os
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root/'exploration'));sys.path.insert(0,str(root/'verification'))
import experiment as ex,inputs,external,mechanism
import numpy as np,pandas as pd
os.chdir(root/'exploration')
rows=[]
for name,x,y,*_ in list(inputs.data())[:2]+[d for d,m in external.external()]:
 rows.append([name,len(y),x.shape[1],y.sum(),100*y.mean()])
os.chdir(root/'verification')
for name in ['German','Sat','Magic','Page','APS']:
 x,y,k,a,v,t,_=ex.get(name,0);rows.append([name,len(y),x.shape[1],y.sum(),100*y.mean()])
pd.DataFrame(rows,columns=['task','records','features','positive','positive_pct']).to_csv('cohorts.csv',index=False)
print(rows,flush=True)
j=np.r_[v,t];n=len(a);q=[]
for ss in np.random.RandomState(710).randint(2**31-1,size=32):
 ix=np.random.RandomState(ss).randint(n,size=n);b=np.bincount(ix,minlength=n)
 tree=ex.DecisionTreeClassifier(min_samples_leaf=20,max_features='sqrt',random_state=ss).fit(x[a],y[a],sample_weight=b)
 q.append(tree.predict_proba(x[j])[:,1])
u=np.mean(q,0);z=u[:len(v)];c=min(np.unique(np.r_[0,z,1.01]),key=lambda h:np.where(y[v],50*(z<h),z>=h).sum())
d=u[len(v):]>=c;fp=sum(d&(y[t]==0));fn=sum(~d&(y[t]==1));assert 10*fp+500*fn==10550
print(c,fp,fn);pd.DataFrame([[c,fp,fn,10550]],columns=['cutoff','fp','fn','total']).to_csv('tuned_aps.csv',index=False)
