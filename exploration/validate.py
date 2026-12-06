import numpy as np,pandas as pd
from itertools import product
from scipy.stats import t
from pathlib import Path
from mechanism import tilt
# Grid extremal check. For fixed common weight and integer grid mass, both
# endpoints are attainable whenever the equal allocation lies on the grid.
checks=0
for B in range(2,6):
 grid=np.array(list(product(range(9),repeat=B)))
 for l,u in [(1,9),(5,5),(2,7)]:
  x=grid/8;mass=grid.sum(1);low=tilt(x,1/u).mean(1);high=tilt(x,1/l).mean(1)
  for h in np.unique(mass):
   q=h/8;lo=tilt(q/B,1/u);hi=(int(q)+tilt(q-int(q),1/l))/B;ix=mass==h
   assert low[ix].min()>=lo-1e-12 and abs(high[ix].max()-hi)<1e-12
   if h%B==0:assert abs(low[ix].min()-lo)<1e-12
   checks+=1
print('Grid checks',checks)
def read(f):return pd.concat([pd.read_csv(prefix+f+'.csv') for prefix in ['','external_']],ignore_index=True)
s=read('policies');d=read('diagnostics');g=['task','mode','leaf'];key=g+['seed']
assert len(d)==390 and len(s)==4080 and not d.duplicated(key).any()
s['loss']=s.regret.fillna(s.cost)*1000
x=s.pivot(index=key,columns='method',values='loss');a=d.set_index(key).reindex(x.index)
assert np.allclose(x.D-x.W,1000*(a.yes_ex+a.no_ex))
assert (a.count_amb<=a.ambiguous+1e-12).all() and (a.count_width<=a.width+1e-10).all()
assert (a.BR==0).all()
out=[]
for k,z in x.groupby(level=g):
 for left,right in [('D','W'),('D','R'),('R','T'),('R','H'),('R','W'),('R','G'),('H','T'),('Select','W'),('Robust','W'),('Three','W')]:
  v=(z[left]-z[right]).dropna()
  if not len(v):continue
  half=t.ppf(.975,len(v)-1)*v.sem() if k[0] in ['Original','Nonlinear'] else np.nan
  out.append([*k,left,right,len(v),v.mean(),v.mean()-half,v.mean()+half,(v< -1e-9).sum(),(abs(v)<=1e-9).sum(),(v>1e-9).sum()])
pd.DataFrame(out,columns=g+'left right n mean low high wins ties losses'.split()).to_csv('paired.csv',index=False)
x.groupby(level=g).mean().to_csv('means.csv');a.groupby(level=g).mean().to_csv('mechanisms.csv')
print('All archived comparisons checked. Simulated values are expected regret, measured values are realised scenario cost per 1000.')
