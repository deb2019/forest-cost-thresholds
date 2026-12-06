import numpy as np,pandas as pd
z=pd.read_csv('verification/pilot.csv')
z=z.merge(pd.read_csv("verification/decision.csv").query("forest=='RF' and trees>=32 and policy=='W'")[["task","seed","leaf","validation"]],on=["task","seed","leaf"],validate="one_to_one")
# Validation sums divided by validation size. Normalise within source task by mean absolute gap.
z['gap']=(z.extra_FP-z.avoided_miss_cost)/z.validation
z['weight']=z.gap/z.gap.abs().groupby(z.task).transform('sum')
out=[]
for target,h in z.groupby('task'):
 b=z[z.task!=target]
 for f in ['purity','J','leaf']:
  best=None
  for s in [-1,1]:
   x=s*b[f];u=np.unique(x);thresholds=np.r_[-np.inf,(u[:-1]+u[1:])/2,np.inf]
   for t in thresholds:
    val=b.weight[x>t].sum()
    if best is None or val<best[0]-1e-12:best=val,s,t
  val,s,t=best
  z.loc[h.index,f+'Rule']=np.where(s*h[f]>t,h.D,h.W)
  out.append((target,f,s,t,val))
pd.DataFrame(out,columns=['target','feature','direction','threshold','objective_sum']).to_csv('verification/rules.csv',index=False)
cols=['W','D','leafRule','purityRule','JRule','Select','T','TunedT','G','Iso','best_pair']
g=z.groupby('task')[cols].mean()
print(g.round(2).to_string())
rows=[]
for c in cols:
 r=z[c]-z.best_pair
 rows.append([c,sum(r<=1e-9),r.groupby(z.task).mean().mean(),sum(g[c]<g.Select-1e-9)])
print(rows)
pd.DataFrame(rows,columns=['rule','at_or_below_pair','macro_excess','tasks_below_Select']).to_csv('verification/comparison.csv',index=False)
z.to_csv('verification/diagnostics_pilot.csv',index=False)
g.to_csv('verification/task_means.csv')
