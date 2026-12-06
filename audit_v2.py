import numpy as np,pandas as pd
z=pd.read_csv('verification/diagnostics_pilot.csv')
assert len(z)==50 and z.task.nunique()==5 and not z.duplicated(['task','seed','leaf']).any()
assert np.allclose(np.where(z.extra_FP<z.avoided_miss_cost,z.D,z.W),z.Select)
assert all(np.allclose(z[c],z[c+'_old']) for c in ['W','D','G'])
for c,h in [('Select',48),('purityRule',45),('leafRule',39),('JRule',28)]:
 assert np.isclose(z[c],np.minimum(z.D,z.W)).sum()==h
g=z.groupby('task')[['Select','purityRule','leafRule','JRule','best_pair','G','TunedT']].mean()
assert (g.G<g.Select).sum()==4 and (g.TunedT<g.Select).sum()==3
r=g.sub(g.best_pair,axis=0)
assert np.allclose(r.mean().values[:4],[.66,12.40,7.53,69.91],atol=.005)
assert np.allclose(r.drop('APS').mean().values[:3],[.83,3.33,9.41],atol=.005)
rng=np.random.default_rng(412)
for i in range(10000):
 k=rng.uniform(1,80);f=rng.uniform(size=rng.integers(1,120));m=f.mean()
 g=lambda x:k*x/(1+(k-1)*x)
 q=g(f).mean();e=q*(1-m)/(m*(1-q))
 assert 1-1e-8<=e<=k+1e-8
 assert (q>=1/(1+k))==(m>=1/(1+k*e))
 assert np.isclose(g(m)-q,k*(k-1)/(1+(k-1)*m)**2*np.mean((f-m)**2/(1+(k-1)*f)))
print('Pilot identities, task sensitivity and 10,000 numerical common-cost checks passed.')
