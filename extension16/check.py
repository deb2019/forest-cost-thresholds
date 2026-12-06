"""Verify the 16-task extension without any raw data."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
book = pd.read_excel(root/'Forest_16_Task_Results.xlsx', sheet_name=None)
tasks = pd.read_csv(root/'tasks.csv')
s = pd.read_csv(root/'splits.csv')
def same(a,b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, atol=1e-8, rtol=1e-9)
same(tasks,book['Data'])
same(s,book['All 96 tests'])
assert len(tasks)==16 and len(s)==96 and tasks.ID.is_unique
assert list(tasks[['Used','Positive','Removed']].sum())==[64562,8282,419]
assert (tasks.Input-tasks.Removed==tasks.Used).all()
np.testing.assert_allclose(s.delta,s.D-s.W)
np.testing.assert_allclose(s.Select,np.where(s.choice=='W',s.W,s.D))
np.testing.assert_allclose(s.regret,s.Select-np.minimum(s.W,s.D),atol=1e-9)
effects=[]
policies=[]
for r in tasks.itertuples():
    v=s[s.task==r.ID]
    assert set(zip(v.seed,v.leaf))=={(i,j) for i in [101,202,303] for j in [1,20]}
    assert (v.n==r.Used).all() and (v.removed==r.Removed).all()
    m=v.groupby('leaf').mean(numeric_only=True)
    effects.append([r.Task,*m[['W','D','delta']].values.flatten()])
    policies.append([r.Task,int((v.regret==0).sum()),*v[['Select','G','TunedT','regret']].mean()])
a=pd.DataFrame(effects,columns=book['Leaf effects'].columns)
b=pd.DataFrame(policies,columns=book['Policy comparison'].columns)
same(a,book['Leaf effects'])
same(b,book['Policy comparison'])
assert ((a.Delta1<0)&(a.Delta20>0)).sum()==14
assert b.Hits.sum()==87 and (b.G<b.Select).sum()==12
assert round((b.Select-b.G)[tasks.ID!='D058'].mean(),2)==4.83
for label,ids in [('First ten',tasks.ID[:10]),('Next six',tasks.ID[10:]),('All',tasks.ID)]:
    v=s[s.task.isin(ids)]
    print(label,(v.regret==0).sum(),v[['W','D','Select','G','TunedT']].mean().round(2).to_dict())
print('Workbook and split checks passed.')
