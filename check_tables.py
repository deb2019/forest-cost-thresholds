"""Read numeric cells from a table snapshot or optional Word manuscript and compare with regenerated CSV files."""
import zipfile,re,xml.etree.ElementTree as ET
import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import t
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
import json,sys
if len(sys.argv)>1:
    root=ET.fromstring(zipfile.ZipFile(sys.argv[1]).read('word/document.xml'))
    tables=[[[ ''.join(x.text or '' for x in c.findall('.//w:t',ns)) for c in r.findall('w:tc',ns)] for r in tab.findall('w:tr',ns)] for tab in root.findall('.//w:tbl',ns)]
else:
    tables=json.loads(Path("docs/table_snapshot.json").read_text(encoding="utf-8"))
assert len(tables)==6
def read(x):return pd.read_csv(('exploration/' if x in ['policies','external_policies','mechanisms','paired'] else 'verification/')+x+'.csv',keep_default_na=False,na_values=[''])
def task(x):return {'Scania':'APS','Landsat':'Sat','MAGIC':'Magic'}.get(x,x)
rows=[]
def check(loc,key,s,v):
 n=s.replace('−','-').replace(',','');tol=0 if '.' not in n else .5*10**(-len(n.split('.')[1]))
 assert abs(float(n)-v)<=tol+1e-9,(loc,key,s,v)
 rows.append([loc,key,s,v])
a=read('cohorts').set_index('task')
for name,n,y,_,_ in tables[1][1:]:
 x=a.loc[task(name.split()[0])];count,pct=re.findall('[0-9.,]+',y)
 for k,s in zip(['records','positive','positive_pct'],[n,count,pct]):check('Table 2',name+' '+k,s,x[k])
b=read('decision').query('trees>=32');z=b.pivot(index=['task','seed','forest','leaf'],columns='policy',values='cost1000')
e=pd.concat([read('policies'),read('external_policies')]);u=e.pivot(index=['task','mode','seed','leaf'],columns='method',values='cost')
v=(z.D-z.W).groupby(['task','forest','leaf']).mean();w=1000*(u.D-u.W).groupby(['task','leaf']).mean()
for name,*cells in tables[2][1:]:
 for h,s in zip(tables[2][0][1:],cells):
  f,l=h.split();k=task(name)
  if s=='—':assert f!='RF' and k in ['Steel','Pump','Credit','Spam'];continue
  check('Table 3',name+' '+h,s,v[(k,f,int(l))] if (k,f,int(l)) in v else w[k,int(l)])
c=b.query('task=="APS" and forest=="RF" and leaf==20').set_index('policy')
for name,fp,fn,total in tables[3][1:]:
 x=read('tuned_aps').iloc[0] if name=='Tuned ordinary cutoff' else c.loc[{'Tuned weighted cutoff':'G','Isotonic weighted score':'Iso'}.get(name,name)]
 for k,s,val in zip(['FP','FN','Total'],[fp,fn,total],[x.fp,x.fn,10*x.fp+500*x.fn]):check('Table 4',name+' '+k,s,val)
q=read('diagnostics_pilot').groupby('task').mean(numeric_only=True)
for name,*cells in tables[4][1:]:
 for h,s in zip(['purityRule','Select','T','TunedT','G','Iso'],cells):check('Table 5',name+' '+h,s,q.loc[task(name),h])
a=read('coverage').query('trees>=32 and forest=="RF"');a=a[~a.task.str.startswith('Sim')].copy();a['pct']=100*a.unresolved/a.n
for name,*cells in tables[5][1:]:
 for (h,prec),s in zip([('Jensen',-1),('Finite',-1),('Counts',-1),('Finite',2),('Direct',2)],cells):
  check('Table 6',name+' '+h+str(prec),s,a[(a.task==task(name))&(a.method==h)&(a.precision==prec)&(a.leaf==20)].pct.mean())
for h,s in [('Direct','0.99'),('Finite','22.28')]:check('Discussion',h,s,a[(a.method==h)&(a.precision==2)].pct.mean())
x=read('phase')
for n,pr,s in [(32,-1,'7.19'),(50,-1,'0.011'),(51,-1,'0'),(52,-1,'2.58'),(64,-1,'4.17'),(102,-1,'0'),(32,2,'6.925'),(52,2,'4.61')]:check('Figure 3',str((n,pr)),s,x[(x.trees==n)&(x.precision==pr)].gain_pp.mean())
m=read('mechanisms')
for name,u,vv in [('Steel','7.28','2.93'),('Pump','9.92','2.93'),('Credit','42.86','33.915'),('Spam','19.09','12.73')]:
 x=m[(m.task==name)&(m.leaf==4)].iloc[0]
 for h,s in [('ambiguous',u),('count_amb',vv)]:check('Section 7.4',name+h,s,100*x[h])
x=m.query('task=="Original" and leaf==20').iloc[0]
for h,s in [('added','78.49'),('added_R','14.72'),('yes_ex','-3.16'),('no_ex','30.79')]:check('Section 7.2',h,s,1000*x[h])
r=e[e.task.isin(['Original','Nonlinear'])].pivot(index=['task','mode','leaf','seed'],columns='method',values='regret')
for key,g in (1000*(r.D-r.W)).groupby(level=[0,1,2]):
 h=t.ppf(.975,len(g)-1)*g.sem();mu=g.mean();x=read('paired');x=x[(x.task==key[0])&(x['mode']==key[1])&(x.leaf==key[2])&(x.left=='D')&(x.right=='W')].iloc[0]
 assert np.allclose([mu,mu-h,mu+h],[x['mean'],x.low,x.high])
loss=read('loss');x=loss.query('task=="APS" and seed==0 and precision==-1').set_index('method')
for h,vals in [('Simple',[2833,-175.5,78.125]),('Finite',[1664,-169.25,5.1875]),('Counts',[1245,-144.125,-47.9375])]:
 for f,val in zip(['ambiguous','lower','upper'],vals):check('Figure 4',h+f,str(val),x.loc[h,f])
assert np.isclose(x.loc['Counts','actual'],-114.5)
assert np.isclose(x.loc['Counts','upper']-x.loc['Counts','lower'],96.1875)
aps=loss.query('task=="APS"');assert np.allclose(aps.upper-aps.lower,1000*(aps.ambiguous+49*aps.ambiguous_positive)/aps.n)
assert ((loss.lower<=loss.actual+1e-9)&(loss.actual<=loss.upper+1e-9)).all()
assert (aps.query('method=="Finite"').upper>0).all()
print(len(rows),'numeric entries passed')
pd.DataFrame(rows,columns=['location','quantity','display','recomputed']).to_csv('verification/numeric_audit.csv',index=False)
