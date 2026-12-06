from pathlib import Path
import pandas as pd,numpy as np
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
raw={p.stem:pd.read_csv(p,keep_default_na=False,na_values=['']) for p in sorted(Path('.').glob('*/*.csv'))}
a,b,c,d,e=[raw[k] for k in ['coverage','decision','phase','loss','paired']]
assert a.errors.sum()==0 and a.n.sum()==19822560 and (a.n-a.unresolved).sum()==16819978
assert ((d.lower<=d.actual+1e-8)&(d.actual<=d.upper+1e-8)).all()
z=d.query('method=="Counts"')
assert len(z.query('task=="APS"'))==10 and (z[z.task=='APS'].upper<0).all()
o=z[z.task!='APS'];assert (o.upper>=0).all() and (o.lower<=0).all()
assert np.allclose(c[c.trees.isin([51,102])].gain_pp,0)
assert round(c.query('trees==32 and precision==-1').gain_pp.mean(),2)==7.19
B=b[b.trees>=32].pivot(index=['task','seed','leaf','forest'],columns='policy',values='cost1000').reset_index()
j=B.query('leaf==20 and forest=="RF"').merge(d,on=['task','seed'])
assert len(j)==130 and np.allclose(j.R-j.D,j.actual)
A=a.query('trees>=32 and leaf==20 and forest=="RF"').copy();A['unresolved_pct']=100*A.unresolved/A.n
A=A.groupby(['task','precision','method'],as_index=False).unresolved_pct.mean()
P=c.groupby(['trees','precision']).gain_pp.agg(['mean','min','max']).reset_index()
F=b.query('task=="APS" and trees==32 and leaf==20 and forest=="RF"').copy();F['total']=10*F.fp+500*F.fn
M=B.assign(change=B.D-B.W).groupby(['task','forest','leaf'],as_index=False).change.mean()
E=e.query('left=="D" and right=="W"')
print(M.query('forest!="WB" and leaf in [1,20]').to_string(index=False))
print(F[['policy','total']])
guide=pd.DataFrame([['Table 5','task_means and comparison. See diagnostics_pilot for the 50 configurations and rules for fitted splits.'],['Table 6','Recovery. Longer RF prefix, leaf 20. Values are percentages unresolved.'],['Figure 3','Tree count. Five seeds on the same APS test set. Gains are percentage points.'],['Figure 4','Use loss for all methods. Filter APS seed 0. Batch loss contains Counts only. Negative differences favour R over D.'],['Table 3','Explore changes and Extension changes. D minus W per 1,000.'],['Table 4','Scania policies. Total uses the published 10 and 500 penalties.'],['Figure 2','Explore changes. Original and Nonlinear use paired simulation intervals.'],['Precision','−1 means unrounded. Other values give decimal places.'],['Names','Sat is Landsat. APS is Scania. Original is heating. See README for policy definitions.'],['Raw sheets','Lowercase sheet names match CSV filenames. Blank fields are unavailable.']],columns=['Location','Interpretation'])
guide=pd.concat([pd.DataFrame([['Table 2','cohorts reports full-source counts, dimensions and positive fractions.'],['Paper checks','Audit of paper compares 172 displayed quantities with regenerated values. Table cells use a frozen Word extract or an optional local Word file.'],['Refit','Refit comparison compares 16 original result files with the full rerun. This historical record is fixed.'],['Table 4 addition','tuned_aps gives the ordinary tuned cutoff, false alarms, misses and total.'],['Figure 1','Analytic two-tree example. See figures.py.'],['Reference numbers','The nine UCI data sources are references 29 through 37 in the final manuscript.']],columns=guide.columns),guide],ignore_index=True)
t=raw['tuned_aps'].iloc[0];row=F[F.policy=='T'].copy()
row['policy']='TunedT';row['fp']=int(t.fp);row['fn']=int(t.fn);row['total']=int(t.total);row['cost1000']=1000*t.total/10/row.test;row['alert_rate']=(row.positives-t.fn+t.fp)/row.test
F=pd.concat([F,row],ignore_index=True)
sheets={'Guide':guide,'Audit of paper':raw.pop('numeric_audit'),'Refit comparison':raw.pop('refit_audit'),'Recovery':A,'Tree count':P,'Batch loss':z,'Explore changes':E,'Extension changes':M,'Scania policies':F,**raw}
with pd.ExcelWriter('Forest_Final_Results.xlsx',engine='openpyxl') as w:
 for name,x in sheets.items():
  x.to_excel(w,sheet_name=name,index=False)
  s=w.sheets[name];s.freeze_panes='B2';s.auto_filter.ref=s.dimensions;s.sheet_view.showGridLines=False;s.sheet_properties.pageSetUpPr.fitToPage=True;s.sheet_properties.tabColor='137A74' if name not in raw else '426483'
  s.row_dimensions[1].height=24
  for i,k in enumerate(x,1):
   s.column_dimensions[get_column_letter(i)].width=min(106,max(15,len(k)+4,x[k].astype(str).str.len().max()+3))
   h=s.cell(1,i);h.fill=PatternFill('solid',fgColor='183C56');h.font=Font(color='FFFFFF',bold=True)
  for row in s.iter_rows(min_row=2):
   for cell in row:
    if isinstance(cell.value,float):cell.number_format='0.000000'
    if cell.row%2==0:cell.fill=PatternFill('solid',fgColor='EAF5F4')
