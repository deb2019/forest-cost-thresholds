from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent;v=root/'verification';e=root/'exploration'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#16354a','text.color':'#16354a','axes.titleweight':'bold','font.family':'DejaVu Sans'})
blue='#235384';green='#007a73';orange='#b44721'
def save(name):
 plt.tight_layout()
 for ext in ['png','pdf']:plt.savefig(root/(name+'.'+ext),dpi=360,bbox_inches='tight')
 plt.close()
fig,ax=plt.subplots(figsize=(7,3.1));q=np.linspace(0,1,1001);h=lambda x:x/(4-3*x);j=np.floor(2*q)
upper=(j+h(2*q-j))/2;ax.fill_between(q,h(q),upper,color='#dcecec');ax.plot(q,h(q),color=blue,label='Minimum');ax.plot(q,upper,color=green,label='Maximum');ax.plot(q,q,ls=':',color='gray',label='Simple upper bound')
ax.axhline(.2,color=orange,ls='--');ax.text(.79,.23,'Threshold 0.20',color=orange);ax.scatter([.4,.4],[1/7,1/4],color=orange,zorder=5);ax.axvline(4/11,lw=.8,ls='--',color='gray');ax.axvline(.5,lw=.8,ls='--',color='gray')
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Archived mean Q',ylabel='Compatible recount mean');ax.legend(frameon=False,loc='upper left');save('interval')
x=pd.read_csv(v/'phase.csv');fig,axes=plt.subplots(2,1,figsize=(7,4.1),sharex=True)
a=axes[0];z=x.query('seed==0 and precision==-1');a.plot(z.trees,z.lower-1/51,'o-',ms=3,color=blue);a.set_ylabel('Extra score width')
a=axes[1]
for p,col,label in [(-1,green,'Unrounded'),(2,orange,'Two decimals')]:
 w=x[x.precision==p].groupby('trees').gain_pp.agg(['mean','min','max']);a.plot(w.index,w['mean'],marker='o' if p<0 else 's',ms=3,color=col,label=label);a.fill_between(w.index.to_numpy(),w['min'].values,w['max'].values,color=col,alpha=.2)
for a in axes:
 for n in [51,102]:a.axvline(n,color='gray',ls=':',lw=1)
axes[1].set(xlabel='Number of trees',ylabel='Gain (percentage points)',xticks=[8,16,24,32,40,51,64,80,96,102]);axes[1].legend(frameon=False,loc='upper right');save('phase_gain')
x=pd.read_csv(v/'loss.csv').query('task=="APS" and seed==0');fig,ax=plt.subplots(figsize=(7,3.15))
for i,p in enumerate([-1,2]):
 w=x.query('precision==@p');y=np.arange(5)+(i-.5)*.23;col=[green,orange][i]
 ax.hlines(y,w.lower,w.upper,lw=2.2,color=col,label=['Unrounded','Two decimals'][i]);ax.scatter(w.lower,y,s=14,color=col);ax.scatter(w.upper,y,s=14,color=col)
ax.axvline(0,color='black',lw=.9);ax.axvline(-114.5,color=blue,ls='--',label='Observed difference')
ax.set_yticks(range(5),['Simple','Finite','Pure counts','Tree scores','Direct recount']);ax.invert_yaxis();ax.legend(frameon=False,fontsize=8,ncol=3,loc='lower left',bbox_to_anchor=(0,1));ax.set_xlabel('Recount minus logged cost per 1,000 records');save('loss_range')
x=pd.read_csv(e/'paired.csv').query('left=="D" and right=="W" and task in ["Original","Nonlinear"]')
fig,ax=plt.subplots(figsize=(7,3.2))
for i,((t,m),w) in enumerate(x.groupby(['task','mode'])):
 y=w['mean'].to_numpy();ax.errorbar(np.arange(3)+(i-1.5)*.11,y,yerr=(w.high-w.low)/2,fmt=['o','s','^','D'][i],color=[blue,orange,green,'#69498b'][i],capsize=3,label=('Heating' if t=='Original' else 'Nonlinear, '+m))
ax.axhline(0,color='gray',lw=.9);ax.set_xticks(range(3),[1,4,20]);ax.set(xlabel='Minimum leaf size',ylabel='Expected cost change per 1,000');ax.legend(frameon=False,fontsize=8,loc='upper left');save('sim')
# Fixed-partition decision comparison. Boxes are exact operations, not empirical estimates.
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(7.5,1.65));ax.set(xlim=(0,10),ylim=(0,3));ax.axis('off')
def box(x,y,w,h,t,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=.09',facecolor=color,edgecolor='none'))
 ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9,color='white')
def arrow(x,y,u,v):ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='#445668',lw=1.3))
box(.03,.83,2.48,1.3,'Fixed partitions\nand bootstrap counts',blue)
box(3.23,1.52,2.79,.87,'Weighted fractions\nmean Q',green)
box(3.23,.15,2.79,.87,'Unweighted recount\nmean m',blue)
for y in [1.96,.59]:arrow(2.52,1.48,3.22,y)
for y,t,c in [(2.58,'W     Q ≥ 1/2',green),(1.63,'D     Q ≥ t',green),(.59,'R     m ≥ t',blue)]:
 box(7.03,y-.35,2.9,.7,t,c);arrow(6.04,1.96 if y>1 else .59,7.02,y)
save('mechanism')
