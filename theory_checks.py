"""Symbolic checks and exhaustive small-batch comparisons, independent of fitted trials."""
import sympy as s
from itertools import product
from fractions import Fraction as F
from verification.recover import recover
a,k,p,q,f,m,v,r=s.symbols('a k p q f m v r',positive=True)
g=lambda x,b:b*x/(1+(b-1)*x)
h=lambda x,b:x/(b-(b-1)*x)
tests=[g(h(q,a),a)-q,h(g(f,a),a)-f,g(1/(1+k),k)-s.Rational(1,2),h(1/(1+k),k)-1/(1+k*k),
 (-k*p/q+(1-p)/(1-q)).subs(q,g(p,k)),
 s.diff(h(q,a),q,2)-2*a*(a-1)/(a-(a-1)*q)**3,
 s.diff(h(q,a),a)+q*(1-q)/(a-(a-1)*q)**2,
 g(m,k)+s.diff(g(m,k),m)*(f-m)-g(f,k)-k*(k-1)*(f-m)**2/((1+(k-1)*m)**2*(1+(k-1)*f)),
 g(v,a)-v-(a-1)*v*(1-v)/(1+(a-1)*v),
 (g(v,r*r)-v).subs(v,1/(1+r))-(r-1)/(r+1),
 s.diff(g(v,r*r)-v,v).subs(v,1/(1+r)),
 (h(1/(1+k),a)-1/(1+k*a)),
 (1-p)-k*p-(1-(1+k)*p)]
assert all(s.simplify(z)==0 for z in tests)
print(len(tests),'symbolic identities')
# Exact, finite grid with heterogeneous multipliers, endpoints, rounded records and pure counts.
ncase=0
for n in range(1,5):
 for pairs in product(list(product([F(0),F(1,4),F(2,3),F(1)],[1,3,7])),repeat=n):
  fs,ws=zip(*pairs);qs=[g(x,b) for x,b in pairs];Q=sum(qs)/n;M=sum(fs)/n
  for radius in [0,F(1,20)]:
   score=Q if not radius else F(round(10*Q),10)
   for counts in [(0,0),(fs.count(1),fs.count(0))]:
    lo,hi,d=recover(score,n,1,7,3,radius,*counts)
    assert lo<=M<=hi and (d=='unresolved' or ((d=='alert')==(M>=F(1,4))))
    ncase+=1
print(ncase,'heterogeneous score and action checks')
# All nonempty subsets of actions allowed under R<=D, for three records.
types=[(y,k,d,A) for y,k in product([0,1],[1,5,50]) for d,A in [(0,[0]),(1,[0]),(1,[1]),(1,[0,1])]]
count=0
for batch in product(types,repeat=3):
 def diff(row,x):
  y,k,d,_=row
  return (x-d)*(1-y-k*y)
 vals=[sum(diff(row,x) for row,x in zip(batch,assignment)) for assignment in product(*(b[3] for b in batch))]
 assert min(vals)==sum(min(diff(b,x) for x in b[3]) for b in batch)
 assert max(vals)==sum(max(diff(b,x) for x in b[3]) for b in batch)
 assert max(vals)-min(vals)==sum(1-y+k*y for y,k,d,A in batch if len(A)>1)
 count+=1
print(count,'exhaustive three-record batches')
