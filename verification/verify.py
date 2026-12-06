from fractions import Fraction as F
from recover import recover
import random
from math import isqrt
def g(x,a):return a*x/(1+(a-1)*x)
def cutoffs(n,L,U,k):
 t=F(1,1+k);j=int(n*t);return (j+g(n*t-j,L))/n,g(t,U)
rng=random.Random(7791)
for i in range(30000):
 n=rng.randint(1,160);L=rng.randint(1,15);U=rng.randint(L,60);k=rng.randint(1,80)
 a,b=cutoffs(n,L,U,k);q=rng.choice([a,b,F(rng.randint(0,1000),1000)])
 e=rng.choice([F(0),F(1,200),F(1,20)])
 lo,hi,d=recover(q,n,L,U,k,e)
 expected='alert' if max(0,q-e)>=b else 'no alert' if min(1,q+e)<a else 'unresolved'
 assert expected==d
 assert (a==F(1,k+1))==(L==1 or n%(k+1)==0)
 assert float(a-F(1,k+1))<=(L**.5-1)/(L**.5+1)/n+1e-15
print('30000 exact rational cutoff comparisons passed, including ties and rounded intervals.')
