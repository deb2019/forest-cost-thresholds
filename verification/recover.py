"""Reference-decision recovery from archived means, using exact rational arithmetic.

Inputs may be integers, decimal strings, or fractions such as '2/5'.
For rounded records supply a nonzero half_width covering the rounding error.
No estimated probability of a real event is certified here.
"""
from fractions import Fraction as F

def recover(mean, trees, lower_weight, upper_weight, miss_cost,
            half_width=0, pure_positive=0, pure_negative=0):
    q, L, U, k, e = [F(str(x)) for x in
                     (mean, lower_weight, upper_weight, miss_cost, half_width)]
    if not all(isinstance(n,int) for n in (trees,pure_positive,pure_negative)):
        raise ValueError('Tree counts must be integers')
    if min(pure_positive,pure_negative)<0 or trees<1 or pure_positive+pure_negative>trees:
        raise ValueError('Invalid counts')
    if not (0<=q<=1 and 1<=L<=U and k>0 and e>=0):
        raise ValueError('Invalid score, weight bounds, query cost or rounding radius')
    z=pure_positive
    b=trees-z-pure_negative
    left=max(F(0),trees*(q-e)-z)
    right=min(F(b),trees*(q+e)-z)
    if left>right:
        raise ValueError('Incompatible scores and pure votes')
    def h(x,a):
        return x/(a-(a-1)*x)
    if b:
        j=int(right)
        low=(z+b*h(left/b,U))/trees
        high=(z+j+h(right-j,L))/trees
    else:
        low=high=F(z,trees)
    threshold=1/(1+k)
    action='alert' if low>=threshold else 'no alert' if high<threshold else 'unresolved'
    return low,high,action

if __name__=='__main__':
    assert recover('.4',2,4,4,4)==(F(1,7),F(1,4),'unresolved')
    assert recover('.4',2,4,4,4,pure_negative=1)[2]=='alert'
    assert recover('.5',2,4,4,4)[2]=='alert'
    assert recover('.5',2,4,4,4,half_width='.01')[2]=='unresolved'
    assert recover('.5',2,1,9,1,pure_positive=1,pure_negative=1)[2]=='alert'
    assert recover('.05',80,1,9,4)[2]=='no alert'
    print('Six examples passed. The example in the report gives',recover('.4',2,4,4,4))
