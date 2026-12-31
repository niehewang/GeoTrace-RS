"""GeoTrace scores all registered identities symmetrically. Computation uses hard outputs and no reference labels."""
import numpy as np
from scipy.ndimage import uniform_filter
import boxmax,softbox,exact_integer
from witness import extend
from scan import evidence,rank,iou
def field(f,g,r=5):
    eq=f==g; n=eq.sum(0)
    d=(len(f)-n)/len(f)
    m=2*r+1
    den=1+np.maximum(0,m*m*uniform_filter(d,size=m,mode='constant'))
    return eq,n,d,den

def trace(bank,g,extra=(),r=5,side=8):
    m,h,w=bank[0][1].shape
    results={}
    def add(key,s,a,b,k):
        if key not in results:
            results[key]=(np.zeros(m),np.zeros((m,4),dtype=np.int32),np.zeros((m,4),dtype=np.int32),np.ones(m,dtype=np.int32))
        v,A,B,K=results[key];change=s>v+1e-8
        v[change]=s[change]
        A[change]=extend(a,k,h,w)[change];B[change]=extend(b,k,h,w)[change];K[change]=k
    for k,f in bank:
        eq,n,d,den=field(f,g,r)
        good=eq|(n==0)
        for key in ('F',)+tuple(extra):
            if key=='G':
                s,b=softbox.best(evidence(f,g),side)
                add(key,s,b,b,k);continue
            if key=='F':mask,wt=good,np.where(n>0,d/den,0)
            elif key=='D':mask,wt=eq,d/den
            elif key=='unscaled':mask,wt=good,np.where(n>0,d,0)
            elif key=='discard':mask,wt=good,np.where(n>0,1./den,0)*(n<len(f))
            elif key=='area_erased':mask,wt=good,(n>0).astype(float)
            elif key=='log_spaced':mask,wt=good,np.where(n>0,np.log(len(f)/np.maximum(n,1))/den,0)
            else:raise KeyError(key)
            s,b,a=boxmax.best(mask,wt,side)
            add(key,s,a,b,k)
    return results

def report(scores,src,mask):
    res={}
    for key,(s,a,b,k) in scores.items():
        loc,v=exact_integer.best(a[src],b[src])
        res[key]=[float(rank(s)[src]),iou(loc,mask),int(k[src]),loc.tolist(),s.tolist(),a[src].tolist(),b[src].tolist(),float(v)]
    return res

def check():
    from witness import prepare
    import revise
    rng=np.random.default_rng(709)
    x=rng.integers(0,7,(20,47,47),dtype='uint8');p=rng.permutation(20)
    bank=prepare(x,7,(1,3,5,7));g=bank[1][1][2].copy();g[15:20,17]=6
    y=trace(bank,g,('D','unscaled','G'))
    z=revise.candidates(bank,g)
    t=trace(prepare(x[p],7,(1,3,5,7)),g,('D','unscaled','G'))
    for key in y:
        assert all(np.allclose(a[p],b,atol=1e-9,rtol=0) for a,b in zip(y[key],t[key]))
        if key in z:assert all(np.array_equal(a,b) for a,b in zip(y[key],z[key]))
    assert np.all(y['F'][0]+1e-7>=y['D'][0])
    for g in (x[0]*0,x[0]*0+1):
        assert not trace([(1,x*0)],g)['F'][0].any()
    print('trace verified')
if __name__=='__main__':check()
