"""Likelihood scans on a hard-label product and a permutation-equivariant model bank.
No training labels, route, source index, or threshold are needed for the scan.
"""
import numpy as np
from scipy.ndimage import uniform_filter

def votes(y, nclass, k):
    if k == 1:
        return y
    shape=(1,)*(y.ndim-2)+(k,k)
    # exact integer counts, nearest image boundary; ties resolved by lower class.
    return np.stack([np.rint(uniform_filter((y==c).astype('float32'),size=shape,mode='nearest')*k*k).astype('uint8')
                     for c in range(nclass)],0).argmax(0).astype('uint8')

def boxes(n=128, stride=8, sides=(16,24,32,48,64,96,128)):
    return np.array([(a,b,a+s,b+s) for s in sides for a in range(0,n-s+1,stride)
                     for b in range(0,n-s+1,stride)],dtype=np.int32)

def integral(x):
    return np.pad(np.cumsum(np.cumsum(x,axis=2,dtype='float64'),axis=1),((0,0),(1,0),(1,0)))

def rect(v,w):
    a,b,c,d=w.T
    return v[:,c,d]+v[:,a,b]-v[:,a,d]-v[:,c,b]

def rank(scores):
    scores=np.asarray(scores)
    assert np.isfinite(scores).all()
    return (scores[None,:]>=scores[:,None]-1e-8).mean(1)

def evidence(f,g,alpha=.98):
    match=f==g
    p=match.mean(0)
    base=np.log1p(-alpha)
    return np.where(match,np.log1p(alpha*(1/np.maximum(p,1/len(f))-1)),base)

def scan(bank,g,w,ks=(1,3,5),alpha=.98):
    """bank is a list of stacks of same models with different map operators."""
    assert len(ks)==len(bank)
    A=np.prod(w[:,2:]-w[:,:2],1)
    result={}
    for k,f in zip(ks,bank):
        m=len(f)
        win=lambda a:rect(integral(a if a.ndim==3 else a[None]),w)
        match=f==g
        hit=win(match)
        agree=hit/A
        s=win(evidence(f,g,alpha))
        # Baselines with access to the same nuisance family.
        z=(agree-agree.mean(0))/(agree.std(0)+.001)
        q=match.mean(0)
        centered=win(match-q)
        d=win(1-q)
        centered2=win((match-q)**2)
        c=win((match-q)*(1-q))/np.sqrt((centered2+1)*(win((1-q)**2)[0]+1))
        table={'support':s,'area':np.where(hit==A,A,0),'zagree':z,'fixed':hit-.98*A,
               'excess':centered/np.sqrt(d+1),'binarycos':c,'raw':agree}
        if k==1:table['native']=s
        if k==1:table['global']=agree[:,[-1]]
        for name,v in table.items():
            index=v.argmax(1)
            best=v[np.arange(m),index]
            region=w[index] if name!='global' else np.tile(w[-1],(m,1))
            if name not in result:result[name]=(best,region.copy(),np.full(m,k))
            else:
                old,loc,op=result[name]
                change=best>old+1e-8
                old[change]=best[change];loc[change]=region[change];op[change]=k
    return result

def refine(score,box,steps=3):
    """Optimize one side at a time with a minimum width of 8 grid cells."""
    v=integral(score[None])
    r=np.array(box).copy()
    for _ in range(steps):
        prev=r.copy()
        for i in [0,2,1,3]:
            grid=np.arange(0,r[i+2]-7) if i<2 else np.arange(r[i-2]+8,score.shape[i%2]+1)
            options=np.tile(r,(len(grid),1));options[:,i]=grid
            vals=rect(v,options)[0]
            if vals.max()>rect(v,r[None])[0,0]+1e-7:r[i]=grid[vals.argmax()]
        if np.array_equal(prev,r):break
    return r

def iou(box,mask):
    a,b,c,d=box
    x=mask[a:c,b:d].sum()
    return float(x/(mask.sum()+(c-a)*(d-b)-x))

def self_test():
    from scipy.ndimage import median_filter
    rand=np.random.default_rng(5)
    f=rand.integers(0,2,(20,128,128),dtype='uint8');g=f[0].copy()
    for k in [3,5]:assert np.array_equal(votes(f,2,k),median_filter(f,size=(1,k,k),mode='nearest'))
    w=boxes()
    for j in (0,45,149,-1):
        a,b,c,d=w[j]
        assert np.allclose(rect(integral(f),w)[:,j],f[:,a:c,b:d].sum((1,2)))
    r=scan([f],g,w,(1,))
    assert r['support'][0].argmax()==0 and rank(r['support'][0])[0]==.05
    assert rank(scan([f*0],g*0,w,(1,))['support'][0]).min()==1
    assert rank(scan([f*0],g*0+1,w,(1,))['support'][0]).min()==1
    for key,(v,loc,op) in scan([f[::-1]],g,w,(1,)).items():assert np.allclose(v[::-1],r[key][0])
    eps=evidence(f,g)
    for i,a,b in [(0,0,0),(5,0,1),(15,35,20)]:
        q=np.mean(f[:,a,b]==g[a,b])
        assert abs(eps[i,a,b]-np.log(.02+.98*float(f[i,a,b]==g[a,b])/q))<1e-8
    m=np.zeros((128,128),bool);m[13:61,19:88]=1
    assert iou(refine(2*m-1,[16,24,48,56]),m)==1
    assert iou([80,80,96,96],m)==0
if __name__=='__main__':self_test();print('scan controls passed')
