"""Exact spatial support search for postprocessed model outputs.

All steps are symmetric in the enrolled models. A candidate id is supplied
only for reporting the final decision and location. Positive weights measure
agreement where one or more independently trained models differ.
"""
import numpy as np
import boxmax
from scan import votes,rank,boxes,rect,integral,iou
from itertools import product

def robust_box(core,outer,path_only=False):
    """Optimize the worst IoU over neighbors of the continuous minimax solution
    and a finite integer interpolation path.
    The uncertainty family contains all rectangles between the two inputs.
    This is a geometric sensitivity score, not a coverage probability.
    """
    ends=np.asarray(list(product((0,1),repeat=4)),dtype=np.int32)
    choices=core[:,None,:]+ends[None]*(outer-core)[:,None,:]
    steps=np.arange(17,dtype=np.int32)[None,:,None]
    paths=((16-steps)*core[:,None,:]+steps*outer[:,None,:]+8)//16
    if not path_only:
        small=np.maximum(1,core[:,2:]-core[:,:2])
        large=np.maximum(1,outer[:,2:]-outer[:,:2])
        fraction=1/(1+np.sqrt(large/small))
        optimum=core+(outer-core)*np.tile(fraction,(1,2))
        rounded=np.where(ends[None],np.ceil(optimum[:,None]),np.floor(optimum[:,None])).astype('int32')
        paths=np.concatenate((rounded,paths),axis=1)
    a=paths[:,:,None,:];b=choices[:,None,:,:]
    area=lambda x:(x[...,2]-x[...,0])*(x[...,3]-x[...,1])
    common=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    vals=(common/np.maximum(1,area(a)+area(b)-common)).min(-1)
    best=vals.argmax(1)
    return paths[np.arange(len(paths)),best],vals.max(1)

def prepare(maps,nclass,kernels=(1,3,5)):
    return [(k,votes(maps,nclass,k)) for k in kernels]

def extend(b,k,h,w):
    r=k//2
    return np.where(np.any(b,axis=1)[:,None],
                    np.clip(b+np.array([-r,-r,r,r]),0,[h,w,h,w]),0).astype('int32')

def estimate(bank,g,variants=True):
    n,h,w=bank[0][1].shape
    assert g.shape==(h,w)
    result={}
    def update(key,s,r,k):
        if key not in result:result[key]=(s.copy(),r.copy(),np.full(n,k,dtype=int))
        else:
            old,b,ks=result[key];ix=s>old+1e-8
            old[ix]=s[ix];b[ix]=r[ix];ks[ix]=k
    for k,f in bank:
        eq=f==g
        # q=0 cannot contribute positive weight because all eq entries are false.
        count=eq.sum(0)
        weight=np.log(n/np.maximum(count,1))
        score,outer,core=boxmax.best(eq,weight,8)
        center=(outer+core+np.array([0,0,1,1]))//2
        corrected,_=robust_box(extend(core,k,h,w),extend(outer,k,h,w))
        update('witness',score,corrected,k)
        if variants:
            update('mid',score,extend(center,k,h,w),k)
            update('outer',score,extend(outer,k,h,w),k)
            update('core',score,extend(core,k,h,w),k)
            if k==1:update('nofilter',score,corrected,1)
            a,b,_=boxmax.best(eq,np.ones_like(weight),8)
            update('area_exact',a,extend(b,k,h,w),k)
            a,b,c=boxmax.best(eq,(count<n).astype(float),8)
            update('discord',a,robust_box(extend(c,k,h,w),extend(b,k,h,w))[0],k)
            a,b,c=boxmax.best(eq,(n-count)/(n-1),8)
            update('linear',a,robust_box(extend(c,k,h,w),extend(b,k,h,w))[0],k)
            if h==w:
                cand=boxes(h)
                hit=rect(integral(eq),cand)
                ev=rect(integral(eq*weight),cand)
                good=hit==np.prod(cand[:,2:]-cand[:,:2],1)
                tally=np.where(good,ev,0.)
                chosen=cand[tally.argmax(1)].copy()
                chosen[tally.max(1)<=1e-8]=0
                update('grid_exact',tally.max(1),extend(chosen,k,h,w),k)
    return result

def footprint(side,shape,origin,hw):
    a,b=origin;h,w=hw
    m=np.zeros((side,side),bool)
    if shape in ('rect','notch'):
        m[a:a+h,b:b+w]=True
        if shape=='notch':m[a:a+h//2,b+w//2:b+w]=False
    elif shape=='oval':
        x,y=np.ogrid[:side,:side]
        m=(((x-a+.5)/h-.5)**2+((y-b+.5)/w-.5)**2<=.25)
    else:raise ValueError(shape)
    return m

def verify():
    rng=np.random.default_rng(1006)
    z=rng.integers(0,4,(20,48,48),dtype='uint8');p=rng.permutation(len(z))
    a,b=7,11;h,w=26,27
    mask=footprint(48,'rect',(a,b),(h,w))
    assert mask.sum()==h*w
    test=np.where(mask,z[2],z[5])
    k=3;f=votes(z,4,k);g=votes(test,4,k)
    assert np.array_equal(f[2,a+1:a+h-1,b+1:b+w-1],g[a+1:a+h-1,b+1:b+w-1])
    s,r,op=estimate(prepare(z,4),g,False)['witness']
    ss,rr,oo=estimate(prepare(z[p],4),g,False)['witness']
    assert np.allclose(s[p],ss) and np.array_equal(r[p],rr) and np.array_equal(op[p],oo)
    assert s[2]>0 and iou(r[2],mask)>.7 and op[2]==k
    s,r,op=estimate(prepare(z[:]*0,4),g*0,False)['witness']
    assert np.all(rank(s)==1) and not r.any()
    assert not estimate(prepare(z[:]*0,4),g*0+1,False)['witness'][0].any()
    s,r,op=estimate(prepare(z,4),z[6],False)['witness']
    assert s.argmax()==6 and rank(s)[6]==.05 and np.all(r[6]==[0,0,48,48])
    assert np.all(extend(np.array([[1,1,47,47],[0,0,0,0]]),5,48,48)==[[0,0,48,48],[0,0,0,0]])
    core=np.array([[2,1,5,4]]);outer=np.array([[0,0,7,6]])
    ans,val=robust_box(core,outer)
    raw=[(a,b,c,d) for a in range(3) for b in range(2) for c in range(5,8) for d in range(4,7)]
    masks=[footprint(8,'rect',(a,b),(c-a,d-b)) for a,b,c,d in raw]
    best=max(min(iou(q,m) for m in masks) for q in [((16-t)*core[0]+t*outer[0]+8)//16 for t in range(17)])
    assert abs(best-robust_box(core,outer,True)[1][0])<1e-12
    assert val[0]>=best-1e-12 and abs(min(iou(ans[0],m) for m in masks)-val[0])<1e-12
    ex,q=robust_box(np.array([[2,1,6,5]]),np.array([[0,0,16,36]]))
    assert np.all((ex[0,2:]-ex[0,:2])==[8,12]) and np.isclose(q[0],.16)
    ex,q=robust_box(np.array([[3,4,7,8]]),np.array([[0,0,16,36]]))
    assert np.array_equal(ex[0],[2,3,10,15]) and np.isclose(q[0],1/6)
    return 'verified'

if __name__=='__main__':print(verify())
