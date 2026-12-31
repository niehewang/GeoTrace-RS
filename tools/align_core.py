"""One identity-invariant translation before the existing GeoTrace scan."""
import numpy as np
import align_guard as guard
def shift(m,p):
    dy,dx=p
    h,w=m.shape[-2:]
    pad=((0,0),)*(m.ndim-2)+((2,2),(2,2))
    return np.pad(m,pad,mode='edge')[...,2-dy:2-dy+h,2-dx:2-dx+w].copy()
def offset(f,g):
    x=g[3:125,3:125]
    c=np.empty((5,5),int)
    for i in range(-2,3):
        for j in range(-2,3):
            c[i+2,j+2]=np.count_nonzero(f[:,3-i:125-i,3-j:125-j]==x)
    y,z=min((int(i),int(j)) for i,j in np.argwhere(c==c.max())-2 if i*i+j*j==min(np.sum((np.argwhere(c==c.max())-2)**2,axis=1)))
    return c,(y,z)
def decide(bank,g,src,mask):
    import trace,exact_integer
    from scan import iou
    s,lo,hi,k=trace.trace(bank,g)['F']
    box,_=exact_integer.best(lo[src],hi[src])
    return dict(scores=s.tolist(),box=list(map(int,box)),k=int(k[src]),iou=float(iou(box,mask)),rank=int(sum(s>=s[src]-1e-8)))
def run_item(job):
    import witness
    ds,idx,f,classes,entries=job
    bank=witness.prepare(f,classes,(1,3,5,7))
    out=[]
    for case,rep,pos,src,g,m,d,b in entries:
        if b is None:
            g1,m1=shift(g,d),shift(m,d)
            assert np.array_equal(g1,guard.shifted(g,d)) and np.array_equal(m1,guard.shifted(m,d))
            g,m=g1,m1
            b=decide(bank,g,src,m)
        c,delta=offset(f,g)
        assert guard.verify(f,g,c,delta)
        aligned=[(k,shift(v,delta)) for k,v in bank]
        guard.verify_bank(bank,aligned,delta)
        a=decide(aligned,g,src,m)
        for r in [a,b]:
            t,l,h,w=r['box']
            pred=np.zeros((128,128),bool);pred[t:h,l:w]=True
            assert 0<=t<=h<=128 and 0<=l<=w<=128
            assert abs(r['iou']-np.sum(pred&m)/np.sum(pred|m))<1e-11
            assert np.all(np.isfinite(r['scores'])) and len(r['scores'])==20
            assert r['rank']==20-sum(v<r['scores'][src]-1e-8 for v in r['scores'])
        if delta==(0,0):
            assert np.allclose(b['scores'],a['scores'],atol=1e-9,rtol=0) and a['box']==b['box'] and a['rank']==b['rank'] and a['k']==b['k']
        yy,xx=np.where(m)
        extent=[int(yy.min()),int(xx.min()),int(yy.max()+1),int(xx.max()+1)]
        assert (extent[2]-extent[0])*(extent[3]-extent[1])==m.sum()
        out.append(dict(actual_mask=extent,pixels=int(m.sum()),dataset=ds,index=int(idx),rep=int(rep),reuse=bool(pos),source=int(src),case=case,counts=c.tolist(),
                truth=d,estimated=delta,before=b,after=a))
    return out
