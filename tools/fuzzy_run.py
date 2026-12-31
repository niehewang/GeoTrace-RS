import numpy as np
DATA={'LandCover':(120,40,5),'Mass':(90,30,2),'DeepEarthMY':(112,28,7),'LoveDA':(120,30,7)}

FILTER=('shift1','shift2','resample')

METRICS=('Grid-Hagen','Grid-Z-Hagen','Shared-Hagen','Shared-Z-Hagen')

def measure(job):
 from witness import prepare
 from scan import iou
 import fuzzy_map
 j,f,c,vals=job
 bank=prepare(f,c,(1,3,5,7))
 records=[]
 for idx,product,src,packed in vals:
    pred=fuzzy_map.evaluate(bank,product)
    scores=np.stack([pred[k][0] for k in METRICS]).astype('float64')
    loc=np.stack([pred[k][1][src] for k in METRICS]).astype('int16')
    op=np.asarray([pred[k][2][src] for k in METRICS],dtype='uint8')
    assert scores.shape==(4,20) and loc.shape==(4,4) and np.all(np.isfinite(scores))
    assert set(op)<=set([1,3,5,7])
    ranks=(scores>=scores[:,src,None]-1e-8).sum(1).astype('uint8')
    mask=np.unpackbits(packed).reshape(product.shape).astype(bool)
    overlap=np.array([iou(p,mask) for p in loc])
    records.append((idx,scores,loc,op,ranks,overlap,src))
 return records

def split(ds,p,maps):
 c=DATA[ds][-1]
 with np.load(p) as table:
    primary=p.stem.startswith('primary_')
    pick=np.arange(len(table['index'])) if primary else np.flatnonzero(np.isin(table['case'],FILTER))
    ix=table['index'];r=table['route'];product=table['product'];packed=table['mask']
    jobs=[(j,maps[:20,j],c,[(idx,product[idx],int(r[idx,0]),packed[idx]) for idx in pick if ix[idx]==j]) for j in np.unique(ix[pick])]
 assert len(pick)==(16 if primary else 6)*len(jobs)
 return jobs
