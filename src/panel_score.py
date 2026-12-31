"""Evaluation interface for a bank of registered predictions and independent backgrounds."""
import sys,time,json,os
import numpy as np
from pathlib import Path
import boxmax,softbox,exact_integer,trace,shared_windows
from scan import rank,iou,boxes,scan,refine,evidence,rect,integral
from witness import prepare,extend
from routes import compose,draw,preservation,boundary
from functools import lru_cache

@lru_cache(maxsize=4)
def grid(n):return boxes(n)
def chosen(q,i):
 s,b,k=q
 return (s,b[i],int(k[i]))
def score(bank,g,y,c,src,rich=False,sensitivity=False):
 """The index is used only after multi-operator maximization for reporting a location."""
 m,h,w=bank[0][1].shape; now=time.perf_counter
 def report(v):
  s,a,b,k=v
  loc,z=exact_integer.best(a[src],b[src])
  return s,loc,int(k[src])
 start=now()
 main=trace.trace(bank,g)['F']
 s,a,b,k=main
 primary=report(main)
 out={'F':primary}
 timing=[now()-start]
 start=now()
 variants=trace.trace(bank,g,('D','unscaled','G') if rich else ('D','unscaled'))
 for name,v in variants.items():
  if name!='F':out[name]=report(v)
 out['inner']=s,a[src],int(k[src])
 out['outer']=s,b[src],int(k[src])
 out['mid']=s,(a[src]+b[src]+[0,0,1,1])//2,int(k[src])
 out['nofilter']=report(trace.trace(bank[:1],g)['F'])
 if sensitivity:
  for radius in (1,3,7,11):
   out['radius'+str(radius)]=report(trace.trace(bank,g,r=radius)['F'])
  for side in (4,12,16):
   out['min'+str(side)]=report(trace.trace(bank,g,side=side)['F'])
 timing.append(now()-start)
 start=now()
 sims=shared_windows.compare(bank,g,y,c,include_grid=True,map_only_full=True)
 for name,q in sims.items():out[name]=chosen(q,src)
 timing.append(now()-start)
 start=now()
 # Same family of majority-vote kernels and a common scale grid.
 wds=grid(h)
 fast=scan([f for _,f in bank],g,wds,tuple(i for i,_ in bank))
 for name in ('global','binarycos','support','area','excess'):
  score,loc,sel=chosen(fast[name],src)
  if name=='support':
   field=evidence(dict(bank)[sel],g)
   loc=refine(field[src],loc)
  out[name]=score,loc,sel
 timing.append(now()-start)
 start=now()
 best={}
 def save(name,s,b,k):
  if name not in best:
   best[name]=[np.zeros(m),np.zeros((m,4),'int32'),np.ones(m,'int32')]
  v,B,K=best[name];win=s>v+1e-8
  v[win]=s[win];B[win]=extend(b,k,h,w)[win];K[win]=k
 for op,f in bank:
  eq,n,d,den=trace.field(f,g);ok=eq|(n==0)
  u,v,_=boxmax.best(eq,np.ones_like(d),8);save('area_exact',u,v,op)
  if rich:
   weight=np.where(n>0,d/den,0.)
   all_match=rect(integral(ok),wds)==np.prod(wds[:,2:]-wds[:,:2],1)
   vals=np.where(all_match,rect(integral(weight[None]),wds),0)
   save('grid_F',vals.max(1),wds[vals.argmax(1)],op)
   u,v,_=boxmax.best(eq,np.log(m/np.maximum(1,n)),8)
   save('log',u,v,op)
 for name,q in best.items():out[name]=chosen(q,src)
 timing.append(now()-start)
 return out,a[src].copy(),b[src].copy(),timing

def pack(out,src,mask):
 names=tuple(out)
 vals=np.stack([out[n][0] for n in names])
 loc=np.asarray([out[n][1] for n in names],dtype='int16')
 op=np.asarray([out[n][2] for n in names],dtype='uint8')
 assert np.isfinite(vals).all() and np.all((loc[:,:2]>=0)&(loc[:,2:]<=128)&(loc[:,:2]<=loc[:,2:]))
 ranks=(vals>=vals[:,src,None]-1e-8).sum(1).astype('uint8')
 def area(x):return np.prod(x[:,2:]-x[:,:2],axis=1)
 hit=rect(integral(mask[None]),loc)[0]
 overlap=hit/(area(loc)+mask.sum()-hit)
 assert np.all((overlap>=0)&(overlap<=1))
 return names,vals,loc,op,ranks,overlap

def evaluate(job):
 # Per-image jobs permit independent reconstruction from saved maps, seeds and routes.
 j,maps,y,c,seed,nrep,cases,rich,sensitivity,bg,shadow=job
 bank=prepare(maps[:20],c,(1,3,5,7));rows=[]
 for rep,route in enumerate(draw(seed,nrep)):
  for case in cases:
   for positive in (True,False):
    base=bg[route.back-20] if bg is not None else None
    replacement=shadow[route.src] if shadow is not None else None
    g,mask=compose(maps,route,case,c,positive,background=base,shadow=replacement)
    out,inner,outer,elapsed=score(bank,g,y,c,route.src,rich,sensitivity)
    names,vals,loc,op,ranks,overlap=pack(out,route.src,mask)
    rows.append(dict(index=j,rep=rep,seed=seed,route=[route.src,route.back,route.ctrl,*route.bounds(),route.seed],
                     case=case,reuse=positive,product=g,mask=np.packbits(mask),scores=vals,loc=loc,op=op,
                     ranks=ranks,iou=overlap,inner=inner,outer=outer,elapsed=elapsed))
 return names,rows

def save(data,path):
 names=data[0][0]
 assert all(a==names for a,_ in data)
 rows=[row for _,group in data for row in group]
 tab={k:np.stack([r[k] for r in rows]) for k in rows[0]}
 tab['methods']=np.array(names)
 with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**tab)
 path.with_suffix('.tmp').replace(path)
 return len(rows)

def check():
 from scan import votes
 rng=np.random.default_rng(202)
 f=rng.integers(0,5,(28,128,128),dtype=np.uint8)
 y=f[22];m=np.zeros((128,128),bool);m[24:66,47:81]=1
 bank=prepare(f[:20],5,(1,3,5,7))
 g=votes(np.where(m,f[3],f[27]),5,3)
 p=rng.permutation(20);a,inner,outer,t=score(bank,g,y,5,3,True,True)
 b,_,_,_=score([(k,z[p]) for k,z in bank],g,y,5,np.flatnonzero(p==3)[0],True,True)
 names,vals,loc,op,ranks,overlaps=pack(a,3,m)
 assert ranks[0]==1 and overlaps[0]>.75 and op[0]==3
 for j,key in enumerate(names):
  assert np.allclose(a[key][0][p],b[key][0],atol=1e-8),key
  assert np.array_equal(a[key][1],b[key][1]),key
  assert abs(overlaps[j]-iou(a[key][1],m))<1e-11
  assert abs(rank(a[key][0])[3]*20-ranks[j])<1e-8
 print('panel checks',len(names),t)
if __name__=='__main__':check()
