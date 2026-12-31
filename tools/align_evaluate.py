from pathlib import Path
from collections import defaultdict
import csv, json
import numpy as np
import align_core as ac

R = Path(__file__).resolve().parents[1] / "out"
B = R / "benchmark"
O = R / "align"
DS={'LandCover':(120,3,5),'Mass':(90,3,2),'DeepEarthMY':(112,4,7),'LoveDA':(120,4,7)}

TAGS=['mode3','noise64','shift1','shift2','resample','diag','diag64']

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def jobs(ds):
 n,step,c=DS[ds];p=B/ds/'R50'
 maps=np.load(p/'maps.npz')['maps']
 assert maps.shape==(28,n,128,128)
 for g in read(p/'scores/complete.json'):
    if g['group'] not in ('primary','change'):continue
    for name in g['hashes']:
      with np.load(p/'scores'/name) as q:
        data={k:q[k] for k in ('case','index','route','rep','ranks','scores','loc','iou','op','product','mask','reuse')}
        assert q['methods'][0]=='F'
      tasks=defaultdict(list)
      for row,tag in enumerate(data['case']):
        if tag not in TAGS[:5]:continue
        j=int(data['index'][row]);src=int(data['route'][row,0]);rep=int(data['rep'][row]);pos=bool(data['reuse'][row])
        m=np.unpackbits(data['mask'][row]).reshape(128,128).astype(bool);pic=data['product'][row]
        b=dict(scores=data['scores'][row,0].tolist(),box=data['loc'][row,0].tolist(),k=int(data['op'][row,0]),iou=float(data['iou'][row,0]),rank=int(data['ranks'][row,0]))
        t=(0,int(tag[-1])) if tag.startswith('shift') else (0,0)
        y,x,h,w=map(int,data['route'][row,3:7])
        ref=np.zeros_like(m);ref[y:y+h,x:x+w]=True
        assert np.array_equal(m,ac.guard.shifted(ref,t))
        tasks[j].append((str(tag),rep,pos,src,pic,m,t,b))
        if j%step and not rep and tag in TAGS[:2]:
            rng=np.random.default_rng([20261230,41,list(DS).index(ds),j])
            vec=[(dy,dx) for dy in (-2,-1,1,2) for dx in (-2,-1,1,2)][rng.integers(16)]
            tasks[j].append(('diag' if tag=='mode3' else 'diag64',rep,pos,src,pic,m,vec,None))
      yield [(ds,j,maps[:20,j],c,vals) for j,vals in tasks.items()]

def summarize(raw):
 records=[json.loads(v) for v in raw.read_text().splitlines()]
 assert len(records)==5560
 out=[]
 for tag in TAGS:
    for stage in ('before','after'):
        byds=[]
        for ds,(n,step,c) in DS.items():
            values=[v for v in records if v['case']==tag and v['dataset']==ds]
            by={(v['index'],v['rep'],v['reuse']):v for v in values}
            count=(2*n if tag in TAGS[:2] else (n-n//step if tag.startswith('diag') else n//step))
            assert len(by)==len(values)==2*count
            assert set(by)=={(i,t,p) for i in range(n) for t in range(2 if tag in TAGS[:2] else 1) for p in (True,False)
                           if tag in TAGS[:2] or (i%step!=0)==tag.startswith('diag')}
            pos=[v for v in values if v['reuse']]
            neg=[by[v['index'],v['rep'],False] for v in pos]
            assert len(pos)==len(neg)==count
            assert all(p['source']==q['source'] and p['truth']==q['truth'] for p,q in zip(pos,neg))
            x,y=[np.array([v[stage]['rank'] for v in s]) for s in [pos,neg]]
            z=np.array([v[stage]['iou'] for v in pos])
            a=x[:,None]-y[None,:]
            r=dict(TPR=(x==1).mean(),FPR=(y==1).mean(),IoU=z.mean(),gIoU=(z*(x==1)).mean(),rankAUC=(a<0).mean()+.5*(a==0).mean())
            if stage=='after':
                r.update(exact=np.mean([v['truth']==v['estimated'] for v in values]),ties=np.mean([np.sum(np.asarray(v['counts'])==np.max(v['counts']))>1 for v in values]))
            else:
                if tag in TAGS[:5]:
                    with (R/'report/methods.csv').open(encoding='utf8') as f:
                        orig=next(t for t in csv.DictReader(f) if t['method']=='F' and t['group'] in ('primary','change') and t['dataset']==ds and t['case']==tag)
                    assert all(abs(float(orig[k])-r[k])<1e-10 for k in r)
            byds.append(dict(dataset=ds,case=tag,phase=stage,pairs=count,exact='',ties='',**{k:v for k,v in r.items() if k not in ('exact','ties')}))
            byds[-1].update(r)
        out.extend(byds)
        out.append(dict(dataset='Macro',case=tag,phase=stage,pairs=sum(t['pairs'] for t in byds),**{k:np.mean([t[k] for t in byds]) for k in r}))
 with (O/'summary.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
