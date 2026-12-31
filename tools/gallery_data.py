"""Extract the entire first-per-state record before looking at scores. No re-ranking."""
import numpy as np,sys,hashlib,json,csv
from pathlib import Path
from scipy.ndimage import uniform_filter

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def voted(f,k):
 def counts(c):return np.rint(uniform_filter((f==c).astype(float),size=(1,k,k),mode='nearest')*k*k)
 return np.stack([counts(c) for c in range(7)]).argmax(0)
def extract(folder,dest):
 d=Path(folder)/'DeepEarthMY'
 vis=np.load(d/'visual.npz'); roster=json.loads((d/'roster.json').read_text())['test']
 primary=json.loads((d/'R50/scores/complete.json').read_text())[0]
 assert primary['group']=='primary' and list(vis['index'])==list(range(0,112,16))
 maps=np.load(d/'R50/maps.npz')['maps']
 assert maps.shape==(28,112,128,128)
 output=[]
 for j,im in zip(vis['index'],vis['rgb']):
    state=roster[j]['grouper']
    assert not any(x['grouper']==state for x in roster[:j])
    name=f'primary_{j//12*12:03d}.npz'
    path=d/'R50/scores'/name
    assert sha(path)==primary['hashes'][name]
    with np.load(path) as batch:
        def locate(tag,positive):
            choices=np.flatnonzero((batch['index']==j)&(batch['case']==tag)&(batch['rep']==0)&(batch['reuse']==positive))
            assert len(choices)==1
            return int(choices[0])
        i=locate('noise64',True);p=locate('mode3',True);q=locate('noise64',False)
        assert np.array_equal(batch['route'][i],batch['route'][p]) and np.array_equal(batch['route'][i],batch['route'][q])
        src,back,ctrl,a,b,h,w,seed=batch['route'][i]
        gold=np.zeros((128,128),dtype=bool);gold[a:a+h,b:b+w]=True
        assert np.array_equal(np.packbits(gold),batch['mask'][i])
        assert list(batch['methods'][:2])==['F','D']
        g=batch['product'][i];f=maps[:20,j];k=batch['op'][i,0]
        r=voted(f,int(k))
        n=(r==g).sum(0)
        evidence=np.select([n==20,n==0,r[src]==g],[0,1,2],default=3).astype('uint8')
        pred=batch['loc'][i,:2];ranks=batch['ranks'][i,:2];iou=batch['iou'][i,:2]
        for loc,rank,score,peaks in zip(pred,ranks,iou,batch['scores'][i,:2]):
            assert (peaks>=peaks[src]-1e-8).sum()==rank
            y,x,bot,right=loc;hyp=np.zeros_like(gold);hyp[y:bot,x:right]=True
            assert abs((hyp&gold).sum()/(hyp|gold).sum()-score)<1e-9
        output.append(dict(state=state,uid=roster[j]['uid'],image=im,source=f[src],product=g,field=evidence,ref=np.array([a,b,a+h,b+w]),
                           pred=pred,ranks=ranks,iou=iou,k=k,sample=j,rep=0,role='noise64',nominee=src,score_hash=sha(path)))
 assert len(output)==len({x['state'] for x in output})==7
 with Path(dest).open('xb') as stream:np.savez_compressed(stream,**{k:np.stack([row[k] for row in output]) for k in output[0]})
 print(dest,sha(Path(dest)))
if __name__=='__main__':extract(*sys.argv[1:])
