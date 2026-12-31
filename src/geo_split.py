"""The split is made at GeoTIFF-sheet level, before extracting RGB chips."""
import hashlib
import numpy as np
from pathlib import Path
from itertools import combinations

VALID=[0,1,13,20,29,35]
TEST=[4,5,9,16,19,26,27,31,38,40]
def split(records):
    assert len(records)==41 and len({x['group'] for x in records})==41
    rec=sorted(records,key=lambda x:x['uid'])
    rects=[]; roles=[]
    for i,r in enumerate(rec):
        h,w=r['shape']
        (dx,dy,_),(_,_,_,x,y,_)=r['geo']
        assert dx==dy and dx in (.25,.5)
        rects.append((x,y-h*dy,x+w*dx,y))
        roles.append('val' if i in VALID else 'test' if i in TEST else 'train')
    def dist(u,v):
        gap=[max(0,u[j]-v[j+2],v[j]-u[j+2]) for j in range(2)]
        return float(np.hypot(*gap))
    distances=[(dist(rects[i],rects[j]),i,j) for i,j in combinations(range(len(rects)),2) if roles[i]!=roles[j]]
    assert min(distances)[0]>=1000, min(distances)
    return roles,min(distances)

def grid(h,w,tag,n):
    boxes=[(y,x) for y in range((h%512)//2,h-511,512) for x in range((w%512)//2,w-511,512)]
    assert n<=len(boxes)
    def key(yx):return hashlib.sha256(('geotrace-rs|'+tag+'|'+str(yx)).encode()).hexdigest()
    return sorted(boxes,key=key)[:n]

