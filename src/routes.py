"""Reconstructible routing for aligned hard-label land-cover products."""
import numpy as np
from scan import votes,integral,rect
from witness import footprint
from scipy.ndimage import maximum_filter,minimum_filter
from PIL import Image
from dataclasses import dataclass
@dataclass(frozen=True)
class Route:
    seed:int
    src:int
    back:int
    ctrl:int
    u:float
    v:float
    h:int
    w:int
    m:int=20
    def bounds(self,h=None,w=None):
        h=h or self.h;w=w or self.w
        return (int(self.u*(129-h)),int(self.v*(129-w)),h,w)

def draw(seed,replicas=2,m=20):
    """Fork random streams so postprocessing never consumes an identity index as a seed."""
    source=np.random.default_rng(np.random.SeedSequence([seed,1]))
    assert 1<=replicas<=2 and m>=2
    srcs=source.choice(m,2,replace=False)[:replicas]
    out=[]
    for rep,src in enumerate(srcs):
        rng=np.random.default_rng(np.random.SeedSequence([seed,2,rep]))
        back,ctrl=map(int,rng.choice(np.arange(m,m+8),size=2,replace=False))
        u,v=map(float,rng.random(2))
        h,w=map(int,rng.integers(26,47,size=2))
        edit=int(rng.integers(0,2**31))
        out.append(Route(edit,int(src),back,ctrl,u,v,h,w,m))
    return out
def boundary(f):
    return maximum_filter(f,size=3,mode='nearest')!=minimum_filter(f,size=3,mode='nearest')
def mask_for(route,case,base):
    mode='rect';a,b,h,w=route.bounds()
    if case.startswith('side'):
        side=int(case[4:]);a,b,h,w=route.bounds(side,side)
    elif case=='thin':
        a,b,h,w=route.bounds(12,90)
    elif case=='notched':mode='notch'
    elif case=='oval':mode='oval'
    elif case=='separate':
        x=np.zeros((128,128),bool)
        y=int(103*route.u);l=int(28*route.v)
        x[y:y+26,l:l+26]=1;x[102-y:128-y,102-l:128-l]=1
        return x
    elif case=='edge':a=0
    elif case in ('complex','plain'):
        # A host may buy a replacement where its own map has many edges.
        # No enrolled map, truth mask or score participates.
        windows=np.asarray([(u,v,u+h,v+w) for u in range(0,129-h,4) for v in range(0,129-w,4)])
        field=rect(integral(boundary(base)[None]),windows)[0]
        i=int(field.argmax() if case=='complex' else field.argmin())
        a,b=map(int,windows[i,:2])
    return footprint(128,mode,(a,b),(h,w))
def apply(raw,mask,case,c,seed):
    k={'direct':1,'mode5':5,'mode7':7,'mode9':9}.get(case,3)
    y=votes(raw,c,k)
    if case in ('noise256','noise64','noise16','regular'):
        rng=np.random.default_rng(seed)
        a=rng.random(mask.shape)
        if case=='regular':
            where=np.zeros(mask.shape,bool)
            where[(seed%8)::8,((seed//8)%8)::8]=True
        else:where=a<(1/int(case[5:]))
        changes=np.where(where,rng.integers(1,c,size=mask.shape),0)
        y=((y+changes)%c).astype('uint8')
    if case in ('shift1','shift2'):
        shift=int(case[-1])
        # Shift delivered labels and evaluation coordinates together.
        move=lambda z:np.pad(z[:,:-shift],((0,0),(shift,0)),mode='edge')
        y,mask=move(y),move(mask)
    if case=='resample':
        im=Image.fromarray(y)
        y=np.array(im.resize((96,96),Image.Resampling.NEAREST).resize((128,128),Image.Resampling.NEAREST))
    if case=='twice':y=votes(y,c,3)
    return y,mask
def compose(maps,route,case,c,reuse,*,background=None,shadow=None):
    assert maps.ndim==3 and maps.shape[1:]==(128,128) and maps.dtype==np.uint8
    base=maps[route.back] if background is None else background
    mask=mask_for(route,case,base)
    source=maps[route.src] if shadow is None else shadow
    cut=np.where(mask,source if reuse else maps[route.ctrl],base)
    return apply(cut,mask,case,c,route.seed)
def preservation(f,g,src,box,classes,denominator=64):
    """Conditional feasibility of an already selected F rectangle after iid random edits."""
    from math import exp
    a,b,c,d=box
    if a==c or b==d:return np.nan
    x=f[:,a:c,b:d];y=g[a:c,b:d];mine=x[src]
    assert np.all((mine==y)|~(x==y).any(0))
    competitors=sum(((x==u).any(0)&(mine!=u)&(y!=u)).astype('int16') for u in range(classes))
    return exp(float(np.log1p(-competitors.astype(float)/(denominator*(classes-1))).sum()))
