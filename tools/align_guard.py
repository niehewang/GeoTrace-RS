"""Independent, read-only checks for an estimated translation of a label bank.

Indices are (dy, dx). A positive dy moves content down in delivery coordinates,
and a positive dx moves content to the right. Only the original unfiltered
20-model bank enters verify(). No footprint, source index or labels are used.

python -B -W error tools/align_guard.py --self-test
"""
import argparse
import json
import numpy as np


SIDE = 128
CENTRE = np.arange(3,125,dtype=np.int64)
SHIFTS = tuple((y,x) for y in range(-2,3) for x in range(-2,3))
KERNELS = (1,3,5,7)
SHAPE = (20,SIDE,SIDE)
MAX_COUNT = SHAPE[0]*len(CENTRE)**2


def _require(ok,reason):
    if not ok:
        raise ValueError(reason)


def _labels(a,shape,name):
    a = np.asarray(a)
    _require(a.shape==shape and a.dtype.kind in 'iub',name+' expected integer hard maps '+str(shape))
    return a


def _offset(offset):
    a = np.asarray(offset)
    _require(a.shape==(2,) and a.dtype.kind in 'iu','offset must be an integer pair (dy, dx)')
    pair = tuple(map(int,a))
    _require(pair in SHIFTS,'offset outside [-2, 2] per axis')
    return pair


def _coordinates(pixels,pair):
    dy,dx = pair
    yy = np.clip(pixels[:,None]-dy,0,SIDE-1)
    xx = np.clip(pixels[None,:]-dx,0,SIDE-1)
    return yy,xx


def reference(f,g):
    """Recount every identity and central pixel using explicit input coordinates."""
    f = _labels(f,SHAPE,'f')
    g = _labels(g,SHAPE[1:],'g')
    delivery = g[CENTRE[:,None],CENTRE[None,:]]
    scores = np.empty((5,5),dtype=np.int64)
    for dy,dx in SHIFTS:
        y,x = _coordinates(CENTRE,(dy,dx))
        scores[dy+2,dx+2] = np.count_nonzero(f[:,y,x]==delivery)
    def priority(pair):
        dy,dx = pair
        return (-int(scores[dy+2,dx+2]),dy*dy+dx*dx,dy,dx)
    return scores,min(SHIFTS,key=priority)


def verify(f,g,counts,offset):
    """Return True on exact agreement, else raise ValueError with a diagnostic.

    counts[dy+2,dx+2] is a total over 20 x 122 x 122 trials. Integral values
    stored as floats are accepted only when exactly equal to the recomputation.
    """
    observed = np.asarray(counts)
    _require(observed.shape==(5,5) and observed.dtype.kind in 'iuf','counts must be a real 5 x 5 matrix')
    _require(np.isfinite(observed).all() and observed.min()>=0 and observed.max()<=MAX_COUNT,
             'invalid count range or overflow')
    pair = _offset(offset)
    expected,winner = reference(f,g)
    bad = np.argwhere(observed!=expected)
    if len(bad):
        y,x = map(int,bad[0])
        raise ValueError(f'{len(bad)} count mismatches, first (dy,dx)=({y-2},{x-2}) '
                         f'expected {expected[y,x]}, got {observed[y,x]}')
    _require(pair==winner,f'offset (dy,dx) expected {winner}, got {pair} at peak {int(expected.max())}')
    return True


def shifted(f,offset):
    """Move an already filtered map or bank, clipping each source coordinate."""
    a = np.asarray(f)
    _require(a.shape in (SHAPE,SHAPE[1:]),'expected one map or a 20-map bank')
    a = _labels(a,a.shape,'f')
    y,x = _coordinates(np.arange(SIDE,dtype=np.int64),_offset(offset))
    return a[...,y,x]


def verify_bank(before,after,offset):
    """Optional full-border check on two sequences of (kernel, filtered bank).

    A count table cannot detect a wrong border extension on the full maps.
    Verify movement of each frozen filtered output separately, in order.
    """
    pair = _offset(offset)
    a,b = list(before),list(after)
    _require(tuple(k for k,_ in a)==tuple(k for k,_ in b)==KERNELS,'kernel roster or order')
    for (k,old),(_,new) in zip(a,b):
        expected = shifted(_labels(old,SHAPE,'input bank'),pair)
        actual = _labels(new,SHAPE,'output bank')
        wrong = np.argwhere(expected!=actual)
        if len(wrong):
            i,y,x = map(int,wrong[0])
            raise ValueError(f'kernel {k}, id {i}, delivery ({y},{x}) expected '
                             f'{expected[i,y,x]}, got {actual[i,y,x]}')
    return True


def self_test():
    """Synthetic cross-check with padded slices, independent of coordinate lookup."""
    def expect_failure(fn,fragment):
        try:
            fn()
        except ValueError as exc:
            _require(fragment in str(exc),'wrong rejection '+str(exc))
        else:
            raise AssertionError('accepted '+fragment)
    def edge_move(a,dy,dx):
        pad = [(0,0)]*(a.ndim-2)+[(2,2),(2,2)]
        b = np.pad(a,pad,mode='edge')
        return b[...,2-dy:130-dy,2-dx:130-dx]
    def counts_by_slice(a,b):
        return np.array([np.sum(a[:,3-y:125-y,3-x:125-x]==b[3:125,3:125],dtype=np.int64)
                         for y in range(-2,3) for x in range(-2,3)]).reshape(5,5)
    rng = np.random.default_rng(201314)
    base = rng.integers(0,7,SHAPE[1:],dtype=np.uint8)
    f = np.repeat(base[None],20,axis=0)
    f.flags.writeable = False
    for dy,dx in SHIFTS:
        g = edge_move(base,dy,dx)
        g.flags.writeable = False
        q = counts_by_slice(f,g)
        _require(q[dy+2,dx+2]==297680 and np.sum(q==q.max())==1,'peak or center size')
        verify(f,g,q,(dy,dx))
        np.testing.assert_array_equal(shifted(base,(dy,dx)),g)
    # A change outside the central evaluation region must never alter voting.
    pair = (2,-1)
    g = edge_move(base,*pair)
    q = counts_by_slice(f,g)
    border = np.ones(g.shape,bool)
    border[3:125,3:125] = False
    g[border] = 250
    verify(f,g,q,pair)
    clipped = f.copy()
    clipped[:,[0,-1],:] = 255
    clipped[:,:,[0,-1]] = 255
    verify(clipped,g,q,pair)
    # A one-pixel change at the included endpoint is counted once per ID.
    g[124,124] = 251
    reduced = counts_by_slice(f,g)
    _require(reduced[4,1]==MAX_COUNT-20,'last included pixel')
    verify(f,g,reduced,pair)
    expect_failure(lambda:verify(f,g,q,pair),'count mismatches')
    expect_failure(lambda:verify(f,g,reduced.T,pair),'count mismatches')
    expect_failure(lambda:verify(f,g,reduced,(-2,1)),'offset (dy,dx)')
    expect_failure(lambda:verify(f,g,reduced,pair[::-1]),'offset (dy,dx)')
    expect_failure(lambda:verify(f[:19],g,reduced,pair),'f expected')
    expect_failure(lambda:verify(f,g,reduced,(3,0)),'outside')
    expect_failure(lambda:verify(f,g,reduced[:4],pair),'5 x 5')
    expect_failure(lambda:verify(f,g,reduced.astype(float)*np.nan,pair),'overflow')
    # Any offset fits a constant image and none fits the opposite constant.
    zero = np.zeros(SHAPE,np.uint8)
    for label,level in [(0,MAX_COUNT),(1,0)]:
        b = np.full(SHAPE[1:],label,np.uint8)
        scores = np.full((5,5),level,np.int32)
        verify(zero,b,scores,(0,0))
        expect_failure(lambda:verify(zero,b,scores,(-2,-2)),'offset (dy,dx)')
    # Encode every offset uniquely modulo 25. Two ten-identity subsets
    # each achieve their exact maximum at a different shift.
    y,x = np.indices(SHAPE[1:])
    ramp = lambda dy,dx: ((5*(y+dy)+x+dx)%25).astype(np.uint8)
    for first,second,winner in [((-2,-2),(1,1),(1,1)),((1,2),(2,-1),(1,2)),
                                ((-1,2),(-1,-2),(-1,-2)),((0,-2),(-1,-1),(-1,-1))]:
        a = np.stack([ramp(*first)]*10+[ramp(*second)]*10)
        target = ramp(0,0)
        q = counts_by_slice(a,target)
        _require(np.sum(q==MAX_COUNT//2)==2,'controlled tie')
        verify(a,target,q,winner)
        verify(a[rng.permutation(20)],target,q,winner)
    # Test all four post-filter banks. A cyclic roll agrees in the center,
    # yet uses invalid opposite-edge values on the border.
    before = [(k,rng.integers(0,7,SHAPE,dtype=np.uint8)) for k in KERNELS]
    after = [(k,edge_move(v,*pair)) for k,v in before]
    verify_bank(before,after,pair)
    swapped = [(k,edge_move(v,*pair[::-1])) for k,v in before]
    expect_failure(lambda:verify_bank(before,swapped,pair),'kernel 1')
    wrong = after[:3]+[(7,np.roll(before[3][1],pair,axis=(-2,-1)))]
    expect_failure(lambda:verify_bank(before,wrong,pair),'kernel 7')
    expect_failure(lambda:verify_bank(before,after[::-1],pair),'roster')
    return dict(status='PASS',synthetic_only=True,offsets=25,two_way_ties=4,constant_cases=2,
                trials_per_offset=MAX_COUNT,kernels=KERNELS)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true',required=True)
    parser.parse_args()
    print(json.dumps(self_test()))
