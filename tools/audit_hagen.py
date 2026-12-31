"""Independent audit of exploratory Hagen adaptations against the primary R50.

python -B tools/audit_hagen.py RUN/benchmark RUN/hagen OUT [--workers 2]
python -B tools/audit_hagen.py --self-test

Only shared_windows.propose and shared_windows.pool are used for the common
candidate set. No fuzzy scorer, ground-truth labels or model weights are read.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sw = None
SOURCE = {
    'shared_windows.py':'15ca456f01d3cf397a346e5fe8d98c5d6ed10d7c31514f20659055cd585ae780',
    'boxmax.py':'1ab6f473b9637f4f85e8003437579ccbc98159febd14f27c9f755b0843cea51e',
    'boxmax.cpp':'a50fb865f6a0aea8d33ad156166bd1df13e482410c87bb6bdb09da1188525bd0',
    'exact_integer.py':'c48a457bd97dd94da275505e7655b43dfc8836ecc344496fbaf171afe6b521b2',
    'external.py':'48a5eeb02063c5e215eac396f2624d80e8b4945f722afb8de36416cbd7e5d957',
    'external_fast.py':'f0a61fbdc31702cd4c45c07965e5e306bc45bdfe61408bff2465957fc5a7e861'}


DATA = {'LandCover':(120,5,3),'Mass':(90,2,3),'DeepEarthMY':(112,7,4),'LoveDA':(120,7,4)}
PRIMARY = ('direct','mode3','noise64','mode7')
CHANGE = ('shift1','shift2','resample')
SUBSET = (3,4,7)  # positions in the frozen nine-condition change group
METHODS = ('Grid-Hagen','Grid-Z-Hagen','Shared-Hagen','Shared-Z-Hagen')
KERNELS = (1,3,5,7)
METRICS = ('TPR','FPR','IoU','gIoU','rankAUC')
TOL = 1e-8
RAW_ATOL = 5e-10
Z_ATOL = 1e-8
IOU_ATOL = 2e-13
M,SIDE = 20,128
WIDTH = 12


def require(test,msg):
    if not test:
        raise ValueError(msg)


def sha(path):
    require(path.is_file() and not path.is_symlink(),'missing or redirected input '+str(path))
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def setup(source):
    global sw
    source = source.resolve(strict=True)
    ext = {'win32':'.dll','darwin':'.dylib'}.get(sys.platform,'.so')
    hashes = {}
    for file,h in SOURCE.items():
        if file.endswith('.cpp') and not (source/file).exists():
            continue
        require(sha(source/file)==h,'unrecognized frozen source '+file)
        hashes[file] = h
    for stem in ('boxmax_native','libexternal_fast'):
        if (source/(stem+ext)).exists():
            hashes[stem+ext] = sha(source/(stem+ext))
    sys.path.insert(0,str(source))
    try:
        sw = importlib.import_module('shared_windows')
        for m in (sw,sw.boxmax,sw.exact_integer,sw.external,sw.external_fast):
            require(Path(m.__file__).resolve()==source/(m.__name__+'.py'),'unexpected module '+m.__name__)
    finally:
        sys.path.pop(0)
    return hashes


def checked(root,relative,hashes):
    p = root/relative
    require(p.resolve(strict=True)==p,'redirected artifact '+relative)
    h = sha(p)
    if hashes is not None:
        require(hashes.get(relative)==h,'manifest digest mismatch '+relative)
    return p,h


def receipt(root):
    p = root/'status.json'
    if not p.exists():
        return None,dict(available=False,digests='computed at verification time')
    h = sha(p)
    d = json.loads(p.read_text(encoding='utf-8-sig'))
    require(d.get('status')=='completed',str(p)+' unfinished')
    hashes = d.get('outputs')
    if not isinstance(hashes,dict) or not any(str(k).endswith('.npz') for k in hashes):
        hashes = None
    return hashes,dict(available=True,sha256=h,output_digests=hashes is not None)


def grid_locations():
    locations = {}
    for k in KERNELS:
        r = k//2
        locations[k] = {(max(0,y-r),max(0,x-r),min(128,y+d+r),min(128,x+d+r))
                        for d in (16,24,32,48,64,96,128)
                        for y in range(0,129-d,8) for x in range(0,129-d,8)}
    return locations


GRID = grid_locations()


def schedule(ds,group,start):
    n,_,step = DATA[ds]
    primary = group=='primary'
    ids = list(range(0,n,1 if primary else step))[start:start+WIDTH]
    require(group in ('primary','change') and ids and start%WIDTH==0,'bad batch')
    stride,reps,cases,selected = (4,2,PRIMARY,range(4)) if primary else (9,1,CHANGE,SUBSET)
    rows = []
    for local,j in enumerate(ids):
        seed = 150000+1000*list(DATA).index(ds)+j
        sources = np.random.default_rng([seed,1]).choice(20,2,replace=False)
        for rep in range(reps):
            rng = np.random.default_rng([seed,2,rep])
            host,control = rng.choice(8,2,replace=False)+20
            u,v = rng.random(2)
            h,w = rng.integers(26,47,2)
            route = list(map(int,(sources[rep],host,control,u*(129-h),v*(129-w),h,w,rng.integers(0,2**31))))
            for offset,case in zip(selected,cases):
                row = 2*((local*reps+rep)*stride+offset)
                for q in (0,1):
                    rows.append((row+q,j,rep,seed,route,case,q==0))
    return len(ids)*2*reps*stride,rows


def jobs():
    for ds,(n,_,step) in DATA.items():
        for group,count in [('primary',n),('change',len(range(0,n,step)))]:
            for start in range(0,count,WIDTH):
                yield ds,group,start


def majority(a,c,k):
    """Exact nearest-edge vote via integer box counts, lower class wins ties."""
    if k==1:
        return a
    pad = [(0,0)]*(a.ndim-2)+[(k//2,k//2)]*2
    ext = np.pad(a,pad,mode='edge')
    # The two leading zeros make the integral coordinates half-open.
    best = np.zeros_like(a,dtype=np.int32)
    out = np.zeros_like(a)
    for label in range(c):
        u = np.pad(ext==label,[(0,0)]*(a.ndim-2)+[(1,0)]*2)
        s = u.cumsum(-1,dtype=np.int32).cumsum(-2,dtype=np.int32)
        count = s[...,k:,k:]-s[...,:-k,k:]-s[...,k:,:-k]+s[...,:-k,:-k]
        out[count>best] = label
        np.maximum(best,count,out=best)
    return out


def product(maps,c,route,case,reuse):
    src,host,ctrl,y,x,h,w,seed = route
    mask = np.zeros((128,128),bool)
    mask[y:y+h,x:x+w] = True
    raw = np.where(mask,maps[src if reuse else ctrl],maps[host])
    g = majority(raw,c,{'direct':1,'mode7':7}.get(case,3))
    if case=='noise64':
        rng = np.random.default_rng(seed)
        where = rng.random(g.shape)<1/64
        delta = rng.integers(1,c,size=g.shape)
        g[where] = (g[where]+delta[where])%c
    if case in ('shift1','shift2'):
        cols = np.maximum(0,np.arange(SIDE)-int(case[-1]))
        g,mask = g[:,cols],mask[:,cols]
    if case=='resample':
        nearest = Image.Resampling.NEAREST
        g = np.asarray(Image.fromarray(g).resize((96,96),nearest).resize((128,128),nearest))
    return g,mask


def distances(a,labels):
    """Absent labels have no valid match, including at the map boundary."""
    return {int(k):distance_transform_edt(a!=k) for k in labels if np.any(a==k)}


def hagen(a,b,db=None):
    """Symmetric map on the whole field. Score = 2^(-max(d_ab,d_ba)/2)."""
    mismatch = a!=b
    result = np.ones(a.shape,dtype=np.float64)
    if not mismatch.any():
        return result
    if db is None:
        db = distances(b,np.unique(a[mismatch]))
    da = distances(a,np.unique(b[mismatch]))
    aa,bb = a[mismatch],b[mismatch]
    d = np.full((2,len(aa)),np.inf)
    for row,labels,lookup in ((0,aa,db),(1,bb,da)):
        for key,f in lookup.items():
            use = labels==key
            if use.any():
                d[row,use] = f[mismatch][use]
    r = np.maximum(*d)
    result[mismatch] = np.where(r<=4.,np.exp2(-.5*r),0.)
    return result


def window_means(maps,g,db,windows):
    # The full-map search above is intentionally performed before windowing.
    a = np.stack([hagen(f,g,db) for f in maps])
    p = np.pad(a,((0,0),(1,0),(1,0))).cumsum(1).cumsum(2)
    y,x,b,r = windows.astype(np.int64).T
    raw = ((p[:,b,r]-p[:,y,r])-(p[:,b,x]-p[:,y,x]))/((b-y)*(r-x))
    q = np.sort(raw,axis=0)
    mean = q.mean(0)
    sd = np.sqrt(np.mean((q-mean)**2,axis=0))
    return raw,(raw-mean)/(sd+.001)


def pick(values,loc,kernels,src):
    """All global maxima plus the declared identity's deterministic report."""
    peak = values.max(1)
    eligible = np.flatnonzero(values[src]>=peak[src]-TOL)
    def key(j):
        t,l,b,r = map(int,loc[j])
        return (-(b-t)*(r-l),int(kernels[j]),t,l,b,r)
    winner = min(eligible,key=key)
    return peak,loc[winner],int(kernels[winner])


def candidates(bank,g,k):
    return sw.pool(bank.shape,k,sw.propose(bank,g,k))


def recompute(get_bank,g,src):
    """Use the shared proposal geometry, with independent scoring and selection."""
    db = distances(g,np.unique(g))
    tiles = []
    for k in KERNELS:
        bank = get_bank(k)
        windows,reported,n = candidates(bank,g,k)
        raw,z = window_means(bank,g,db,windows)
        tiles.append((raw,z,reported,np.full(len(reported),k),np.arange(len(reported))<n))
    raw,z,boxes,ops,grid = [np.concatenate(parts,axis=1 if i<2 else 0)
                            for i,parts in enumerate(zip(*tiles))]
    return {key:pick(v[:,ix],boxes[ix],ops[ix],src)
            for key,v,ix in zip(METHODS,(raw,z,raw,z),(grid,grid,slice(None),slice(None)))}


def overlap(loc,mask):
    t,l,b,r = map(int,loc)
    require(0<=t<=b<=128 and 0<=l<=r<=128 and
            ((t<b and l<r) or (t,l,b,r)==(0,0,0,0)),'invalid half-open location '+str(loc))
    same = int(mask[t:b,l:r].sum())
    return same/(int(mask.sum())+(b-t)*(r-l)-same)


def verify_values(d,i,j,src,mask,method):
    v = d['scores'][i,j]
    require(v.shape==(M,) and np.isfinite(v).all(),method+' score vector')
    rank = int(np.count_nonzero(v>=v[src]-TOL))
    require(rank==d['ranks'][i,j],method+' rank')
    loc,k = tuple(map(int,d['loc'][i,j])),int(d['op'][i,j])
    require(k in KERNELS,method+' operator')
    iou = overlap(loc,mask)
    require(abs(iou-float(d['iou'][i,j]))<=IOU_ATOL,method+' IoU')
    if method!='F':
        require(any(loc),method+' empty window')
        if '-Z-' not in method:
            require(np.min(v)>=-RAW_ATOL and np.max(v)<=1+RAW_ATOL,method+' raw bound')
        else:
            require(np.max(np.abs(v))<=math.sqrt(M-1)+Z_ATOL,method+' standardized bound')
        if method.startswith('Grid-'):
            require(loc in GRID[k],method+' not a reported grid location')
    return rank,iou,loc,k


def verify_peaks(sample,d,i,columns):
    errors = {}
    for method,j in columns.items():
        scores,loc,k = sample[method]
        diff = np.abs(d['scores'][i,j]-scores)
        err = float(diff.max())
        require(err<=(Z_ATOL if '-Z-' in method else RAW_ATOL),
                f'{method} peak id={int(diff.argmax())} absolute difference {err:.12g}')
        require(np.array_equal(loc,d['loc'][i,j]) and k==d['op'][i,j],
                f"{method} winner recomputed {loc} k={k} vs stored {d['loc'][i,j]} k={d['op'][i,j]}")
        errors[method] = err
    return errors


def read_return(path,ids):
    n = len(ids)
    shapes = dict(indices=(n,),methods=(4,),scores=(n,4,20),loc=(n,4,4),op=(n,4),
                  ranks=(n,4),iou=(n,4),src=(n,))
    with np.load(path,allow_pickle=False) as z:
        require(set(shapes)<=set(z.files) and len(z.files)==len(set(z.files)),'return array roster')
        d = {k:z[k] for k in shapes}
    for k,shape in shapes.items():
        require(d[k].shape==shape,k+' return shape')
    require(d['indices'].dtype==np.int32 and np.array_equal(d['indices'],ids),'absolute file row indices')
    require(d['scores'].dtype==np.float64 and d['iou'].dtype.kind=='f','score / IoU type')
    for key in ('op','ranks','loc','src'):
        require(d[key].dtype.kind in 'iu',key+' integer type')
    names = d['methods'].astype(str).tolist()
    require(set(names)==set(METHODS),'Hagen method names')
    return d,{k:names.index(k) for k in METHODS}


def read_original(path,n,ids):
    with np.load(path,allow_pickle=False) as z:
        names = z['methods'].astype(str).tolist()
        require(len(set(names))==len(names) and 'F' in names,'primary method inventory')
        j = names.index('F')
        d = {}
        for key in ('index','rep','seed','route','case','reuse','mask','product','scores','op','ranks','loc','iou'):
            q = z[key]
            require(len(q)==n,'primary array length '+key)
            d[key] = q[ids,j:j+1] if key in ('scores','op','ranks','loc','iou') else q[ids]
    return d


def audit_rows(ds,plan,original,fuzzy,cols,maps,check_pool=True):
    n,c,_ = DATA[ds]
    require(maps.shape==(28,n,SIDE,SIDE) and maps.dtype==np.uint8,'primary map dimensions')
    d = original
    sampled,rows = [],[]
    extras = 0
    for i,(row,j,rep,seed,route,case,positive) in enumerate(plan):
        try:
            if not i or plan[i-1][1]!=j:
                block = np.ascontiguousarray(maps[:,j])
                require(block.max()<c,'map label range')
                cache = {1:block[:M]}
                def get_bank(k):
                    if k not in cache:
                        cache[k] = majority(block[:M],c,k)
                    return cache[k]
            src = route[0]
            require((d['index'][i],d['rep'][i],d['seed'][i],d['case'][i],d['reuse'][i])==
                    (j,rep,seed,case,positive) and np.array_equal(d['route'][i],route),'primary row identity or route')
            require(fuzzy['src'][i]==src,'declared identity')
            g,mask = product(block,c,route,case,positive)
            require(np.array_equal(g,d['product'][i]) and np.array_equal(np.packbits(mask),d['mask'][i]),
                    'frozen product or footprint')
            result = {'F':verify_values(d,i,0,src,mask,'F')[:2]}
            pool = {}
            for method,h in cols.items():
                rank,iou,loc,k = verify_values(fuzzy,i,h,src,mask,method)
                result[method] = rank,iou
                if check_pool and i>=2 and method.startswith('Shared-') and loc not in GRID[k]:
                    if k not in pool:
                        _,reported,ngrid = candidates(get_bank(k),g,k)
                        pool[k] = {tuple(q) for q in reported[ngrid:]}
                        extras += 1
                    require(loc in pool[k],method+' absent from shared candidates')
            for gkey,skey in zip(METHODS[:2],METHODS[2:]):
                require(np.all(fuzzy['scores'][i,cols[gkey]]<=fuzzy['scores'][i,cols[skey]]+TOL),
                        'shared superset monotonicity '+skey)
            if i<2:
                require(positive==(i==0),'sampling order')
                err = verify_peaks(recompute(get_bank,g,src),fuzzy,i,cols)
                sampled.append(dict(row=row,index=j,rep=rep,case=case,positive=positive,src=src,errors=err))
            rows.append((case,positive,result))
        except Exception as exc:
            raise ValueError(f'{ds} original row {row}, chip {j}, rep {rep}, {case}, '
                             f'positive={positive}, src={route[0]}: {exc}') from exc
    return rows,sampled,extras


_CACHE = {}


def audit_chunk(task):
    bench,fuzzy,old,new,check_pool,ds,group,start = task
    name = f'{group}_{start:03d}.npz'
    try:
        key = (bench,ds)
        if key not in _CACHE:
            _CACHE.clear()
            p,h = checked(bench,ds+'/R50/maps.npz',old)
            with np.load(p,allow_pickle=False) as z:
                _CACHE[key] = (z['maps'],h)
        maps,h = _CACHE[key]
        base,a = checked(bench,ds+'/R50/scores/'+name,old)
        test,b = checked(fuzzy,ds+'/'+name,new)
        n,plan = schedule(ds,group,start)
        ids = np.asarray([r[0] for r in plan],np.int32)
        d = read_original(base,n,ids)
        f,cols = read_return(test,ids)
        rows,sampled,extras = audit_rows(ds,plan,d,f,cols,maps,check_pool)
        return ds,rows,dict(dataset=ds,file=name,maps_sha256=h,original_sha256=a,return_sha256=b,
                            rows=len(rows),sampled=sampled,extra_pool_checks=extras)
    except Exception as exc:
        raise ValueError(ds+'/'+name+' '+str(exc)) from exc


def metrics(pos,neg):
    require(len(pos)==len(neg)>0,'unpaired observations')
    p,q = np.asarray(pos),np.asarray(neg)
    hit = p[:,0]==1
    positive,negative = p[:,0,None],q[None,:,0]
    auc = np.mean((positive<negative)+.5*(positive==negative))
    return dict(pairs=len(p),TP=int(hit.sum()),FP=int((q[:,0]==1).sum()),
                TPR=float(hit.mean()),FPR=float((q[:,0]==1).mean()),IoU=float(p[:,1].mean()),
                gIoU=float(np.mean(p[:,1]*hit)),rankAUC=float(auc))


def statistics(groups):
    for case in PRIMARY+CHANGE:
        for method in ('F',*METHODS):
            common = dict(bank='R50',group='primary' if case in PRIMARY else 'change',case=case,
                          method=method,provenance='primary' if method=='F' else 'exploratory_adaptation')
            all_ds = []
            for ds,(n,c,step) in DATA.items():
                pos,neg = [groups[ds,case,method,p] for p in (True,False)]
                expected = 2*n if case in PRIMARY else len(range(0,n,step))
                require(len(pos)==len(neg)==expected,f'{ds} {case} {method} pair count')
                info = metrics(pos,neg)
                all_ds.append(info)
                yield dict(dataset=ds,**common,**info)
            counts = {k:sum(row[k] for row in all_ds) for k in ('pairs','TP','FP')}
            values = {k:math.fsum(row[k] for row in all_ds)/4 for k in METRICS}
            yield dict(dataset='Macro',**common,**counts,**values)


def run(bench,fuzzy,out,workers,source,check_pool):
    bench,fuzzy,out = (p.resolve() for p in (bench,fuzzy,out))
    require(bench.is_dir() and fuzzy.is_dir() and bench!=fuzzy,'distinct input directories required')
    for src in (bench,fuzzy):
        require(not out.is_relative_to(src) and not src.is_relative_to(out),'output must be separate')
    require(1<=workers<=8,'use 1 to 8 audit workers')
    out.mkdir(exist_ok=True,parents=True)
    require(not any(out.iterdir()),'fresh output directory required')
    report = dict(status='running',scope='exploratory Hagen adaptations against stored GeoTrace scores, R50 only',
        citation='10.1080/13658810210157822',method='whole-map mutual label distance, radius 4, half-life 2',
        metrics='Positive IoU and rank-1 gated IoU. rankAUC includes half ties. Macro averages four datasets.',
        sampling='First selected positive and negative in every original file. Other peaks not recalculated.',
        audit_sha256=sha(Path(__file__)),numpy=np.__version__,workers=workers,
        all_non_grid_location_membership=check_pool,
        tolerances=dict(rank=TOL,peak_tie=TOL,raw=RAW_ATOL,standardized=Z_ATOL,iou=IOU_ATOL),
        files=[],products=0)
    begin = time.monotonic()
    def save():
        report['elapsed_s'] = time.monotonic()-begin
        tmp = out/'status.json.tmp'
        tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
        tmp.replace(out/'status.json')
    save()
    try:
        report['source_hashes'] = setup(source)
        report['native_proposal_search'] = sw.boxmax.HAS_NATIVE
        old,report['bench_receipt'] = receipt(bench)
        new,report['fuzzy_receipt'] = receipt(fuzzy)
        tasks = [(bench,fuzzy,old,new,check_pool,*job) for job in jobs()]
        require(len(tasks)==51,'expected 51 chunks')
        for ds in DATA:
            wanted = {f'{group}_{start:03d}.npz' for data,group,start in jobs() if data==ds}
            actual = {p.name for q in ('primary_*.npz','change_*.npz') for p in (fuzzy/ds).glob(q)}
            require(wanted==actual,ds+' batch inventory '+str(sorted(wanted^actual)))
        groups = defaultdict(list)
        def collect(stream):
            for ds,rows,log in stream:
                for case,positive,result in rows:
                    for method,value in result.items():
                        groups[ds,case,method,positive].append(value)
                report['files'].append(log)
                report['products'] += len(rows)
                save()
                print(f"{len(report['files'])}/51 {ds}/{log['file']} {report['products']} rows",flush=True)
        if workers==1:
            collect(map(audit_chunk,tasks))
        else:
            with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(source,)) as executor:
                collect(executor.map(audit_chunk,tasks))
        sampled = [r for log in report['files'] for r in log['sampled']]
        require(len(sampled)==102 and report['products']==7840,'incomplete audit')
        stats = list(statistics(groups))
        require(len(stats)==175,'incomplete summary')
        with (out/'stats.csv').open('x',encoding='utf8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(stats[0]))
            writer.writeheader()
            writer.writerows(stats)
        report.update(status='PASS',stats_sha256=sha(out/'stats.csv'),rows=len(stats),
            product_method_rank_iou_checks=report['products']*5,peak_products=len(sampled),
            peak_vector_entries=len(sampled)*M*4,
            max_abs_error={k:max(r['errors'][k] for r in sampled) for k in METHODS})
        save()
    except BaseException:
        report.update(status='FAIL',error=traceback.format_exc())
        save()
        raise


def self_test(source):
    """All mock files live in memory. No experiment inputs or outputs."""
    hashes = setup(source)
    def rejects(call,fragment):
        try:
            call()
        except ValueError as exc:
            require(fragment in str(exc),'unexpected self-test error '+str(exc))
        else:
            raise AssertionError('accepted invalid '+fragment)
    def stream(d):
        buf = io.BytesIO()
        np.savez_compressed(buf,**d)
        buf.seek(0)
        return buf
    rng = np.random.default_rng(233105)
    require(len(list(jobs()))==51 and sum(len(schedule(*v)[1]) for v in jobs())==7840,'schedule total')
    require([q[0] for q in schedule('LoveDA','change',0)[1][:6]]==[6,7,8,9,14,15],'sparse indices')
    require(schedule('Mass','primary',84)[0]==96,'last batch size')
    # Exhaustive Euclidean-distance reference on a small rectangle, including
    # a class present only on one side and no off-map neighbour.
    a = rng.integers(0,4,(10,13),dtype=np.uint8)
    b = rng.integers(0,3,(10,13),dtype=np.uint8)
    def brute(x,y,p):
        hits = np.argwhere(y==x[p])
        dist = min((math.dist(p,q) for q in hits),default=math.inf)
        return 2**(-dist/2) if dist<=4 else 0.
    ref = np.array([min(brute(a,b,p),brute(b,a,p)) for p in np.ndindex(a.shape)]).reshape(a.shape)
    np.testing.assert_allclose(hagen(a,b),ref,rtol=0,atol=2e-15)
    np.testing.assert_array_equal(hagen(b,a),hagen(a,b))
    x,y = np.zeros_like(a),np.zeros_like(a)
    x[0,0] = y[0,4] = 1
    require(hagen(x,y)[0,0]==.25,'inclusive radius')
    y[0,4],y[0,5] = 0,1
    require(hagen(x,y)[0,0]==0,'radius cutoff')
    windows = np.array([[0,0,2,4],[0,1,10,13],[2,5,6,8]])
    raw,z = window_means(np.stack([a,b,a]),b,distances(b,np.unique(b)),windows)
    np.testing.assert_allclose(raw[0],[ref[t:r,l:e].mean() for t,l,r,e in windows],atol=2e-14,rtol=0)
    np.testing.assert_allclose(z,(raw-raw.mean(0))/(.001+raw.std(0)),atol=1e-12,rtol=0)
    for k in KERNELS:
        pad = np.pad(a,k//2,mode='edge')
        target = np.array([np.bincount(pad[t:t+k,l:l+k].ravel()).argmax()
                           for t,l in np.ndindex(a.shape)]).reshape(a.shape)
        np.testing.assert_array_equal(majority(a,4,k),target)
    loc = np.array([[1,1,3,3],[1,0,5,5],[0,1,5,5],[0,0,4,5],[0,0,9,9]])
    val = np.array([[1,1-3e-9,1-4e-9,1-5e-9,1-1.1e-8]])
    peak,winner,k = pick(val,loc,np.array([1,3,1,1,1]),0)
    require(peak[0]==1 and k==1 and winner.tolist()==[0,0,4,5],'operator and location tie')
    # A fully uniform map gives every raw similarity 1, every Z similarity
    # zero, every rank 20 and the entire map as the preferred location.
    ds = 'Mass'
    nr,plan = schedule(ds,'change',0)
    plan = plan[:4]
    n = len(plan)
    maps = np.broadcast_to(np.uint8(0),(28,90,128,128))
    original = dict(methods=np.array(['F']),index=np.zeros(nr,int),rep=np.zeros(nr,int),
        seed=np.zeros(nr,int),route=np.zeros((nr,8),int),case=np.empty(nr,'U12'),
        reuse=np.zeros(nr,bool),mask=np.zeros((nr,2048),np.uint8),product=np.zeros((nr,128,128),np.uint8),
        scores=np.zeros((nr,1,20)),op=np.ones((nr,1),np.uint8),ranks=np.full((nr,1),20),
        loc=np.zeros((nr,1,4),np.int16),iou=np.zeros((nr,1)))
    shuffle = (3,0,2,1)
    f = dict(indices=np.array([v[0] for v in plan],np.int32),methods=np.array(METHODS)[list(shuffle)],
        scores=np.ones((n,4,20)),op=np.ones((n,4),np.uint8),ranks=np.full((n,4),20),
        loc=np.tile([0,0,128,128],(n,4,1)),iou=np.zeros((n,4)),src=np.zeros(n,np.int32))
    f['scores'][:,[0,3]] = 0.
    for i,(idx,j,rep,seed,route,case,positive) in enumerate(plan):
        for key,value in zip(('index','rep','seed','route','case','reuse'),plan[i][1:]):
            original[key][idx] = value
        _,mask = product(maps[:,j],2,route,case,positive)
        original['mask'][idx] = np.packbits(mask)
        f['iou'][i] = mask.mean()
        f['src'][i] = route[0]
    old = read_original(stream(original),nr,f['indices'])
    new,columns = read_return(stream(f),f['indices'])
    rows,sampled,extras = audit_rows(ds,plan,old,new,columns,maps)
    require(len(rows)==4 and len(sampled)==2 and not extras and not any(sampled[0]['errors'].values()),
            'synthetic end-to-end audit')
    rejects(lambda:read_return(stream(f),f['indices'][::-1]),'absolute file row')
    for key,ix,bad,msg in [('src',0,99,'declared identity'),('ranks',(0,0),1,'rank'),
                           ('loc',(0,1,2),129,'location'),('iou',(0,0),.5,'IoU')]:
        prior = new[key][ix]
        new[key][ix] = bad
        rejects(lambda:audit_rows(ds,plan,old,new,columns,maps),msg)
        new[key][ix] = prior
    aligned = {k:(new['scores'][0,j].copy(),new['loc'][0,j],int(new['op'][0,j])) for k,j in columns.items()}
    aligned[METHODS[0]][0][17] -= .001
    rejects(lambda:verify_peaks(aligned,new,0,columns),'peak id=17')
    scored = metrics([(1,.8),(2,.4)],[(1,.7),(3,.5)])
    np.testing.assert_allclose([scored[k] for k in METRICS],[.5,.5,.6,.4,.625])
    groups = {}
    for library,(count,_,step) in DATA.items():
        for case in PRIMARY+CHANGE:
            count_case = count*2 if case in PRIMARY else len(range(0,count,step))
            for key in ('F',*METHODS):
                groups[library,case,key,True] = [(1 if library=='Mass' else 2,1.)]*count_case
                groups[library,case,key,False] = [(2,1.)]*count_case
    table = list(statistics(groups))
    require(len(table)==175 and all(r['TPR']==.25 for r in table if r['dataset']=='Macro'),'macro weight')
    print(json.dumps(dict(status='PASS',synthetic_only=True,source_hashes=hashes,
                          native_proposal_search=sw.boxmax.HAS_NATIVE)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('bench','fuzzy','out'):
        parser.add_argument(label,type=Path,nargs='?')
    parser.add_argument('--src',type=Path,default=ROOT/'src',help='path to a frozen source tree')
    parser.add_argument('--workers',type=int,default=1,help='1 to 8 local audit workers')
    parser.add_argument('--skip-pool-diagnostics',action='store_true',
                        help='omit off-grid pool membership only outside the 102 fully recomputed rows')
    parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(args.src)
    else:
        if None in (args.bench,args.fuzzy,args.out):
            parser.error('bench, fuzzy and out are required')
        run(args.bench,args.fuzzy,args.out,args.workers,args.src,not args.skip_pool_diagnostics)
