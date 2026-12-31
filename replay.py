"""Index the input archives, train the model banks and run the comparison studies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
NATURAL = 'imagenetv2-matched-frequency.tar.gz'
OUT = ROOT / 'out' / 'benchmark'
DATA = {'LandCover': (41, 800, 120), 'Mass': (151, 1233, 90),
        'DeepEarthMY': (4007, 2344, 112), 'LoveDA': (4191, 2522, 120)}
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tools')]


def check(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def write(path, obj):
    with path.open('x', encoding='utf-8') as file:
        json.dump(obj, file, allow_nan=False, sort_keys=True)


def index(name, md, hd, np):
    from PIL import Image
    rows = md.records(name, ASSETS)
    check(len(rows) == DATA[name][0], 'unexpected native inventory')
    with md.cached_archives():
        for r in rows:
            if name == 'LandCover':
                with zipfile.ZipFile(ASSETS/r['archive']) as z:
                    with z.open(r['image']) as buf, Image.open(buf) as im:
                        r['geo'] = [list(im.tag_v2[t]) for t in (33550, 33922)]
            x, y = md.read(r, ASSETS)
            check(x.shape[:2] == y.shape, 'wrong paired shape')
            r['shape'] = list(y.shape)
            labels = list(range(len(md.CLASS_NAMES[name]))) + [255]
            r['counts'] = np.bincount(y.ravel(), minlength=256)[labels].tolist()
            check(sum(r['counts']) == y.size, 'unsupported label')
            r['pixel_sha256'] = hashlib.sha256(x).hexdigest()
            r['label_sha256'] = hashlib.sha256(y).hexdigest()
            del x, y
    train, test = hd.protocol(name, rows)
    check((len(train), len(test)) == DATA[name][1:], 'wrong split')
    check({e['record']['pixel_sha256'] for e in train}.isdisjoint(
          {e['record']['pixel_sha256'] for e in test}), 'duplicated pixels across roles')
    print(name, 'verified', len(train), len(test), flush=True)
    return {'name': name, 'records': rows}


def inputs():
    import numpy as np
    import maps_data as md
    import holdout_data as hd
    from verify_inputs import digest
    pins = json.loads((ASSETS/'checksums.json').read_text(encoding='utf-8'))
    archives = {file for name in DATA for file in md._ARCHIVES[name]}
    check(set(pins) == archives, 'supply exactly five independent archive checksums')
    for file in sorted(archives):
        check(digest(ASSETS/file) == pins[file], 'archive checksum mismatch '+file)
    return {name: index(name, md, hd, np) for name in DATA}, pins


def verify_branch(suite, seg, name, kind):
    path = OUT/name/kind
    n = DATA[name][2]
    models = json.loads((path/'quality.json').read_text())
    check(len(models) == 28 and len({m['weights'] for m in models}) == 28, 'model count')
    check(suite.panel(path).shape == (28, n, 128, 128), 'map count')
    for i, model in enumerate(models):
        for k, pattern in [('weights','model%02d.pt'), ('pred','pred%02d.npz')]:
            check(model[k] == seg.sha(path/'weights'/(pattern%i)), 'model or prediction checksum')
    reports = json.loads((path/'scores/complete.json').read_text())
    expected = list(suite.groups(name, kind, n))
    check(len(reports) == len(expected), 'group count')
    for q, (label, ids, cases, reps, _, _) in zip(reports, expected):
        check(q['group'] == label and q['indices'] == list(ids) and q['cases'] == list(cases)
              and q['replicas'] == reps and q['rows'] == len(ids)*len(cases)*reps*2,
              'incomplete evaluation')
        check(set(q['hashes']) == {label+'_%03d.npz'%j for j in range(0,len(ids),12)}, 'chunks')
        for f,h in q['hashes'].items():
            check(seg.sha(path/'scores'/f) == h, 'chunk checksum')
    return [name, kind, sum(q['rows'] for q in reports)]


def train():
    import platform, PIL, scipy, torch, torchvision, numpy as np
    import panel_fit as fit, panel_suite as suite, segmodels as seg, panel_score
    import boxmax, softbox, external_fast
    check(boxmax.HAS_NATIVE and softbox.HAS_NATIVE and external_fast.HAS_NATIVE,
          'build all native kernels first')
    versions = [platform.python_version(), torch.__version__, torchvision.__version__,
                np.__version__, scipy.__version__, PIL.__version__]
    check(versions == ['3.10.20','2.5.1+cu121','0.20.1+cu121','2.2.6','1.15.1','12.2.0'],
          'version drift '+str(versions))
    import shutil
    check(not OUT.exists() and shutil.disk_usage(ROOT).free > 45e9, 'fresh output and free space needed')
    check(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 60*1024**3, 'GPU capacity')
    torch.set_num_threads(3)
    for file, h in seg.WEIGHTS.values():
        check(seg.sha(seg.ARCHIVE/file) == h, 'encoder checksum')
    panel_score.check()
    dbs, pins = inputs()
    rgb, names = fit.natural(ASSETS/NATURAL)
    OUT.mkdir(parents=True)
    write(OUT/'natural.json', {'archive':fit.NATURAL, 'ids':names})
    verified = []
    for name, db in dbs.items():
        stream = fit.panels(name, db, ASSETS, OUT/name, suite.CLASSES[name],
                            130001+suite.CODES[name]*1000, rgb, seg.ARCHIVE)
        for kind in stream:
            check(shutil.disk_usage(ROOT).free > 45e9, 'low disk')
            cmd = [sys.executable, '-B', '-u', 'src/panel_suite.py', str(OUT/name), kind, '6']
            subprocess.run(cmd, env={**os.environ, 'CUDA_VISIBLE_DEVICES':''}, check=True)
            verified.append(verify_branch(suite, seg, name, kind))
            write(OUT/name/kind/'scoring.json', {'status':'completed','exit':0,'origin':'local replay'})
        torch.cuda.empty_cache()
    check([r[:2] for r in verified] == [[n,k] for n in DATA for k in suite.FAMILIES], 'branch order')
    write(OUT/'verified.json', verified)
    all_files = {p.relative_to(OUT).as_posix():seg.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    write(OUT/'all_files.json', all_files)
    outputs = {k:v for k,v in all_files.items() if '/weights/' not in k}
    outputs['all_files.json'] = seg.sha(OUT/'all_files.json')
    write(OUT/'status.json', dict(status='completed', origin='local replay', inputs=pins,
                                  versions=versions, outputs=outputs))


def hagen():
    from multiprocessing import get_context
    from verify_inputs import digest
    import numpy as np
    from fuzzy_run import split, measure, METRICS
    import fuzzy_map, boxmax
    check(fuzzy_map.HAS_NATIVE and boxmax.HAS_NATIVE, 'build all native kernels first')
    meta = json.loads((OUT/'status.json').read_text())
    check(meta['status'] == 'completed' and meta['origin'] == 'local replay', 'fresh local run required')
    def checked(p):
        check(digest(p) == meta['outputs'][p.relative_to(OUT).as_posix()], 'input drift')
        return p
    dest = OUT.parent/'hagen'
    dest.mkdir()
    outputs = {}
    count = 0
    with get_context('spawn').Pool(6) as pool:
        for ds, (_, _, n) in DATA.items():
            folder = OUT/ds/'R50'
            with np.load(checked(folder/'maps.npz'), allow_pickle=False) as a:
                maps = a['maps']
            check(maps.shape == (28,n,128,128), 'map shape')
            (dest/ds).mkdir()
            groups = json.loads(checked(folder/'scores/complete.json').read_text())
            for g in groups:
                if g['group'] not in ('primary','change'):
                    continue
                for name in sorted(g['hashes']):
                    p = checked(folder/'scores'/name)
                    groups_out = pool.map(measure, split(ds,p,maps), chunksize=1)
                    rows = sorted(sum(groups_out,[]), key=lambda t:t[0])
                    ii,scores,loc,op,ranks,overlap,src = map(np.stack,zip(*rows))
                    out = dest/ds/name
                    with out.open('xb') as f:
                        np.savez_compressed(f,indices=ii.astype('int32'),methods=np.array(METRICS),
                            scores=scores,loc=loc,op=op,ranks=ranks,iou=overlap,src=src.astype('int16'))
                    outputs[ds+'/'+name] = digest(out)
                    count += len(ii)
    check(count == 7840, 'incomplete exploratory contrast')
    write(dest/'status.json', dict(status='completed', origin='local replay', n=count, outputs=outputs))


def alignment_libraries():
    import boxmax, softbox, exact_integer, scan, trace, witness
    import align_guard, align_core, align_evaluate
    for folder, modules in [('src',(boxmax,softbox,exact_integer,scan,trace,witness)),
                            ('tools',(align_guard,align_core,align_evaluate))]:
        for m in modules:
            check(Path(m.__file__).resolve() == ROOT/folder/(m.__name__+'.py'),
                  'unexpected alignment module '+m.__name__)
    check(boxmax.HAS_NATIVE and __debug__, 'native rectangle search and assertions required')


def align():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from verify_inputs import digest
    import shutil
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU-only registration required')
    alignment_libraries()
    import align_evaluate as ae
    dest = OUT.parent/'align'
    check(ae.B == OUT and ae.O == dest and ae.R == OUT.parent, 'unexpected output roots')
    check(not dest.exists() and shutil.disk_usage(ROOT).free > 2e9, 'fresh registration output required')
    meta = ae.read(OUT/'status.json')
    check(meta['status'] == 'completed' and meta['origin'] == 'local replay', 'local maps required')
    report = ae.read(OUT.parent/'report/status.json')
    methods = OUT.parent/'report/methods.csv'
    check(report['complete'] and report['files']['methods.csv'] == digest(methods), 'baseline report drift')
    prior = ae.read(OUT.parent/'hagen_audit/status.json')
    check(prior['status'] == 'PASS' and prior['stats_sha256'] == digest(OUT.parent/'hagen_audit/stats.csv'),
          'local exploratory comparison required')
    def checked(path):
        h = digest(path)
        check(h == meta['outputs'][path.relative_to(OUT).as_posix()], 'registration input drift')
        return h
    for name in DATA:
        branch = OUT/name/'R50'
        checked(branch/'maps.npz')
        catalog = branch/'scores/complete.json'
        checked(catalog)
        groups = [g for g in ae.read(catalog) if g['group'] in ('primary','change')]
        check([g['group'] for g in groups] == ['primary','change'], 'missing registration group')
        for g in groups:
            for file,h in g['hashes'].items():
                check(Path(file).name == file and checked(catalog.parent/file) == h, 'chunk drift')
    dest.mkdir()
    raw = dest/'predictions.jsonl'
    count = 0
    with raw.open('x',encoding='utf-8') as stream, ProcessPoolExecutor(
            max_workers=3,mp_context=get_context('spawn'),initializer=alignment_libraries) as pool:
        for name in ae.DS:
            for batch in ae.jobs(name):
                for rows in pool.map(ae.ac.run_item,batch):
                    for row in rows:
                        print(json.dumps(row,allow_nan=False),file=stream)
                        count += 1
                stream.flush()
                print(name,count,flush=True)
    check(count == 5560, 'incomplete exploratory registration')
    ae.summarize(raw)
    write(dest/'status.json', dict(status='completed', origin='local replay', n=count,
          baseline_sha256=digest(methods), outputs={p.name:digest(p) for p in (raw,dest/'summary.csv')}))


if __name__ == '__main__':
    check(__debug__, 'assertions required')
    check(Path.cwd().resolve() == ROOT, 'run from the package root')
    check(len(sys.argv) == 2 and sys.argv[1] in ('inputs','train','hagen','align'),
          'usage: python -B replay.py inputs|train|hagen|align')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    if sys.argv[1]=='align':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    {'inputs':inputs,'train':train,'hagen':hagen,'align':align}[sys.argv[1]]()
