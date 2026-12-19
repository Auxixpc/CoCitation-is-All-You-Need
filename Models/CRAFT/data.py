"""Local I/O for the four course splits. No other model package is imported."""
import os, sys, time, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('GRAPH_ROOT', HERE.parents[1]))
RESULTS = Path(os.getenv('GRAPH_RESULTS', ROOT/'runs'/'training'))
CACHE = Path(os.getenv('GRAPH_CACHE', ROOT/'craft-runtime'))
DATA = json.loads((HERE/'datasets.json').read_text(encoding='utf8'))
MODEL = HERE.name
LIBS = []
if sys.platform == 'win32':
    for path in [CACHE/'packages/pywin32_system32', Path(os.environ.get('nvcc_path','')).parent, CACHE/'python310/tools']:
        if path.is_absolute() and path.is_dir():
            LIBS.append(os.add_dll_directory(str(path)))

def now():
    return datetime.now(timezone.utc).isoformat()

def log(*xs):
    print(now(), MODEL, *xs, flush=True)

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda: f.read(8<<20), b''):
            h.update(buf)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, obj):
    p=Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(p)

def arrays(p, **values):
    p=Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **values)
    tmp.replace(p)

def directory(name, mode='fresh'):
    check(name in DATA and mode == 'fresh', 'Unknown experiment')
    d=RESULTS/mode/MODEL/name
    d.mkdir(parents=True, exist_ok=True)
    return d

def gpu():
    import jittor as jt
    if os.getenv('CRAFT_JIT_CACHE'):
        jt.flags.cache_path=os.environ['CRAFT_JIT_CACHE']
    jt.flags.use_cuda=1
    check(jt.flags.use_cuda,'CUDA required for this run')
    return jt

def folder(name):
    raw = os.environ.get('GRAPH_DATA')
    if raw:
        return Path(raw)/name
    return ROOT/'data'/'tgb-seq_processed'/name

def load_verified(f, expected):
    check(sha(f)==expected,'Unexpected data hash '+str(f))
    return np.load(f,mmap_mode='r',allow_pickle=False)

def csv_events(name, prefix_only):
    import pandas as pd
    m=DATA[name]
    nr=m['train']+m['dev']+m['history'] if prefix_only else None
    f=folder(name)/(name+'.csv')
    if not prefix_only:
        check(sha(f)==m['csv_sha'],'CSV digest mismatch')
    cols=['src','dst','time','split']
    a=pd.read_csv(f, usecols=cols,dtype='int32',nrows=nr)
    return np.ascontiguousarray(a[cols].values.T, dtype='i')

def verify_array(a, expected):
    # Hash the NPY stream without persisting another copy.
    import io
    b=io.BytesIO()
    np.lib.format.write_array_header_1_0(b,np.lib.format.header_data_from_array_1_0(a))
    h=hashlib.sha256(b.getvalue())
    h.update(a)
    check(h.hexdigest()==expected,'Array digest mismatch')

def prefix(name):
    # The only records loaded during fitting are training and pre-test validation.
    m=DATA[name]
    d=CACHE/'rolling-craft'/name
    if not os.getenv('GRAPH_DATA') and (d/'train.npy').is_file() and (d/'dev.npy').is_file():
        tr=load_verified(d/'train.npy',m['train_sha'])
        dev=load_verified(d/'dev.npy',m['dev_sha'])
    else:
        a=csv_events(name,True)
        check((a[3,:m['train']]==0).all(),'Training split mismatch')
        tr=np.ascontiguousarray(a[:3,:m['train']])
        dev=np.ascontiguousarray(a[:,m['train']:])
        verify_array(tr,m['train_sha'])
        verify_array(dev,m['dev_sha'])
    check(tr.shape==(3,m['train']) and dev.shape==(4,m['history']+m['dev']) and
          (dev[3]==1).sum()==m['dev'] and np.isin(dev[3],[1,-1]).all() and
          (np.diff(tr[2])>=0).all() and (np.diff(dev[2])>=0).all() and
          tr[2,-1]<dev[2,0]<=dev[2,-1]<m['first_test'], 'Non-causal training or validation input')
    return tr,dev

def official(name):
    m=DATA[name]
    d=CACHE/'residual-craft/official'/name
    if not os.getenv('GRAPH_DATA') and (d/'events.npy').is_file() and (d/'positions.npy').is_file():
        e=load_verified(d/'events.npy',m['events_sha'])
        rows=load_verified(d/'positions.npy',m['rows_sha'])
    else:
        a=csv_events(name,False)
        e=np.ascontiguousarray(a[:3])
        rows=np.flatnonzero(a[3]==2).astype('i')
        verify_array(e,m['events_sha'])
        verify_array(rows,m['rows_sha'])
    neg=load_verified(folder(name)/'test_ns.npy',m['ns_sha'])
    check(e.shape[0]==3 and (np.diff(e[2])>=0).all() and (np.diff(rows)>0).all()
          and neg.shape==(len(rows),100) and len(rows)==m['test']
          and e[2,rows[0]]==m['first_test'], 'Test event/negative misalignment')
    return e,rows,neg

def report(d,name,rr,**kwargs):
    a=np.asarray(rr,dtype='d')
    check(a.shape==(DATA[name]['test'],) and np.isfinite(a).all() and a.min()>=1/101-1e-10 and a.max()<=1,'Invalid test ranks')
    twice=np.rint(2/a).astype(np.uint8)
    np.testing.assert_allclose(2./twice,a,rtol=0,atol=1e-10)
    arrays(d/'ranks.npz',twice_rank=twice)
    result=dict(model=MODEL,dataset=name,mode=d.parent.parent.name,test_queries=len(a),
                candidates=101,mrr=float(a.mean()),mrr_pct=float(100*a.mean()),
                ranking='average rank including ties',history='timestamp < query time',
                finished_utc=now(),data=DATA[name],ranks_sha256=sha(d/'ranks.npz'),
                source_sha256={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.cpp','.json')},**kwargs)
    write(d/'metrics.json',result)
    log(name,'test rows',len(a),'MRR %',result['mrr_pct'])
    return result
