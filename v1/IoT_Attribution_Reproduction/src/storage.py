"""Durable, content-addressed checkpoints and reproducibility metadata."""
import os, contextlib, hashlib, json, shutil, sys, time, traceback, platform, datetime
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
def require(x,msg):
    if not bool(x): raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def js(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def serial(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,Path): return str(x)
    raise TypeError(type(x).__name__)

def sync_dir(p):
    if os.name!='nt':
        fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

def atomic_json(p,o):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(o,f,ensure_ascii=False,indent=2,sort_keys=True,default=serial,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p);sync_dir(p.parent)

def csv(p,rows):
    if not isinstance(rows,pd.DataFrame): rows=pd.DataFrame(rows)
    rows.to_csv(p,index=False,encoding='utf-8-sig',float_format='%.17g')

def rng(seed,*args):
    s=hashlib.sha256(json.dumps([seed,*args],default=serial,sort_keys=True).encode()).digest()
    return np.random.default_rng(int.from_bytes(s[:8],'little'))

def env():
    d={}
    for p in ['numpy','pandas','scipy','scikit-learn','joblib','pyarrow','matplotlib']:
        try:d[p]=version(p)
        except PackageNotFoundError:d[p]=None
    return {'python':sys.version,'platform':platform.platform(),'packages':d,'threads':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}

@contextlib.contextmanager
def process_lock(root):
    root.mkdir(parents=True,exist_ok=True)
    with open(root/'process.lock','a+b') as f:
        f.seek(0); f.write(b'0');f.flush();f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)

class Store:
    def __init__(self,root): self.root=Path(root); self.units=self.root/'units'; self.units.mkdir(parents=True,exist_ok=True)
    def event(self,name,status):
        with open(self.root/'checkpoint_events.jsonl','a',encoding='utf-8') as f:
            f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checkpoint':name,'status':status})+'\n')
            f.flush()
    def valid(self,name,dep=None):
        p=self.units/name
        try:
            d=js(p/'DONE.json')
            if dep is not None and d['dependencies']!=dep:return False
            actual={str(q.relative_to(p)).replace('\\','/') for q in p.rglob('*') if q.is_file() and q.name!='DONE.json'}
            return actual==set(d['files']) and all(sha(p/k)==v for k,v in d['files'].items())
        except (OSError,ValueError,KeyError,TypeError):return False
    def token(self,p):return sha(p/'DONE.json')
    def archive_failure(self,p,name):
        # Keep small diagnostic files from unfinished work, not incomplete binary arrays.
        if not p.exists():return
        ident=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        d=self.root/'recovery_history'/ident/name;d.mkdir(parents=True,exist_ok=True)
        for f in p.glob('*.txt'):
            if f.is_file():shutil.copy2(f,d/f.name)
        atomic_json(d/'recovery.json',{'checkpoint':name,'utc':ident,'reason':'unfinished or invalid checkpoint','previous_files':[f.name for f in p.iterdir()]})
    def unit(self,name,dep,fn):
        p=self.units/name
        if self.valid(name,dep):
            print("SKIP",name,flush=True);self.event(name,"SKIP");return p
        tmp=p.with_name(p.name+'.work');p.parent.mkdir(parents=True,exist_ok=True)
        if tmp.exists():self.archive_failure(tmp,name);shutil.rmtree(tmp)
        tmp.mkdir();t=time.perf_counter();print('RUN',name,flush=True);self.event(name,'RUN')
        try:
            fn(tmp)
            files={str(q.relative_to(tmp)).replace('\\','/'):sha(q) for q in tmp.rglob('*') if q.is_file()}
            for q in tmp.rglob('*'):
                if q.is_file():
                    with open(q,'r+b') as f:os.fsync(f.fileno())
            atomic_json(tmp/'DONE.json',{'dependencies':dep,'files':files,'seconds':time.perf_counter()-t})
            if p.exists():self.archive_failure(p,name);shutil.rmtree(p)
            os.replace(tmp,p);sync_dir(p.parent);self.event(name,"PASS")
            return p
        except BaseException:
            (tmp/'FAILED.txt').write_text(traceback.format_exc(),encoding='utf-8');self.event(name,'FAILED');raise
