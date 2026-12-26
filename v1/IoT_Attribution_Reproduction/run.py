"""One executable pipeline for the published experiment. See README.md."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key,'2')
from pathlib import Path
import argparse, datetime, json, shutil, sys, traceback, zipfile
import pandas as pd
import numpy as np
from src.storage import *
from src.inputs import *
from src.experiment import fit_score, verify_scores, overlap, trials, decision_audit, paired, MODELS

ROOT=Path(__file__).resolve().parent
def code_fingerprint():
    files=[ROOT/'run.py',ROOT/'render_report.py',ROOT/'requirements.txt',*sorted((ROOT/'src').glob('*.py')),*sorted(PROTOCOL.glob('*'))]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files if p.is_file()}

def locations(config):
    p=js(config)
    required={'ciciot2023_root','ciciomt2024_root','output'}
    require(required<=set(p),'Missing path configuration')
    a,b,out=(Path(p[k]).expanduser().resolve() for k in ('ciciot2023_root','ciciomt2024_root','output'))
    require(not out.is_relative_to(ROOT) and not ROOT.is_relative_to(out),'Output must be separate from code')
    require(not out.is_relative_to(a) and not a.is_relative_to(out) and not out.is_relative_to(b) and not b.is_relative_to(out),'Output must be separate from input data')
    return a,b,out

def tasks():
    m23,m24,a,b=design()
    for case in AUDIT_SCENARIOS:
        for profile in (['Compact','Full'] if case in ('represented','SYN_PSHACK') else ['Compact']):
            p=a[a.scenario_pair==case]
            yield dict(dataset='CICIoT2023',study='audit',scenario_pair=case,profile=profile,
                split_replicate=0,arm='single'),p
    for (ds,case,rep,arm),p in b.groupby(['dataset','scenario_pair','replicate','arm'],sort=True):
        yield dict(dataset=ds,study='paired',scenario_pair=case,profile='Compact',
            split_replicate=int(rep),arm=arm),p

def key(meta):
    return '/'.join(str(meta[k]) for k in ('study','dataset','scenario_pair','profile','split_replicate','arm'))

def input_for(sample,plan):
    require(plan.group_id.is_unique,'Duplicate group in experiment plan')
    t=sample.merge(plan[['group_id','role']],on='group_id',validate='many_to_one')
    require(len(t)==len(sample),'Incomplete sample join')
    t=t[t.role!='unused'].sort_values('record_id').reset_index(drop=True)
    require(t.groupby('group_id').size().eq(CFG['records_per_file']).all(),'Missing records per file')
    require(t.groupby('role').label.nunique().eq(2).all(),'Missing class')
    return t

def read_scores(p):
    return verify_scores(pd.read_csv(p/'scores.csv.gz',keep_default_na=False))

def entry(name,meta=None,model=None):
    return name,dict(meta or {},**({'model':model} if model else {}))

def required_entries():
    m23,m24,a,b=design()
    yield entry('CP00_inventory')
    yield entry('CP01_sample/CICIoT2023')
    for r in m24[m24.selection=='included'].itertuples():
        yield entry('CP01_sample/files/'+r.group_id)
    yield entry('CP01_sample/CICIoMT2024')
    for meta,_ in tasks():
        k=key(meta)
        yield entry('CP02_overlap/'+k,meta)
        for m in MODELS:
            yield entry('CP02_fit/'+k+'/'+m,meta,m)
            sizes=CFG['reference_sizes'] if meta['study']=='audit' else [5000]
            for n in sizes:
                for start in range(0,CFG['references_per_size'],10):
                    yield entry(f'CP03_reference/{k}/{m}/n{n:05d}_r{start:03d}',meta,m)
            yield entry('CP04_decision/'+k+'/'+m,meta,m)
    for (ds,case,rep),_ in b.groupby(['dataset','scenario_pair','replicate']):
        for m in MODELS:
            meta=dict(dataset=ds,study='paired',scenario_pair=case,profile='Compact',split_replicate=int(rep),arm='compare')
            yield entry('CP04_compare/'+key(meta)+'/'+m,meta,m)

def run_experiments(store,archive,root24,token,inventory_token,logger):
    m23,m24,a,b=design()
    s23=store.unit('CP01_sample/CICIoT2023',[token,inventory_token],lambda d:sample23(archive,d))
    pieces=[]
    for row in m24[m24.selection=='included'].itertuples():
        pieces.append(store.unit('CP01_sample/files/'+row.group_id,[token,inventory_token],lambda d,row=row:sample24_file(row,root24,d)))
    s24=store.unit('CP01_sample/CICIoMT2024',[token]+[store.token(p) for p in pieces],lambda d:merge24(pieces,d))
    sample_units={'CICIoT2023':s23,'CICIoMT2024':s24}
    last=None
    for meta,plan in tasks():
        ds=meta['dataset']; k=key(meta)
        if ds!=last:
            sample=pd.read_parquet(sample_units[ds]/'sample.parquet');last=ds
        features=CFG['features'][ds][meta['profile']]
        t=input_for(sample,plan)
        dep=[token,store.token(sample_units[ds])]
        ov=store.unit('CP02_overlap/'+k,dep,lambda d:overlap(t,features,d))
        for m in MODELS:
            fit=store.unit('CP02_fit/'+k+'/'+m,dep,lambda d:fit_score(t,features,m,d))
            s=read_scores(fit)
            sizes=CFG['reference_sizes'] if meta['study']=='audit' else [5000]
            methods=('point','hoeffding','bernstein') if meta['study']=='audit' else ('hoeffding','bernstein')
            for n in sizes:
                for start in range(0,CFG['references_per_size'],10):
                    store.unit(f'CP03_reference/{k}/{m}/n{n:05d}_r{start:03d}',[store.token(fit)],lambda d:trials(s,n,start,d,methods))
            store.unit('CP04_decision/'+k+'/'+m,[store.token(fit),store.token(ov)],lambda d:decision_audit(s,ov,d))
            del s
        del t
    for (ds,case,rep),_ in b.groupby(['dataset','scenario_pair','replicate']):
        for m in MODELS:
            meta=dict(dataset=ds,study='paired',scenario_pair=case,profile='Compact',split_replicate=int(rep),arm='compare')
            u=store.units/('CP04_decision/'+key(dict(meta,arm='unseen'))+'/'+m)
            v=store.units/('CP04_decision/'+key(dict(meta,arm='seen'))+'/'+m)
            require(store.valid(str(u.relative_to(store.units))) and store.valid(str(v.relative_to(store.units))),'Missing paired decisions')
            store.unit('CP04_compare/'+key(meta)+'/'+m,[store.token(u),store.token(v)],lambda d:paired(u,v,d))
    logger('All model, reference and paired checkpoints completed.')

def export_results(store,entries,dest):
    tables={};audit=[];artifacts=[];fits=[]
    for name,meta in entries:
        require(store.valid(name),'Incomplete checkpoint: '+name)
        unit=store.units/name; done=js(unit/'DONE.json')
        audit.append(dict(checkpoint=name,status='PASS',digest=store.token(unit),seconds=done['seconds']))
        for f in sorted(unit.glob('*')):
            if f.name=='DONE.json':continue
            artifacts.append(dict(checkpoint=name,path=f.relative_to(store.root).as_posix(),sha256=done['files'][f.name],bytes=f.stat().st_size))
            if f.suffix=='.csv' and meta:
                q=pd.read_csv(f)
                for col,value in reversed(list(meta.items())):q.insert(0,col,value)
                q.insert(0,'checkpoint',name);tables.setdefault(f.name,[]).append(q)
        if name.startswith('CP02_fit/'):
            fi=js(unit/'fit_info.json');fits.append(dict(**meta,warnings=fi['warnings'],warning_text=(unit/'warnings.txt').read_text(encoding='utf-8'),parameters=json.dumps(fi['parameters'],sort_keys=True)))
    for name,ls in tables.items():csv(dest/name,pd.concat(ls,ignore_index=True))
    csv(dest/'checkpoint_status.csv',audit);csv(dest/'record_artifacts.csv',artifacts);csv(dest/'fit_diagnostics.csv',fits)
    for f in (store.units/'CP00_inventory').glob('*.csv'):shutil.copy2(f,dest/f.name)
    for ds in DATASETS:
        shutil.copy2(store.units/'CP01_sample'/ds/'sampling_summary.csv',dest/f'sampling_summary_{ds}.csv')
        shutil.copy2(store.units/'CP01_sample'/ds/'record_index.csv.gz',dest/f'record_index_{ds}.csv.gz')
    # All tables and figures are generated from newly computed aggregate CSVs.
    from src.report import build
    build(dest)

def pack(store,root,entries,token):
    exp=store.units/'CP05_export'
    required=[token]+[store.token(store.units/n) for n,_ in entries]
    require(all(store.valid(n) for n,_ in entries) and store.valid('CP05_export',required),'Incomplete export; run again')
    dest=root/'paper_results.zip'; tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        z.write(root/'LOCK.json','LOCK.json')
        for f in sorted(exp.rglob('*')):
            if f.is_file():z.write(f,'paper/'+f.relative_to(exp).as_posix())
        for n,_ in entries:
            z.write(store.units/n/'DONE.json','checkpoints/'+n+'/DONE.json')
        for f in sorted(PROTOCOL.glob('*')):
            if f.is_file():z.write(f,'protocol/'+f.name)
        for f in [ROOT/'run.py',ROOT/'render_report.py',ROOT/'requirements.txt',*sorted((ROOT/'src').glob('*.py'))]:
            if f.is_file():z.write(f,'code/'+f.relative_to(ROOT).as_posix())
        for f in [root/'run.log',root/'checkpoint_events.jsonl']:
            if f.is_file():z.write(f,'logs/'+f.name)
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Archive CRC failure')
    with open(tmp,'r+b') as f:os.fsync(f.fileno())
    os.replace(tmp,dest);sync_dir(root)
    atomic_json(root/'PACK.json',dict(sha256=sha(dest),checkpoints=len(entries)+1,size=dest.stat().st_size))
    print('PACK PASS',dest,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['selftest','prepare','freeze','run','status','pack'])
    ap.add_argument('--paths',type=Path,default=ROOT/'paths.json')
    args=ap.parse_args()
    if args.command=='selftest':
        from tests.selftest import main as test
        return test()
    archive,root24,out=locations(args.paths)
    with process_lock(out):
        store=Store(out);lock=out/'LOCK.json';fp=code_fingerprint()
        def log(msg):
            with open(out/'run.log','a',encoding='utf-8') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+msg+'\n')
            print(msg,flush=True)
        if args.command=='prepare':
            require(not lock.exists(),'Frozen run; use run, not prepare')
            # Always recheck raw inputs, even when an earlier inventory exists.
            fresh=inventory(archive,root24,None)
            dep=[fp,fresh]
            unit=store.unit('CP00_inventory',dep,lambda d:write_inventory(fresh,d))
            log('PREPARE PASS: review '+str(unit));return
        require(store.valid('CP00_inventory'),'Prepare inventory first')
        prepared=js(store.units/'CP00_inventory'/'DONE.json')['dependencies']
        require(prepared[0]==fp,'Code or protocol changed; use original version or new output')
        if args.command=='freeze':
            require(not lock.exists(),'Already frozen')
            fresh=inventory(archive,root24,None);require(fresh==prepared[1],'Inputs differ from prepared inventory')
            atomic_json(lock,dict(code=fp,inventory=store.token(store.units/'CP00_inventory'),raw_inputs=fresh,environment=env(),protocol=CFG,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            log('FREEZE PASS');return
        require(lock.is_file(),'Freeze the reviewed inventory first')
        l=js(lock);require(l['code']==fp and l['inventory']==store.token(store.units/'CP00_inventory'),'Frozen code or inventory changed')
        token=sha(lock);entries=list(required_entries())
        if args.command=='status':
            # Verify contents and recorded parent digests. No raw data read in status.
            known={token};invalid=[]
            # Entries are in topological order, except inventory whose dependencies are raw hashes.
            for name,_ in entries:
                ok=store.valid(name)
                if ok and name!='CP00_inventory':
                    deps=js(store.units/name/'DONE.json')['dependencies'];ok=all(x in known for x in deps)
                if ok:known.add(store.token(store.units/name))
                else:invalid.append(name)
            print(f'{len(entries)-len(invalid)}/{len(entries)} verified experiment checkpoints.')
            for n in invalid[:30]:print('PENDING/INVALID',n)
            if len(invalid)>30:print('Additional pending/invalid:',len(invalid)-30)
            ready=not invalid and store.valid('CP05_export',[token]+[store.token(store.units/n) for n,_ in entries])
            print('CP05_export', 'PASS' if ready else 'PENDING/INVALID')
            if (out/'PACK.json').exists() and (out/'paper_results.zip').exists() and ready:
                print('PACK', 'PASS' if sha(out/'paper_results.zip')==js(out/'PACK.json')['sha256'] else 'INVALID')
            return
        if args.command=='run':
            require(l['environment']==env(),'Environment changed. Restore frozen environment; do not mix results.')
            require(inventory(archive,root24,None)==l['raw_inputs'],'Raw input differs from LOCK')
            try:
                run_experiments(store,archive,root24,token,l['inventory'],log)
                store.unit('CP05_export',[token]+[store.token(store.units/n) for n,_ in entries],lambda d:export_results(store,entries,d))
                pack(store,out,entries,token);log('COMPLETE')
            except BaseException:
                log('RUN INTERRUPTED OR FAILED; inspect recovery files; rerun same command after fixing cause.')
                with open(out/'run.log','a',encoding='utf-8') as f:f.write(traceback.format_exc())
                raise
            return
        if args.command=='pack':pack(store,out,entries,token)
if __name__=='__main__':main()
