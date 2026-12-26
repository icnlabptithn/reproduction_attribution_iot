"""Input contract and immutable file-level experiment design."""
from pathlib import Path
import pandas as pd
import numpy as np
from .storage import require, sha, csv, rng
from .experiment import CFG, CL
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'protocol'
DATASETS=('CICIoT2023','CICIoMT2024')
AUDIT_SCENARIOS=('represented','SYN_PSHACK','TCP_ACK_fragmentation','UDP_ICMP',
    'SYN_ICMP_fragmentation','TCP_RSTFIN','UDP_SYN','SYN_SynonymousIP',
    'TCP_TCP','UDP_UDP','SYN_UDP_fragmentation')
PAIR_SCENARIOS=('SYN_PSHACK','TCP_TCP','UDP_UDP','ICMP','SYN','TCP','UDP')

# DEVIATION FROM PUBLISHED PROTOCOL: CICIoT2023 is read from the official per-capture CSVs
# (the original ciciot2023.parquet is unavailable). Mapping from the normalized feature names
# used by the protocol to the official CSV column names. Positions follow the CSV column order;
# the CSV column "Tot size" is not used. Number/Variance/Tot sum are matched by meaning.
COLUMN_MAP23={'header_length':'Header_Length','protocol_type':'Protocol Type','time_to_live':'Time_To_Live','rate':'Rate',
 'fin_flag_number':'fin_flag_number','syn_flag_number':'syn_flag_number','rst_flag_number':'rst_flag_number',
 'psh_flag_number':'psh_flag_number','ack_flag_number':'ack_flag_number','ece_flag_number':'ece_flag_number',
 'cwr_flag_number':'cwr_flag_number','ack_count':'ack_count','syn_count':'syn_count','fin_count':'fin_count',
 'rst_count':'rst_count','http':'HTTP','https':'HTTPS','dns':'DNS','telnet':'Telnet','smtp':'SMTP','ssh':'SSH',
 'irc':'IRC','tcp':'TCP','udp':'UDP','dhcp':'DHCP','arp':'ARP','icmp':'ICMP','igmp':'IGMP','ipv':'IPv','llc':'LLC',
 'total_sum':'Tot sum','min_packet_size':'Min','max_packet_size':'Max','mean_packet_size':'AVG','std_packet_size':'Std',
 'inter_arrival_time':'IAT','packet_count':'Number','packet_size_variance':'Variance'}

def csv_rows(p):
    """Data rows of a CSV, not counting a truncated final row (fewer fields than the header)."""
    p=Path(p);size=p.stat().st_size;n=0
    with open(p,'rb') as f:
        fields=f.readline().count(b',')+1
        for b in iter(lambda:f.read(1<<24),b''):n+=b.count(b'\n')
        f.seek(size-1)
        if f.read(1)!=b'\n':n+=1
        f.seek(max(0,size-65536));last=f.read().rstrip(b'\r\n').rsplit(b'\n',1)[-1]
    if n>0 and last.count(b',')+1<fields:n-=1
    return n

def read(name):
    return pd.read_csv(PROTOCOL/name,keep_default_na=False)

def design():
    m23=read('sources_2023.csv');m24=read('sources_2024.csv')
    a=read('audit_plan.csv');b=read('paired_plan.csv')
    require(m23.group_id.is_unique and m23.source.is_unique,'2023 duplicate source')
    require(m24.group_id.is_unique and m24.file_id.is_unique,'2024 duplicate source')
    u=m23[m23.selection=='included'];v=m24[m24.selection=='included']
    require(len(u)==149 and len(v)==50 and len(m24)==72,'Unexpected source inventory')
    require((m23.reason=='reserved_source').sum()==89,'Reserved source count changed')
    require(set(a.scenario_pair)==set(AUDIT_SCENARIOS),'Audit cases changed')
    require(set(b.scenario_pair)==set(PAIR_SCENARIOS),'Paired cases changed')
    for name,t in a.groupby('scenario_pair'):
        require(t.group_id.is_unique and set(t.group_id)==set(u.group_id),'Audit source mismatch')
        require(set(t.role)=={'fit','cal','test'} and t.groupby('role').label.nunique().eq(2).all(),'Audit class missing')
        if name!='represented':
            require(not set(t[t.role=='test'].scenario_id)&set(t[t.role!='test'].scenario_id),'Audit scenario leakage')
    expect={'CICIoT2023':u,'CICIoMT2024':v}
    for ds,m in expect.items():
        t=b[b.dataset==ds]
        require(len(t[['scenario_pair','replicate']].drop_duplicates())==(9 if ds=='CICIoT2023' else 4),'Paired design count changed')
        for (case,repl),z in t.groupby(['scenario_pair','replicate']):
            require(set(z.arm)=={'unseen','seen'},'Incomplete paired arms')
            o=z[z.arm=='unseen'];s=z[z.arm=='seen']
            for q in (o,s):
                require(q.group_id.is_unique and set(q.group_id)==set(m.group_id),'Paired source mismatch')
                require(q.groupby('role').label.nunique().eq(2).all(),'Paired class missing')
                if ds=='CICIoMT2024':
                    q=q.join(m.set_index('group_id').official_split,on='group_id')
                    require(q[q.role.isin(['fit','cal'])].official_split.eq('train').all() and q[q.role=='test'].official_split.eq('test').all(),'Official split leakage')
            require(o.groupby(['role','label']).size().equals(s.groupby(['role','label']).size()),'Class budgets differ')
            for role in ('test','cal'):
                require(set(o[o.role==role].group_id)==set(s[s.role==role].group_id),'Pairing mismatch')
            require(not set(o[o.role=='test'].scenario_id)&set(o[o.role.isin(['fit','cal'])].scenario_id),'Paired scenario leakage')
            require(set(s[s.role=='test'].scenario_id)<=set(s[s.role=='fit'].scenario_id),'Exposure missing')
            for c in CL:
                x=set(o[(o.label==c)&(o.role=='fit')].group_id);y=set(s[(s.label==c)&(s.role=='fit')].group_id)
                require(len(x-y)==len(y-x)==2,'Exposure/donor budget mismatch')
    for t,m in [(a,u),(b[b.dataset=='CICIoT2023'],u),(b[b.dataset=='CICIoMT2024'],v)]:
        q=t.join(m.set_index('group_id')[['scenario_id','canonical_label']],on='group_id',rsuffix='_source')
        require(q.scenario_id.eq(q.scenario_id_source).all() and q.label.eq(q.canonical_label).all(),'Label or scenario mismatch')
    return m23,m24,a,b

def file_path(root,rel):
    p=(root/rel).resolve()
    require(p.is_relative_to(root.resolve()),'Unsafe source path')
    return p

def inventory(root23, root24, dest):
    m23,m24,a,b=design()
    require(root23.is_dir(),'Missing CICIoT2023 directory')
    rows=[]
    # Only the 149 included sources are opened; the 89 reserved/sealed sources are never read.
    for row in m23[m23.selection=='included'].itertuples():
        p=file_path(root23,row.source)
        require(p.is_file(),'Missing '+row.source)
        require(set(COLUMN_MAP23.values())<=set(pd.read_csv(p,nrows=0).columns),'2023 schema mismatch '+row.source)
        n=csv_rows(p);require(n==int(row.rows),f'CICIoT2023 row count mismatch {row.source}: {n} != {row.rows}')
        rows.append(dict(dataset='CICIoT2023',path=str(p),sha256=sha(p),rows=n,status='PASS'))
    for row in m24.itertuples():
        p=file_path(root24,row.file_id)
        require(p.is_file(),'Missing '+row.file_id)
        h=sha(p);require(h==row.container_sha256,'CICIoMT2024 SHA mismatch: '+row.file_id)
        if row.selection=='included':
            require(set(CFG['features']['CICIoMT2024']['Compact'])<=set(pd.read_csv(p,nrows=0).columns),'2024 schema mismatch '+row.file_id)
        rows.append(dict(dataset='CICIoMT2024',path=str(p),sha256=h,rows=row.rows,status='PASS'))
    if dest is not None:write_inventory(rows,dest)
    return rows

def write_inventory(rows,dest):
    m23,m24,a,b=design()
    csv(dest/'input_hashes.csv',rows)
    csv(dest/'source_inventory.csv',pd.concat([m23.assign(dataset='CICIoT2023'),m24.assign(dataset='CICIoMT2024')],ignore_index=True))
    csv(dest/'audit_plan.csv',a);csv(dest/'paired_plan.csv',b)
    csv(dest/'audit_plan_counts.csv',a.groupby(['scenario_pair','role','label']).size().rename('files').reset_index())
    csv(dest/'paired_plan_counts.csv',b.groupby(['dataset','scenario_pair','replicate','arm','role','label']).size().rename('files').reset_index())

def sample23(root,dest):
    """DEVIATION: draw 3,000 finite records per included source file from the official CICIoT2023 CSVs
    (seeded per file, same scheme as the CICIoMT2024 sampler) instead of the frozen parquet row positions."""
    m=read('sources_2023.csv');m=m[m.selection=='included']
    require(len(m)==149,'Unexpected 2023 source count')
    fields=CFG['features']['CICIoT2023']['Full'];cols=[COLUMN_MAP23[f] for f in fields];cap=CFG['records_per_file'];parts=[]
    for row in m.itertuples():
        p=file_path(Path(root),row.source);n=csv_rows(p)
        t=pd.read_csv(p,usecols=cols)[cols]
        if len(t)==n+1:t=t.iloc[:n]   # drop truncated final row
        require(len(t)==n==int(row.rows),'2023 row count mismatch '+row.source)
        x=t.set_axis(fields,axis=1).apply(pd.to_numeric,errors='raise').astype('float32')
        valid=np.flatnonzero(np.isfinite(x.to_numpy()).all(1))
        require(len(valid)>=cap,'Insufficient finite records '+row.group_id)
        ix=np.sort(rng(CFG['seed'],'ciciot2023-csv',row.group_id).choice(valid,cap,replace=False))
        q=x.iloc[ix].copy();q.insert(0,'label',row.canonical_label);q.insert(0,'scenario_id',row.scenario_id)
        q.insert(0,'source',row.source);q.insert(0,'group_id',row.group_id)
        q.insert(0,'row_index',ix);q.insert(0,'record_id',[f'CICIoT2023:{row.group_id}:{i}' for i in ix])
        parts.append(q)
    out=pd.concat(parts,ignore_index=True)
    require(out.record_id.is_unique and len(out)==149*cap,'2023 sample size')
    out.to_parquet(dest/'sample.parquet',index=False)
    idx=out[['record_id','row_index','group_id','source','scenario_id','label']]
    csv(dest/'record_index.csv.gz',idx)
    csv(dest/'sampling_summary.csv',idx.groupby(['group_id','source','scenario_id','label']).size().rename('sample').reset_index())

def sample24_file(row,root,dest):
    f=CFG['features']['CICIoMT2024']['Compact'];p=file_path(root,row.file_id)
    t=pd.read_csv(p,usecols=f);require(len(t)==row.rows,'2024 row count mismatch')
    x=t[f].apply(pd.to_numeric,errors='raise').astype('float32')
    valid=np.flatnonzero(np.isfinite(x.to_numpy()).all(1));cap=CFG['records_per_file']
    require(len(valid)>=cap,'Insufficient finite records '+row.file_id)
    ix=np.sort(rng(CFG['sample_seed_2024'],'external',row.group_id).choice(valid,cap,replace=False))
    q=x.iloc[ix].copy();q['record_id']=[f'CICIoMT2024:{row.group_id}:{i}' for i in ix];q['row_index']=ix
    q['group_id']=row.group_id;q['source']=row.file_id;q['scenario_id']=row.scenario_id;q['label']=row.canonical_label
    q.to_parquet(dest/'sample.parquet',index=False)
    csv(dest/'sampling_summary.csv',[dict(group_id=row.group_id,source=row.file_id,scenario_id=row.scenario_id,label=row.canonical_label,rows=len(t),finite=len(valid),sample=cap)])

def merge24(units,dest):
    q=pd.concat([pd.read_parquet(u/'sample.parquet') for u in units],ignore_index=True)
    require(q.record_id.is_unique and len(q)==50*CFG['records_per_file'],'2024 sample size')
    q.to_parquet(dest/'sample.parquet',index=False)
    csv(dest/'record_index.csv.gz',q[['record_id','row_index','group_id','source','scenario_id','label']])
    csv(dest/'sampling_summary.csv',pd.concat([pd.read_csv(u/'sampling_summary.csv') for u in units],ignore_index=True))
