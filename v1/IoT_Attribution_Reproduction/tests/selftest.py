"""Synthetic unit and integration tests; never write research output."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import zipfile
import numpy as np
import pandas as pd
from src.storage import Store, sha
from src.inputs import design, CFG
from src.experiment import (fit_score,verify_scores,overlap,decision_audit,paired,trials,
                            bounds,signs,orient_bounds,CL)

def main():
    sources23,sources24,a,b=design()
    from run import tasks,required_entries
    assert len(list(tasks()))==13+26
    assert sum(n.startswith('CP02_fit/') for n,_ in required_entries())==117
    assert sum(n.startswith('CP04_compare/') for n,_ in required_entries())==39
    print('PASS: 149+50 files, 117 model configurations, 39 paired comparisons')
    lo,hi=bounds(np.array([-.4,.3]),np.array([.1,.2]),5000,2,1,.05,'bernstein')
    assert np.all(lo<=np.array([-.4,.3])) and np.all(hi>=np.array([-.4,.3]))
    assert signs(np.array([.4,.8,0.]),orient_bounds(np.array([-.6,.2]),np.array([-.6,.2]),np.array([False,True,False])),1e-5).tolist()==[2,2,3]
    rng=np.random.default_rng(321);n=480
    # Both classes in each role; training, calibration and test are separate.
    t=pd.DataFrame(dict(record_id=[f'synthetic:{i:05d}' for i in range(n)],group_id=np.repeat(['fit1','cal1','test1'],160),
                      scenario_id='synthetic',label=np.tile(CL,n//2),role=np.repeat(['fit','cal','test'],160)))
    t['f1']=rng.normal(size=n).astype('float32')+(t.label=='DoS').astype('float32')
    t['f2']=rng.normal(size=n).astype('float32')
    t.loc[320,['f1','f2']]=t.loc[0,['f1','f2']].to_numpy()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);st=Store(root)
        x=st.unit('resume',['dependency'],lambda d:(d/'dummy.txt').write_text('test'))
        token=st.token(x);assert st.valid('resume',['dependency'])
        st.unit('resume',['dependency'],lambda d:(_ for _ in ()).throw(RuntimeError('Should be skipped')))
        assert token==st.token(x)
        (x/'dummy.txt').write_text('corrupt');assert not st.valid('resume',['dependency'])
        st.unit('resume',['dependency'],lambda d:(d/'dummy.txt').write_text('test'))
        assert st.valid('resume',['dependency']) and not st.valid('resume',['new-dependency'])
        try:st.unit('interrupted',['dep'],lambda d:(_ for _ in ()).throw(RuntimeError('simulated loss')))
        except RuntimeError:pass
        assert not st.valid('interrupted')
        st.unit('interrupted',['dep'],lambda d:(d/'dummy.txt').write_text('recovered'))
        assert st.valid('interrupted',['dep'])
        print('PASS: interruption recovery, hash corruption, dependency mismatch, skip')
        ov=st.unit('overlap',['sample'],lambda d:overlap(t,['f1','f2'],d))
        match=pd.read_csv(ov/'exact_vector_rows.csv.gz')
        assert int(match.loc[match.record_id==t.record_id.iloc[320],'train_count'].iloc[0])>=1
        for model in CFG['models']:
            fit=st.unit('fit/'+model,['sample'],lambda d:fit_score(t,['f1','f2'],model,d))
            s=verify_scores(pd.read_csv(fit/'scores.csv.gz',keep_default_na=False))
            tr=st.unit('trial/'+model,[st.token(fit)],lambda d:trials(s,50,0,d))
            ranges=pd.read_csv(tr/'reference_bounds.csv')
            assert len(ranges)==30 and set(ranges.method)=={'point','hoeffding','bernstein'}
            dec=st.unit('decision/'+model,[st.token(fit)],lambda d:decision_audit(s,ov,d))
            a=pd.read_csv(dec/'sign_identity.csv');assert (a.mismatch<=a.near_boundary).all()
            ss=pd.read_csv(dec/'risk_coverage.csv');assert (ss.accepted<=ss.n).all() and (ss.errors<=ss.accepted).all()
            a=st.unit('paired/'+model,[st.token(dec)],lambda d:paired(dec,dec,d))
            q=pd.read_csv(a/'paired_summary.csv');assert (q.wrong_unseen==q.wrong_seen).all()
            print('PASS:',model,'fit, trial, gate, paired records')
    # Raw input reader tests with a miniature archive (149 source IDs, 3 records each).
    from src import inputs
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td);cap=3
        fields=CFG['features']['CICIoT2023']['Full']
        from src.inputs import COLUMN_MAP23
        groups=[f'g{i}' for i in range(149)];lab=[CL[i%2] for i in range(149)];rows_n=5
        m=pd.DataFrame(dict(group_id=groups,source=[f'{g}/{g}.pcap.csv' for g in groups],canonical_label=lab,scenario_id=lab,selection='included',rows=rows_n))
        cols=list(COLUMN_MAP23.values())
        for g,sfile in zip(groups,m.source):
            (dest/g).mkdir();body=pd.DataFrame(np.ones((rows_n,len(cols))),columns=cols);body.to_csv(dest/sfile,index=False)
        with open(dest/m.source[0],'a') as f:f.write('1,1,1')      # truncated final row, must be ignored
        m.loc[0,'rows']=rows_n
        n=149*cap
        (dest/'a').mkdir();(dest/'b').mkdir()
        def mockread(name):
            return m.copy()
        with patch.dict(CFG,{'records_per_file':cap}),patch.object(inputs,'read',side_effect=mockread):
            inputs.sample23(dest,dest/'a')
            q=pd.read_parquet(dest/'a'/'sample.parquet');assert len(q)==n and q.record_id.is_unique
            f=CFG['features']['CICIoMT2024']['Compact'];t=pd.DataFrame(np.arange(10*len(f)).reshape(10,len(f)),columns=f);t.to_csv(dest/'source.csv',index=False)
            row=SimpleNamespace(file_id='source.csv',rows=10,group_id='g2024',scenario_id='DoS_ICMP',canonical_label='DoS')
            inputs.sample24_file(row,dest,dest/'b')
            q=pd.read_parquet(dest/'b'/'sample.parquet');assert len(q)==cap and q.record_id.is_unique
        print('PASS: CICIoT2023 CSV sampler (truncated row ignored) and CICIoMT2024 CSV sampler')
        from run import pack
        st=Store(dest/'packtest');lock=st.root/'LOCK.json';lock.write_text('{}');token=sha(lock)
        u=st.unit('test',['dep'],lambda d:(d/'test.csv').write_text('x\n1\n'))
        st.unit('CP05_export',[token,st.token(u)],lambda d:(d/'table.csv').write_text('x\n1\n'))
        pack(st,st.root,[('test',{})],token)
        with zipfile.ZipFile(st.root/'paper_results.zip') as z:assert z.testzip() is None and 'paper/table.csv' in z.namelist()
        print('PASS: result packaging and manifest')
    print('SELFTEST PASS (synthetic, no research data)')
if __name__=='__main__':main()
