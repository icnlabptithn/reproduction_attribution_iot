"""Binary flooding classification, statistical sign assessment and paired comparison."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, log_loss, roc_auc_score
from .storage import require, csv, rng, atomic_json, js
CFG=js(Path(__file__).resolve().parents[1]/'protocol'/'experiment.json')
CL=CFG['classes']; MODELS=CFG['models']; TOL=CFG['sign_tolerance']; ALPHA=CFG['reference_alpha']; TARGETS=CFG['calibration_targets']; N=5000
EPS=1e-10
def exact_counts(x,features,classes):
    return x.groupby(features+['label'],sort=False,dropna=False).size().unstack('label',fill_value=0).reindex(columns=classes,fill_value=0)

def exact_eval(train,test,features,classes):
    ct=exact_counts(train,features,classes).reset_index().rename(columns={c:'train_'+c for c in classes});q=test[['record_id','group_id','label']+features].merge(ct,on=features,how='left',validate='many_to_one',sort=False);cc=['train_'+c for c in classes];q[cc]=q[cc].fillna(0).astype('int64');q['train_count']=q[cc].sum(axis=1);q['train_mixed']=(q[cc]>0).sum(axis=1)>1;q['train_pair_mixed']=(q['train_DoS']>0)&(q['train_DDoS']>0)
    pair_n=q.train_DoS+q.train_DDoS
    q['pair_history']=np.select([q.train_pair_mixed,q.train_DoS>0,q.train_DDoS>0],['both','DoS_only','DDoS_only'],default='no_pair_history')
    q['train_history']=np.where(q.train_count==0,'unseen',np.where(pair_n==0,'other_only',q.pair_history))
    q['train_pair_count']=pair_n
    q['train_ddos_fraction']=np.divide(q.train_DDoS.to_numpy(float),pair_n.to_numpy(float),out=np.full(len(q),np.nan),where=pair_n.to_numpy()>0)
    return q[['record_id','group_id','label',*cc,'train_count','train_mixed','train_pair_mixed','pair_history','train_history','train_pair_count','train_ddos_fraction']]

def train_model(name,cfg):
    k=cfg['model_parameters'][name];seed=cfg['seed']
    if name=='HGB':return HistGradientBoostingClassifier(random_state=seed,early_stopping=False,**k)
    if name=='RF':return RandomForestClassifier(random_state=seed,**k)
    if name=='MLP':return make_pipeline(StandardScaler(),MLPClassifier(random_state=seed,early_stopping=False,**k))
    raise ValueError(name)

def probabilities(m,x,classes):
    p=m.predict_proba(np.asarray(x,dtype='float64'));p=p[:,[list(m.classes_).index(c) for c in classes]];require(np.isfinite(p).all() and np.all(p>=-EPS) and np.all(p<=1+EPS) and np.max(abs(p.sum(1)-1))<1e-6,'Invalid probabilities');return p

def eval_metrics(y,p,cl):
    yh=np.array(cl)[p.argmax(1)];y=np.asarray(y);b=y=='Benign';atk=~b
    return dict(n=len(y),accuracy=accuracy_score(y,yh),macro_f1=f1_score(y,yh,labels=cl,average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,yh),brier=float(np.mean(np.sum((p-np.eye(len(cl))[[cl.index(v) for v in y]])**2,axis=1))),log_loss=log_loss(y,p[:,np.argsort(cl)],labels=sorted(cl)))

def bounds(mu,sd,n,K,M,alpha,method,lo=-1.,hi=1.):
    if method=='point':return mu.copy(),mu.copy()
    W=hi-lo
    if method=='hoeffding':r=W*np.sqrt(np.log(2*K*M/alpha)/(2*n))
    elif method=='bernstein':
        t=np.log(4*K*M/alpha);r=np.sqrt(2*sd**2*t/n)+7*W*t/(3*(n-1))
    else:raise ValueError(method)
    return np.maximum(lo,mu-r),np.minimum(hi,mu+r)

def signs(g,ex,tol=EPS):
    A,B,C,D=ex;out=np.full(np.shape(g),0,dtype=np.int8);out[g<A-tol]=1;out[g>B+tol]=2;out[(g>C+tol)&(g<D-tol)]=3;return out
def ratio(a,b):return a/b if b else np.nan

def joint(s,ts,wrong,mask,**meta):
    n=int(mask.sum()); w=int((wrong&mask).sum()); cert=(s==2)&mask; ncert=int(cert.sum()); cw=int((cert&wrong).sum()); anycert=(s!=0)&mask
    return dict(**meta,n=n,errors=w,positive_certified=ncert,positive_certified_wrong=cw,positive_certified_rate=ratio(ncert,n),error_given_positive=ratio(cw,ncert),positive_given_error=ratio(cw,w),negative_certified=int(((s==1)&mask).sum()),switch_certified=int(((s==3)&mask).sum()),unresolved=int(((s==0)&mask).sum()),false_certificate=int((anycert&(ts!=s)).sum()))

def fit_score(data,features,m,d):
    fit=data[data.role=='fit']; md=train_model(m,CFG)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always');md.fit(fit[features].to_numpy(),fit.label.to_numpy())
    (d/'warnings.txt').write_text('\n'.join(sorted(set(str(x.message) for x in w))),encoding='utf-8')
    atomic_json(d/'fit_info.json',{'features':features,'model':m,'warnings':len(w),'parameters':CFG['model_parameters'][m]})
    q=data[['record_id','group_id','scenario_id','label','role']].copy(); p=probabilities(md,data[features],CL)
    q['predicted']=np.array(CL)[p.argmax(1)];q['p_DoS']=p[:,0];q['p_DDoS']=p[:,1];q['gap']=abs(p[:,0]-p[:,1]);q['confidence']=p.max(1)
    x=fit[features].to_numpy(dtype='float64'); mean=x.mean(0); sd=x.std(0);sd[sd==0]=1
    centers=np.stack([((x[fit.label.to_numpy()==c]-mean)/sd).mean(0) for c in CL]); xx=(data[features].to_numpy(dtype='float64')-mean)/sd
    q['novelty']=np.sqrt(np.min(np.stack([np.sum((xx-v)**2,axis=1) for v in centers]),axis=0))
    q['wrong']=q.predicted.ne(q.label)
    csv(d/'scores.csv.gz',q)
    met=[];conf=[]
    for phase,t in q.groupby('role'):
        met.append(dict(role=phase,**eval_metrics(t.label,t[['p_DoS','p_DDoS']].to_numpy(),CL)))
        for i,c in enumerate(CL):
            for j,k in enumerate(CL):conf.append(dict(role=phase,actual=c,predicted=k,count=int(((t.label==c)&(t.predicted==k)).sum())))
    csv(d/'performance.csv',met);csv(d/'confusion.csv',conf)
    csv(d/'scenario_errors.csv',q.groupby(['role','label','scenario_id']).agg(n=('record_id','size'),errors=('wrong','sum')).reset_index())
    csv(d/'source_errors.csv',q.groupby(['role','label','scenario_id','group_id']).agg(n=('record_id','size'),errors=('wrong','sum')).reset_index())

def orient_bounds(lo,hi,reverse):
    a,b,c,d=min(lo),max(hi),min(hi),max(lo)
    return np.stack([np.where(reverse,-b,a),np.where(reverse,-a,b),np.where(reverse,-d,c),np.where(reverse,-c,d)])

def draw(s,n,r):
    pop=[(s.loc[(s.role=='fit')&(s.label==c),'p_DoS']-s.loc[(s.role=='fit')&(s.label==c),'p_DDoS']).to_numpy() for c in CL]
    truth=np.array([v.mean() for v in pop]); samples=[rng(CFG['seed'],'reference',n,r,c).choice(v,n,replace=True) for c,v in zip(CL,pop)]
    mu=np.array([v.mean() for v in samples]); sd=np.array([v.std(ddof=1) for v in samples])
    return truth,mu,sd

def trials(s,n,start,d,methods=('point','hoeffding','bernstein')):
    q=s[s.role=='test']; rev=q.predicted.eq('DDoS').to_numpy();g=q.gap.to_numpy();wrong=q.wrong.to_numpy(bool);out=[]; bs=[]; fixed=None
    pop=[(s.loc[(s.role=='fit')&(s.label==c),'p_DoS']-s.loc[(s.role=='fit')&(s.label==c),'p_DDoS']).to_numpy() for c in CL]
    truth=np.array([v.mean() for v in pop]); ts=signs(g,orient_bounds(truth,truth,rev),TOL)
    for r in range(start,min(start+10,CFG['references_per_size'])):
        samples=[rng(CFG['seed'],'reference',n,r,c).choice(v,n,replace=True) for c,v in zip(CL,pop)]
        mu=np.array([v.mean() for v in samples]); sd=np.array([v.std(ddof=1) for v in samples])
        for method in methods:
            lo,hi=bounds(mu,sd,n,2,1,ALPHA,method); st=signs(g,orient_bounds(lo,hi,rev),TOL)
            bs.append(dict(n_reference=n,replicate=r,method=method,alpha=ALPHA,mu_DoS=mu[0],mu_DDoS=mu[1],true_DoS=truth[0],true_DDoS=truth[1],lo_DoS=lo[0],hi_DoS=hi[0],lo_DDoS=lo[1],hi_DDoS=hi[1],covered=bool(((lo<=truth)&(truth<=hi)).all())))
            for c in ['ALL',*CL]:
                mask=np.ones(len(q),bool) if c=='ALL' else q.label.eq(c).to_numpy()
                out.append(joint(st,ts,wrong,mask,n_reference=n,replicate=r,label=c,method=method,alpha=ALPHA))
            if (n,r,method)==(5000,0,'bernstein'):
                vv=s[s.role.isin(['cal','test'])].copy(); reverse=vv.predicted.eq('DDoS').to_numpy()
                vv['sign_state']=signs(vv.gap.to_numpy(),orient_bounds(lo,hi,reverse),TOL)
                fixed=vv[['record_id','role','sign_state']]
    csv(d/'joint_trials.csv',out);csv(d/'reference_bounds.csv',bs)
    if fixed is not None:csv(d/'fixed_sign.csv.gz',fixed)

def overlap(data,features,d):
    fit=data[data.role=='fit']; test=data[data.role=='test']; a=exact_eval(fit,test,features,CL)
    csv(d/'exact_vector_rows.csv.gz',a)
    csv(d/'overlap_summary.csv',a.groupby('label').agg(n=('record_id','size'),matched=('train_count',lambda v:(v>0).sum()),mixed=('train_mixed','sum')).reset_index())
def verify_scores(s):
    require(s.record_id.is_unique and set(s.role)=={'fit','cal','test'} and set(s.label)==set(CL),'Invalid score IDs/roles')
    p=s[['p_DoS','p_DDoS']].to_numpy(float)
    require(np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and np.max(abs(p.sum(1)-1))<1e-8,'Probability invalid')
    require((s.predicted==np.array(CL)[p.argmax(1)]).all(),'prediction mismatch')
    require(np.allclose(s.gap,abs(p[:,0]-p[:,1]),rtol=0,atol=1e-12) and np.allclose(s.confidence,p.max(1),rtol=0,atol=1e-12),'score mismatch')
    s=s.copy();s['wrong']=s.predicted.ne(s.label);return s

def fixed_bounds(s):
    truth,mu,sd=draw(s,N,0); lo,hi=bounds(mu,sd,N,2,1,ALPHA,'bernstein')
    return lo,hi,truth

def sign_data(s,lo,hi,truth):
    q=s[s.role.isin(['cal','test'])].copy(); rev=q.predicted.eq('DDoS').to_numpy()
    ex=orient_bounds(lo,hi,rev); q['sign_state']=signs(q.gap.to_numpy(),ex,TOL)
    q['truth_state']=signs(q.gap.to_numpy(),orient_bounds(truth,truth,rev),TOL)
    q['p_threshold']=(1+ex[1]+TOL)/2; q['p_gate']=q.confidence>q.p_threshold
    # Floating-point ties are recorded without changing the deadband.
    q['gate_mismatch']=q.p_gate.ne(q.sign_state.eq(2));q['near_boundary']=abs(q.confidence-q.p_threshold)<=1e-12
    require(not (q.gate_mismatch&~q.near_boundary).any(),'Algebraic identity violated away from boundary')
    return q

def groups(z):
    yield 'overall','ALL',np.ones(len(z),bool)
    for c in CL:
        yield 'true',c,z.label.eq(c).to_numpy();yield 'predicted',c,z.predicted.eq(c).to_numpy()
    if 'matched' in z:
        for c in CL:
            for match in [False,True]:yield 'true_overlap',c+(' matched' if match else ' unmatched'),z.label.eq(c).to_numpy()&z.matched.eq(match).to_numpy()

def selective_audit(q,d):
    cal=q[q.role=='cal']; out=[]; thresholds=[]; roc=[]
    for role,z in q.groupby('role'):
        for axis,c,mask in groups(z):
            y=z.wrong.to_numpy()[mask]; p=z.confidence.to_numpy()[mask]
            auc=float(roc_auc_score(y,-p)) if len(np.unique(y))==2 else np.nan
            roc.append(dict(role=role,axis=axis,group=c,n=int(mask.sum()),errors=int(y.sum()),error_ranking_auc=auc))
    for target in TARGETS:
        glob=float(np.quantile(cal.confidence,1-target)); nt=float(np.quantile(cal.novelty,target))
        th={c:float(np.quantile(cal.loc[cal.predicted==c,'confidence'],1-target)) if (cal.predicted==c).any() else np.inf for c in CL}
        thresholds.append(dict(target=target,global_confidence=glob,DoS_threshold=th['DoS'],DDoS_threshold=th['DDoS'],novelty_threshold=nt,DoS_cal_predictions=int(cal.predicted.eq('DoS').sum()),DDoS_cal_predictions=int(cal.predicted.eq('DDoS').sum())))
        for role,z in q.groupby('role'):
            pc=z.predicted.map(th).to_numpy();sg=z.sign_state.eq(2).to_numpy(); conf=z.confidence.to_numpy();nov=z.novelty.to_numpy()
            rules={'all':np.ones(len(z),bool),'confidence':conf>=glob,'predicted_class_confidence':conf>=pc,'positive_sign':sg,'algebraic_threshold':z.p_gate.to_numpy(),'novelty':nov<=nt,'confidence_novelty':(conf>=glob)&(nov<=nt),'sign_confidence_novelty':sg&(conf>=glob)&(nov<=nt),'algebraic_confidence_novelty':z.p_gate.to_numpy()&(conf>=glob)&(nov<=nt)}
            for method,ac in rules.items():
                for axis,c,mask in groups(z):
                    n=int(mask.sum());nac=int((mask&ac).sum());err=int((mask&ac&z.wrong.to_numpy()).sum())
                    out.append(dict(target=target,role=role,method=method,axis=axis,group=c,n=n,accepted=nac,errors=err,coverage=ratio(nac,n),risk=ratio(err,nac),unfiltered_errors=int((mask&z.wrong.to_numpy()).sum())))
    csv(d/'risk_coverage.csv',out);csv(d/'thresholds.csv',thresholds);csv(d/'error_auc.csv',roc)
    csv(d/'sign_identity.csv',q.groupby(['role','predicted']).agg(n=('record_id','size'),threshold=('p_threshold','first'),mismatch=('gate_mismatch','sum'),near_boundary=('near_boundary','sum')).reset_index())

def paired(u,v,d):
    a=pd.read_csv(u/'decision_records.csv.gz',float_precision='round_trip');b=pd.read_csv(v/'decision_records.csv.gz',float_precision='round_trip')
    a=a[a.role=='test'];b=b[b.role=='test'];z=a.merge(b,on=['record_id','group_id','scenario_id','label','role'],suffixes=('_unseen','_seen'),validate='one_to_one')
    require(len(z)==len(a)==len(b),'Paired test mismatch')
    for arm in ['unseen','seen']:z['positive_'+arm]=z['sign_state_'+arm].eq(2)
    rows=[]; files=[]
    for axis,group,mask in [('overall','ALL',np.ones(len(z),bool))]+[('true',c,z.label.eq(c)) for c in CL]+[('both_unmatched',c,z.label.eq(c)&~z.matched_seen&~z.matched_unseen) for c in CL]:
        y=z[mask]; n=len(y);a0=y.wrong_unseen.to_numpy(bool);a1=y.wrong_seen.to_numpy(bool)
        row=dict(axis=axis,group=group,n=n,wrong_unseen=int(a0.sum()),wrong_seen=int(a1.sum()),risk_unseen=ratio(a0.sum(),n),risk_seen=ratio(a1.sum(),n),delta_seen_minus_unseen=ratio(a1.sum()-a0.sum(),n),corrected=int((a0&~a1).sum()),new_errors=int((~a0&a1).sum()))
        for arm in ['unseen','seen']:
            pos=y['positive_'+arm];w=y['wrong_'+arm];row[arm+'_positive']=int(pos.sum());row[arm+'_positive_wrong']=int((pos&w).sum());row[arm+'_risk_given_positive']=ratio((pos&w).sum(),pos.sum());row[arm+'_positive_given_wrong']=ratio((pos&w).sum(),w.sum())
        rows.append(row)
    for (label,gid),y in z.groupby(['label','group_id']):
        files.append(dict(label=label,group_id=gid,n=len(y),wrong_unseen=int(y.wrong_unseen.sum()),wrong_seen=int(y.wrong_seen.sum()),delta_risk=float(y.wrong_seen.mean()-y.wrong_unseen.mean()),matched_unseen=int(y.matched_unseen.sum()),matched_seen=int(y.matched_seen.sum())))
    csv(d/'paired_summary.csv',rows);csv(d/'paired_files.csv',files);csv(d/'paired_records.csv.gz',z)

def decision_audit(scores, overlap_path, dest):
    s=verify_scores(scores)
    lo,hi,truth=fixed_bounds(s)
    q=sign_data(s,lo,hi,truth)
    match=pd.read_csv(overlap_path/'exact_vector_rows.csv.gz')
    require(match.record_id.is_unique and set(match.record_id)==set(q[q.role=='test'].record_id),'Exact overlap mismatch')
    q['matched']=q.record_id.map(match.set_index('record_id').train_count).fillna(-1).astype(int)>0
    q['overlap_available']=q.role.eq('test')
    selective_audit(q,dest)
    for file in ('risk_coverage.csv','error_auc.csv'):
        a=pd.read_csv(dest/file);csv(dest/file,a[~((a.role=='cal')&(a.axis=='true_overlap'))])
    csv(dest/'decision_records.csv.gz',q)
    csv(dest/'fixed_reference.csv',[dict(n=N,replicate=0,alpha=ALPHA,method='bernstein',
        lo_DoS=lo[0],hi_DoS=hi[0],lo_DDoS=lo[1],hi_DDoS=hi[1],true_DoS=truth[0],true_DDoS=truth[1],
        covered=bool(((lo<=truth)&(truth<=hi)).all()))])
