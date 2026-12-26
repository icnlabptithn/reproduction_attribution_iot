"""Regenerate the five figures and five tables from newly exported CSVs."""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

def build(P):
    P=Path(P)
    D=P/'figure_data'; F=P/'figures'; T=P/'tables'
    for f in [D,F,T]:f.mkdir(exist_ok=True)
    def read(filename):return pd.read_csv(P/filename,low_memory=False)
    s=read('paired_summary.csv');r=read('risk_coverage.csv');i=read('sign_identity.csv')
    b=read('reference_bounds.csv');j=read('joint_trials.csv');p=read('performance.csv');f=read('paired_files.csv')
    assert (s.wrong_unseen-s.wrong_seen==s.corrected-s.new_errors).all()
    assert np.allclose(s.risk_seen,s.wrong_seen/s.n)
    assert (i.mismatch<=i.near_boundary).all()
    q=s[s.axis=='true'].copy();q['recall_unseen']=1-q.risk_unseen;q['recall_seen']=1-q.risk_seen
    overall=s[s.axis=='overall'].copy()
    assert len(overall)==39
    assert len(q)==78
    models=['HGB','RF','MLP']; pairs=['SYN_PSHACK','TCP_TCP','UDP_UDP','ICMP','SYN','TCP','UDP']
    names={'SYN_PSHACK':'SYN/PSHACK','TCP_TCP':'TCP','UDP_UDP':'UDP','ICMP':'ICMP','SYN':'SYN','TCP':'TCP','UDP':'UDP'}
    colors={'HGB':'#124b79','RF':'#b34c19','MLP':'#387548'}
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.045)
        fig.savefig(F/(name+'.png'),dpi=240,bbox_inches='tight',pad_inches=.045)
        plt.close(fig)
    # Network schematic to scale for two columns.
    fig,ax=plt.subplots(figsize=(7.1,2.95));ax.set_xlim(0,12);ax.set_ylim(0,5);ax.axis('off')
    def box(x,y,w,h,txt):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',edgecolor='#204765',facecolor='white',lw=1.3))
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=9)
    def arr(x,y,xx,yy,ls='-'):
        ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=1.2,color='#263238',linestyle=ls))
    box(.1,3.55,2.25,1.1,'IoT devices\nNormal /\ncompromised')
    box(3.05,3.55,2.3,1.1,'Access network\nGateway')
    box(6.05,3.55,2.25,1.1,'Application\nservices')
    box(3.05,1.7,2.3,1.1,'Traffic\nstatistics\n$\\mathbf{x}=\\psi(\\mathcal{T})$')
    box(6.05,1.7,2.25,1.1,'DoS / DDoS\nclassifier')
    box(9,1.7,2.85,1.1,'Margin $g$\nPredicted class')
    box(.1,.15,2.25,1.1,'Traffic samples\nClass mixtures')
    box(3.05,.15,2.3,1.1,'Class means\nConfidence\nintervals')
    box(6.05,.15,2.25,1.1,'Aggregate sign\nassessment')
    box(9,.15,2.85,1.1,'Alarm review\nNot an error\nguarantee')
    arr(2.35,4.1,3.05,4.1);arr(5.35,4.1,6.05,4.1);arr(4.2,3.55,4.2,2.8,'--');arr(5.35,2.25,6.05,2.25);arr(8.3,2.25,9,2.25);arr(2.35,.7,3.05,.7);arr(5.35,.7,6.05,.7);arr(8.3,.7,9,.7);arr(9.7,1.7,8.2,1.25)
    ax.text(4.45,3.17,'traffic copy',fontsize=9,ha='left');save(fig,'network')
    # paired class recall arrows
    fig,axs=plt.subplots(2,4,figsize=(7.3,4.65),sharex=True,sharey=True)
    for k,pair in enumerate(pairs):
        ax=axs.flat[[0,1,2,4,5,6,7][k]]; z=q[q.scenario_pair==pair]; ax.plot([0,1],[1,0],':',color='0.55',lw=1)
        for (m,rep),t in z.groupby(['model','split_replicate']):
            x=t.set_index('group');a=x.loc['DoS',['recall_unseen','recall_seen']].to_numpy();c=x.loc['DDoS',['recall_unseen','recall_seen']].to_numpy()
            ax.annotate('',xy=(a[1],c[1]),xytext=(a[0],c[0]),arrowprops={'arrowstyle':'->','color':colors[m],'lw':1.15,'alpha':.85});ax.scatter(a[0],c[0],s=14,color=colors[m],marker='o',facecolors='none');ax.scatter(a[1],c[1],s=13,color=colors[m])
        ax.set(title=names[pair],xlim=(-.08,1.08),ylim=(-.08,1.08),xticks=[0,.5,1],yticks=[0,.5,1]);ax.grid(alpha=.17);ax.tick_params(labelsize=9)
    axs.flat[3].axis('off');axs.flat[3].legend(handles=[Line2D([0],[0],color=colors[m],lw=1.6,label=m) for m in models]+[Line2D([0],[0],marker='o',markerfacecolor='white',color='0.3',lw=0,label='Unseen'),Line2D([0],[0],marker='o',color='0.3',lw=0,label='Seen')],loc='center',frameon=False)
    fig.supxlabel('DoS recall',y=.015);fig.supylabel('DDoS recall',x=.015);fig.tight_layout(rect=(.035,.05,1,1));save(fig,'paired_recall')
    q.to_csv(D/'fig_paired_recall.csv',index=False)
    # Audit risk vs coverage true DoS, B2 and unseen max selected 3 fold. Scatter test actual coverage.
    z=r[(r.role=='test')&(r.axis=='true')&(r.group=='DoS')&(r.study.eq('audit'))&(r.profile=='Compact')&(r.scenario_pair.isin(['represented','SYN_PSHACK','TCP_TCP','UDP_UDP']))&(r.method.isin(['positive_sign','confidence','predicted_class_confidence','novelty','sign_confidence_novelty']))].copy()
    z=z[(z.coverage>=.01)&z.risk.notna()].copy();z=z[~((z.method=='positive_sign')&(z.target!=.5))]
    z.to_csv(D/'fig_risk_coverage.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.75),sharey=True)
    meth={'confidence':('o','#124b79'),'predicted_class_confidence':('s','#b34c19'),'novelty':('^','#387548'),'sign_confidence_novelty':('x','#6f4c9b'),'positive_sign':('D','#111111')}
    for ax,sel,title in [(axs[0],z.scenario_pair=='represented','Represented scenarios'),(axs[1],z.scenario_pair!='represented','Held-out scenarios')]:
        for method,(marker,c) in meth.items():
            g=z[sel&(z.method==method)]; ax.scatter(g.coverage*100,g.risk*100,c=c,marker=marker,s=(26 if method=='positive_sign' else 16),alpha=.65,lw=.8)
        ax.set(title=title,xlim=(0,103),ylim=(-2,103),xlabel='DoS test coverage (%)');ax.grid(alpha=.2)
    axs[0].set_ylabel('Error among retained DoS (%)')
    fig.legend(handles=[Line2D([0],[0],marker=mk,color=co,lw=0,label=lab) for (mk,co),lab in zip(meth.values(),['Confidence','Class threshold','Distance','Joint gate','Positive sign'])],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.10))
    fig.tight_layout();save(fig,'risk_coverage')
    # Positive sign reliability by paired condition all models
    a=overall.copy();a['label']=a.scenario_pair.map(names);a.to_csv(D/'fig_sign_risk.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.1),sharey=True,gridspec_kw={'width_ratios':[3,4]})
    for ax,ps in zip(axs,[pairs[:3],pairs[3:]]):
        for k,pa in enumerate(ps):
            z=a[a.scenario_pair==pa]
            for m,offset in zip(models,[-.24,0,.24]):
                g=z[z.model==m];x=k+offset
                for row in g.itertuples():ax.plot([x-.07,x+.07],[100*row.unseen_risk_given_positive,100*row.seen_risk_given_positive],color=colors[m],alpha=.55,lw=1);ax.scatter(x-.07,100*row.unseen_risk_given_positive,facecolors='none',edgecolors=colors[m],s=19);ax.scatter(x+.07,100*row.seen_risk_given_positive,color=colors[m],s=17)
        ax.set_xticks(range(len(ps)),[names[x] for x in ps],rotation=20,ha='right');ax.set_ylim(-3,103);ax.grid(axis='y',alpha=.2)
    axs[0].set_title('CICIoT2023');axs[1].set_title('CICIoMT2024');axs[0].set_ylabel('Error given positive sign (%)')
    fig.legend(handles=[Line2D([0],[0],color=colors[m],label=m) for m in models]+[Line2D([0],[0],marker='o',markerfacecolor='white',color='0.3',lw=0,label='Unseen'),Line2D([0],[0],marker='o',color='0.3',lw=0,label='Seen')],loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.5,1.04));fig.tight_layout(rect=(0,0,1,.9));save(fig,'sign_risk')
    # Reference sample size: V6 compact average over configurations and draws, not pooled records
    vj=j[j.study.eq('audit')];vb=b[b.study.eq('audit')];u=vj[(vj.label=='ALL')&(vj.profile=='Compact')&(vj.method!='point')].copy();u['resolved']=1-u.unresolved/u.n
    agg=u.groupby(['n_reference','method']).resolved.agg(['mean','min','max']).reset_index();agg.to_csv(D/'fig_sample_size.csv',index=False)
    fig,ax=plt.subplots(figsize=(3.45,2.25))
    for method,c,mk in [('hoeffding','#124b79','o'),('bernstein','#b34c19','s')]:
        z=agg[agg.method==method];ax.plot(z.n_reference,z['mean']*100,marker=mk,label=method.capitalize(),color=c)
    ax.set(xscale='log',xticks=[50,200,1000,5000],xticklabels=['50','200','1000','5000'],xlabel='Reference records per class',ylabel='Resolved signs (%)',ylim=(0,103));ax.grid(alpha=.2);ax.legend(frameon=False,loc='lower right');fig.tight_layout();save(fig,'sample_size')
    # table values generated from data
    def pct(x):return f'{100*x:.1f}'
    def ran(x):return pct(x.min())+'--'+pct(x.max())
    def tab(name,rows):
        (T/(name+'.tex')).write_text('\n'.join(rows)+'\n',encoding='utf-8')
        columns={
          'plan':['scenario','fit_DoS_DDoS','cal_DoS_DDoS','test_DoS_DDoS'],
          'paired':['scenario','DoS_recall_unseen_pct','DoS_recall_seen_pct','DDoS_recall_unseen_pct','DDoS_recall_seen_pct','balanced_accuracy_seen_pct','positive_error_seen_pct'],
          'identity':['evaluation','instances','mismatch','boundary'],
          'coverage':['evaluation','hoeffding_covered_total','bernstein_covered_total'],
          'selectivity':['gate','lower','same','higher','coverage_below_1pct']}[name]
        values=[]
        for row in rows:
            if ' & ' not in row:continue
            values.append([x.strip().replace('\\%','%') for x in row.rsplit('\\\\',1)[0].split(' & ')])
        table=pd.DataFrame(values,columns=columns)
        if name in ('plan','paired'):
            table.insert(0,'dataset',['CICIoT2023']*3+['CICIoMT2024']*4)
        table.to_csv(T/(name+'.csv'),index=False)
    rows=[]
    for pa in pairs:
        x=q[q.scenario_pair==pa]; y=overall[overall.scenario_pair==pa];ba=p[(p.scenario_pair==pa)&(p.role=='test')&(p.arm=='seen')&p.study.eq('paired')]
        rr=[]
        for c in ['DoS','DDoS']:
            t=x[x.group==c];rr.extend([ran(t.recall_unseen),ran(t.recall_seen)])
        rows.append(' & '.join([names[pa],*rr,ran(ba.balanced_accuracy),ran(y.seen_risk_given_positive)])+r' \\')
    tab('paired',rows)
    rows=[]
    for beg,z in [('Audit',i[i.study.eq('audit')]),('2023 paired',i[i.study.eq('paired') & i.dataset.eq('CICIoT2023')]),('2024 paired',i[i.dataset.eq('CICIoMT2024')])]:
        rows.append(f'{beg} & {z.n.sum():,} & {z.mismatch.sum()} & {z.near_boundary.sum()}'+r' \\')
    tab('identity',rows)
    rows=[]
    for dataset,zz in [('2023 audit',vb[(vb.n_reference==5000)&(vb.method!='point')]),('2023 paired',b[b.study.eq('paired') & b.dataset.eq('CICIoT2023')]),('2024 paired',b[b.study.eq('paired') & b.dataset.eq('CICIoMT2024')])]:
        out=[]
        for m in ['hoeffding','bernstein']:
            t=zz[zz.method==m];out.append(f'{int(t.covered.sum()):,}/{len(t):,}')
        rows.append(' & '.join([dataset,*out])+r' \\')
    tab('coverage',rows)
    # Direct check of frozen tables
    c=r[(r.role=='test')&(r.axis=='overall')&(r.group=='ALL')&(r.study.eq('audit'))&(r['scenario_pair']!='represented')&(r.profile=='Compact')]
    assert c.checkpoint.nunique()==30
    rows=[]
    for method,target,label in [('positive_sign',.5,'Positive sign'),('confidence',.5,'Confidence (50\\%)'),('confidence',.8,'Confidence (80\\%)'),('predicted_class_confidence',.5,'Class threshold (50\\%)'),('predicted_class_confidence',.8,'Class threshold (80\\%)'),('novelty',.5,'Distance (50\\%)'),('novelty',.8,'Distance (80\\%)'),('sign_confidence_novelty',.5,'Joint gate (50\\%)'),('sign_confidence_novelty',.8,'Joint gate (80\\%)')]:
        t=c[(c.method==method)&np.isclose(c.target,target)].copy();assert len(t)==30
        delta=t.risk-t.unfiltered_errors/t.n; low=t.coverage<.01
        cnt=[int((~low&(delta<-.02)).sum()),int((~low&(abs(delta)<=.02)).sum()),int((~low&(delta>.02)).sum()),int(low.sum())]
        rows.append(' & '.join([label,*map(str,cnt)])+r' \\')
    tab('selectivity',rows)
    # Table I: verify constant role and class budgets over both arms and exposure choices.
    pc=read('paired_plan_counts.csv')
    assert pc.groupby(['dataset','scenario_pair','role','label']).files.nunique().max()==1
    rows=[]
    for pa in pairs:
        t=pc[(pc.scenario_pair==pa)&(pc.replicate==0)&(pc.arm=='unseen')].set_index(['role','label']).files
        if pa==pairs[0]:rows.append(r'\multicolumn{4}{l}{CICIoT2023}\\')
        if pa=='ICMP':rows.extend([r'\midrule',r'\multicolumn{4}{l}{CICIoMT2024}\\'])
        rows.append(' & '.join([{'TCP_TCP':'TCP/TCP','UDP_UDP':'UDP/UDP'}.get(pa,names[pa])]+[str(t.loc[(role,'DoS')])+'/'+str(t.loc[(role,'DDoS')]) for role in ['fit','cal','test']])+r' \\')
    tab('plan',rows)
    (T/'generated.tex').write_text(''.join('\\newcommand{\\rows'+n+'}{%\n'+(T/(n+'.tex')).read_text()+'}\n' for n in ('plan','identity','paired','coverage','selectivity')),encoding='utf-8')
    print('REPORT PASS: five figures and five tables')

    # Manuscript text numbers: explicit coverage/recall, sign errors and acceptance counts.
    stats=[]
    for (ds,case,axis,group),z in s.groupby(['dataset','scenario_pair','axis','group']):
        for arm in ('unseen','seen'):
            risk=z['risk_'+arm]; sign=z[arm+'_risk_given_positive'];cov=z[arm+'_positive']/z.n.replace(0,np.nan)
            stats.append(dict(dataset=ds,scenario_pair=case,axis=axis,group=group,arm=arm,
                comparisons=len(z),risk_min=risk.min(),risk_max=risk.max(),positive_risk_min=sign.min(),positive_risk_max=sign.max(),
                positive_coverage_min=cov.min(),positive_coverage_max=cov.max()))
    pd.DataFrame(stats).to_csv(T/'text_result_ranges.csv',index=False)
    jj=j[j.label.eq('ALL')].groupby(['dataset','study','profile','n_reference','method']).agg(
        trials=('n','size'),evaluation_instances=('n','sum'),false_certificates=('false_certificate','sum'),
        positive=('positive_certified','sum'),unresolved=('unresolved','sum')).reset_index()
    jj.to_csv(T/'reference_trial_summary.csv',index=False)
    # Overall paired changes and directionality at the stated two-point threshold.
    overall=s[s.axis.eq('overall')].copy()
    overall['lower']=overall.delta_seen_minus_unseen<-.02
    overall['higher']=overall.delta_seen_minus_unseen>.02
    overall['same']=~(overall.lower|overall.higher)
    overall.groupby('dataset').agg(comparisons=('n','size'),lower=('lower','sum'),same=('same','sum'),higher=('higher','sum')).reset_index().to_csv(T/'paired_direction_summary.csv',index=False)

    # Published structural totals are checks, not tuning targets or replacements for newly measured results.
    checks=[
        ('identity_evaluation_instances',int(i.n.sum()),10953000),
        ('audit_configurations',int(i[i.study.eq('audit')].checkpoint.nunique()),39),
        ('paired_comparisons',int(len(s[s.axis.eq('overall')])),39),
        ('paired_2023_bound_trials',int(len(b[b.study.eq('paired') & b.dataset.eq('CICIoT2023')])),10800),
        ('paired_2024_bound_trials',int(len(b[b.study.eq('paired') & b.dataset.eq('CICIoMT2024')])),4800)]
    pd.DataFrame([dict(metric=k,observed=v,expected=e,status='PASS' if v==e else 'REVIEW') for k,v,e in checks]).to_csv(T/'structural_checks.csv',index=False)
    assert all(v==e for _,v,e in checks),'Unexpected experimental totals'
