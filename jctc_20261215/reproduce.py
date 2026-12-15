"""Offline reconstruction of the JCTC tables from released derived data."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import argparse, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C.parent))
from privileged_training_shuffle import array_sha256, build_training_dos_assignment
if not __debug__:
    raise RuntimeError('Use Python without -O to enable the numerical checks.')
ap=argparse.ArgumentParser()
ap.add_argument('--data',type=Path,required=True,help='Root of Crystal-DOS-ResearchData')
ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args()
D=args.data/C.name
O=args.out
O.mkdir(parents=True,exist_ok=True)
def read(name):
    return pd.read_csv(D/name,float_precision='round_trip')
def close(x,y,tol=1e-9):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=False)
def export(df,name):
    df.to_csv(O/(name+'.csv'),index=False)
def load(p):
    return json.loads(p.read_bytes())
for root in [C,D]:
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        sha,file=line.split('  ',1)
        assert hashlib.sha256((root.parent/file).read_bytes()).hexdigest()==sha,file

P='lowlabel_full_correct'
S='lowlabel_structure'
H='lowlabel_full_shuffled'
arms=[P,S,H]
keys=['resource','fold','fraction','seed','variant']
cell=['resource','fraction','variant']
M=read('membership.csv.gz')
V=read('validation_runs.csv')
E=read('validation_errors.csv.gz')
cfg=load(C/'configs.json')
ref=read('../validation_run_metrics.csv')
assert len(V)==len(ref)==486 and set(V.config_id)==set(cfg) and len(cfg)==54
assert V.run_id.is_unique and not E.duplicated(['run_id','material_id']).any()
assert not M.duplicated(['resource','fold','material_id']).any()
assert M.groupby('resource').material_id.nunique().to_dict()=={'AFLOW':2560,'MP':10682}
counts=read('e0_fold_checks.csv').set_index(['resource','fold','budget'])
assert len(counts)==54 and counts.index.is_unique
for (res,fold),v in V.groupby(['resource','fold']):
    u=M[(M.resource==res)&(M.fold==fold)].sort_values('crystal_row').reset_index(drop=True)
    assert np.array_equal(u.crystal_row,np.arange(len(u)))
    tr=u[u.split=='train'].sort_values('split_rank').index.to_numpy()
    orig=u.dos_row.to_numpy('int64')
    data=SimpleNamespace(evaluation_unit=fold,partitions={'train':tr},observed=orig>=0,dos_rows=orig)
    assert (u.label_1<=u.label_5).all() and (u.label_5<=u.label_10).all()
    assert not u.loc[u.split!='train','label_10'].any()
    for seed in v.seed.unique():
        sh=build_training_dos_assignment(data,evaluation_unit=fold,base_seed=int(seed))
        assert np.array_equal(u['shuffle_'+str(seed)],sh.full_dos_rows)
    for r in v.itertuples():
        b=int(r.fraction[-3:])
        mask=u['label_'+str(b)].to_numpy('uint8')
        assigned=u['shuffle_'+str(r.seed)].to_numpy('int64') if r.variant==H else orig
        assert array_sha256(mask)==r.label_membership_sha256
        assert array_sha256(assigned)==r.assigned_dos_rows_sha256
        row=counts.loc[(res,fold,r.fraction)]
        assert (len(tr),mask.sum(),r.material_count,(u.split=='test').sum())==(row.train,row.labelled,row.validation,row.held_out)
        c=cfg[r.config_id]
        assert r.config_id==f'{res}_{r.fraction}_{r.seed}_{r.variant}'
        assert c['base_seed']==r.seed and c['label_fraction']==b/100 and r.label_repeat==0
        assert 0<r.best_epoch<=c['epochs'] and c['student_inference_modalities']==['crystal']
assert (E[['k_ae_gpa','g_ae_gpa']]>=0).all().all()
X=E.merge(V[['run_id',*keys]],validate='m:1')
assert len(X)==len(E)==V.material_count.sum()
assert len(X.merge(M[M.split=='validation'][['resource','fold','material_id']],validate='m:1'))==len(X)
agg=E.groupby('run_id').agg(n=('material_id','size'),k_mae_gpa=('k_ae_gpa','mean'),g_mae_gpa=('g_ae_gpa','mean'))
T=V.merge(agg,on='run_id',validate='1:1')
assert len(T)==486 and (T.n==T.material_count).all()
T=T.merge(ref,on=keys,validate='1:1',suffixes=('','_saved'))
for t in 'kg':
    close(T[t+'_mae_gpa'],T['plot_'+t+'_mae_gpa'],1e-9)
    close(T[t+'_mae_gpa'],T[t+'_mae_gpa_saved'],1e-7)
    score=T[t+'_mae_gpa']/T['normalizer_'+t.upper()+'_sd']
    close(score,T[t+'_selection_score'],1e-5)
close((T.k_selection_score+T.g_selection_score)/2,T.selection_score,1e-6)
stats=T.groupby(cell)[['selection_score','k_mae_gpa','g_mae_gpa']].agg(['mean','std'])
stats.columns=['_'.join(k) for k in stats.columns]
assert T.groupby(cell).size().eq(27).all() and len(stats)==18
close(stats,read('validation_by_budget.csv').set_index(cell).sort_index()[stats.columns],1e-7)
export(stats.reset_index(),'validation')
t=T.set_index(keys)
contrast=t.xs(P,level='variant')[['k_mae_gpa','g_mae_gpa']]-t.xs(S,level='variant')[['k_mae_gpa','g_mae_gpa']]
close(contrast.sort_index(),read('../paired_target_deltas.csv').set_index(keys[:-1]).sort_index(),1e-7)
export(contrast.rename(columns=lambda c:c.replace('mae','delta')).reset_index(),'paired_deltas')

# Average repeated validation appearances within material before resampling.
rng=np.random.default_rng(20261215)
gr=read('validation_groups.csv')
results=[]
for lib in ['MP','AFLOW']:
    x=X[X.resource==lib].rename(columns={'k_ae_gpa':'K','g_ae_gpa':'G'}).copy()
    x['budget']=x.fraction.str[-3:].astype(int)
    arr=x.pivot(index=['material_id','fold','seed'],columns=['budget','variant'],values=['K','G'])
    arr=arr.reindex(columns=pd.MultiIndex.from_product([['K','G'],[1,5,10],arms]))
    assert arr.notna().all().all() and arr.groupby(level=[0,1]).size().eq(3).all()
    mat=arr.groupby(level=0).mean()
    labels=gr[gr.resource==lib].set_index('material_id').sort_index()
    assert labels.index.equals(mat.index)
    close(labels.partitions,arr.groupby(level=0).size()/3)
    for dim,groups in [('all',['All']),('composition',['O','S-Se-Te','Metal-only','Other']),('arity',['1','2','3','4+'])]:
        for g in groups:
            ids=labels.index if dim=='all' else labels.index[labels[dim]==g]
            n=len(ids)
            if not n:continue
            def cube(values):
                a=values.to_numpy().reshape(len(values),2,3,3)
                return np.concatenate([a,a.mean(axis=2,keepdims=True)],axis=2)
            a=cube(mat.loc[ids])
            f=cube(arr[arr.index.get_level_values(0).isin(ids)].groupby(level=1).mean())
            delta=a[:,:,:,:1]-a[:,:,:,1:]
            fd=f[:,:,:,:1]-f[:,:,:,1:]
            w=rng.multinomial(n,np.full(n,1/n),size=2000)
            ci=np.quantile((w@delta.reshape(n,-1)/n).reshape(2000,2,4,2),[.025,.975],axis=0)
            for j,target in enumerate('KG'):
                for k,b in enumerate(['1','5','10','mean']):
                    for i,control in enumerate(['Structure','Shuffled']):
                        d=delta[:,j,k,i]
                        ds=fd[:,j,k,i]
                        results.append([lib,dim,g,target,b,control,n,*a[:,j,k].mean(0),d.mean(),*ci[:,j,k,i],np.median(d),np.mean(d<0),sum(ds<0),len(ds),ds.mean()])
expected=read('group_metrics.csv')
found=pd.DataFrame(results,columns=expected.columns)
assert len(found)==272 and found.iloc[:,:6].equals(expected.iloc[:,:6])
close(found.iloc[:,6:],expected.iloc[:,6:])
export(found,'group_metrics')

# Restore the first minimum on the archived validation trajectory.
hist=read('epochs.csv.gz').sort_values(['run_id','epoch'])
assert np.array_equal(hist.epoch,np.tile(np.arange(1,31),486))
minima=hist.loc[hist.groupby('run_id').validation_selection_score.idxmin()].merge(T,on='run_id',validate='1:1')
assert len(minima)==486 and (minima.epoch==minima.best_epoch).all()
close(minima.validation_selection_score,minima.selection_score)

# SI Figure S1. Each cell is a matched difference over 27 fold-seed pairs.
pot=read('potnet_units.csv')
pk=['resource','potnet_window','comparator','fraction']
assert len(pot)==648 and not pot.duplicated(pk+['fold','seed']).any()
vals=[]
for k,d in pot.groupby(pk):
    assert len(d)==27
    for t in 'kg':
        y=d[t+'_mae_gpa_potnet']-d[t+'_mae_gpa_comparator']
        close(y,d[t+'_mae_gpa_delta_potnet_minus_comparator'])
        vals.append([*k,t,len(y),y.mean()])
pk+=['target']
potnet=pd.DataFrame(vals,columns=pk+['paired_n','mean_delta_gpa'])
def match(df,ref,index):
    a=df.set_index(index).sort_index()
    b=ref.set_index(index).sort_index()
    assert a.index.equals(b.index) and a.index.is_unique
    close(a,b[a.columns])
match(potnet,read('../potnet_validation_plot_values.csv'),pk)
export(potnet,'potnet')

# MP held-out electronic descriptors. Pool variances refer to the same 4904 IDs.
ids=read('probe_membership.csv')
assert ids.material_id.is_unique and len(ids)==4904
assert len(ids.merge(M.query("resource=='MP' and split=='test'"),on=['fold','material_id','dos_row'],validate='1:1'))==4904
nf=read('paired_counts.csv').set_index('fold').test
close(ids.groupby('fold').size(),nf)
probe=read('per_probe.csv')
assert len(probe)==4050 and (probe.n==probe.fold.map(nf)).all()
close(probe.MAE/probe.training_sd,probe.normalized_MAE)
var=read('descriptor_variances.csv').set_index('descriptor').variance_ddof0
cols=['budget','arm','feature']
def micro(q,col):
    return np.average(q[col],weights=q.n)
sc=[];me=[];part={}
for k,d in probe.groupby(cols):
    primary=d[d.descriptor.isin(['D1','D2','D4'])]
    folds=primary.groupby('fold').normalized_MAE.mean().sort_index()
    part[k]=folds.to_numpy()
    sc.append([*k,len(ids),micro(primary,'normalized_MAE'),folds.mean(),micro(d,'normalized_MAE')])
    for desc,q in d.groupby('descriptor'):
        assert len(q)==27 and not q.duplicated(['fold','seed']).any() and q.n.sum()==3*len(ids)
        mse=np.average(q.RMSE**2,weights=q.n)
        me.append([*k,desc,len(ids),micro(q,'MAE'),q.MAE.mean(),np.sqrt(mse),1-mse/var[desc],micro(q,'normalized_MAE')])
scores=pd.DataFrame(sc,columns=read('scores.csv').columns)
metrics=pd.DataFrame(me,columns=read('metrics.csv').columns)
match(scores,read('scores.csv'),cols)
match(metrics,read('metrics.csv'),cols+['descriptor'])
export(scores,'scores')
export(metrics,'probe_metrics')
idx=scores.set_index(cols).primary_micro
contrasts=[]
for b in [1,5,10]:
    for f,c in [('p','Structure'),('p','Shuffled'),('h','Structure')]:
        a=(b,'Paired',f)
        z=(b,c,f)
        diff=part[a]-part[z]
        contrasts.append([b,f,c,idx[a],idx[z],idx[a]-idx[z],100*(1-idx[a]/idx[z]),diff.mean(),sum(diff<0),*diff])
cs=pd.DataFrame(contrasts,columns=read('contrasts.csv').columns)
match(cs,read('contrasts.csv'),['budget','feature','control'])
export(cs,'probe_contrasts')
ag=read('agreement_runs.csv').merge(V,on='run_id',validate='1:1')
assert len(ag)==81 and (ag.variant==P).all() and (ag.resource=='MP').all()
aa=read('within_paired.csv')
for r in aa.itertuples():
    d=ag[ag.fraction==f'label_fraction_{r.budget:03}']
    close([micro(d,k) for k in aa.columns[2:]],list(r)[3:])

# External transfer. Compute point estimates from run metrics, retain published interval endpoints.
ex=read('external_runs.csv')
status=read('external_target_status.csv')
prov=load(D/'external_provenance.json')
assert len(status)==424 and status.material_id.is_unique and status.status.value_counts().to_dict()==prov['target_status_counts']
assert (status.status=='eligible').sum()==82
assert len(ex)==1944 and not ex.duplicated(keys).any() and ex.run_number.is_unique
assert set(ex.loc[ex.status=='failed','run_number'])=={2,3}
assert ex.loc[ex.status=='failed',['K_MAE_GPa','G_MAE_GPa']].isna().all().all()
summary=read('../external_all_72_groups.csv').set_index(cell)
ext=[]
for a in load(D/'external_arms.json'):
    k=tuple(a[c] for c in cell)
    d=ex.groupby(cell).get_group(k)
    s=d[d.status=='success']
    v=summary.loc[k]
    assert len(d)==v.planned_runs==27 and len(s)==v.successful_runs==a['successful_runs']
    assert (len(s)==27)==v.complete_27_run_aggregate_available
    for t in 'KG':
        assert s[t+'_n'].eq(82).all()
        y=s[t+'_MAE_GPa']
        z=a['completed_run_descriptive'][t]
        close([y.mean(),y.std()],[v[t+'_completed_mean_MAE_GPa'],v[t+'_completed_run_SD_GPa']])
        close([y.mean(),y.std()],[z['mean_run_MAE_GPa'],z['sd_run_MAE_GPa']])
        ext.append([*k,t,len(s),y.mean(),y.std()])
ext=pd.DataFrame(ext,columns=cell+['target','completed','mean','sd'])
assert len(ext)==144 and not ext.duplicated(cell+['target']).any()
export(ext,'external_summary')
ref=read('../external_primary_6_groups.csv').set_index(['resource','fraction'])
primary=[]
for (r,b,t),g in ext[ext.variant.isin(arms)].groupby(['resource','fraction','target']):
    assert g.completed.eq(27).all()
    p,s,h=g.set_index('variant').loc[arms,'mean']
    saved=ref.loc[(r,b)]
    close(p-s,saved[t+'_paired_minus_structure_GPa'])
    primary.append([r,b,t,82,27,s,p,h,p-s,p-h,saved[t+'_saved_bootstrap_95pct_lower_GPa'],saved[t+'_saved_bootstrap_95pct_upper_GPa']])
pri=pd.DataFrame(primary,columns=read('external_primary_recomputed.csv').columns)
match(pri,read('external_primary_recomputed.csv'),['resource','budget','target'])
export(pri,'external_primary')

# CPU timings are paired measurements, not a GPU time estimate.
forward=read('matched_cpu.csv')
backward=read('matched_backward_cpu.csv')
assert len(forward)==80 and len(backward)==140
cost={}
for model in [S,P]:
    fw=forward[forward.model==model].ms_64
    bw=backward[backward.model==model].groupby('batch').ms
    assert len(fw)==40 and len(bw)==35 and bw.size().eq(2).all()
    cost[model]=dict(forward_ms_q25_median_q75=np.quantile(fw,[.25,.5,.75]).tolist(),
                     backward_inclusive_ms_q25_median_q75=np.quantile(bw.mean(),[.25,.5,.75]).tolist(),
                     seconds_35_batches=bw.mean().sum()/1000)
cost['relative_percent']=100*(cost[P]['seconds_35_batches']/cost[S]['seconds_35_batches']-1)
close(round(cost['relative_percent'],2),4.91)
receipt=dict(validation_runs=len(T),validation_error_rows=len(E),epochs=len(hist),configurations=len(cfg),
             material_group_intervals=len(found),potnet_cells=len(potnet),probe_fits=len(probe),
             probe_scores=len(scores),probe_contrasts=len(cs),external_attempts=len(ex),
             external_successes=int((ex.status=='success').sum()),external_groups=len(summary),
             external_primary=len(pri),external_intervals='saved endpoints only',cost=cost,
             python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__)
(O/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
