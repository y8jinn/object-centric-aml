#!/usr/bin/env python3
"""LI all-active OOF, fixed HI conditional-module baseline and context arms."""
import gc,hashlib,json,os,resource,runpy,sys,time
from pathlib import Path
import numpy as np,pandas as pd,psutil
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';OUT=O/'13_overall_models';G=O/'09_account_gfp/account_gfp.parquet';F=O/'10_fanin_context/fanin_context.parquet';C=O/'11_cycle_context/CONTEXT.parquet';P=O/'12_cycle_process12/PROCESS_FEATURES.parquet';S=O/'08_splits/SPLITS.parquet';CO=O/'06_cohort/COHORT_LABEL_FREE.parquet';FI=O/'04_fanin_candidates/FANIN_CANDIDATES.parquet';FP=O/'14_fanin_process/PROCESS_FEATURES.parquet';SEED=20260807
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def prepare():
 assert not OUT.exists();OUT.mkdir();s=pd.read_parquet(S);s=s[s.task.eq('OVERALL')].sort_values('account_id');assert len(s)==540566 and s.account_id.is_unique and int(s.label.sum())==4864 and set(s.fold)=={1,2,3,4,5};c=pd.read_parquet(CO);assert len(c)==len(s) and set(c.account_id)==set(s.account_id)
 fs=json.loads((R/'outputs/amlworld_ocpm_ablation_v2_inputs_v1/FEATURE_SETS.json').read_text())['arms'];rich=json.loads((R/'outputs/amlworld_ocpm_rich_v3_development_results_v1/FROZEN_INPUTS.json').read_text())['features'];cn=json.loads((R/'config/cycle_5hop_context_protocol_v1.json').read_text())['context_features'];pn=json.loads((R/'outputs/amlworld_cycle_role_object_variant_development_v1/CONTRACT.json').read_text())['feature_set'];assert len(fs['GFP'])==860 and len(fs['M0'])==870 and len(rich)==970 and len(cn)==11 and len(pn)==12
 features=fs['GFP']+['fanin_module_applies','cycle3_module_applies']+['fi__'+x for x in fs['M0'][860:]]+['cy__'+x for x in cn]+['fi__'+x for x in rich[870:]]+['cy__'+x for x in pn];assert len(features)==995 and len(set(features))==995;save(OUT/'FEATURES.json',{'M0':features[:860],'M1':features[:862],'M2':features[:883],'M3':features})
 files=[S,CO,G,F,C,P,FI,R/'src/gfp_account_projection_baseline.py',R/'outputs/amlworld_ocpm_ablation_v2_inputs_v1/FEATURE_SETS.json',R/'outputs/amlworld_ocpm_rich_v3_development_results_v1/FROZEN_INPUTS.json',R/'outputs/amlworld_cycle_role_object_variant_development_v1/CONTRACT.json',Path(__file__)];contract={'task':'all 540566 active LI accounts; direct Is Laundering sender or receiver in target window; group 5-fold; fold-local negative/positive scale weight','target_and_splits':'08_splits/SPLITS.parquet OVERALL fixed seed 20260807','features':'same HI feature names/ordering; applicability flags, native NaN; FI module for candidates only and Cycle module for 3-hop candidates only','configuration':'GFP860, applies2, FI Context10, Cycle Context11, FI Process100, Cycle Process12; XGB factory 200 trees/depth6 lr.1 seed=20260807+fold n_jobs8','pending_fanin_process':'M3 MUST NOT run until exact original 100-column FI Process matches specification and has source verification; no replacement or fill','k':[3033,27028],'feature_or_param_tuning':False,'source_sha256':{str(p.relative_to(R)):sha(p) for p in files},'features_sha256':sha(OUT/'FEATURES.json'),'no_api':True};save(OUT/'CONTRACT.json',contract);save(OUT/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(OUT/'CONTRACT.json')});print('LI OVERALL CONTRACT FROZEN; expected FI Process unavailable until validated',flush=True)
def frozen():
 d=json.loads((OUT/'CONTRACT.json').read_text());assert sha(OUT/'CONTRACT.json')==json.loads((OUT/'CONTRACT_SHA256.json').read_text())['CONTRACT.json'];assert sha(OUT/'FEATURES.json')==d['features_sha256'];
 for p,h in d['source_sha256'].items():assert sha(R/p)==h,p
 return d
def assemble(m3=False):
 frozen();split=pd.read_parquet(S);split=split[split.task.eq('OVERALL')].sort_values('account_id').reset_index(drop=True);co=pd.read_parquet(CO);u=split.merge(co,on='account_id',validate='one_to_one');assert len(u)==540566 and u.account_id.is_unique
 fs=json.loads((R/'outputs/amlworld_ocpm_ablation_v2_inputs_v1/FEATURE_SETS.json').read_text())['arms'];g=pd.read_parquet(G,columns=['account_id','feature_available_at']+fs['GFP']);loc=pd.Index(g.account_id).get_indexer(u.account_id);assert (loc>=0).all() and (pd.to_datetime(g.feature_available_at.iloc[loc])==pd.Timestamp('2022-09-17 15:29')).all();width=995 if m3 else 883;X=np.full((len(u),width),np.nan,np.float32);X[:,:860]=g[fs['GFP']].iloc[loc].to_numpy(np.float32);del g,loc;gc.collect();assert not np.isinf(X[:,:860]).any();X[:,860]=u.fanin.to_numpy(np.float32);X[:,861]=u.cycle3.to_numpy(np.float32)
 f=pd.read_parquet(F);q=pd.Index(u.account_id).get_indexer(f.account_id);assert len(f)==int(u.fanin.sum()) and (q>=0).all() and f.account_id.is_unique;X[q,862:872]=f[fs['M0'][860:]].to_numpy(np.float32);cy=pd.read_parquet(C);cy=cy[cy.hop.eq(3)];q=pd.Index(u.account_id).get_indexer(cy.account_id);cn=json.loads((R/'config/cycle_5hop_context_protocol_v1.json').read_text())['context_features'];assert len(cy)==int(u.cycle3.sum()) and (q>=0).all();X[q,872:883]=cy[cn].to_numpy(np.float32)
 if m3:
  assert FP.exists() and (FP.parent/'VALIDATION.json').exists(),'Exact FI Process input is not available; do not impute or relabel.'
  v=json.loads((FP.parent/'VALIDATION.json').read_text());assert v['status']=='PASS';fi=pd.read_parquet(FP);want=json.loads((R/'outputs/amlworld_ocpm_rich_v3_development_results_v1/FROZEN_INPUTS.json').read_text())['features'][870:];assert set(want)<=set(fi.columns);q=pd.Index(u.account_id).get_indexer(fi.account_id);assert len(fi)==int(u.fanin.sum()) and (q>=0).all();X[q,883:983]=fi[want].to_numpy(np.float32);cp=pd.read_parquet(P);pn=json.loads((R/'outputs/amlworld_cycle_role_object_variant_development_v1/CONTRACT.json').read_text())['feature_set'];q=pd.Index(u.account_id).get_indexer(cp.account_id);assert len(cp)==int(u.cycle3.sum()) and (q>=0).all();X[q,983:995]=cp[pn].to_numpy(np.float32)
 assert not np.isinf(X).any();return u,X
def train(arms):
 d=frozen();m3='M3' in arms;u,X=assemble(m3);factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster'];import xgboost;assert xgboost.__version__=='3.2.0';y=u.label.to_numpy(int);fold=u.fold.to_numpy(int);grp=u.group_id.to_numpy(str);widths={'M0':860,'M1':862,'M2':883,'M3':995}
 for arm in arms:
  for k in range(1,6):
   model=OUT/f'MODEL_{arm}_FOLD{k}.json';pred=OUT/f'PRED_{arm}_FOLD{k}.npy';meta=OUT/f'RUN_{arm}_FOLD{k}.json'
   if any(x.exists() for x in (model,pred,meta)):
    assert all(x.exists() for x in (model,pred,meta));r=json.loads(meta.read_text());assert sha(model)==r['model_sha256'] and sha(pred)==r['pred_sha256'];print('CHECKPOINT',arm,k,flush=True);continue
   if psutil.disk_usage(OUT).free<1024**3:raise RuntimeError('disk reserve below 1GiB, stop without sampling')
   tr=fold!=k;va=~tr;assert not set(grp[tr])&set(grp[va]) and len(set(y[tr]))==len(set(y[va]))==2;mod,spec=factory('xgboost',SEED+k,y[tr]);t=time.monotonic();mod.fit(X[tr,:widths[arm]],y[tr]);z=mod.predict_proba(X[va,:widths[arm]])[:,1];assert np.isfinite(z).all();b=mod.get_booster();split=sum('"split"' in x for x in b.get_dump(dump_format='json'));assert split>0;b.save_model(str(model));np.save(pred,z,allow_pickle=False);r={'arm':arm,'fold':k,'train':int(tr.sum()),'validation':int(va.sum()),'train_positive':int(y[tr].sum()),'valid_positive':int(y[va].sum()),'features':widths[arm],'seed':SEED+k,'scale_pos_weight':float((tr.sum()-y[tr].sum())/y[tr].sum()),'nontrivial_trees':split,'unique_scores':len(np.unique(z)),'seconds':round(time.monotonic()-t,2),'peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'model_sha256':sha(model),'pred_sha256':sha(pred),'spec':spec};save(meta,r);print('FIT',arm,k,'sec',r['seconds'],'rss_mib',r['peak_rss_mib'],flush=True);del mod,b,z;gc.collect()
def evaluate():
 d=frozen();s=pd.read_parquet(S);u=s[s.task.eq('OVERALL')].sort_values('account_id').reset_index(drop=True).merge(pd.read_parquet(CO),on='account_id',validate='one_to_one');y=u.label.to_numpy(int);fold=u.fold.to_numpy(int);ids=u.account_id.to_numpy(str);out=[];foldout=[];sub=[];scores={};comparisons=[]
 for arm in ['M0','M1','M2','M3']:
  if not all((OUT/f'RUN_{arm}_FOLD{k}.json').exists() for k in range(1,6)):print('ARM_INCOMPLETE',arm,flush=True);continue
  z=np.full(len(u),np.nan)
  for k in range(1,6):
   meta=json.loads((OUT/f'RUN_{arm}_FOLD{k}.json').read_text());p=OUT/f'PRED_{arm}_FOLD{k}.npy';assert sha(p)==meta['pred_sha256'];z[fold==k]=np.load(p,allow_pickle=False)
  assert np.isfinite(z).all();scores[arm]=z;order=np.lexsort((ids,-z));rank=np.empty(len(y),int);rank[order]=np.arange(1,len(y)+1);u['score_'+arm]=z;u['rank_'+arm]=rank
  for k in d['k']:
   top=rank<=k;hits=int(y[top].sum());out.append({'model':arm,'n':len(y),'positive':int(y.sum()),'AP':float(average_precision_score(y,z)),'AUROC':float(roc_auc_score(y,z)),'K':k,'P_at_K':hits/k,'R_at_K':hits/int(y.sum()),'positive_at_K':hits})
   for typ,sel in [('FANIN_ONLY',u.fanin&~u.cycle3),('CYCLE_ONLY',~u.fanin&u.cycle3),('BOTH',u.fanin&u.cycle3),('NEITHER',~u.fanin&~u.cycle3)]:
    sel=sel.to_numpy(bool);ys=y[sel];sub.append({'model':arm,'K':k,'subgroup':typ,'n':int(sel.sum()),'positive':int(ys.sum()),'AP_within':float(average_precision_score(ys,z[sel])) if 0<ys.sum()<len(ys) else None,'AUROC_within':float(roc_auc_score(ys,z[sel])) if 0<ys.sum()<len(ys) else None,'positive_in_global_topK':int(y[top&sel].sum()),'accounts_in_global_topK':int((top&sel).sum())})
  for k in range(1,6):
   m=fold==k;foldout.append({'model':arm,'fold':k,'n':int(m.sum()),'positive':int(y[m].sum()),'AP':float(average_precision_score(y[m],z[m])),'AUROC':float(roc_auc_score(y[m],z[m])),'score_min':float(z[m].min()),'score_median':float(np.median(z[m])),'score_max':float(z[m].max())})
 for a,b in [('M0','M1'),('M1','M2'),('M2','M3'),('M0','M3')]:
  if a not in scores or b not in scores:continue
  for k in d['k']:
   ia=u['rank_'+a]<=k;ib=u['rank_'+b]<=k;plus=ib&~ia;minus=ia&~ib;new=int(u.loc[plus,'label'].sum());lost=int(u.loc[minus,'label'].sum());comparisons.append({'comparison':a+'->'+b,'K':k,'new_positive':new,'lost_positive':lost,'net_positive':new-lost})
 u.to_parquet(OUT/'OOF_AVAILABLE_ARMS.parquet',index=False);pd.DataFrame(out).to_csv(OUT/'METRICS_AVAILABLE_ARMS.csv',index=False);pd.DataFrame(foldout).to_csv(OUT/'FOLD_METRICS_AVAILABLE_ARMS.csv',index=False);pd.DataFrame(sub).to_csv(OUT/'SUBGROUP_METRICS_AVAILABLE_ARMS.csv',index=False);pd.DataFrame(comparisons).to_csv(OUT/'TOPK_CHANGES_AVAILABLE_ARMS.csv',index=False);print(pd.DataFrame(out).to_string(index=False),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['prepare']:prepare()
 elif sys.argv[1:] and sys.argv[1]=='train':train(sys.argv[2:])
 elif sys.argv[1:]==['evaluate']:evaluate()
 else:raise SystemExit('prepare | train M0 M1 M2 | evaluate')
