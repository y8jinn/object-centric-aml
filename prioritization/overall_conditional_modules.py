#!/usr/bin/env python3
"""Retrospective all-active-account conditional typology module experiment."""
import gc,hashlib,json,os,resource,runpy,shutil,sys,threading,time
from pathlib import Path
import numpy as np,pandas as pd,psutil
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_overall_conditional_modules_v1';U=R/'outputs/amlworld_unified_account_feasibility_audit_v1';I=R/'outputs/amlworld_ocpm_ablation_v2_inputs_v1';F=R/'outputs/amlworld_ocpm_rich_v3_development_results_v1';G=R/'outputs/amlworld_gfp_account_safe_v1';S=R/'outputs/amlworld_cycle_documented_population_v1';C=R/'outputs/amlworld_cycle_documented_generalized_context_v1';P=R/'outputs/amlworld_cycle_crosslength_process_development_v1';M=R/'outputs/amlworld_cycle_role_object_variant_development_v1';CFG=R/'config/cycle_5hop_context_protocol_v1.json';AC=R/'data/amlworld/HI-Small_accounts.csv';EDGE=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';IX=R/'outputs/amlworld_ocpm_eda_features_v2_evidence_index_v1/ACCOUNT_EVIDENCE_INDEX.parquet';SEED=20260807;MEM_GIB=24;DISK_MIN=1024**3
SOURCES=[Path(__file__),R/'src/gfp_account_projection_baseline.py',U/'UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet',U/'OUTPUT_SHA256.json',I/'ROW_KEYS.parquet',I/'FEATURE_SETS.json',F/'MODEL_FEATURES_970.parquet',F/'FROZEN_INPUTS.json',F/'FROZEN_INPUTS_SHA256.txt',G/'account_gfp.parquet',G/'manifest.json',S/'SPLITS.parquet',S/'SHA256.json',C/'CONTEXT.parquet',C/'SHA256.json',P/'PROCESS_FEATURES.parquet',P/'VALIDATION.json',M/'CONTRACT.json',M/'VALIDATION.json',CFG,AC,EDGE,IX]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def guard():
 proc=psutil.Process(os.getpid())
 def monitor():
  while True:
   if proc.memory_info().rss>MEM_GIB*1024**3:
    (O/'RESOURCE_STOP.json').write_text(json.dumps({'reason':'RSS_LIMIT_EXCEEDED','rss':proc.memory_info().rss,'limit_gib':MEM_GIB})+'\n');os._exit(75)
   time.sleep(2)
 threading.Thread(target=monitor,daemon=True).start()
def diskcheck():
 free=shutil.disk_usage(O).free
 if free<DISK_MIN:raise RuntimeError(f'disk below 1GiB reserve: {free}')
def verify():
 for folder,manifest,names in [(U,'OUTPUT_SHA256.json',['UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet']),(S,'SHA256.json',['SPLITS.parquet']),(C,'SHA256.json',['CONTEXT.parquet'])]:
  h=json.loads((folder/manifest).read_text())
  for n in names:assert sha(folder/n)==h[n],str(folder/n)
 f=json.loads((F/'FROZEN_INPUTS.json').read_text());assert sha(F/'FROZEN_INPUTS.json')==(F/'FROZEN_INPUTS_SHA256.txt').read_text().strip();assert sha(F/'MODEL_FEATURES_970.parquet')==f['features_sha256'];assert sha(I/'ROW_KEYS.parquet')==f['row_keys_sha256']
 g=json.loads((G/'manifest.json').read_text());assert sha(G/'account_gfp.parquet')==g['output_sha256'];assert str(g['observation_start_inclusive']).startswith('2022-09-02') and str(g['observation_end_exclusive']).startswith('2022-09-18 16:19');assert json.loads((M/'VALIDATION.json').read_text())['status']=='PASS';assert json.loads((P/'VALIDATION.json').read_text())['all_checks_pass']
def module_metadata():
 fs=json.loads((I/'FEATURE_SETS.json').read_text())['arms'];fn=fs['M3_v2']+[x for x in json.loads((F/'FROZEN_INPUTS.json').read_text())['features'][888:]];assert len(fn)==970 and fn[:870]==fs['M0'] and len(fs['GFP'])==860
 cn=json.loads(CFG.read_text())['context_features'];pn=json.loads((M/'CONTRACT.json').read_text())['feature_set'];assert len(cn)==11 and len(pn)==12
 return fs,fn,cn,pn
def prepare():
 assert not O.exists();O.mkdir(mode=0o700);guard();verify();diskcheck();t=time.monotonic();fs,fn,cn,pn=module_metadata()
 u=pd.read_parquet(U/'UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet').sort_values('account_id').reset_index(drop=True);assert len(u)==396218 and u.account_id.is_unique and int(u.label.sum())==5943; n=len(u)
 master=pd.read_csv(AC,dtype=str,usecols=['Bank ID','Account Number','Entity ID']);master['account_id']=master['Bank ID'].map(lambda x:x.lstrip('0') or '0')+':'+master['Account Number'];assert master.account_id.is_unique
 z=u.merge(master[['account_id','Entity ID']],on='account_id',how='left',validate='one_to_one');owner=z['Entity ID'].fillna('').astype(str);owner=owner.where(owner.str.strip()!='','__MISSING_ACCOUNT__'+z.account_id)
 fk=pd.read_parquet(I/'ROW_KEYS.parquet');cy=pd.read_parquet(S/'SPLITS.parquet');cy=cy[(cy.hop==3)&(cy.population=='A_PRIMARY')];assert fk.account_id.is_unique and cy.account_id.is_unique and len(fk)==60663 and len(cy)==565
 f=z[['account_id']].merge(fk[['account_id','group_id']],on='account_id',how='left',validate='one_to_one');c=z[['account_id']].merge(cy[['account_id','strong_group']],on='account_id',how='left',validate='one_to_one');assert np.array_equal(f.group_id.notna().to_numpy(),u.fanin.to_numpy()) and np.array_equal(c.strong_group.notna().to_numpy(),u.cycle3.to_numpy())
 # Union only owner and already-frozen typology groups; no global TX transitive closure.
 ii=np.arange(n,dtype=np.int32);edges_i=[];edges_j=[]
 for vals in [owner,f.group_id,c.strong_group]:
  v=pd.Series(vals).reset_index(drop=True);sel=v.notna().to_numpy();first=pd.DataFrame({'v':v[sel].to_numpy(),'i':ii[sel]}).groupby('v',sort=False).i.transform('min').to_numpy(np.int32);edges_i.append(ii[sel]);edges_j.append(first)
 row=np.concatenate(edges_i);col=np.concatenate(edges_j);mat=coo_matrix((np.ones(len(row),np.uint8),(row,col)),shape=(n,n)).tocsr();ng,grp=connected_components(mat,directed=False);u['overall_group']=grp;del mat,row,col,edges_i,edges_j;gc.collect()
 for vals in [owner,f.group_id,c.strong_group]:
  q=pd.DataFrame({'v':vals,'g':grp});assert (q.dropna().groupby('v').g.nunique()<=1).all()
 cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED);fold=np.zeros(n,dtype=np.int8)
 for i,(tr,va) in enumerate(cv.split(np.zeros(n,dtype=np.int8),u.label.to_numpy(),grp),1):
  assert set(grp[tr]).isdisjoint(grp[va]);yy=u.label.to_numpy();assert set(yy[tr])==set(yy[va])=={0,1};fold[va]=i
 assert (fold>0).all();u['fold']=fold;gs=u.groupby('overall_group').agg(n=('label','size'),positive=('label','sum'));assert len(gs)==ng
 x=u[['account_id','label','fanin','cycle3','candidate_group','overall_group','fold']].copy();x.to_parquet(O/'FROZEN_SPLITS.parquet',index=False)
 rows=[]
 for k,g in u.groupby('candidate_group'):
  rows.append({'population':str(k),'accounts':len(g),'positive':int(g.label.sum()),'negative':len(g)-int(g.label.sum()),'positive_rate':float(g.label.mean())})
 rows.append({'population':'ALL','accounts':n,'positive':int(u.label.sum()),'negative':n-int(u.label.sum()),'positive_rate':float(u.label.mean())});pd.DataFrame(rows).to_csv(O/'COHORT_AND_LABEL_COUNTS.csv',index=False)
 foldinfo=[]
 for foldnum in range(1,6):
  tr=u[u.fold!=foldnum];va=u[u.fold==foldnum];foldinfo.append({'fold':foldnum,'train_n':len(tr),'train_positive':int(tr.label.sum()),'train_negative':len(tr)-int(tr.label.sum()),'valid_n':len(va),'valid_positive':int(va.label.sum()),'valid_negative':len(va)-int(va.label.sum()),'valid_positive_groups':int(va.loc[va.label.eq(1),'overall_group'].nunique())})
 save(O/'SPLIT_AUDIT.json',{'policy':'Union documented owner and existing Fan-in candidate group + Cycle strong group only; missing entity singleton; no global direct-TX closure','seed':SEED,'method':'StratifiedGroupKFold','n_groups':int(ng),'largest_group':int(gs.n.max()),'positive_groups':int((gs.positive>0).sum()),'largest_group_positives':int(gs.loc[gs.n.idxmax(),'positive']),'folds':foldinfo,'all_owner_and_existing_groups_preserved':True,'seconds':round(time.monotonic()-t,2)})
 features=[]
 for name in fs['GFP']:features.append({'model_name':name,'source_name':name,'family':'GFP','applicability':'all active','missing':'native NaN'})
 for name in ['fanin_module_applies','cycle3_module_applies']:features.append({'model_name':name,'source_name':name,'family':'APPLIES','applicability':'all active','missing':'boolean'})
 for cols,prefix,family in [(fn[860:870],'fi__','FANIN_CONTEXT'),(cn,'cy__','CYCLE_CONTEXT'),(fn[870:],'fi__','FANIN_PROCESS'),(pn,'cy__','CYCLE_PROCESS')]:
  for name in cols:features.append({'model_name':prefix+name,'source_name':name,'family':family,'applicability':'matching module only','missing':'outside module NaN, applied original NaN preserved'})
 ft=pd.DataFrame(features);assert ft.model_name.is_unique and len(ft)==860+2+10+11+100+12;ft.to_csv(O/'FEATURE_MANIFEST.csv',index=False)
 spec={'M0':860,'M1':862,'M2':883,'M3':995};assert sum(ft.family.isin(['GFP','APPLIES','FANIN_CONTEXT','CYCLE_CONTEXT']))==883
 save(O/'CONTRACT.json',{'scope':'retrospective all 396218 active; conditional cached FI and 3-hop Cycle modules only; not full process reconstruction','label':'direct Is Laundering transaction sender OR receiver, self transfer included; no neighbor/owner propagation; window [2022-09-02,2022-09-18 16:19)','features':spec,'features_policies':'native XGBoost NaN; outside module NOT_APPLIED_BY_DESIGN; do not zero-fill; apply flags observed independently from labels','time':'GFP target-window account aggregation with Sep1 warmup, feature availability period end; retrospective','cv':'union owner + old fanin and cycle strong groups; 5 fold StratifiedGroupKFold seed 20260807; no transaction closure','model':'XGBoost factory fixed 200 estimators depth6 learning_rate .1 hist 8 threads seed 20260807+fold; train-fold class weighting','resource':'single fit at a time, RSS soft stop 24GiB, disk reserve 1GiB; no full input duplicate on disk','k':[3033,int(.05*n)],'source_sha256':{str(p.relative_to(R)):sha(p) for p in SOURCES},'pretrain_sha256':{p.name:sha(p) for p in O.iterdir() if p.is_file() and p.name!='CONTRACT.json'},'no_api':True,'no_new_features':True});save(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print('PREPARE PASS groups',ng,'largest',int(gs.n.max()),'seconds',round(time.monotonic()-t,2),flush=True)
def frozen():
 d=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 for p,h in d['source_sha256'].items():assert sha(R/p)==h,p
 for p,h in d['pretrain_sha256'].items():assert sha(O/p)==h,p
 assert sha(Path(__file__))==d['source_sha256'][str(Path(__file__).relative_to(R))]
 return d
def assemble():
 frozen();guard();diskcheck();fs,fn,cn,pn=module_metadata();u=pd.read_parquet(O/'FROZEN_SPLITS.parquet');n=len(u);assert len(u)==396218 and u.account_id.is_unique
 # Align via indexed take; preserve original missing, build a single float32 matrix.
 gt=pd.read_parquet(G/'account_gfp.parquet',columns=['account_id','feature_available_at']+fs['GFP']);assert gt.account_id.is_unique
 loc=pd.Index(gt.account_id).get_indexer(u.account_id);assert (loc>=0).all();avail=pd.to_datetime(gt.feature_available_at.iloc[loc]);assert (avail==pd.Timestamp('2022-09-18 16:19:00')).all()
 X=np.full((n,995),np.nan,dtype=np.float32);X[:,:860]=gt[fs['GFP']].iloc[loc].to_numpy(dtype=np.float32);del gt,loc;gc.collect();assert not np.isinf(X[:,:860]).any();nonnull=np.sum(~np.isnan(X[:,:860]),axis=1)
 X[:,860]=u.fanin.to_numpy(dtype=np.float32);X[:,861]=u.cycle3.to_numpy(dtype=np.float32)
 fk=pd.read_parquet(I/'ROW_KEYS.parquet');fv=pd.read_parquet(F/'MODEL_FEATURES_970.parquet');assert len(fk)==len(fv)==60663 and fk.row_index.tolist()==list(range(len(fk)));fi=pd.Index(u.account_id).get_indexer(fk.account_id);assert (fi>=0).all() and u.fanin.iloc[fi].all();
 # Same account GFP in both storages must match; no model-specific definitions hidden in module.
 for j in range(0,860,40):
  stop=min(j+40,860);assert np.allclose(X[fi,j:stop],fv.iloc[:,j:stop].to_numpy(dtype=np.float32),equal_nan=True,rtol=0,atol=0),j
 X[fi,862:872]=fv.iloc[:,860:870].to_numpy(dtype=np.float32);X[fi,883:983]=fv.iloc[:,870:970].to_numpy(dtype=np.float32);del fv;gc.collect()
 c=pd.read_parquet(C/'CONTEXT.parquet');c=c[c.hop==3].copy();p=pd.read_parquet(P/'PROCESS_FEATURES.parquet');assert c.account_id.is_unique and p.account_id.is_unique;ci=pd.Index(u.account_id).get_indexer(c.account_id);pi=pd.Index(u.account_id).get_indexer(p.account_id);assert (ci>=0).all() and (pi>=0).all() and set(c.account_id)==set(p.account_id)==set(u.loc[u.cycle3,'account_id']);X[ci,872:883]=c[cn].to_numpy(dtype=np.float32);X[pi,983:995]=p[pn].to_numpy(dtype=np.float32);assert not np.isinf(X).any()
 fam=[('GFP',0,860,np.ones(n,bool)),('FANIN_CONTEXT',862,872,u.fanin.to_numpy()),('CYCLE_CONTEXT',872,883,u.cycle3.to_numpy()),('FANIN_PROCESS',883,983,u.fanin.to_numpy()),('CYCLE_PROCESS',983,995,u.cycle3.to_numpy())];states=[]
 for name,a,b,ap in fam:
  missing=np.isnan(X[:,a:b]);states.append({'family':name,'features':b-a,'applied_accounts':int(ap.sum()),'not_applied':int((~ap).sum()),'applied_cells':int(ap.sum()*(b-a)),'observed_cells':int((~missing[ap]).sum()),'applied_null_cells':int(missing[ap].sum()),'applied_all_null_accounts':int(missing[ap].all(axis=1).sum()),'not_applied_nonnull_cells':int((~missing[~ap]).sum())})
 assert all(x['not_applied_nonnull_cells']==0 for x in states);pd.DataFrame(states).to_csv(O/'FEATURE_STATE_COUNTS.csv',index=False);save(O/'INPUT_VALIDATION.json',{'status':'PASS','accounts':n,'gfp_all_860_missing_accounts':int((nonnull==0).sum()),'gfp_any_nonnull_accounts':int((nonnull>0).sum()),'fanin_gfp_exact_match_860':'PASS','fan_in_applicable':len(fi),'cycle_applicable':len(ci),'feature_matrix_shape':list(X.shape),'feature_source_joins_unique_and_complete':True,'nonapplied_is_nan':True,'rss_bytes':psutil.Process().memory_info().rss});return u,X
def train():
 d=frozen();u,X=assemble();factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster'];y=u.label.to_numpy(int);folds=u.fold.to_numpy(int);groups=u.overall_group.to_numpy();import xgboost;assert xgboost.__version__=='3.2.0'
 for model,width in d['features'].items():
  for f in range(1,6):
   diskcheck();tr=folds!=f;va=~tr;assert not set(groups[tr])&set(groups[va]);mp=O/f'MODEL_{model}_FOLD{f}.json';pp=O/f'PRED_{model}_FOLD{f}.npy';rp=O/f'RUN_{model}_FOLD{f}.json'
   if any(p.exists() for p in (mp,pp,rp)):
    assert all(p.exists() for p in (mp,pp,rp));old=json.loads(rp.read_text());assert sha(mp)==old['model_sha256'] and sha(pp)==old['pred_sha256'];print('CHECKPOINT',model,f,flush=True);continue
   mod,spec=factory('xgboost',SEED+f,y[tr]);start=time.monotonic();mod.fit(X[tr,:width],y[tr]);pred=mod.predict_proba(X[va,:width])[:,1];assert np.isfinite(pred).all();b=mod.get_booster();splits=sum('"split"' in x for x in b.get_dump(dump_format='json'));assert splits>0;b.save_model(str(mp));np.save(pp,pred,allow_pickle=False)
   row={'model':model,'fold':f,'width':width,'train':int(tr.sum()),'valid':int(va.sum()),'train_positive':int(y[tr].sum()),'valid_positive':int(y[va].sum()),'scale_pos_weight':float((tr.sum()-y[tr].sum())/y[tr].sum()),'seed':SEED+f,'nontrivial_trees':splits,'unique_scores':int(len(np.unique(pred))),'score_min':float(pred.min()),'score_max':float(pred.max()),'seconds':round(time.monotonic()-start,2),'peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'model_sha256':sha(mp),'pred_sha256':sha(pp),'spec':spec};save(rp,row);print('FIT',model,f,'seconds',row['seconds'],'RSS_MiB',row['peak_rss_mib'],flush=True);del mod,b,pred;gc.collect()
def evaluate():
 d=frozen();u=pd.read_parquet(O/'FROZEN_SPLITS.parquet');y=u.label.to_numpy(int);ids=u.account_id.to_numpy(str);folds=u.fold.to_numpy();scores={};foldrows=[];n=len(u);budgets=d['k'];metrics=[];subs=[];changes=[];swaprows=[]
 for model in d['features']:
  score=np.full(n,np.nan)
  for f in range(1,6):
   mp=O/f'MODEL_{model}_FOLD{f}.json';pp=O/f'PRED_{model}_FOLD{f}.npy';rp=O/f'RUN_{model}_FOLD{f}.json';r=json.loads(rp.read_text());assert sha(mp)==r['model_sha256'] and sha(pp)==r['pred_sha256'];va=folds==f;score[va]=np.load(pp,allow_pickle=False)
  assert np.isfinite(score).all();scores[model]=score;rank=np.empty(n,int);rank[np.lexsort((ids,-score))]=np.arange(1,n+1)
  for f in range(1,6):
   m=folds==f;foldrows.append({'model':model,'fold':f,'n':int(m.sum()),'positive':int(y[m].sum()),'negative':int(m.sum()-y[m].sum()),'AP':float(average_precision_score(y[m],score[m])),'AUROC':float(roc_auc_score(y[m],score[m])),'score_min':float(score[m].min()),'score_median':float(np.median(score[m])),'score_max':float(score[m].max())})
  for k in budgets:
   top=rank<=k;hit=int(y[top].sum());metrics.append({'model':model,'n':n,'positive':int(y.sum()),'AP':float(average_precision_score(y,score)),'AUROC':float(roc_auc_score(y,score)),'K':k,'P@K':hit/k,'R@K':hit/int(y.sum()),'positives@K':hit})
   for group in sorted(u.candidate_group.unique()):
    m=u.candidate_group.eq(group).to_numpy();yp=y[m];sp=score[m];ms=m&top;subs.append({'model':model,'K':k,'subgroup':group,'n':int(m.sum()),'positive':int(yp.sum()),'AP_within_group':float(average_precision_score(yp,sp)) if 0<yp.sum()<len(yp) else None,'AUROC_within_group':float(roc_auc_score(yp,sp)) if 0<yp.sum()<len(yp) else None,'subgroup_positives_in_global_topK':int(y[ms].sum()),'subgroup_accounts_in_global_topK':int(ms.sum())})
  u['score_'+model]=score;u['rank_'+model]=rank
 for a,b in [('M0','M1'),('M1','M2'),('M2','M3'),('M0','M3')]:
  for k in budgets:
   at=u['rank_'+a].to_numpy()<=k;bt=u['rank_'+b].to_numpy()<=k;new=bt&~at;lost=at&~bt;pn=int(y[new].sum());pl=int(y[lost].sum());changes.append({'comparison':a+'→'+b,'K':k,'new_positive':pn,'lost_positive':pl,'net_positive':pn-pl,'new_positive_groups':int(u.loc[new&(y==1),'overall_group'].nunique()),'lost_positive_groups':int(u.loc[lost&(y==1),'overall_group'].nunique())})
   part=u.loc[new|lost,['account_id','label','candidate_group','overall_group','fold','rank_'+a,'rank_'+b]].copy();part['change']=np.where(new[new|lost],'ADDED','REMOVED');part['comparison']=a+'→'+b;part['K']=k;swaprows.append(part)
 u.to_parquet(O/'OOF_SCORES.parquet',index=False);pd.DataFrame(metrics).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(foldrows).to_csv(O/'FOLD_METRICS.csv',index=False);pd.DataFrame(subs).to_csv(O/'SUBGROUP_METRICS.csv',index=False);pd.DataFrame(changes).to_csv(O/'TOPK_CHANGES.csv',index=False);pd.concat(swaprows).to_parquet(O/'TOPK_ACCOUNT_CHANGES.parquet',index=False);print(pd.DataFrame(metrics).to_string(index=False),flush=True);print(pd.DataFrame(changes).to_string(index=False),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['prepare']:prepare()
 elif sys.argv[1:]==['train']:train()
 elif sys.argv[1:]==['evaluate']:evaluate()
 else:raise SystemExit('prepare | train | evaluate')
