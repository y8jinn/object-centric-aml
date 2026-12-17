#!/usr/bin/env python3
"""One post-result, frozen, 12-feature Cycle development comparison; no API."""
import hashlib,json,runpy,sys,time
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score

R=Path(__file__).resolve().parents[1]
O=R/'outputs/amlworld_cycle_role_object_variant_development_v1'
I=R/'outputs/amlworld_cycle_crosslength_process_development_v1'
P=R/'outputs/amlworld_cycle_role_currency_development_v1'
S=R/'outputs/amlworld_cycle_documented_population_v1/SPLITS.parquet'
C=R/'outputs/amlworld_cycle_documented_generalized_context_v1/CONTEXT.parquet'
G=R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet'
CFG=R/'config/cycle_5hop_context_protocol_v1.json'
BASE7=['cyx_search_complete','cyx_focal_SR_pair_fraction','cyx_focal_SR_gap_median_min','cyx_focal_RS_pair_count_lower','cyx_peer_RS_gap_median_min','cyx_peer_same_currency_fraction','cyx_peer_comparable_amount_ratio_median']
OBJECT3=['cyx_counterparty_account_count_lower','cyx_counterparty_entity_count_lower','cyx_counterparty_entities_per_account']
VARIANT2=['cyx_structural_variants_lower','cyx_same_variant_disjoint_windows']
FEATURES=BASE7+OBJECT3+VARIANT2
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def get_data():
 s=pd.read_parquet(S);s=s[(s.hop==3)&(s.population=='A_PRIMARY')].sort_values('account_id')
 ctx=pd.read_parquet(C);ctx=ctx[ctx.hop==3];cn=json.loads(CFG.read_text())['context_features']
 db=duckdb.connect();db.execute('SET threads=2');db.register('s',s[['account_id']])
 g=db.execute('SELECT g.* FROM read_parquet(?) g JOIN s USING(account_id)',[str(G)]).df();gc=[x for x in g if x.startswith(('out_mean__','out_max__','in_mean__','in_max__'))]
 f=pd.read_parquet(I/'PROCESS_FEATURES.parquet')
 data=s.merge(g[['account_id']+gc],on='account_id',validate='one_to_one').merge(ctx[['account_id']+cn],on='account_id',validate='one_to_one').merge(f,on='account_id',validate='one_to_one').sort_values('account_id').reset_index(drop=True)
 ref=pd.read_parquet(P/'OOF_PAIRED.parquet').sort_values('account_id').reset_index(drop=True)
 assert len(data)==565 and int(data.label.sum())==40 and len(gc)==860 and len(cn)==11
 for k in ['account_id','label','fold','strong_group']:assert data[k].equals(ref[k]),k
 return data,ref,cn,gc
def freeze():
 assert not O.exists();assert len(FEATURES)==12 and len(set(FEATURES))==12
 old=json.loads((P/'CONTRACT.json').read_text());orig=json.loads((I/'CONTRACT.json').read_text())
 assert old['feature_set']==BASE7 and set(FEATURES)<=set(orig['feature_names'])
 assert json.loads((I/'VALIDATION.json').read_text())['all_checks_pass'] and json.loads((P/'VALIDATION.json').read_text())['all_checks_pass']
 paths=[Path(__file__),R/'src/cycle_role_currency.py',R/'src/evaluate_bc_detection.py',R/'src/gfp_account_projection_baseline.py',S,C,G,CFG,I/'CONTRACT.json',I/'PROCESS_FEATURES.parquet',I/'VALIDATION.json',P/'CONTRACT.json',P/'OOF_PAIRED.parquet',P/'RESULT.json',P/'VALIDATION.json']+[P/f'ROLE_MONEY_FOLD{i}.json' for i in range(1,5)]
 O.mkdir(mode=0o700)
 d={'status':'POSTHOC_FEATURE_COMBINATION_FROZEN_BEFORE_THIS_FIT','purpose':'7 existing role/time/currency features plus all 3 existing account/entity count features and both existing path-structural-variant features; no new feature engineering','feature_groups':{'original_7':BASE7,'object_relationship_3':OBJECT3,'structural_variant_2':VARIANT2},'feature_set':FEATURES,'baseline':'frozen GFP860+Cycle Context11+original 7; compare to same-fold frozen Context, 20 and 58 references','data':'565 structural 3-hop accounts, 40 documented CYCLE participant positives, original strong-group 4-fold, K=28','model':'same existing feature-preparation function and XGBoost factory; fold training median for extras; seed=20260807+fold; no tuning; one fit per fold','selection':'user requested 7+object/variant after inspecting prior results; this is outcome-exposed exploratory development and not an independent or preregistered confirmation','scope':'existing 2-7 hop strictly chronological bounded witness paths only; path structural variant is not a full OCEL execution variant; owner denotes documented owner; missing/unknown from existing inputs preserved prior to fold-local imputation','limitations':'9 positive strong groups, prior outcome exposure, known cross-source transaction and possible indirect dependencies, pooled fold scores, label definition and path scope mismatch; temporal ordering does not establish same funds','no_api':True,'source_sha256':{str(p.relative_to(R)):sha(p) for p in paths}}
 save(O/'CONTRACT.json',d);save(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')});print('FROZEN: 7 + 3 + 2 = 12',flush=True)
def execute():
 assert not (O/'RESULT.json').exists();d=json.loads((O/'CONTRACT.json').read_text());assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 for p,h in d['source_sha256'].items():assert sha(R/p)==h,p
 data,ref,cn,gc=get_data();y=data.label.to_numpy(int);ids=data.account_id.to_numpy(str)
 mod=runpy.run_path(str(R/'src/evaluate_bc_detection.py'));prep=mod['features'];factory=mod['S043'].make_gfp_booster
 import xgboost as xgb
 result=np.full(len(data),np.nan);used=[];folds=[];t=time.monotonic()
 for fold in range(1,5):
  tr=data[data.fold!=fold];va=data[data.fold==fold];ii=np.flatnonzero(data.fold.to_numpy()==fold)
  assert not set(tr.strong_group)&set(va.strong_group) and set(tr.label)==set(va.label)=={0,1}
  # Reproduce stored baseline using the same data, feature order, imputer and software.
  _,v7=prep(tr,va,cn+BASE7,gc,True);b=xgb.Booster();b.load_model(str(P/f'ROLE_MONEY_FOLD{fold}.json'))
  old=b.predict(xgb.DMatrix(v7,feature_names=list(v7.columns)));assert np.allclose(old,ref.FIXED_ROLE_MONEY.to_numpy()[ii],rtol=0,atol=1e-7)
  X,V=prep(tr,va,cn+FEATURES,gc,True);assert len(X.columns)==883 and list(X.columns)==list(V.columns)
  model,spec=factory('xgboost',20260807+fold,tr.label.to_numpy(int));model.fit(X,tr.label.to_numpy(int));result[ii]=model.predict_proba(V)[:,1]
  booster=model.get_booster();booster.save_model(str(O/f'MODEL_FOLD{fold}.json'));u=booster.get_score(importance_type='weight');used.extend({'fold':fold,'feature':n,'splits':int(u.get(n,0))} for n in FEATURES)
  folds.append({'fold':fold,'train_n':len(tr),'valid_n':len(va),'train_positive_groups':int(tr.loc[tr.label.eq(1),'strong_group'].nunique()),'valid_positive_groups':int(va.loc[va.label.eq(1),'strong_group'].nunique()),'valid_positive':int(va.label.sum()),'baseline7_ap':float(average_precision_score(va.label,old)),'new12_ap':float(average_precision_score(va.label,result[ii])),'old_model_replay_max_abs':float(np.max(np.abs(old-ref.FIXED_ROLE_MONEY.to_numpy()[ii]))),'model_spec':str(spec)})
  print('fold',fold,'complete',flush=True)
 assert np.isfinite(result).all()
 scores={k:ref[k].to_numpy() for k in ['GFP','CONTEXT','V3','ALL20','FIXED_ROLE_MONEY','INNER_SELECTED']};scores['ROLE_OBJECT_VARIANT_12']=result
 tops={n:set(np.lexsort((ids,-v))[:28]) for n,v in scores.items()}
 def metric(k):
  v=scores[k];n=int(sum(y[i] for i in tops[k]));return {'AP':float(average_precision_score(y,v)),'AUROC':float(roc_auc_score(y,v)),'positive_at_28':n,'precision_at_28':n/28,'recall_at_28':n/int(y.sum())}
 def diff(a,b):
  add=tops[b]-tops[a];lost=tops[a]-tops[b];n=int(sum(y[i] for i in add));l=int(sum(y[i] for i in lost))
  return {'before':a,'after':b,'delta_AP':metric(b)['AP']-metric(a)['AP'],'new_accounts':len(add),'new_positives':n,'lost_positives':l,'net_positive_gain':n-l,'new_positive_groups':int(data.iloc[list(add)].loc[lambda z:z.label.eq(1),'strong_group'].nunique()),'lost_positive_groups':int(data.iloc[list(lost)].loc[lambda z:z.label.eq(1),'strong_group'].nunique())}
 out=data[['account_id','label','fold','strong_group']].copy()
 for n,v in scores.items():out[n]=v;out['top_'+n]=[i in tops[n] for i in range(len(y))]
 out.to_parquet(O/'OOF_PAIRED.parquet',index=False);pd.DataFrame(used).to_csv(O/'FEATURE_SPLITS.csv',index=False)
 changes=[]
 for base in ['CONTEXT','FIXED_ROLE_MONEY','ALL20','V3']:
  for status,ix in [('ADDED',tops['ROLE_OBJECT_VARIANT_12']-tops[base]),('REMOVED',tops[base]-tops['ROLE_OBJECT_VARIANT_12'])]:
   for i in sorted(ix):changes.append({'comparison':base,'change':status,'account_id':ids[i],'label':int(y[i]),'fold':int(data.fold.iloc[i]),'strong_group':data.strong_group.iloc[i],'rank_before':int(np.lexsort((ids,-scores[base])).tolist().index(i)+1),'rank_after':int(np.lexsort((ids,-result)).tolist().index(i)+1)})
 pd.DataFrame(changes).to_csv(O/'TOP28_CHANGES.csv',index=False)
 rng=np.random.default_rng(20260807);gr=data.strong_group.to_numpy();keys=np.unique(gr);parts=[np.flatnonzero(gr==k) for k in keys];boot={k:[] for k in ['CONTEXT','FIXED_ROLE_MONEY','ALL20']}
 for _ in range(2000):
  ix=np.concatenate([parts[i] for i in rng.integers(0,len(keys),len(keys))]);yy=y[ix]
  if len(np.unique(yy))<2:continue
  ap=average_precision_score(yy,result[ix])
  for k in boot:boot[k].append(float(ap-average_precision_score(yy,scores[k][ix])))
 res={'status':'POSTHOC_GROUPED_DEVELOPMENT_NOT_INDEPENDENT','accounts':len(data),'positive_accounts':int(y.sum()),'positive_groups':int(data.loc[data.label.eq(1),'strong_group'].nunique()),'features':FEATURES,'models':{n:metric(n) for n in scores},'comparisons':{n:diff(n,'ROLE_OBJECT_VARIANT_12') for n in ['CONTEXT','FIXED_ROLE_MONEY','ALL20','V3']},'folds':folds,'fixed_prediction_group_bootstrap_delta_ap_95':{k:np.quantile(v,[.025,.975]).tolist() for k,v in boot.items()},'bootstrap_note':'fixed predictions only; does not account for retraining, posthoc feature selection, repeated exposure or indirect dependence','limits':d['limitations'],'seconds':round(time.monotonic()-t,2),'api_calls':0}
 save(O/'RESULT.json',res);save(O/'SHA256.json',{p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file() and p.name!='SHA256.json'});print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1:]==['--freeze']:freeze()
 elif sys.argv[1:]==['--execute']:execute()
 else:raise SystemExit('use --freeze or --execute')
