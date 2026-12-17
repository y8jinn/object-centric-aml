#!/usr/bin/env python3
"""Reproduce fixed role/currency OOF and training-only selector decisions."""
import hashlib,importlib.util,json,runpy
from pathlib import Path
import duckdb,numpy as np,pandas as pd,xgboost as xgb
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_cycle_role_currency_development_v1';I=R/'outputs/amlworld_cycle_crosslength_process_development_v1';N=R/'outputs/amlworld_cycle_nested_feature_selection_development_v1';S=R/'outputs/amlworld_cycle_documented_population_v1/SPLITS.parquet';C=R/'outputs/amlworld_cycle_documented_generalized_context_v1/CONTEXT.parquet';G=R/'outputs/amlworld_gfp_account_safe_v1/account_gfp.parquet';CFG=R/'config/cycle_5hop_context_protocol_v1.json';sp=importlib.util.spec_from_file_location('role',R/'src/cycle_role_currency.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not (O/'VALIDATION.json').exists();contract=json.loads((O/'CONTRACT.json').read_text());result=json.loads((O/'RESULT.json').read_text())
 for n,h in json.loads((O/'SHA256.json').read_text()).items():assert sha(O/n)==h,n
 for n,h in contract['source_sha256'].items():assert sha(R/n)==h,n
 s=pd.read_parquet(S);s=s[(s.hop==3)&(s.population=='A_PRIMARY')].sort_values('account_id');ctx=pd.read_parquet(C);ctx=ctx[ctx.hop==3];cn=json.loads(CFG.read_text())['context_features'];db=duckdb.connect();db.execute('SET threads=2');db.register('s',s[['account_id']]);g=db.execute('SELECT g.* FROM read_parquet(?) g JOIN s USING(account_id)',[str(G)]).df();gc=[x for x in g if x.startswith(('out_mean__','out_max__','in_mean__','in_max__'))];data=s.merge(g[['account_id']+gc],on='account_id',validate='one_to_one').merge(ctx[['account_id']+cn],on='account_id',validate='one_to_one').merge(pd.read_parquet(I/'PROCESS_FEATURES.parquet'),on='account_id',validate='one_to_one').sort_values('account_id').reset_index(drop=True);o=pd.read_parquet(O/'OOF_PAIRED.parquet').sort_values('account_id').reset_index(drop=True);prior=pd.read_parquet(N/'OOF_PAIRED.parquet').sort_values('account_id').reset_index(drop=True);inner=pd.read_parquet(N/'INNER_SPLITS.parquet');metrics=pd.read_csv(N/'INNER_METRICS.csv');prep=runpy.run_path(str(R/'src/evaluate_bc_detection.py'))['features'];assert len(data)==len(o)==565
 for col in ['account_id','label','fold','strong_group']:assert data[col].equals(o[col]) and data[col].equals(prior[col]),col
 assert np.array_equal(o.CONTEXT.to_numpy(),prior.CONTEXT.to_numpy());delta=0.;choices={}
 for fold in range(1,5):
  tr=data[data.fold!=fold];va=data[data.fold==fold];ii=inner[inner.outer_fold.eq(fold)];assert set(ii.account_id)==set(tr.account_id) and not set(ii.account_id)&set(va.account_id) and ii.groupby('strong_group').inner_fold.nunique().max()==1 and not set(tr.strong_group)&set(va.strong_group);choice,_=m.choose_inner(metrics,fold);choices[fold]=choice;assert set(o.loc[o.fold.eq(fold),'inner_selected_candidate'])=={choice};_,V=prep(tr,va,cn+m.FEATURES,gc,True);model=xgb.Booster();model.load_model(str(O/f'ROLE_MONEY_FOLD{fold}.json'));assert list(model.feature_names)==list(V.columns) and not {'account_id','label','fold','strong_group','inner_fold'}&set(V.columns);q=model.predict(xgb.DMatrix(V,feature_names=list(V.columns)));ix=np.flatnonzero(data.fold.to_numpy()==fold);delta=max(delta,float(np.max(np.abs(q-o.loc[ix,'FIXED_ROLE_MONEY'].to_numpy()))));expected=q if choice=='ROLE_MONEY' else o.loc[ix,'CONTEXT'].to_numpy();assert np.array_equal(expected,o.loc[ix,'INNER_SELECTED'].to_numpy())
 assert delta==0.;ids=o.account_id.to_numpy(str);y=o.label.to_numpy(int)
 for name in ['FIXED_ROLE_MONEY','INNER_SELECTED']:
  score=o[name].to_numpy();assert abs(average_precision_score(y,score)-result['models'][name]['AP'])<1e-12;top=np.lexsort((ids,-score))[:28];assert int(y[top].sum())==result['models'][name]['positive_at_28']
 res={'all_checks_pass':True,'accounts':len(data),'original_folds_preserved':True,'known_inner_witness_crossfold_tx':0,'feature_selection_uses_existing_training_inner_metrics':True,'no_outer_labels_in_selection':True,'max_model_oof_difference':delta,'no_ids_or_labels_as_features':True,'AP_and_top28_reproduced':True,'fold_choices':choices,'limits':'The seven candidate features were chosen post-hoc after this same development sample was inspected; evaluation is not independent and overfitting cannot be ruled out. Global GFP/Context transaction dependencies remain unproven.','validator_sha256':sha(Path(__file__)),'api_calls':0};(O/'VALIDATION.json').write_text(json.dumps(res,indent=2)+'\n');(O/'VALIDATION_SHA256.json').write_text(json.dumps({'VALIDATION.json':sha(O/'VALIDATION.json')},indent=2)+'\n');print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':main()
