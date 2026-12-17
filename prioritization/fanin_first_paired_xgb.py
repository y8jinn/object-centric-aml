#!/usr/bin/env python3
"""One frozen five-fold paired GFP vs GFP+10 Fan-in Context XGBoost comparison."""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/amlworld_phase3_first_paired_v1'
VIEWS=BASE/'fan_in_model_views_v1'
CONTEXT=BASE/'fan_in_context_v1'
GFP_MANIFEST=ROOT/'outputs/amlworld_gfp_account_safe_v1/manifest.json'
SEED=20260807

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def metrics(y,score,ids):
    n=len(y);positive=int(y.sum());k=max(1,int(math.floor(.05*n)))
    order=np.lexsort((np.asarray(ids,dtype=str),-np.asarray(score,float)))
    hits=int(y[order[:k]].sum())
    return {'rows':n,'positive':positive,'negative':n-positive,
            'ap':float(average_precision_score(y,score)) if 0<positive<n else None,
            'budget_5pct_k':k,'budget_5pct_hits':hits,
            'precision_at_5pct':hits/k,'recall_at_5pct':hits/positive if positive else None}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outdir',type=Path,default=BASE/'fan_in_first_compare_v1')
    args=ap.parse_args();out=args.outdir.resolve()
    if out.exists():raise FileExistsError(out)
    t0=time.monotonic()
    view_manifest=json.loads((VIEWS/'manifest.json').read_text())
    context_manifest=json.loads((CONTEXT/'manifest.json').read_text())
    gfp_manifest=json.loads(GFP_MANIFEST.read_text())
    gcols=gfp_manifest['feature_columns']
    ccols=context_manifest['feature_columns']
    if len(gcols)!=860 or len(ccols)!=10 or view_manifest['gfp_feature_columns']!=gcols or view_manifest['context_feature_columns']!=ccols:
        raise ValueError('Unexpected paired feature contract')
    baseline=pd.read_parquet(VIEWS/'baseline.parquet')
    proposed=pd.read_parquet(VIEWS/'proposed.parquet')
    if len(baseline)!=60663 or len(proposed)!=len(baseline):
        raise ValueError('Paired row count mismatch')
    same_cols=list(baseline.columns)
    if list(proposed.columns)!=same_cols+['context_feature_available_at']+ccols:
        raise ValueError('Proposed is not Baseline plus exactly 10 Context columns')
    if not baseline[same_cols].equals(proposed[same_cols]):
        raise ValueError('Paired candidate/GFP values or NULL locations differ')
    if baseline.candidate_id.duplicated().any() or baseline.account_id.isna().any():
        raise ValueError('Invalid paired candidate keys')
    if set(gcols)&{'account_id','candidate_id','feature_available_at','label','validation_fold'}:
        raise ValueError('Metadata leaked into GFP features')
    if set(ccols)&{'account_id','candidate_id','feature_available_at','label','validation_fold'}:
        raise ValueError('Metadata leaked into Context features')
    if not (baseline.observation_start.eq(pd.Timestamp('2022-09-02 00:00:00')) &
            baseline.observation_end.eq(pd.Timestamp('2022-09-18 16:19:00')) &
            baseline.gfp_feature_available_at.le(baseline.observation_end) &
            proposed.context_feature_available_at.le(proposed.observation_end)).all():
        raise ValueError('Observation/availability mismatch')
    frozen=pd.read_parquet(BASE/'fan_in_candidates_for_340.parquet')
    candidate_fields=['candidate_id','account_id','typology','observation_start','observation_end']
    frozen_ordered=frozen.sort_values('candidate_id')[candidate_fields].reset_index(drop=True)
    if not all(baseline[name].eq(frozen_ordered[name]).all() for name in candidate_fields):
        raise ValueError('Paired rows differ from frozen candidate view')
    truth=pd.read_parquet(BASE/'candidate_truth.parquet')
    split=pd.read_parquet(BASE/'split_assignment.parquet')
    diag=pd.read_parquet(CONTEXT/'context_diagnostics.parquet',columns=['account_id','receiving_currency_count','fi_a01_reason'])
    meta=baseline[['candidate_id','account_id']].merge(truth,on='candidate_id',validate='one_to_one').merge(
        split[['candidate_id','account_id','group_id','validation_fold']],on=['candidate_id','account_id'],validate='one_to_one').merge(
        diag,on='account_id',validate='one_to_one')
    if len(meta)!=len(baseline) or meta.label.isna().any() or meta.validation_fold.isna().any():
        raise ValueError('Truth/split/diagnostic coverage mismatch')
    if not meta.candidate_id.equals(baseline.candidate_id):
        raise ValueError('Truth/split join changed candidate order')
    if set(meta.validation_fold.astype(int))!=set(range(1,6)):
        raise ValueError('Stored five-fold assignment incomplete')
    Xb=baseline[gcols].to_numpy(dtype=np.float32)
    Xp=proposed[gcols+ccols].to_numpy(dtype=np.float32)
    if np.isinf(Xb).any() or np.isinf(Xp).any():
        raise ValueError('Infinite input feature; no arbitrary replacement permitted')
    if not np.array_equal(Xb,Xp[:,:860],equal_nan=True):
        raise ValueError('GFP matrix or missingness changed in Proposed')
    y=meta.label.to_numpy(dtype=np.int8)
    ids=meta.account_id.to_numpy(dtype=str)
    folds=meta.validation_fold.to_numpy(dtype=int)
    groups=meta.group_id.to_numpy(dtype=str)
    preflight_seconds=time.monotonic()-t0
    old=module('src/gfp_account_projection_baseline.py','frozen_043_for_aw_paired')
    scores={'Baseline':np.full(len(y),np.nan),'Proposed':np.full(len(y),np.nan)}
    fold_rows=[];fit_times=[];model_spec=None
    for fold in range(1,6):
        train=np.flatnonzero(folds!=fold);valid=np.flatnonzero(folds==fold)
        if set(groups[train])&set(groups[valid]):raise ValueError(f'Fold {fold} group leakage')
        if set(y[train])!={0,1} or set(y[valid])!={0,1}:raise ValueError(f'Fold {fold} class missing')
        for name,X in [('Baseline',Xb),('Proposed',Xp)]:
            fit_start=time.monotonic()
            model,spec=old.make_gfp_booster('xgboost',SEED+fold,y[train])
            model.fit(X[train],y[train])
            score=model.predict_proba(X[valid])[:,1]
            fit_seconds=time.monotonic()-fit_start
            if not np.isfinite(score).all():raise ValueError(f'Nonfinite {name} prediction in fold {fold}')
            scores[name][valid]=score
            model_spec=spec
            fit_times.append({'fold':fold,'model':name,'seconds':fit_seconds,
                              'train_rows':len(train),'validation_rows':len(valid),
                              'train_positive':int(y[train].sum()),'validation_positive':int(y[valid].sum()),
                              'train_groups':len(set(groups[train])),'validation_groups':len(set(groups[valid]))})
            fold_rows.append({'fold':fold,'model':name,**metrics(y[valid],score,ids[valid])})
            print(f'FOLD {fold}/5 {name} train={len(train)} valid={len(valid)} seconds={fit_seconds:.1f}',flush=True)
    if not all(np.isfinite(x).all() for x in scores.values()):raise ValueError('Incomplete OOF predictions')
    predictions=meta[['candidate_id','account_id','label','group_id','validation_fold','receiving_currency_count','fi_a01_reason']].copy()
    predictions['baseline_score']=scores['Baseline']
    predictions['proposed_score']=scores['Proposed']
    fold_metrics=pd.DataFrame(fold_rows)
    paired=fold_metrics.pivot(index='fold',columns='model',values=['ap','precision_at_5pct','recall_at_5pct'])
    deltas=pd.DataFrame({'fold':range(1,6)})
    for measure in ('ap','precision_at_5pct','recall_at_5pct'):
        deltas['delta_'+measure]=paired[(measure,'Proposed')].to_numpy()-paired[(measure,'Baseline')].to_numpy()
    overall=pd.DataFrame([{'model':name,**metrics(y,score,ids)} for name,score in scores.items()])
    by_currency=[]
    for group,mask in [('single_currency',meta.receiving_currency_count.eq(1).to_numpy()),
                       ('mixed_currency',meta.receiving_currency_count.gt(1).to_numpy())]:
        for name,score in scores.items():
            by_currency.append({'currency_group':group,'model':name,**metrics(y[mask],score[mask],ids[mask])})
    out.mkdir(parents=True,exist_ok=False)
    predictions.to_parquet(out/'oof_predictions.parquet',index=False)
    fold_metrics.to_csv(out/'fold_metrics.csv',index=False)
    deltas.to_csv(out/'fold_deltas.csv',index=False)
    overall.to_csv(out/'overall_oof_metrics.csv',index=False)
    pd.DataFrame(by_currency).to_csv(out/'currency_group_metrics.csv',index=False)
    pd.DataFrame(fit_times).to_csv(out/'fit_times.csv',index=False)
    result={'status':'complete','paired_rows':len(y),'folds':5,'seed':SEED,
            'baseline_features':len(gcols),'proposed_features':len(gcols)+len(ccols),
            'feature_columns_baseline':gcols,'feature_columns_context':ccols,
            'model_spec':model_spec,'missing_value_policy':'XGBoost native NaN; no imputation or zero fill',
            'constant_column_policy':'retained; XGBoost handles constant columns; no selection from labels',
            'early_stopping':False,'input_identical_rows_truth_split_gfp_values_and_missingness':True,
            'candidate_scope':'full-period retrospective analysis',
            'runtime_seconds':{'preflight_and_matrix':preflight_seconds,
                               'fit_predict_total':sum(x['seconds'] for x in fit_times),
                               'overall':time.monotonic()-t0},
            'model_training_performed':True,'llm_calls':0}
    (out/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'overall':overall.to_dict('records'),'runtime_seconds':result['runtime_seconds']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
