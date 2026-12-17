#!/usr/bin/env python3
"""Post-hoc evaluation of preserved OOF scores using three documented labels."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

R = Path(__file__).resolve().parents[1]
O = R / 'outputs/amlworld_three_label_oof_posthoc_v1'
S = {
 'fanin_scores':'outputs/amlworld_ocpm_rich_v3_development_results_v1/OOF_SCORES.parquet',
 'fanin_hash':'outputs/amlworld_ocpm_rich_v3_development_results_v1/OOF_SCORES_SHA256.txt',
 'cycle_scores':'outputs/amlworld_cycle_role_object_variant_development_v1/OOF_PAIRED.parquet',
 'cycle_hash':'outputs/amlworld_cycle_role_object_variant_development_v1/SHA256.json',
 'general_labels':'outputs/amlworld_unified_account_feasibility_audit_v1/UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet',
 'unified_hash':'outputs/amlworld_unified_account_feasibility_audit_v1/OUTPUT_SHA256.json',
 'fanin_blocks':'outputs/amlworld_fanin_documented_pattern_rank_audit_v2/FANIN_PATTERN_BLOCKS.parquet',
 'fanin_hash_manifest':'outputs/amlworld_fanin_documented_pattern_rank_audit_v2/SHA256.json',
 'cycle_blocks':'outputs/amlworld_cycle_pattern_truth_audit_v2/CYCLE_PATTERN_BLOCKS.parquet',
 'pattern_tx':'outputs/amlworld_cycle_pattern_truth_audit_v2/PATTERN_TX_MATCHES.parquet',
 'pattern_hash':'outputs/amlworld_cycle_pattern_truth_audit_v2/SHA256.json',
}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def verify_manifests():
 assert sha(R/S['fanin_scores']) == (R/S['fanin_hash']).read_text().strip()
 for data,manifest in [('cycle_scores','cycle_hash'),('general_labels','unified_hash'),('fanin_blocks','fanin_hash_manifest'),('cycle_blocks','pattern_hash'),('pattern_tx','pattern_hash')]:
  d=R/S[data]; m=json.loads((R/S[manifest]).read_text()); assert sha(d)==m[d.name], data
def freeze():
 assert not O.exists();verify_manifests();O.mkdir(mode=0o700)
 spec={'status':'POST_HOC_DESCRIPTIVE_NOT_PRE_REGISTERED',
 'purpose':'Use existing OOF rankings on general direct-participation and documented typology labels, separately within each model population; no model fitting, no new labels from raw files.',
 'window':'[2022-09-02 00:00, 2022-09-18 16:19)',
 'general':'Direct sender or receiver of transaction with Is Laundering=1 in the observation window, including self transfers. Not the original Fan-in inbound-only training target.',
 'fanin_participants':'Sender or receiver in an exact uniquely matched, fully in-window documented FAN-IN block. Partial-only block participation is unknown. Listed scope only.',
 'fanin_centers':'Documented unique receiver center of fully in-window verified FAN-IN block; partial-only centers unknown. Listed scope only.',
 'cycle':'Sender or receiver in exact uniquely matched, fully in-window, simple documented CYCLE block. Partial-only participation unknown. Listed scope only.',
 'positive_precedence':'Full positive wins if account also participates in a partial block; all partial-only accounts are unknown.',
 'conditions':{'Fan-in candidates':{'n':60663,'k':3033,'folds':5,'trained_target':'non-self inbound Is Laundering','columns':['PRIMARY_GFP','PRIMARY_M0','PRIMARY_M3_rich']},'3-hop Cycle candidates':{'n':565,'k':28,'folds':4,'trained_target':'documented CYCLE participation','columns':['GFP','CONTEXT','ROLE_OBJECT_VARIANT_12']}},
 'metrics':'Each original model ranks all original candidates by descending score then ascending account_id; fixed original K, unknowns stay in top K and are counted separately. Top-K yield=known positives/K and is not full binary precision when unknowns are present. Recall denominator is known positives among original candidates. AP and AUROC computed only on known labels, rank order preserved; documented nonparticipants are listing-scope negatives, not verified clean or all laundering negative. Report AP as posthoc descriptive.',
 'limitations':['Pattern matching is historical and scenario exposure occurred; OOF is not independent validation.','Cycle Process features and selection are repeatedly explored on same data; results not confirmatory.','No claim on full-population performance; methods have different populations, labels, folds, and scores cannot be pooled.','Features and labels are retrospective; no prospective deployment claim.','No evidence of causal fund transfer, real-world crime, or independent OCPM superiority.'],
 'sources_sha256':{k:sha(R/p) for k,p in S.items()},'script_sha256':sha(Path(__file__)),'training':False,'api':False}
 save(O/'CONTRACT.json',spec);save(O/'CONTRACT_SHA256.json',{'CONTRACT.json':sha(O/'CONTRACT.json')})
 print('Frozen post-hoc contract; no scoring yet.')
def accounts(df): return set(df.source.dropna()) | set(df.target.dropna())
def evaluate():
 assert sha(O/'CONTRACT.json')==json.loads((O/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']; spec=json.loads((O/'CONTRACT.json').read_text())
 assert sha(Path(__file__))==spec['script_sha256'];verify_manifests()
 for k,p in S.items(): assert sha(R/p)==spec['sources_sha256'][k], k
 assert not (O/'SUMMARY.json').exists()
 tx=pd.read_parquet(R/S['pattern_tx']);fb=pd.read_parquet(R/S['fanin_blocks']);cb=pd.read_parquet(R/S['cycle_blocks']);general=pd.read_parquet(R/S['general_labels'])[['account_id','label']].rename(columns={'label':'general'});assert general.account_id.is_unique
 assert fb.all_exact_unique.all() and fb.valid_fanin_center.all()
 ffull=fb[fb.fully_within_window];fpartial=fb[fb.partially_in_window]
 ptx=tx[(tx.pattern_type=='FAN-IN') & tx.pattern_id.isin(ffull.pattern_id)];ptxp=tx[(tx.pattern_type=='FAN-IN') & tx.pattern_id.isin(fpartial.pattern_id)]
 assert ptx.match_status.eq('EXACT_UNIQUE').all() and ptxp.match_status.eq('EXACT_UNIQUE').all()
 fpart=accounts(ptx); fp_unknown=accounts(ptxp)-fpart; fcenter=set(ffull.center); fc_unknown=set(fpartial.center)-fcenter
 assert cb.exact_unique.all() and cb.simple_cycle.all()
 cfull=cb[cb.fully_in_target_window]; cpartial=cb[cb.overlaps_target_window & ~cb.fully_in_target_window]
 ctx=tx[(tx.pattern_type=='CYCLE') & tx.pattern_id.isin(cfull.pattern_id)];ctxp=tx[(tx.pattern_type=='CYCLE') & tx.pattern_id.isin(cpartial.pattern_id)]
 assert ctx.match_status.eq('EXACT_UNIQUE').all() and ctxp.match_status.eq('EXACT_UNIQUE').all()
 cyc=accounts(ctx);cy_unknown=accounts(ctxp)-cyc
 truthsets={'FAN_IN_PARTICIPANT':(fpart,fp_unknown),'FAN_IN_CENTER':(fcenter,fc_unknown),'CYCLE_PARTICIPANT':(cyc,cy_unknown)}
 fan=pd.read_parquet(R/S['fanin_scores']); cy=pd.read_parquet(R/S['cycle_scores']);assert len(fan)==60663 and len(cy)==565 and fan.account_id.is_unique and cy.account_id.is_unique
 populations=[('Fan-in candidates',fan,3033,{'GFP':'PRIMARY_GFP','Context':'PRIMARY_M0','Process':'PRIMARY_M3_rich'}),('3-hop Cycle candidates',cy,28,{'GFP':'GFP','Context':'CONTEXT','Process':'ROLE_OBJECT_VARIANT_12'})]
 out=[];comparisons=[];details=[]
 for pop,df,k,models in populations:
  df=df.merge(general,on='account_id',how='left',validate='one_to_one');assert df.general.notna().all()
  for typ,(pos,unk) in truthsets.items(): df[typ]=pd.array([1 if a in pos else pd.NA if a in unk else 0 for a in df.account_id],dtype='Int64')
  df['GENERAL_IS_LAUNDERING']=df.general.astype('Int64')
  if pop=='3-hop Cycle candidates':
   # Existing Cycle primary labels excluded all partial-block participants; verify exact alignment before comparison.
   assert not df.CYCLE_PARTICIPANT.isna().any() and (df.CYCLE_PARTICIPANT.astype(int)==df.label).all()
  labels=['GENERAL_IS_LAUNDERING','FAN_IN_PARTICIPANT','FAN_IN_CENTER','CYCLE_PARTICIPANT']
  for name,col in models.items():
   assert df[col].notna().all();order=df.sort_values([col,'account_id'],ascending=[False,True],kind='mergesort').copy();order['rank']=np.arange(1,len(order)+1)
   for label in labels:
    known=order[order[label].notna()];y=known[label].astype(int);top=order.head(k);tp=int(top[label].eq(1).fillna(False).sum());unknown=int(top[label].isna().sum());p=int(y.sum())
    out.append({'population':pop,'model':name,'label':label,'n':len(order),'known':len(known),'unknown':len(order)-len(known),'positive':p,'positive_rate_known':p/len(known),'ap':float(average_precision_score(y,known[col])) if p and p<len(y) else None,'auroc':float(roc_auc_score(y,known[col])) if p and p<len(y) else None,'k':k,'top_known_positives':tp,'top_unknown':unknown,'top_documented_yield':tp/k,'recall_known_positives':tp/p if p else None})
   details.append(order[['account_id','rank',col,*labels]].rename(columns={col:'score'}).assign(population=pop,model=name))
  ranked={name:df.sort_values([col,'account_id'],ascending=[False,True],kind='mergesort').head(k).set_index('account_id') for name,col in models.items()}
  for before,after in [('GFP','Context'),('Context','Process'),('GFP','Process')]:
   for label in labels:
    a=ranked[before];b=ranked[after];entered=b.loc[b.index.difference(a.index)];lost=a.loc[a.index.difference(b.index)];np_=int(entered[label].eq(1).fillna(False).sum());nl=int(lost[label].eq(1).fillna(False).sum())
    comparisons.append({'population':pop,'label':label,'comparison':before+' → '+after,'new_known_positives':np_,'lost_known_positives':nl,'net_known_positives':np_-nl,'new_unknown':int(entered[label].isna().sum()),'lost_unknown':int(lost[label].isna().sum())})
 pd.DataFrame(out).to_csv(O/'METRICS.csv',index=False);pd.DataFrame(comparisons).to_csv(O/'TOPK_CHANGES.csv',index=False);pd.concat(details,ignore_index=True).to_parquet(O/'RANKED_ACCOUNTS.parquet',index=False)
 summary={'source_validation':'PASS','pattern_blocks':{'fanin_full':len(ffull),'fanin_partial':len(fpartial),'cycle_full':len(cfull),'cycle_partial':len(cpartial)},'known_full_positive_account_counts':{k:len(v[0]) for k,v in truthsets.items()},'partial_only_unknown_account_counts':{k:len(v[1]) for k,v in truthsets.items()},'population_overlap':len(set(fan.account_id)&set(cy.account_id)),'general_all_active_positive':int(general.general.sum()),'general_all_active_accounts':len(general),'no_training':True,'no_api':True,'metrics_file':'METRICS.csv','changes_file':'TOPK_CHANGES.csv'}
 save(O/'SUMMARY.json',summary);save(O/'OUTPUT_SHA256.json',{p.name:sha(p) for p in O.iterdir() if p.is_file() and p.name!='OUTPUT_SHA256.json'})
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','evaluate']);a=p.parse_args();freeze() if a.stage=='freeze' else evaluate()
