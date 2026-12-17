"""Execute frozen v1 account calculation for a rank batch; append diagnostics and FI controls."""
import argparse,json,hashlib,os,sys,time
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];BASE=R/'src/ocpm_boundary_feasibility.py';FI=R/'src/ocpm_fi_matched_24h_controls.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace_once(src,a,b):
 assert src.count(a)==1,('unexpected template',a,src.count(a));return src.replace(a,b,1)
def main():
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,required=True);p.add_argument('--end',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert 1<=a.start<=a.end<=60663 and not a.output.exists()
 frozen=json.loads((R/'outputs/amlworld_ocpm_process_feasibility_2000_v1/OUTPUT_AND_SOURCE_SHA256.json').read_text());fi_frozen=json.loads((R/'outputs/amlworld_ocpm_scope_matched_feasibility_v1/OUTPUT_AND_SOURCE_SHA256.json').read_text())
 assert sha(BASE)==frozen['new_output_and_code_sha256'][str(BASE.relative_to(R))];assert sha(FI)==fi_frozen[str(FI.relative_to(R))]
 text=BASE.read_text();text=replace_once(text,"O=R/'outputs/amlworld_ocpm_boundary_feasibility_v1'",'O=Path('+repr(str(a.output))+')')
 text=replace_once(text,'WHERE rn BETWEEN 2034 AND 4033',f'WHERE rn BETWEEN {a.start} AND {a.end}');n=a.end-a.start+1
 assert text.count("fetchone()[0]==2000")==2;text=text.replace("fetchone()[0]==2000",f"fetchone()[0]=={n}")
 text=replace_once(text,"'planned':2000,'processed':len(df),'unprocessed':2000-len(df)",f"'planned':{n},'processed':len(df),'unprocessed':{n}-len(df)")
 text=replace_once(text,'if idx==19:', 'if False:')
 text=replace_once(text,"'reason':'GRAPH_EVENT_OR_ACCOUNT_TIME_CAP'","'reason':('GRAPH_EVENT_LIMIT' if len(events)>MAX_EVENTS else 'ACCOUNT_TIME_LIMIT')")
 scope={'__name__':'__main__','__file__':str(BASE)};exec(compile(text,str(BASE),'exec'),scope)
 # Run the already-frozen FI matched control code on only this batch.
 fsrc=FI.read_text();fsrc=replace_once(fsrc,"D=R/'outputs/amlworld_ocpm_boundary_feasibility_v1'",'D=Path('+repr(str(a.output))+')');fsrc=replace_once(fsrc,"O=R/'outputs/amlworld_ocpm_fi_matched_24h_controls_v1'",'O=Path('+repr(str(a.output/'fi_control'))+')');fsrc=replace_once(fsrc,'assert len(z)==len(fi)==15997','assert len(z)==len(fi)')
 exec(compile(fsrc,str(FI),'exec'),{'__name__':'__main__','__file__':str(FI)})
 f=pd.read_parquet(a.output/'FEATURES.parquet');an=pd.read_parquet(a.output/'ANCHOR_EXECUTION_WITNESSES.parquet');limits=json.loads((a.output/'RESOURCE_LIMITS.json').read_text());failmap={(x['account_id'],int(x['anchor_txid'])):x['reason'] for x in limits};limit_accounts={x['account_id'] for x in limits}
 # Observation is independent of computation; witness present is positive even with clipped context.
 start=pd.Timestamp('2022-09-02');end=pd.Timestamp('2022-09-18 16:19');rows=[]
 for x in an.itertuples(index=False):
  t=pd.Timestamp(x.anchor_minute);lc=t-pd.Timedelta(minutes=1440)>=start;rc=t+pd.Timedelta(minutes=1440)<end;np_,no=len(x.prior_txids),len(x.outbound_txids)
  pre='WITNESSED' if np_ else 'ABSENT_COMPLETE_SCOPE' if lc else 'UNKNOWN_INCOMPLETE_SCOPE';post='WITNESSED' if no else 'ABSENT_COMPLETE_SCOPE' if rc else 'UNKNOWN_INCOMPLETE_SCOPE'
  joint='WITNESSED' if np_ and no else 'ABSENT_COMPLETE_RELEVANT_LEG' if (not np_ and lc) or (not no and rc) else 'UNKNOWN_INCOMPLETE_SCOPE'
  reason=failmap.get((x.account_id,int(x.anchor_txid)),'UNRESOLVED_ISOMORPHISM_OR_OWNERSHIP' if x.variant_unresolved else None)
  rows.append({'account_id':x.account_id,'anchor_txid':int(x.anchor_txid),'prior_scope_complete':lc,'post_scope_complete':rc,'prior_state':pre,'out_state':post,'joint_state':joint,'prior_witness_count_observed_lower_bound':np_,'out_witness_count_observed_lower_bound':no,'variant_resolved':not x.variant_unresolved,'computation_limit_reason':reason})
 status=pd.DataFrame(rows);status.to_parquet(a.output/'ANCHOR_STATUS.parquet',index=False)
 lower=status.groupby('account_id',sort=False).agg(observed_joint_anchor_lower_bound=('joint_state',lambda s:int((s=='WITNESSED').sum())),prior_incomplete_anchors=('prior_scope_complete',lambda s:int((~s).sum())),post_incomplete_anchors=('post_scope_complete',lambda s:int((~s).sum())),computational_unresolved_anchors=('variant_resolved',lambda s:int((~s).sum()))).reset_index();lower.to_parquet(a.output/'ACCOUNT_COVERAGE_DIAGNOSTICS.parquet',index=False)
 # Variant concentration follows 491: physical TX-set based; local IDs stay out of model view.
 d={}
 for x in an.itertuples(index=False):
  sets=d.setdefault(x.account_id,{});key=tuple(x.physical_txids)
  if key in sets and sets[key] is not None and x.variant_class is not None:assert sets[key]==x.variant_class
  if key not in sets or sets[key] is None:sets[key]=x.variant_class
 from collections import Counter
 conc=[]
 for x in f.itertuples(index=False):
  xsets=d[x.account_id];valid=x.boundary_complete and not x.resource_limited and not x.variant_unresolved
  if valid:
   assert all(v is not None for v in xsets.values());counts=Counter(xsets.values());num=len(xsets);dom=max(counts.values())/num
  else:num=dom=None
  conc.append({'candidate_id':x.candidate_id,'p2_unique_selected_txset_count':num,'p2_dominant_variant_txset_share':dom})
 fi=pd.read_parquet(a.output/'fi_control/FI_MATCHED_CONTROLS.parquet');fi=fi[['candidate_id']+[x for x in fi if x.startswith('fi24_')]]
 meta=['candidate_id','account_id','phase3_rank','validation_fold'];features=[x for x in f if x.startswith(('m2_','p1_','p2_'))];model=f[meta+features].merge(fi,on='candidate_id',validate='one_to_one').merge(pd.DataFrame(conc),on='candidate_id',validate='one_to_one');assert len(model)==n and len(set(model.account_id))==n
 model.to_parquet(a.output/'MODEL_FEATURES.parquet',index=False)
 # Same source/event scope drives all arms. FI scope is a subset of the same anchor membership.
 assert len(an)==int(f.anchor_count.sum()) and not an.duplicated(['account_id','anchor_txid']).any() and len(f)==n
 counts={'accounts':n,'anchor_rows':len(an),'model_rows':len(model),'observed_joint_anchor_lower_bound':int(lower.observed_joint_anchor_lower_bound.sum()),'partial_prior_anchors':int((~status.prior_scope_complete).sum()),'partial_post_anchors':int((~status.post_scope_complete).sum()),'variant_unresolved_anchors':int((~status.variant_resolved).sum()),'resource_limit_anchors':len(limits),'resource_limit_accounts':len(limit_accounts),'time_limit_occurred':any(x['reason']=='ACCOUNT_TIME_LIMIT' for x in limits),'labels_read':False,'api_calls':0}
 (a.output/'BATCH_CHECKS.json').write_text(json.dumps(counts,indent=2)+'\n');print('BATCH_OK',json.dumps(counts),flush=True)
if __name__=='__main__':main()
