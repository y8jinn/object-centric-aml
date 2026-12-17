#!/usr/bin/env python3
"""Independently audit existing FAN-IN participant vs focal candidate selection."""
import hashlib,json
from pathlib import Path
import duckdb, pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_fanin_participant_label_audit_v1'
P=R/'outputs/amlworld_cycle_pattern_truth_audit_v2';B=R/'outputs/amlworld_fanin_documented_pattern_rank_audit_v2';Q=R/'outputs/amlworld_three_label_oof_posthoc_v1';F=R/'outputs/amlworld_ocpm_rich_v3_development_results_v1/OOF_SCORES.parquet';E=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not O.exists();O.mkdir(mode=0o700)
 for d,names in [(P,['PATTERN_TX_MATCHES.parquet']),(B,['FANIN_PATTERN_BLOCKS.parquet'])]:
  h=json.loads((d/'SHA256.json').read_text())
  for n in names:assert sha(d/n)==h[n]
 q=json.loads((Q/'OUTPUT_SHA256.json').read_text()); assert sha(Q/'RANKED_ACCOUNTS.parquet')==q['RANKED_ACCOUNTS.parquet']
 assert sha(F)==(F.parent/'OOF_SCORES_SHA256.txt').read_text().strip()
 b=pd.read_parquet(B/'FANIN_PATTERN_BLOCKS.parquet');full=b[b.fully_within_window & b.valid_fanin_center & b.all_exact_unique];t=pd.read_parquet(P/'PATTERN_TX_MATCHES.parquet');t=t[t.pattern_type.eq('FAN-IN') & t.pattern_id.isin(full.pattern_id)].copy();assert t.match_status.eq('EXACT_UNIQUE').all() and t.txid.is_unique
 centers=set(full.center);senders=set(t.source);allp=centers|senders;scores=pd.read_parquet(F);candidate=set(scores.account_id);assert len(scores)==60663
 rows=pd.DataFrame({'account_id':sorted(allp)});rows['center']=rows.account_id.isin(centers);rows['sender']=rows.account_id.isin(senders);rows['existing_candidate']=rows.account_id.isin(candidate)
 con=duckdb.connect();con.execute('SET threads=2');con.register('p',rows[['account_id']]);
 stat=con.execute("""SELECT p.account_id,COUNT(DISTINCT CASE WHEN e.source<>e.target THEN e.source END) AS distinct_nonself_senders, COUNT(CASE WHEN e.source<>e.target THEN 1 END) AS inbound_tx FROM p LEFT JOIN read_parquet(?) e ON e.target=p.account_id AND e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-18 16:19' GROUP BY p.account_id""",[str(E)]).df();rows=rows.merge(stat,on='account_id',validate='one_to_one');rows['independent_candidate']=rows.distinct_nonself_senders>=3
 # Verify every reused pattern transaction against the event-edge ledger.
 con.register('pattern',t[['pattern_id','txid','source','target','minute']]);chk=con.execute("""SELECT COUNT(*) n,COUNT(e.txid) matched,COUNT(*) FILTER(WHERE e.txid IS NOT NULL AND p.source=e.source AND p.target=e.target AND p.minute=e.minute) exact FROM pattern p LEFT JOIN read_parquet(?) e ON CAST(e.txid AS BIGINT)=CAST(p.txid AS BIGINT)""",[str(E)]).fetchone();assert chk==(len(t),len(t),len(t)),chk
 z=rows.merge(scores[['account_id','PRIMARY_GFP','PRIMARY_M0','PRIMARY_M3_rich']],on='account_id',how='left',validate='one_to_one');rank=pd.read_parquet(Q/'RANKED_ACCOUNTS.parquet');rank=rank[(rank.population=='Fan-in candidates') & rank.account_id.isin(allp)];z=z.merge(rank.pivot(index='account_id',columns='model',values='rank').reset_index(),on='account_id',how='left',validate='one_to_one')
 stats={}
 for role,mask in [('all',rows.center|rows.sender),('center_only',rows.center&~rows.sender),('sender_only',rows.sender&~rows.center),('both',rows.center&rows.sender)]:
  x=rows[mask];stats[role]={'n':len(x),'in_candidates':int(x.existing_candidate.sum()),'outside_candidates':int((~x.existing_candidate).sum()),'zero_inbound':int((x.distinct_nonself_senders==0).sum()),'one_inbound_sender':int((x.distinct_nonself_senders==1).sum()),'two_inbound_senders':int((x.distinct_nonself_senders==2).sum()),'three_plus_inbound_senders':int((x.distinct_nonself_senders>=3).sum())}
 mismatch=rows[rows.existing_candidate!=rows.independent_candidate];summary={'full_blocks':len(full),'matched_physical_tx':len(t),'matched_ledger_exact_source_target_time':chk[2],'unique_participants':len(allp),'distinct_center_accounts':len(centers),'distinct_sender_accounts':len(senders),'roles':stats,'candidate_rule_mismatches':len(mismatch),'note':'Counts participant accounts once; a single account may be sender and center in different blocks. Candidate eligibility recomputed over all target-window inbound TX, not just pattern transactions. Listed membership is not a complete AML truth.'}
 z.to_csv(O/'PARTICIPANT_AUDIT.csv',index=False);t[['pattern_id','txid','source','target','minute']].to_csv(O/'DOCUMENTED_PHYSICAL_TX.csv',index=False);(O/'SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');(O/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in sorted(O.iterdir()) if p.is_file()},indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2));print('examples');print(z.sort_values(['center','existing_candidate','account_id'],ascending=[False,False,True]).head(5).to_string(index=False));print(z[~z.center&~z.existing_candidate].head(4).to_string(index=False))
if __name__=='__main__':main()
