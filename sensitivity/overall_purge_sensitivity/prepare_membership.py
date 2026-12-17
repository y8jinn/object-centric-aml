#!/usr/bin/env python3
"""Rebuild frozen, label-independent direct/witness exclusions per held-out fold."""
import hashlib,json,time
from pathlib import Path
import duckdb,pandas as pd
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent
P=R/'outputs/amlworld_overall_conditional_modules_v1'; A=R/'outputs/amlworld_overall_direct_sharing_feasibility_v1'
IX=R/'outputs/amlworld_ocpm_eda_features_v2_evidence_index_v1/ACCOUNT_EVIDENCE_INDEX.parquet'; CW=R/'outputs/amlworld_cycle_crosslength_process_development_v1/PATH_WITNESSES.parquet'; EDGE=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
expected=json.loads((A/'FEASIBILITY.json').read_text())['sources']
for name,h in expected.items():assert sha(R/name)==h,name
s=pd.read_parquet(P/'FROZEN_SPLITS.parquet');assert len(s)==396218 and s.account_id.is_unique and s.label.sum()==5943
con=duckdb.connect();con.execute('SET threads=2');con.execute("SET memory_limit='3GB'");con.register('splits',s[['account_id','overall_group','fold']]);t=time.monotonic()
con.execute("""CREATE TEMP TABLE edge AS SELECT e.txid,e.source,e.target,a.fold sf,b.fold tf FROM read_parquet(?) e JOIN splits a ON e.source=a.account_id JOIN splits b ON e.target=b.account_id WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-18 16:19'""",[str(EDGE)])
assert con.execute('SELECT count(*),count(*) FILTER(WHERE sf<>tf) FROM edge').fetchone()==(3963424,2995316)
con.execute('''CREATE TEMP TABLE bad AS SELECT DISTINCT val_fold,account_id FROM (SELECT tf val_fold,source account_id FROM edge WHERE sf<>tf UNION ALL SELECT sf val_fold,target account_id FROM edge WHERE sf<>tf)''')
ix=pd.read_parquet(IX,columns=['account_id','anchor_witness_path']); paths=sorted(set(ix.anchor_witness_path));assert len(paths)==608;con.register('expected',ix)
con.execute('''CREATE TEMP TABLE fi AS SELECT DISTINCT w.account_id,s.fold,UNNEST(w.physical_txids) txid FROM read_parquet(?,union_by_name=true,filename=true) w JOIN expected e ON w.account_id=e.account_id AND w.filename=e.anchor_witness_path JOIN splits s ON s.account_id=w.account_id''',[paths])
con.execute('''CREATE TEMP TABLE cy AS SELECT DISTINCT w.account_id,s.fold,UNNEST(w.txids) txid FROM read_parquet(?) w JOIN splits s ON s.account_id=w.account_id''',[str(CW)])
con.execute('CREATE TEMP TABLE witness AS SELECT DISTINCT account_id,fold,txid FROM (SELECT * FROM fi UNION ALL SELECT * FROM cy)')
con.execute('CREATE TEMP TABLE validation_witness AS SELECT DISTINCT fold,txid FROM witness')
con.execute('''CREATE TEMP TABLE witness_bad AS SELECT DISTINCT v.fold val_fold,w.account_id FROM validation_witness v JOIN witness w USING(txid) WHERE w.fold<>v.fold''')
con.execute('CREATE TEMP TABLE combined_bad AS SELECT val_fold,account_id FROM bad UNION SELECT val_fold,account_id FROM witness_bad')
con.execute('''CREATE TEMP TABLE combined_bad_group AS SELECT DISTINCT b.val_fold,s.overall_group FROM combined_bad b JOIN splits s USING(account_id)''')
con.execute('''CREATE TEMP TABLE keep AS SELECT f.fold val_fold,s.account_id,s.fold original_fold,s.overall_group,cb.account_id IS NULL endpoint_witness_keep,cg.overall_group IS NULL group_witness_keep FROM (SELECT range::int fold FROM range(1,6)) f CROSS JOIN splits s LEFT JOIN combined_bad cb ON f.fold=cb.val_fold AND s.account_id=cb.account_id LEFT JOIN combined_bad_group cg ON f.fold=cg.val_fold AND s.overall_group=cg.overall_group WHERE s.fold<>f.fold''')
for mode in ('endpoint_witness_keep','group_witness_keep'):
 leak=con.execute(f'''SELECT COUNT(*) FROM edge e JOIN keep k ON k.account_id=e.source AND k.val_fold=e.tf AND k.{mode} WHERE e.sf<>e.tf''').fetchone()[0]+con.execute(f'''SELECT COUNT(*) FROM edge e JOIN keep k ON k.account_id=e.target AND k.val_fold=e.sf AND k.{mode} WHERE e.sf<>e.tf''').fetchone()[0];assert leak==0
 leak=con.execute(f'''SELECT count(DISTINCT a.txid) FROM witness a JOIN validation_witness b USING(txid) JOIN keep k ON a.account_id=k.account_id AND k.val_fold=b.fold AND k.{mode} WHERE a.fold<>b.fold''').fetchone()[0];assert leak==0
out=con.execute('SELECT * FROM keep ORDER BY val_fold,account_id').df(); assert not out.duplicated(['val_fold','account_id']).any();out.to_parquet(O/'TRAIN_MEMBERSHIP.parquet',index=False)
check=out.merge(s[['account_id','label']],on='account_id',validate='many_to_one').groupby('val_fold').apply(lambda g:pd.Series({k+'_n':int(g[k].sum()) for k in ['endpoint_witness_keep','group_witness_keep']}|{k+'_pos':int(g.loc[g[k],'label'].sum()) for k in ['endpoint_witness_keep','group_witness_keep']}),include_groups=False)
old=pd.read_csv(A/'PURGE_FOLD_FEASIBILITY.csv').set_index('val_fold')
for k,prefix in [('endpoint_witness_keep','endpoint_witness'),('group_witness_keep','group_witness')]:
 assert (check[k+'_n']==old[prefix+'_train']).all() and (check[k+'_pos']==old[prefix+'_pos']).all()
check.to_csv(O/'TRAIN_MEMBERSHIP_COUNTS.csv'); print('MEMBERSHIP PASS',len(out),'seconds',round(time.monotonic()-t,1),flush=True)
