"""Index account and transaction memberships for cross-fold overlap checks."""
from pathlib import Path
import json,time,hashlib
import duckdb,pyarrow.parquet as pq
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;B=R/'outputs/amlworld_hi_medium_validation_v1';E=B/'02_ocel_graph/transaction_edges.parquet';S=B/'13_overall_models/OOF_AVAILABLE_ARMS.parquet';CY=B/'12_cycle_process12/PATH_WITNESSES.parquet';W=O/'witness_partitions'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8388608),b''):h.update(c)
 return h.hexdigest()
def save(n,x):(O/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
files=sorted(W.glob('*.parquet'));assert len(files)==336 and not (O/'MEMBERSHIP_VALIDATION.json').exists()
for p in files:
 m=json.loads(p.with_suffix('.json').read_text());assert sha(p)==m['output_sha256'] and pq.read_metadata(p).num_rows==m['rows']
plan={'method':'exact per-batch distinct + TX fold bitwise OR + account bitwise OR; no truncation','inputs':{'contract':sha(O/'CONTRACT.json'),'cohort':sha(O/'COHORT.parquet'),'witness_batch_plan':sha(O/'WITNESS_BATCH_PLAN_V2.json'),'cycle_witness':sha(CY),'edge':sha(E)},'source_sha256':sha(Path(__file__)),'witness_partitions':len(files),'witness_rows':sum(pq.read_metadata(p).num_rows for p in files),'duckdb_memory_limit':'48GB','duckdb_temp_limit':'80GB'};save('MEMBERSHIP_BUILD_PLAN_V3.json',plan)
t=time.monotonic();d=duckdb.connect();d.execute('SET threads=6');d.execute("SET memory_limit='48GB'");d.execute('SET preserve_insertion_order=false');d.execute(f"SET temp_directory='{O}/duckdb_tmp'");d.execute("SET max_temp_directory_size='80GB'")
d.execute(f"CREATE TEMP TABLE s AS SELECT account_id,label,fold,group_id,eligible,last_tx FROM read_parquet('{O}/COHORT.parquet')")
d.execute(f"CREATE TEMP TABLE edge AS SELECT e.txid,e.source,e.target,a.fold sf,b.fold tf FROM read_parquet('{E}') e JOIN s a ON e.source=a.account_id JOIN s b ON e.target=b.account_id WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-28 15:59'")
assert d.execute('SELECT count(*),count(*) FILTER(WHERE sf<>tf) FROM edge').fetchone()==(27432253,21008047)
d.execute('''CREATE TEMP TABLE direct AS SELECT account_id,bit_or(1 << (val_fold-1))::UTINYINT bad_bits FROM (SELECT tf val_fold,source account_id FROM edge WHERE sf<>tf UNION ALL SELECT sf val_fold,target account_id FROM edge WHERE sf<>tf) GROUP BY account_id''')
print('DIRECT READY',round(time.monotonic()-t,1),flush=True)
d.execute('''CREATE TEMP TABLE cy AS SELECT DISTINCT w.account_id,s.fold,UNNEST(w.txids) txid FROM read_parquet(?) w JOIN s ON s.account_id=w.account_id''',[str(CY)])
d.execute("CREATE TEMP VIEW w AS SELECT account_id,fold,txid FROM read_parquet('"+str(W/'*.parquet').replace("'","''")+"') UNION ALL SELECT account_id,fold,txid FROM cy")
d.execute('CREATE TEMP TABLE tx_folds AS SELECT txid,bit_or(1 << (fold-1))::UTINYINT folds FROM w GROUP BY txid')
print('TX_FOLDS',d.execute('SELECT count(*) FROM tx_folds').fetchone()[0],round(time.monotonic()-t,1),flush=True)
d.execute('''CREATE TEMP TABLE wbad AS SELECT w.account_id,bit_or(t.folds & ~(1 << (w.fold-1)))::UTINYINT bad_bits FROM w JOIN tx_folds t USING(txid) WHERE (t.folds & ~(1 << (w.fold-1)))<>0 GROUP BY w.account_id''')
print('WBAD',d.execute('SELECT count(*) FROM wbad').fetchone()[0],round(time.monotonic()-t,1),flush=True)
d.execute('''CREATE TEMP TABLE c AS SELECT s.*, (coalesce(d.bad_bits,0)|coalesce(w.bad_bits,0))::UTINYINT bad_fold_bits FROM s LEFT JOIN direct d USING(account_id) LEFT JOIN wbad w USING(account_id)''')
checkd=d.execute('''SELECT count(*) FROM (SELECT source account_id,tf val_fold FROM edge WHERE sf<>tf UNION ALL SELECT target account_id,sf val_fold FROM edge WHERE sf<>tf) e JOIN c USING(account_id) WHERE (c.bad_fold_bits & (1 << (e.val_fold-1)))=0''').fetchone()[0];assert checkd==0
checkw=d.execute('''SELECT count(*) FROM w JOIN tx_folds t USING(txid) JOIN c USING(account_id) WHERE ((t.folds & ~(1 << (w.fold-1))) & ~c.bad_fold_bits)<>0''').fetchone()[0];assert checkw==0
output=O/'COHORT_AND_PURGE.parquet';assert not output.exists();d.execute(f"COPY (SELECT * FROM c ORDER BY account_id) TO '{output}' (FORMAT PARQUET,COMPRESSION ZSTD)")
folds=[]
for f in range(1,6):
 k=1<<(f-1);row=d.execute(f'''SELECT count(*) FILTER(WHERE fold={f}),sum(label) FILTER(WHERE fold={f}), count(*) FILTER(WHERE fold<>{f} AND eligible),sum(label) FILTER(WHERE fold<>{f} AND eligible),count(*) FILTER(WHERE fold<>{f} AND (bad_fold_bits & {k})=0),sum(label) FILTER(WHERE fold<>{f} AND (bad_fold_bits & {k})=0),count(*) FILTER(WHERE fold<>{f} AND eligible AND (bad_fold_bits & {k})=0),sum(label) FILTER(WHERE fold<>{f} AND eligible AND (bad_fold_bits & {k})=0) FROM c''').fetchone();folds.append(dict(zip(['valid_n','valid_positive','time_train_n','time_train_positive','purge_train_n','purge_train_positive','combined_train_n','combined_train_positive'],map(int,row)))|{'fold':f});assert min(row[1],row[3],row[5],row[7])>0
save('MEMBERSHIP_VALIDATION.json',{'status':'PASS','accounts':1671263,'positives':40528,'eligible':1666424,'eligible_positive':35689,'late':4839,'late_positive':4839,'edges':27432253,'crossfold_edges':21008047,'witness_partitions':len(files),'fanin_account_tx_rows':plan['witness_rows'],'tx_with_witness':d.execute('SELECT count(*) FROM tx_folds').fetchone()[0],'witness_conflicted_accounts':d.execute('SELECT count(*) FROM wbad').fetchone()[0],'direct_purge_missed_edges':checkd,'witness_purge_missed_rows':checkw,'folds':folds,'output_sha256':sha(output),'build_plan_sha256':sha(O/'MEMBERSHIP_BUILD_PLAN_V3.json'),'seconds':round(time.monotonic()-t,1)})
print('MEMBERSHIP PASS',json.dumps(folds),round(time.monotonic()-t,1),flush=True)
