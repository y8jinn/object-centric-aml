"""Prepare the HI-Medium temporal and shared-transfer restrictions."""
from pathlib import Path
import duckdb,json,time,hashlib
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;B=R/'outputs/amlworld_hi_medium_validation_v1';S=B/'13_overall_models/OOF_AVAILABLE_ARMS.parquet';E=B/'02_ocel_graph/transaction_edges.parquet';C=B/'12_cycle_process12/PATH_WITNESSES.parquet'; F=sorted((B/'15_fanin_executions/batches').glob('*/ANCHOR_EXECUTION_WITNESSES.parquet'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8388608),b''):h.update(c)
 return h.hexdigest()
def save(n,x):(O/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
assert len(F)==336 and not (O/'CONTRACT.json').exists(); t=time.monotonic()
inputs=[S,E,C,B/'13_overall_models/FEATURES.json',B/'13_overall_models/CONTRACT.json',B/'14_fanin_process/PROCESS_FEATURES.parquet',R/'src/li_overall_supervised.py']
contract={'study':'HI-Medium retrospective sensitivity; original group 5-fold and frozen GFP Context Process features; not independent external validation','cutoff':'2022-09-17 00:00 is a post-hoc selected calendar cutoff, not a prospective simulation; remove accounts with target-window activity at or beyond cutoff from train and evaluation in time-restricted arms','time_restricted_input':'set only four explicit raw GFP minute aggregates to NaN for all arms during training and inference; preserve other relative-time and process features','purge':'exclude train accounts sharing direct target-window physical TX endpoints or shared recorded Fan-in anchor execution / Cycle path witness TX with the held-out fold, regardless of whether a held-out tail account is excluded; precomputed full-network features remain','arms':['TIME_REDUCED','DIRECT_WITNESS_PURGE','TIME_REDUCED_PLUS_DIRECT_WITNESS_PURGE'],'models':{'M0':860,'M2':883,'M3':995},'budgets':[3033,83563],'seed':20260807,'features':'same original columns; native NaN; M2 has applicability flags + context','limitations':['cutoff selected after prior label inspection','removing tail changes prevalence and evaluation problem','posthoc historical cutoff not prospective deployment','remaining time proxies and full-period precomputed graph can contain tail or cross-fold data','purge changes training size and class composition','witness is limited to anchor execution and cycle paths; other feature lineage may remain shared','same-data HI-Medium OOF development'], 'input_sha256':{str(p.relative_to(R)):sha(p) for p in inputs},'fanin_witness_files':{str(p.relative_to(R)):sha(p) for p in F},'prepare_sha256':sha(Path(__file__)),'no_api':True}
save('CONTRACT.json',contract); print('CONTRACT frozen',round(time.monotonic()-t,1),'s',flush=True)
d=duckdb.connect();d.execute("SET threads=6");d.execute("SET memory_limit='32GB'");d.execute(f"SET temp_directory='{O}/duckdb_tmp'");d.execute("SET max_temp_directory_size='80GB'")
d.execute(f"CREATE TEMP TABLE s AS SELECT account_id, label, fold, group_id FROM read_parquet('{S}')");n,ys,unq=d.execute('SELECT count(*),sum(label),count(DISTINCT account_id) FROM s').fetchone();assert (n,ys,unq)==(1671263,40528,1671263)
d.execute(f"CREATE TEMP TABLE edge AS SELECT e.txid,e.minute,e.source,e.target,a.fold sf,b.fold tf FROM read_parquet('{E}') e JOIN s a ON e.source=a.account_id JOIN s b ON e.target=b.account_id WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-28 15:59'")
counts=d.execute('SELECT count(*),count(*) FILTER(WHERE sf<>tf) FROM edge').fetchone();assert counts==(27432253,21008047);print('EDGES',counts,round(time.monotonic()-t,1),'s',flush=True)
d.execute("CREATE TEMP TABLE latest AS SELECT account_id,max(minute) last_tx FROM (SELECT source account_id,minute FROM edge UNION ALL SELECT target account_id,minute FROM edge) GROUP BY account_id")
d.execute("CREATE TEMP TABLE cohort AS SELECT s.*,l.last_tx,l.last_tx<TIMESTAMP '2022-09-17' eligible FROM s JOIN latest l USING(account_id)")
x=d.execute('SELECT count(*),sum(label),count(*) FILTER(WHERE NOT eligible),sum(label) FILTER(WHERE NOT eligible) FROM cohort').fetchone();assert x==(1671263,40528,4839,4839),x
d.execute(f"COPY (SELECT * FROM cohort ORDER BY account_id) TO '{O}/COHORT.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)")
d.execute('CREATE TEMP TABLE direct_bad AS SELECT DISTINCT val_fold,account_id FROM (SELECT tf val_fold,source account_id FROM edge WHERE sf<>tf UNION ALL SELECT sf val_fold,target account_id FROM edge WHERE sf<>tf)')
print('DIRECT conflicts',d.execute('SELECT count(*) FROM direct_bad').fetchone()[0],round(time.monotonic()-t,1),'s',flush=True)
files=[str(p) for p in F]
d.execute('''CREATE TEMP TABLE fi AS SELECT DISTINCT w.account_id,s.fold,UNNEST(w.physical_txids) txid FROM read_parquet(?,union_by_name=true) w JOIN s ON s.account_id=w.account_id''',[files])
print('FANIN witness distinct',d.execute('SELECT count(*) FROM fi').fetchone()[0],round(time.monotonic()-t,1),'s',flush=True)
d.execute('''CREATE TEMP TABLE cy AS SELECT DISTINCT w.account_id,s.fold,UNNEST(w.txids) txid FROM read_parquet(?) w JOIN s ON s.account_id=w.account_id''',[str(C)])
d.execute('CREATE TEMP TABLE witness AS SELECT DISTINCT account_id,fold,txid FROM (SELECT * FROM fi UNION ALL SELECT * FROM cy)')
d.execute('DROP TABLE fi');d.execute('DROP TABLE cy')
d.execute('CREATE TEMP TABLE vwit AS SELECT DISTINCT fold,txid FROM witness')
d.execute('CREATE TEMP TABLE witness_bad AS SELECT DISTINCT v.fold val_fold,w.account_id FROM vwit v JOIN witness w USING(txid) WHERE w.fold<>v.fold')
d.execute('CREATE TEMP TABLE bad AS SELECT * FROM direct_bad UNION SELECT * FROM witness_bad')
d.execute("CREATE TEMP TABLE masks AS SELECT account_id, SUM(1 << (val_fold-1))::UTINYINT bad_fold_bits FROM bad GROUP BY account_id")
d.execute(f"COPY (SELECT c.*,coalesce(m.bad_fold_bits,0)::UTINYINT bad_fold_bits FROM cohort c LEFT JOIN masks m USING(account_id) ORDER BY account_id) TO '{O}/COHORT_AND_PURGE.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)")
check=d.execute('''SELECT COUNT(*) FROM (SELECT e.source account_id,e.tf val_fold FROM edge e WHERE e.sf<>e.tf UNION ALL SELECT e.target account_id,e.sf val_fold FROM edge e WHERE e.sf<>e.tf) x LEFT JOIN masks m USING(account_id) WHERE (coalesce(m.bad_fold_bits,0)&(1 << (x.val_fold-1)))=0''').fetchone()[0];assert check==0
checkw=d.execute('''SELECT count(*) FROM witness w JOIN vwit v USING(txid) LEFT JOIN masks m ON w.account_id=m.account_id WHERE w.fold<>v.fold AND (coalesce(m.bad_fold_bits,0)&(1 << (v.fold-1)))=0''').fetchone()[0];assert checkw==0
cw=d.execute('SELECT count(*) FROM witness').fetchone()[0];wb=d.execute('SELECT count(*) FROM witness_bad').fetchone()[0];bc=d.execute('SELECT count(*) FROM bad').fetchone()[0]
folds=[]
for f in range(1,6):
 row=d.execute('''SELECT count(*) FILTER(WHERE fold=?),sum(label) FILTER(WHERE fold=?), count(*) FILTER(WHERE fold<>? AND eligible),sum(label) FILTER(WHERE fold<>? AND eligible),count(*) FILTER(WHERE fold<>? AND (bad_fold_bits & ?) = 0),sum(label) FILTER(WHERE fold<>? AND (bad_fold_bits & ?)=0),count(*) FILTER(WHERE fold<>? AND eligible AND (bad_fold_bits & ?)=0),sum(label) FILTER(WHERE fold<>? AND eligible AND (bad_fold_bits & ?)=0) FROM read_parquet(?)''',[f,f,f,f,f,1<<(f-1),f,1<<(f-1),f,1<<(f-1),f,1<<(f-1),str(O/'COHORT_AND_PURGE.parquet')]).fetchone()
 folds.append({'fold':f,'valid_n':row[0],'valid_positive':row[1],'time_train_n':row[2],'time_train_positive':row[3],'purge_train_n':row[4],'purge_train_positive':row[5],'combined_train_n':row[6],'combined_train_positive':row[7]});assert min(row[1],row[3],row[5],row[7])>0
save('MEMBERSHIP_VALIDATION.json',{'status':'PASS','edges':counts[0],'crossfold_edges':counts[1],'direct_conflicts':d.execute('SELECT count(*) FROM direct_bad').fetchone()[0],'fanin_witness_paths':len(F),'unique_witness_account_fold_tx':cw,'witness_conflicts':wb,'combined_fold_account_conflicts':bc,'excluded_late':4839,'excluded_late_positive':4839,'direct_purge_leaks':check,'recorded_witness_purge_leaks':checkw,'folds':folds,'cohort_sha256':sha(O/'COHORT_AND_PURGE.parquet'),'seconds':round(time.monotonic()-t,1)})
print('MEMBERSHIP PASS',json.dumps(folds),round(time.monotonic()-t,1),'s',flush=True)
