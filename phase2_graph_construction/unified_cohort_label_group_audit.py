#!/usr/bin/env python3
"""After pilot freeze, compute unified transaction labels and group feasibility."""
import hashlib,json,resource,time
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_unified_account_feasibility_audit_v1';G=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';T=R/'outputs/amlworld_evaluation_truth_v1/transaction_truth.parquet';AC=R/'data/amlworld/HI-Small_accounts.csv'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def main():
 assert not (O/'COHORT_COVERAGE.csv').exists();resource.setrlimit(resource.RLIMIT_AS,(6*1024**3,6*1024**3));start=time.monotonic()
 for n,h in json.loads((O/'PILOT_PRELABEL_SHA256.json').read_text()).items():assert sha(O/n)==h,n
 con=duckdb.connect();con.execute('SET threads=2');con.execute("SET memory_limit='2GB'");con.execute("SET temp_directory='scratch/ocfm_unified_678'")
 con.execute("""CREATE TEMP TABLE t AS SELECT e.txid,e.source,e.target,e.minute,y.is_laundering FROM read_parquet(?) e LEFT JOIN read_parquet(?) y USING(txid) WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-18 16:19'""",[str(G),str(T)]);q=con.execute('SELECT count(*),count(DISTINCT txid),count(*) FILTER(WHERE is_laundering IS NULL OR is_laundering NOT IN (0,1)),count(*) FILTER(WHERE is_laundering=1) FROM t').fetchone();assert q[0]==q[1]==3963424 and q[2]==0
 active_path=str(O/'ACTIVE_ACCOUNTS_LABEL_FREE.parquet').replace("'","''");con.execute("CREATE TEMP VIEW active AS SELECT * FROM read_parquet('"+active_path+"')");rows=[];frames={}
 for mode in ('INCLUDE_SELF','EXCLUDE_SELF'):
  where='TRUE' if mode=='INCLUDE_SELF' else 'source<>target'
  df=con.execute('''WITH endpoints AS (SELECT source account_id,(source<>target) AS sends_flag,FALSE AS receives_flag,(source=target) AS self_flag,is_laundering FROM t WHERE '''+where+''' UNION ALL SELECT target account_id,FALSE,TRUE,FALSE,is_laundering FROM t WHERE source<>target), a AS (SELECT account_id,count(*) tx_count,sum(CAST(sends_flag AS INT)) sends,sum(CAST(receives_flag AS INT)) receives,sum(CAST(self_flag AS INT)) selfs,max(is_laundering) AS unified_label FROM endpoints GROUP BY 1) SELECT a.*,b.fanin,b.cycle3 FROM a JOIN active b USING(account_id) ORDER BY account_id''').df().rename(columns={'unified_label':'label'});assert df.label.notna().all() and df.account_id.is_unique
  df['role']=np.select([(df.sends>0)&(df.receives>0),df.sends>0,df.receives>0],['BOTH','SEND_ONLY','RECEIVE_ONLY'],default='SELF_ONLY');df['candidate_group']=np.select([df.fanin&df.cycle3,df.fanin,df.cycle3],['BOTH','FANIN_ONLY','CYCLE3_ONLY'],default='NEITHER');frames[mode]=df;den=int(df.label.sum())
  for dim,col in [('TOTAL',None),('ROLE','role'),('STRUCTURE','candidate_group')]:
   for k,z in [('ALL',df)] if col is None else df.groupby(col,sort=True):
    n=len(z);pos=int(z.label.sum());rows.append({'self_policy':mode,'dimension':dim,'category':k,'accounts':n,'positive':pos,'negative':n-pos,'unknown':0,'positive_rate':pos/n if n else None,'share_of_all_positives':pos/den if den else None})
 df=frames['INCLUDE_SELF'];assert len(df)==396218;df.to_parquet(O/'UNIFIED_ACCOUNT_LABELS_EVALUATOR_ONLY.parquet',index=False)
 stats=pd.DataFrame(rows);stats.to_csv(O/'COHORT_COVERAGE.csv',index=False)
 # Exact identity collision audit on account master; no native account-only identity assumption.
 master=pd.read_csv(AC,dtype=str,usecols=['Bank ID','Account Number','Entity ID']);master['bank']=master['Bank ID'].map(lambda x:x.lstrip('0') or '0');master['account_id']=master.bank+':'+master['Account Number'];assert not master.account_id.duplicated().any();collisions=master.groupby('Account Number').bank.nunique();collision_raw=int((collisions>1).sum());ident=df[['account_id']].merge(master[['account_id','Entity ID']],on='account_id',how='left',validate='one_to_one');assert ident['Entity ID'].notna().all()
 # Account + owner + direct-transaction connected components, a strong transductive grouping diagnostic.
 ids=df.account_id.to_numpy();mapping=pd.Series(np.arange(len(ids),dtype=np.int32),index=ids);edges=con.execute('SELECT DISTINCT source,target FROM t WHERE source<>target').df();si=mapping.loc[edges.source].to_numpy();di=mapping.loc[edges.target].to_numpy();owner=ident['Entity ID'].astype(str);codes,_=pd.factorize(owner);first=pd.DataFrame({'code':codes,'row':np.arange(len(ids),dtype=np.int32)}).groupby('code').row.transform('min').to_numpy(np.int32);ii=np.concatenate([si,np.arange(len(ids),dtype=np.int32)]);jj=np.concatenate([di,first]);matrix=coo_matrix((np.ones(len(ii),dtype=np.uint8),(ii,jj)),shape=(len(ids),len(ids))).tocsr();components,labels=connected_components(matrix,directed=False);df['strong_group']=labels;gs=df.groupby('strong_group').agg(accounts=('account_id','size'),positive=('label','sum'));gs['negative']=gs.accounts-gs.positive;largest=gs.loc[gs.accounts.idxmax()];df[['account_id','strong_group']].to_parquet(O/'STRONG_GROUPS_LABEL_FREE.parquet',index=False)
 inc=stats[(stats.self_policy=='INCLUDE_SELF')&(stats.dimension=='STRUCTURE')].set_index('category');total=int(df.label.sum());fan=int(inc.loc['FANIN_ONLY','positive']+inc.loc['BOTH','positive']);cy=int(inc.loc['CYCLE3_ONLY','positive']+inc.loc['BOTH','positive']);union=int(total-inc.loc['NEITHER','positive'])
 result={'scope':'frozen retrospective target window','transaction_rows':q[0],'transaction_label_unknown_or_invalid':q[2],'positive_transactions':q[3],'include_self':{'accounts':len(df),'positive':total},'exclude_self':{'accounts':len(frames['EXCLUDE_SELF']),'positive':int(frames['EXCLUDE_SELF'].label.sum())},'identity_raw_account_numbers_with_multiple_banks':collision_raw,'account_master_identity_missing':0,'existing_fanin_positive_coverage':fan/total,'existing_cycle3_positive_coverage':cy/total,'union_positive_coverage':union/total,'positive_outside_both':int(inc.loc['NEITHER','positive']),'strong_groups':int(components),'positive_bearing_groups':int((gs.positive>0).sum()),'negative_bearing_groups':int((gs.negative>0).sum()),'largest_group_accounts':int(largest.accounts),'largest_group_positive':int(largest.positive),'largest_group_negative':int(largest.negative),'component_edges_distinct':len(edges),'independence':'direct TX + same documented owner components; no claim indirect dependencies fully removed; separate temporal split still needed','maxrss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'seconds':round(time.monotonic()-start,2),'training':False,'api_calls':0}
 (O/'COHORT_SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
