#!/usr/bin/env python3
"""Apply the frozen length-generalized Cycle Context calculation to LI 3-hop."""
import collections,hashlib,json,runpy,time
from pathlib import Path
import duckdb,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';G=O/'02_ocel_graph/transaction_edges.parquet';OUT=O/'11_cycle_context'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not OUT.exists();start=time.monotonic();src=R/'src/cycle_generalized_context.py';calc=runpy.run_path(str(src))['calc'];names=json.loads((R/'config/cycle_5hop_context_protocol_v1.json').read_text())['context_features'];assert len(names)==11;rt=pd.read_parquet(O/'05_shortcycles/ROUTES.parquet');routes=[(x.route_id,tuple(x.route)) for x in rt[rt.hop.eq(3)].itertuples()];pairs=sorted({(r[i],r[(i+1)%len(r)]) for _,r in routes for i in range(len(r))});db=duckdb.connect();db.execute('SET threads=2');db.register('p',pd.DataFrame(pairs,columns=['source','target']));raw=db.execute("""SELECT t.source,t.target,t.minute,t.amount_relative_log1p,t.txid FROM read_parquet(?) t JOIN p USING(source,target) WHERE t.minute>=TIMESTAMP '2022-09-01' AND t.minute<TIMESTAMP '2022-09-17 15:29' ORDER BY t.source,t.target,t.minute,t.txid""",[str(G)]).df();assert raw.txid.is_unique;raw['amount']=np.expm1(raw.amount_relative_log1p.to_numpy(float));assert np.isfinite(raw.amount).all();raw['step']=((raw.minute-pd.Timestamp('2022-09-01')).dt.total_seconds()/60).astype(int);hist={}
 for (s,d),z in raw.groupby(['source','target'],sort=False):hist[(s,d)]=(z.step.tolist(),z.amount.tolist())
 by=collections.defaultdict(list);rows=[];wit=[]
 for rid,route in routes:
  val,anchor,st=calc(route,hist,names);rows.append({'route_id':rid,'hop':3,'anchor':str(pd.Timestamp('2022-09-01')+pd.Timedelta(minutes=anchor)),**val})
  for a in route:by[a].append(val)
  for i in range(len(route)):wit.append({'route_id':rid,'hop':3,'edge_index':i,'source':route[i],'target':route[(i+1)%3],'anchor_step':anchor,'representative_step':st[i]})
 features=[]
 for a,vals in sorted(by.items()):
  r={'hop':3,'account_id':a}
  for name in names:
   x=np.array([z[name] for z in vals],float);x=x[np.isfinite(x)];r[name]=float(np.mean(x) if name.endswith('_mean') else np.median(x)) if len(x) else None
  features.append(r)
 f=pd.DataFrame(features);co=pd.read_parquet(O/'06_cohort/COHORT_LABEL_FREE.parquet');assert set(f.account_id)==set(co.loc[co.cycle3,'account_id']) and f.account_id.is_unique;assert all(x['representative_step']<=x['anchor_step'] for x in wit);OUT.mkdir(mode=0o700);f.to_parquet(OUT/'CONTEXT.parquet',index=False);pd.DataFrame(rows).to_parquet(OUT/'ROUTE_FEATURES.parquet',index=False);pd.DataFrame(wit).to_parquet(OUT/'ROUTE_WITNESSES.parquet',index=False);summ={'accounts':len(f),'routes':len(routes),'feature_count':len(names),'frozen_calc_function_from':str(src.relative_to(R)),'source_sha256':sha(src),'graph_sha256':sha(G),'label_blind':True,'window_minutes':1440,'li_currency_median':'first LI day','seconds':round(time.monotonic()-start,2)};(OUT/'SUMMARY.json').write_text(json.dumps(summ,indent=2)+'\n');(OUT/'SHA256.json').write_text(json.dumps({x.name:sha(x) for x in OUT.iterdir() if x.is_file()},indent=2)+'\n');print(json.dumps(summ,indent=2))
if __name__=='__main__':main()
