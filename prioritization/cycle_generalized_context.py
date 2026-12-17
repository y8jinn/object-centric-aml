#!/usr/bin/env python3
"""Label-blind length-generalized AMLSim Context11, 2/3/5-hop."""
import bisect,collections,hashlib,json,time
from pathlib import Path
import duckdb,numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_cycle_documented_generalized_context_v1';P=R/'outputs/amlworld_cycle_documented_context_protocol_v1';G=R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet';ORG=pd.Timestamp('2022-09-01');TARGET=1440;END=pd.Timestamp('2022-09-18 16:19');WIN=1440
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def calc(route,hist,names):
 n=len(route);assert n in (2,3,5) and len(set(route))==n;pairs=[(route[i],route[(i+1)%n]) for i in range(n)]
 first_target=[]
 for p in pairs:
  steps,_=hist[p];ix=bisect.bisect_left(steps,TARGET);assert ix<len(steps);first_target.append(steps[ix])
 anchor=max(first_target);ages=[];prior=[];recency=[];steps_out=[];amounts=[];new=[];recent=[]
 for p in pairs:
  s,am=hist[p];first=s[0];latest=bisect.bisect_right(s,anchor)-1;assert latest>=0;chosen=s[latest];begin=bisect.bisect_left(s,chosen);ar=np.array(am[begin:latest+1],float);ar=ar[np.isfinite(ar)&(ar>0)]
  amounts.append(float(np.median(ar)) if len(ar) else np.nan);ages.append(anchor-first);prior.append(bisect.bisect_left(s,anchor-WIN));recency.append(anchor-chosen);steps_out.append(chosen);new.append(first>=anchor-WIN);recent.append(chosen>=anchor-WIN)
 ar=np.array(amounts);good=np.isfinite(ar).all() and (ar>0).all()
 vals=[sum(new)/n,float(np.median(prior)),float(np.median(ages)),float(np.median(recency)),float(ar.min()/ar.max()) if good else np.nan,float(ar.std()/ar.mean()) if good else np.nan,float(np.median(np.abs(np.log1p(ar)-np.roll(np.log1p(ar),-1)))) if good else np.nan,float(max(steps_out)-min(steps_out)),max(collections.Counter(steps_out).values())/n,sum(recent)/n,float(max(prior))]
 return dict(zip(names,vals)),anchor,steps_out
def main():
 assert not O.exists();t=time.monotonic();contract=P/'CONTRACT.json';assert sha(contract)==json.loads((P/'CONTRACT_SHA256.json').read_text())['CONTRACT.json']
 names=json.loads((R/'config/cycle_5hop_context_protocol_v1.json').read_text())['context_features'];assert len(names)==11
 routes=[]
 for folder in ['amlworld_shortcycles_target_candidates_v1','amlworld_cycle5_phase3_candidates_v1']:
  d=R/'outputs'/folder
  for fn,h in json.loads((d/'SHA256.json').read_text()).items():assert sha(d/fn)==h
  f=pd.read_parquet(d/'ROUTES.parquet');routes += [(x.route_id,tuple(x.route)) for x in f.itertuples()]
 pairs=sorted({(route[i],route[(i+1)%len(route)]) for _,route in routes for i in range(len(route))});p=pd.DataFrame(pairs,columns=['source','target']);db=duckdb.connect();db.execute('SET threads=2');db.register('p',p)
 raw=db.execute("""SELECT t.source,t.target,t.minute,t.amount_relative_log1p,t.txid FROM read_parquet(?) t JOIN p USING(source,target) WHERE t.minute>=TIMESTAMP '2022-09-01' AND t.minute<TIMESTAMP '2022-09-18 16:19' ORDER BY t.source,t.target,t.minute,t.txid""",[str(G)]).df();assert raw.txid.is_unique;raw['amount']=np.expm1(raw.amount_relative_log1p.to_numpy(float));assert np.isfinite(raw.amount).all();raw['step']=((raw.minute-ORG).dt.total_seconds()/60).astype(int)
 hist={}
 for (s,d),z in raw.groupby(['source','target'],sort=False):hist[(s,d)]=(z.step.tolist(),z.amount.tolist())
 by=collections.defaultdict(list);feature_rows=[];witness=[]
 for rid,route in routes:
  val,anchor,st=calc(route,hist,names);feature_rows.append({'route_id':rid,'hop':len(route),'anchor':str(ORG+pd.Timedelta(minutes=anchor)),**val})
  for a in route:by[(len(route),a)].append(val)
  for i in range(len(route)):witness.append({'route_id':rid,'hop':len(route),'edge_index':i,'source':route[i],'target':route[(i+1)%len(route)],'anchor_step':anchor,'representative_step':st[i]})
 features=[]
 for (h,a),vals in sorted(by.items()):
  row={'hop':h,'account_id':a}
  for name in names:
   x=np.array([z[name] for z in vals],float);x=x[np.isfinite(x)];row[name]=float(np.mean(x) if name.endswith('_mean') else np.median(x)) if len(x) else None
  features.append(row)
 f=pd.DataFrame(features);reused=pd.read_parquet(R/'outputs/amlworld_cycle5_minute_context11_v1/CONTEXT11.parquet');test=f[f.hop==5].merge(reused,on='account_id',validate='one_to_one',suffixes=('_new','_old'));assert len(test)==48
 assert np.allclose(test[[n+'_new' for n in names]].to_numpy(),test[[n+'_old' for n in names]].to_numpy(),equal_nan=True,rtol=1e-11,atol=1e-11)
 assert all(x['representative_step']<=x['anchor_step'] for x in witness)
 # Same-minute row permutation leaves the mathematical per-minute median invariant.
 for rid,route in routes[:30]:
  for i in range(len(route)):
   s,am=hist[(route[i],route[(i+1)%len(route)])];assert all(s[j]<=s[j+1] for j in range(len(s)-1))
 O.mkdir(mode=0o700);f.to_parquet(O/'CONTEXT.parquet',index=False);pd.DataFrame(feature_rows).to_parquet(O/'ROUTE_FEATURES.parquet',index=False);pd.DataFrame(witness).to_parquet(O/'ROUTE_WITNESSES.parquet',index=False)
 summary={'label_blind':True,'routes':len(routes),'accounts_by_hop':{str(h):int((f.hop==h).sum()) for h in (2,3,5)},'no_later_representatives':True,'fivehop_matches_frozen_11':True,'missing_values_by_hop':{str(h):int(f.loc[f.hop==h,names].isna().sum().sum()) for h in (2,3,5)},'anchor':'target first occurrence; history from Sep1','time_window_minutes':1440,'amount':'relative within currency, not FX','same_minute':'median, no forced order','seconds':round(time.monotonic()-t,2),'api_calls':0}
 (O/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');(O/'INPUT_SHA256.json').write_text(json.dumps({'protocol':sha(contract),'runner':sha(Path(__file__)),'graph':sha(G)},indent=2)+'\n');(O/'SHA256.json').write_text(json.dumps({x.name:sha(x) for x in sorted(O.iterdir()) if x.is_file()},indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
