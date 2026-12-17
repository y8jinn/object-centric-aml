"""Label-blind bounded feasibility for 24h temporal vs exact OC execution features."""
import json,time
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timedelta
from runpy import run_path
import duckdb,numpy as np,pandas as pd,psutil
R=Path(__file__).resolve().parents[1]; O=R/'outputs/amlworld_ocpm_boundary_feasibility_v1';SRC=R/'outputs/amlworld_account_event_ocel_v1/full';P=R/'outputs/amlworld_phase3_first_paired_v1';H=R/'outputs/amlworld_fanin_exact_ocpm_variants_v1';V=R/'outputs/amlworld_fanin_exact_ocpm_sensitivity_v1';E=R/'outputs/amlworld_e1_e3_development_pilot_v1'
MAX_EVENTS=350;MAX_CHECKS=50000;MAX_ACCOUNT_SECONDS=30;MAX_RUN_SECONDS=900;MEM_LIMIT='3GB';TSTART=1440;TEND=int((datetime(2022,9,18,16,19)-datetime(2022,9,1)).total_seconds()/60)
M=run_path(str(R/'src/exact_ocpm_structure.py'));m=type('Namespace',(),M);Track=run_path(str(R/'src/e1_e3.py'))['Track']
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n')
def sl(t,low,high):return int(np.searchsorted(t,low,'left')),int(np.searchsorted(t,high,'left'))
def neutral(g):
 for _,d in g.nodes(data=True):
  if d['family']=='T':d['color']='EVENT'
 return g
def main():
 assert not O.exists(),'output exists';O.mkdir();now=time.monotonic();proc=psutil.Process();master=R/'data/amlworld/HI-Small_accounts.csv';graph=SRC/'transaction_edges.parquet';oof=P/'fan_in_first_compare_v1/oof_predictions.parquet';fi=P/'fan_in_context_v1/fi_episode_tx_evidence.parquet';p3=P/'fan_in_model_views_v1/proposed.parquet';e1=E/'PROCESS_EVIDENCE.parquet'
 write(O/'PRESPECIFIED_POLICY.json',{'batch':'account ordinal','classification':'account-local exact','max_events':MAX_EVENTS,'max_nodes':2500,'checks':MAX_CHECKS,'account_seconds':MAX_ACCOUNT_SECONDS})
 stats=Counter()
 db=duckdb.connect();db.execute("SET threads=4");db.execute("SET memory_limit='3GB'");db.execute("SET temp_directory='scratch/ocpm_boundary_duckdb'")
 db.execute('''CREATE TEMP TABLE pool AS SELECT candidate_id,account_id,proposed_score,validation_fold,rn FROM (SELECT candidate_id,account_id,proposed_score,validation_fold,row_number() OVER (ORDER BY proposed_score DESC,account_id ASC) rn FROM read_parquet(?)) WHERE rn BETWEEN 2034 AND 4033''',[str(oof)]);assert db.execute('select count(*) from pool').fetchone()[0]==2000
 pool=db.execute('select * from pool order by rn').df();
 db.execute('''CREATE TEMP TABLE acc AS WITH x AS (SELECT CAST("Bank ID" AS BIGINT)::VARCHAR || ':' || "Account Number" acct,"Entity ID" entity FROM read_csv(?,all_varchar=true)) SELECT acct,entity,(row_number() OVER(ORDER BY acct)-1)::INT vid FROM x''',[str(master)])
 aa=db.execute('select acct,entity from acc order by vid').fetchnumpy();accounts=aa['acct'];owner=aa['entity'];size=len(accounts);assert size==518581
 db.execute('''CREATE TEMP TABLE edge AS SELECT e.txid::INT tx,date_diff('minute',TIMESTAMP '2022-09-01',e.minute)::INT t,s.vid s,d.vid d FROM read_parquet(?) e JOIN acc s ON e.source=s.acct JOIN acc d ON e.target=d.acct WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-18 16:19:00' AND e.source<>e.target''',[str(graph)])
 db.execute('CREATE TEMP TABLE foc AS SELECT a.vid,p.* FROM pool p JOIN acc a ON a.acct=p.account_id');assert db.execute('select count(*) from foc').fetchone()[0]==2000
 db.execute('CREATE TEMP TABLE anchor AS SELECT e.* FROM edge e JOIN foc f ON e.d=f.vid');
 def track(q):return Track(db.execute(q).fetchnumpy(),size)
 anchors=track('SELECT d v,t,tx,s peer FROM anchor ORDER BY v,t,tx');outs=track('SELECT s v,t,tx,d peer FROM edge JOIN foc f ON s=f.vid ORDER BY v,t,tx');ins=track('SELECT e.d v,e.t,e.tx,e.s peer FROM edge e JOIN (SELECT DISTINCT s FROM anchor) a ON e.d=a.s ORDER BY v,t,tx')
 chosen=db.execute('select vid,account_id,candidate_id,rn,validation_fold,proposed_score from foc order by rn').df();prep=time.monotonic()-now;print('PREPROCESSING_DONE',round(prep,2),'rss_mb',round(proc.memory_info().rss/1048576,1),flush=True)
 # Pilot from both sides of cutoff, then every remaining account in original rank order.
 rows=list(chosen.itertuples(index=False));sample=rows[:10]+rows[1000:1010];ids={x.vid for x in sample};order=sample+[x for x in rows if x.vid not in ids]
 dates=[(datetime(2022,9,1)+timedelta(minutes=x)).strftime('%Y-%m-%d %H:%M:%S') for x in range(TEND+1)];features=[];anchor_evidence=[];recurrence=[];transition_evidence=[];limits=[];sample_secs=[];start=time.monotonic()
 for idx,row in enumerate(order):
  began=time.monotonic();f=int(row.vid);ats,atx,send=anchors.get(f);ot,otx,op=outs.get(f);n=len(ats);assert n>0
  complete=bool(int(ats[0])-1440>=TSTART and int(ats[-1])+1440<TEND)
  # Direct-only temporal control; duplicate references collapse by physical outbound.
  left=np.searchsorted(ats,ot-1440,'left');right=np.searchsorted(ats,ot,'left');ref=right-left;out_eligible=int((ref>0).sum());out_shared=int((ref>1).sum())
  prev=[]; nxt=[];first=[];joint=[];eventsets=[];variant_names=[];parent=list(range(n));firstseen={};trans=set();local_buckets=defaultdict(list);cache={};unresolved=False;resource=False;execdata=[]
  def find(a):
   while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
   return a
  for i,(t,aid,sid) in enumerate(zip(ats,atx,send)):
   t=int(t);aid=int(aid);sid=int(sid);it,ix,ip=ins.get(sid);pl,pr=sl(it,t-1440,t);ol,orr=sl(ot,t+1,t+1441);fa,fb=sl(ats,t-1440,t+1441)
   okprior=[j for j in range(pl,pr) if int(ip[j])!=f];prior=bool(okprior);post=ol<orr;prev.append(prior);nxt.append(post);joint.append(prior and post)
   if post:first.append(int(ot[ol])-t)
   # Exact same selected execution events as the 350 ±24h rules.
   allp,allq=sl(it,t-1440,t+1);oo,oq=sl(ot,t,t+1441);events={};roles={}
   def add(tx,tt,s,d,role):
    tx=int(tx)
    if tx in events:return
    events[tx]={'txid':tx,'minute':dates[int(tt)],'source':accounts[int(s)],'target':accounts[int(d)]};roles[tx]=role
   add(aid,t,sid,f,'anchor')
   for j in range(allp,allq):add(ix[j],it[j],ip[j],sid,'sender_receipt')
   for j in range(fa,fb):add(atx[j],ats[j],send[j],f,'focal_other_receipt')
   for j in range(oo,oq):add(otx[j],ot[j],f,op[j],'focal_dispatch')
   members=sorted(events);eventsets.append(set(members));
   for tx in members:
    if tx in firstseen:parent[find(i)]=find(firstseen[tx])
    else:firstseen[tx]=i
   txprior=[int(ix[j]) for j in okprior];txout=[int(q) for q in otx[ol:orr]]
   if len(events)>MAX_EVENTS or time.monotonic()-began>MAX_ACCOUNT_SECONDS:
    unresolved=True;resource=True;variant_names.append(None);limits.append({'account_id':row.account_id,'anchor_txid':aid,'event_count':len(events),'reason':'GRAPH_EVENT_OR_ACCOUNT_TIME_CAP'});execdata.append((aid,t,events,roles,txprior,txout));continue
   # Account-role ordering is only between selected minutes; same-minute unordered.
   for actor in (accounts[f],accounts[sid]):
    timeline=defaultdict(list)
    for tx,x in events.items():
     if actor==x['source']:timeline[x['minute']].append((tx,'Send'))
     if actor==x['target']:timeline[x['minute']].append((tx,'Receive'))
    ordered=sorted(timeline)
    for a,b in zip(ordered,ordered[1:]):
     for u,ur in timeline[a]:
      for v,vr in timeline[b]:
       if u!=v:trans.add((actor,u,v,ur,vr))
   key=tuple(members);variant=cache.get(key)
   if not variant:
    owners={x:owner[int(np.searchsorted(accounts,x))] for d in events.values() for x in (d['source'],d['target'])}
    if any(not x or pd.isna(x) for x in owners.values()):unresolved=True;variant=None
    else:
     g=neutral(m.graph(events,roles,accounts[f],owners));h=m.prepare(g);unknown=False;variant=None
     # Representatives and identical-event caches are reset at each focal account.
     for name,rep in local_buckets[h]:
      equal,_=m.exact(g,rep,h,h,stats,max_checks=MAX_CHECKS,max_nodes=2500)
      if equal is True:variant=name;break
      if equal is None:unknown=True
     if variant is None and not unknown:
      variant=f'LOCAL_{sum(map(len,local_buckets.values()))+1}';local_buckets[h].append((variant,g))
     if unknown and variant is None:unresolved=True
    if variant:cache[key]=variant
   variant_names.append(variant);execdata.append((aid,t,events,roles,txprior,txout))
  groups=[find(i) for i in range(n)];group_count=len(set(groups));repeat_pairs=set();eligible_pairs=set()
  # Different union-find groups have disjoint eventsets by construction.
  # A valid cross-group pair exists exactly when their extrema are >2880 apart.
  bounds={};byvariant=defaultdict(list)
  for i,g in enumerate(groups):
   t=int(ats[i]);lo,hi=bounds.get(g,(t,t));bounds[g]=(min(lo,t),max(hi,t))
   if variant_names[i] is not None:byvariant[variant_names[i]].append(i)
  gs=sorted(bounds)
  for gi,g in enumerate(gs):
   for h in gs[gi+1:]:
    if max(bounds[g][1]-bounds[h][0],bounds[h][1]-bounds[g][0])>2880:eligible_pairs.add((g,h))
  matches=[]
  for variant,ix in byvariant.items():
   for pos,i in enumerate(ix):
    for j in ix[pos+1:]:
     if groups[i]==groups[j] or abs(int(ats[i])-int(ats[j]))<=2880:continue
     pair=tuple(sorted((groups[i],groups[j])));repeat_pairs.add(pair);matches.append((i,j,pair))
  for i,j,pair in sorted(matches):recurrence.append({'account_id':row.account_id,'anchor_a':int(atx[i]),'anchor_b':int(atx[j]),'group_a':int(groups[i]),'group_b':int(groups[j]),'variant_class':variant_names[i]})
  for i,(aid,t,events,roles,txprior,txout) in enumerate(execdata):anchor_evidence.append({'account_id':row.account_id,'anchor_txid':aid,'anchor_minute':dates[t],'overlap_group':int(groups[i]),'variant_class':variant_names[i],'physical_txids':sorted(events),'prior_txids':txprior,'outbound_txids':txout,'variant_unresolved':variant_names[i] is None})
  for a,u,v,ur,vr in sorted(trans):transition_evidence.append({'account_id':row.account_id,'object_account':a,'from_txid':u,'to_txid':v,'from_role':ur,'to_role':vr})
  # NULL means unknown or no comparison opportunity, never fabricated zero.
  valid=complete and not resource; p2valid=valid and not unresolved
  vals={'account_id':row.account_id,'candidate_id':row.candidate_id,'phase3_rank':int(row.rn),'validation_fold':int(row.validation_fold),'anchor_count':n,'boundary_complete':complete,'resource_limited':resource,'variant_unresolved':unresolved,'m2_24_prior_fraction':sum(prev)/n if complete else None,'m2_24_out_fraction':sum(nxt)/n if complete else None,'m2_24_unique_out_count':out_eligible if complete else None,'m2_24_shared_out_count':out_shared if complete else None,'m2_24_median_first_out_lag':float(np.median(first)) if complete and first else None,'p1_joint_role_fraction':sum(joint)/n if valid else None,'p1_overlap_group_count':group_count if valid else None,'p1_unique_selected_role_transitions':len(trans) if valid else None,'p1_selected_transition_type_count':len({(x[3],x[4]) for x in trans}) if valid else None,'p2_distinct_exact_variants':len(set(variant_names)) if p2valid else None,'p2_repeat_group_pairs':len(repeat_pairs) if p2valid else None,'p2_comparable_group_pairs':len(eligible_pairs) if p2valid else None,'p2_repeat_group_fraction':len(repeat_pairs)/len(eligible_pairs) if p2valid and eligible_pairs else None,'seconds':time.monotonic()-began,'rss_mb':proc.memory_info().rss/1048576}
  features.append(vals)
  if idx<20:sample_secs.append(vals['seconds'])
  if idx==19:
   projected=sum(sample_secs)/20*2000
   print('PILOT_20',json.dumps({'elapsed_s':sum(sample_secs),'projected_account_compute_s':projected,'partial_or_resource':sum(not x['boundary_complete'] or x['resource_limited'] or x['variant_unresolved'] for x in features)}),flush=True)
   if projected>MAX_RUN_SECONDS:print('STOP_SAMPLE_COST_EXCESS',flush=True);break
  if (idx+1)%100==0:print('PROGRESS',idx+1,'elapsed_s',round(time.monotonic()-start,1),'rss_mb',round(proc.memory_info().rss/1048576,1),flush=True)
  if time.monotonic()-start>MAX_RUN_SECONDS:print('STOP_TIME_CAP',flush=True);break
 df=pd.DataFrame(features);df.to_parquet(O/'FEATURES.parquet',index=False);pd.DataFrame(anchor_evidence).to_parquet(O/'ANCHOR_EXECUTION_WITNESSES.parquet',index=False);pd.DataFrame(transition_evidence).to_parquet(O/'ROLE_TRANSITION_WITNESSES.parquet',index=False);pd.DataFrame(recurrence).to_parquet(O/'RECURRENCE_WITNESSES.parquet',index=False);write(O/'RESOURCE_LIMITS.json',limits)
 summary={'planned':2000,'processed':len(df),'unprocessed':2000-len(df),'full_period_complete':int(df.boundary_complete.sum()),'partial':int((~df.boundary_complete).sum()),'resource_limited':int(df.resource_limited.sum()),'variant_unresolved_accounts':int(df.variant_unresolved.sum()),'m2_m3_feature_nulls':df[[x for x in df.columns if x.startswith(('m2_','p1_','p2_'))]].isna().sum().to_dict(),'anchors_processed':int(df.anchor_count.sum()),'exact_search_stats':dict(stats),'setup_seconds':prep,'pilot_account_seconds':sum(sample_secs),'account_compute_seconds':time.monotonic()-start,'account_seconds_quantiles':df.seconds.quantile([.5,.9,.99,1]).to_dict(),'rss_peak_measured_mb':float(df.rss_mb.max()),'projected_60663_account_seconds':float(df.seconds.mean()*60663),'projected_60663_note':'linear extrapolation only; 2000 cutoff sample not representative; excludes full setup, spikes and worst-case complexity','labels_accessed':False,'training':False,'api_calls':False,'account_scope':'all observed nonself inbounds, not just FI; M2 and M3 same 24h data; existing E1–E3 FI scope differs and must not be interpreted as isolated window effect'}
 write(O/'SUMMARY.json',summary);print('DONE',json.dumps(summary,ensure_ascii=False,default=str),flush=True)
if __name__=='__main__':main()
