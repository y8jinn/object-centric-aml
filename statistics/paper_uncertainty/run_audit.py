#!/usr/bin/env python3
"""Post-hoc fixed-OOF paired cluster bootstrap and paired investigation audit; no fitting/API."""
import collections,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
OO=R/'outputs/amlworld_typology_target_supervised_v1/OOF_ALL_TARGETS.parquet'
L=R/'outputs/amlworld_hismall_claude_crossllm_preflight_v1/CROSSLLM_LINKED_REVIEWS.json'
CYC=R/'outputs/amlworld_cycle12_four_strata_aggregate_v1/PAIRED_REVIEWS.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for p,m,key in [(OO,OO.parent/'OUTPUT_SHA256.json','OOF_ALL_TARGETS.parquet'),(L,L.parent/'FINAL_SHA256.json','CROSSLLM_LINKED_REVIEWS.json'),(CYC,CYC.parent/'SHA256.json','PAIRED_REVIEWS.json')]:
 assert sha(p)==json.loads(m.read_text())[key],str(p)
df=pd.read_parquet(OO);targets=[('FANIN_CANDIDATES_PATTERN_CENTER','Fan-in',3033,60659,31),('CYCLE_CANDIDATES_PATTERN','Cycle',28,565,40)]
wide=[]
for target,name,k,n,pos in targets:
 z=df[df.target==target];assert set(z.model)=={'G','G_A','G_A_P'} and not z.duplicated(['account_id','model']).any()
 ids=['account_id','group_id','fold','label'];assert (z.groupby('account_id')[['group_id','fold','label']].nunique()==1).all().all()
 w=z.pivot(index=ids,columns='model',values='score').reset_index();w.columns.name=None;assert len(w)==n and w.label.sum()==pos and w[['G','G_A','G_A_P']].notna().all().all()
 assert w.groupby('group_id').fold.nunique().max()==1
 w.insert(0,'target',target);w['K']=k;wide.append(w)
w=pd.concat(wide,ignore_index=True);w.to_parquet(O/'ACCOUNT_PAIRED_OOF.parquet',index=False);w.to_csv(O/'ACCOUNT_PAIRED_OOF.csv',index=False)
linked=json.loads(L.read_text());cy=json.loads(CYC.read_text());groups={r['case_id']:r['strong_group'] for r in cy};assert len(groups)==28
cases=[]; opp=[]
for typ,n in [('fanin',48),('cycle',28)]:
 x=[r for r in linked if r['type']==typ and r['arm'] in ('B','C') and r['model']=='GPT-5.2'];by=collections.defaultdict(dict)
 for r in x:assert r['arm'] not in by[r['case']];by[r['case']][r['arm']]=r
 assert len(by)==n and all(set(v)=={'B','C'} for v in by.values())
 for cid,z in sorted(by.items()):
  br,cr=z['B'],z['C'];ba={q['claim_id']:q['status'] for q in br['retention']};ca={q['claim_id']:q['status'] for q in cr['retention']};assert len(ba)==len(br['retention']) and len(ca)==len(cr['retention'])
  bm={a:v for a,v in ba.items() if v in ('RETAINED','OMITTED')};cm={a:v for a,v in ca.items() if v in ('RETAINED','OMITTED')};assert set(bm)==set(cm),(cid,bm,cm)
  for key in sorted(set(ba)|set(ca)):opp.append({'type':typ,'case_id':cid,'opportunity_id':key,'B_status':ba.get(key,'MISSING'),'C_status':ca.get(key,'MISSING'),'paired_evaluable':key in bm})
  cases.append({'type':typ,'case_id':cid,'strong_group':groups.get(cid),'B_materiality':br['statuses']['materiality'],'C_materiality':cr['statuses']['materiality'],'B_unsupported_suspicion':br['statuses']['unsupported_suspicion'],'C_unsupported_suspicion':cr['statuses']['unsupported_suspicion'],'B_evaluable_opportunities':len(bm),'C_evaluable_opportunities':len(cm),'B_retained':sum(v=='RETAINED' for v in bm.values()),'C_retained':sum(v=='RETAINED' for v in cm.values())})
case=pd.DataFrame(cases);case.to_csv(O/'CASE_PAIRED_REVIEWS.csv',index=False);pd.DataFrame(opp).to_csv(O/'CASE_OPPORTUNITY_STATUSES.csv',index=False)
f=case[case.type=='fanin'];assert len(f)==48 and sum(f.B_materiality.isin(['M1','M2']))==27 and sum(f.C_materiality.isin(['M1','M2']))==7
c=case[case.type=='cycle'];assert len(c)==28 and c.B_evaluable_opportunities.sum()==c.C_evaluable_opportunities.sum()==176 and c.B_retained.sum()==135 and c.C_retained.sum()==166 and c.strong_group.nunique()==25
be=f.B_materiality.isin(['M1','M2']).to_numpy();ce=f.C_materiality.isin(['M1','M2']).to_numpy();bo=int((be&~ce).sum());co=int((~be&ce).sum());assert (bo,co)==(23,3)
mc={'B_only_error':bo,'C_only_error':co,'both_error':int((be&ce).sum()),'neither_error':int((~be&~ce).sum()),'pairs':48,'exact_two_sided_p':float(binomtest(min(bo,co),bo+co,.5).pvalue),'assumption':'independent paired observations; known case overlap violates guaranteed independence','reviewer':'GPT-6.1 Sol automated post-hoc; Variant information uneven'}

def prep(z,score):
 ids=z.account_id.to_numpy(str);s=z[score].to_numpy(float);y=z.label.to_numpy(int);order=np.lexsort((ids,-s));ss=s[order];bound=np.r_[0,1+np.flatnonzero(ss[1:]!=ss[:-1])];return order,bound,y[order]
def metrics(pre,wgt,k,kprop=None):
 order,bound,y=pre;ww=wgt[order];end=np.cumsum(np.add.reduceat(ww,bound));pos=np.cumsum(np.add.reduceat(ww*y,bound));dy=np.diff(np.r_[0,pos]);precision=np.divide(pos,end,out=np.zeros_like(pos,dtype=float),where=end>0);ap=float(np.sum(precision*dy)/pos[-1])
 before=np.cumsum(ww)-ww;top=float(np.sum(y*np.maximum(0,np.minimum(ww,k-before))))
 if kprop is None:return ap,top
 topprop=float(np.sum(y*np.maximum(0,np.minimum(ww,kprop-before))));return ap,top,topprop
seed=20261205;reps=10000;rg=np.random.default_rng(seed); summaries={};samples=[]
for target,name,k,n,pos in targets:
 z=w[w.target==target].sort_values('account_id').reset_index(drop=True);y=z.label.to_numpy(int);_,gidx=np.unique(z.group_id.to_numpy(str),return_inverse=True);ng=int(gidx.max()+1);pa=prep(z,'G_A');pp=prep(z,'G_A_P');ones=np.ones(n,dtype=int)
 a,at=metrics(pa,ones,k);p,pt=metrics(pp,ones,k);assert abs(a-average_precision_score(y,z.G_A))<1e-12 and abs(p-average_precision_score(y,z.G_A_P))<1e-12
 assert (name!='Fan-in' or (round(a,6),round(p,6),at,pt)==(.444494,.455101,28,29)) and (name!='Cycle' or (round(a,6),round(p,6),at,pt)==(.829630,.838659,23,24))
 vals=[];validzero=invalidK=0;frac=k/n
 for j in range(reps):
  mult=np.bincount(rg.integers(0,ng,ng),minlength=ng);weights=mult[gidx];tot=int(weights.sum());npositive=int(np.dot(weights,y))
  if npositive==0:validzero+=1;continue
  if tot<k:invalidK+=1;continue
  kprop=max(1,min(tot,int(np.floor(frac*tot+.5))));ma,ta,tpa=metrics(pa,weights,k,kprop);mp,tp,tpp=metrics(pp,weights,k,kprop)
  vals.append((j,mp-ma,tp-ta,tpp-tpa,tot,npositive,kprop))
 v=np.asarray(vals,float);summaries[name]={'n':n,'positive_accounts':pos,'groups':ng,'positive_groups':int(z.loc[z.label.eq(1),'group_id'].nunique()),'K_original':k,'fixed_oof_AP_context':a,'fixed_oof_AP_process':p,'observed_delta_AP':p-a,'observed_positive_at_K_context':int(at),'observed_positive_at_K_process':int(pt),'observed_delta_positive_at_K':int(pt-at),'bootstrap_replicates':reps,'valid':len(v),'invalid_no_positive':validzero,'invalid_N_lt_K':invalidK,'delta_AP_percentile95':np.quantile(v[:,1],[.025,.975]).tolist(),'delta_top_positive_fixed_K_percentile95':np.quantile(v[:,2],[.025,.975]).tolist(),'delta_top_positive_rescaled_K_percentile95':np.quantile(v[:,3],[.025,.975]).tolist(),'resampled_row_count_range':[int(v[:,4].min()),int(v[:,4].max())]}
 samples.extend({'target':name,'replicate':int(q[0]),'delta_AP':q[1],'delta_top_positives_fixed_K':int(q[2]),'delta_top_positives_rescaled_K':int(q[3]),'sample_accounts':int(q[4]),'sample_positives':int(q[5]),'rescaled_K':int(q[6])} for q in vals)
 print(name, json.dumps(summaries[name]),flush=True)
pd.DataFrame(samples).to_csv(O/'GROUP_BOOTSTRAP_REPLICATES.csv.gz',index=False,compression='gzip')
def ret_boot(g,cluster_col):
 cats,ix=np.unique(g[cluster_col].to_numpy(str),return_inverse=True);n=len(cats);a=g.B_retained.to_numpy(int);b=g.C_retained.to_numpy(int);d=g.B_evaluable_opportunities.to_numpy(int);ds=[];none=0
 for j in range(reps):
  weights=np.bincount(rg.integers(0,n,n),minlength=n)[ix];den=int(np.dot(weights,d))
  if den==0:none+=1;continue
  ds.append(float(np.dot(weights,b-a)/den))
 return {'cluster_count':n,'replicates':reps,'invalid_no_opportunities':none,'valid':len(ds),'delta_retention_rate_percentile95':np.quantile(ds,[.025,.975]).tolist()}
c=c.copy();c['case_cluster']=c.case_id;ret={'B_retained':135,'C_retained':166,'opportunities_each':176,'observed_delta':31/176,'case_cluster':ret_boot(c,'case_cluster'),'strong_group_sensitivity':ret_boot(c,'strong_group')}
res={'status':'POSTHOC_DEVELOPMENT_FIXED_OOF_NOT_INDEPENDENT','seed':seed,'bootstrap':'paired cluster resampling with replacement, fixed OOF scores; unstratified groups; percentile 2.5–97.5; does not refit models; invalid no-positive replicates excluded and counted','top_K':'fixed original absolute K primary; sensitivity K*=round(K/N × resampled N), same K for both arms','data_dependency':'sampling unit is existing group; cross-group network and prior selection remain','performance':summaries,'fanin_mcnemar':mc,'cycle_retention':ret,'no_retraining':True,'no_api':True,'source_sha256':{str(p.relative_to(R)):sha(p) for p in (OO,L,CYC)}}
(O/'STATISTICS.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n');print('DONE',flush=True)
