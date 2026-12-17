#!/usr/bin/env python3
"""Fix LI same-entity/type-group splits and report target feasibility."""
import hashlib,json
from pathlib import Path
import duckdb,numpy as np,pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
R=Path(__file__).resolve().parents[1];O=R/'outputs/amlworld_li_small_validation_v1';G=O/'02_ocel_graph/transaction_edges.parquet';AC=R/'data/amlworld/LI-Small_accounts.csv';OUT=O/'08_splits';SEED=20260807
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def component(n,ij):
 a=np.concatenate([x[0] for x in ij]);b=np.concatenate([x[1] for x in ij]);return connected_components(coo_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(n,n)).tocsr(),directed=False)[1]
def grouping_edges(series,indices):
 v=pd.Series(series).reset_index(drop=True);sel=v.notna().to_numpy();first=pd.DataFrame({'v':v[sel].to_numpy(),'i':indices[sel]}).groupby('v',sort=False).i.transform('min').to_numpy(np.int32);return indices[sel],first
def main():
 assert not OUT.exists();OUT.mkdir();c=pd.read_parquet(O/'06_cohort/COHORT_LABEL_FREE.parquet').sort_values('account_id').reset_index(drop=True);truth=pd.read_parquet(O/'07_truth_v2/ACCOUNT_LABELS_EVALUATOR_ONLY.parquet');assert c.account_id.is_unique and truth.account_id.is_unique;c=c.merge(truth,on='account_id',validate='one_to_one');own=pd.read_csv(AC,dtype=str,usecols=['Bank ID','Account Number','Entity ID']);own['account_id']=own['Bank ID'].map(lambda x:x.lstrip('0') or '0')+':'+own['Account Number'];assert own.account_id.is_unique;c=c.merge(own[['account_id','Entity ID']],on='account_id',how='left',validate='one_to_one');c['owner']=c['Entity ID'].fillna('');c.loc[c.owner.str.strip().eq(''),'owner']='__MISSING__'+c.account_id
 # Reproduce Cycle strong group: route membership + documented owner + direct candidate-to-candidate TX.
 cy=c[c.cycle3].copy().reset_index(drop=True);n=len(cy);ids=pd.Index(cy.account_id);ix=np.arange(n,dtype=np.int32);edges=[grouping_edges(cy.owner,ix)];routes=pd.read_parquet(O/'05_shortcycles/ROUTES.parquet');mem=pd.read_parquet(O/'05_shortcycles/MEMBERS.parquet');mem=mem[mem.route_id.isin(set(routes.loc[routes.hop.eq(3),'route_id']))];mem['i']=ids.get_indexer(mem.account_id);assert (mem.i>=0).all();first=mem.groupby('route_id').i.transform('min');edges.append((mem.i.to_numpy(np.int32),first.to_numpy(np.int32)));db=duckdb.connect();db.execute('SET threads=2');db.register('cy',cy[['account_id']]);direct=db.execute('''SELECT DISTINCT e.source,e.target FROM read_parquet(?) e JOIN cy a ON e.source=a.account_id JOIN cy b ON e.target=b.account_id WHERE e.minute>=TIMESTAMP '2022-09-02' AND e.minute<TIMESTAMP '2022-09-17 15:29' ''',[str(G)]).df();edges.append((ids.get_indexer(direct.source).astype(np.int32),ids.get_indexer(direct.target).astype(np.int32)));cy['cygroup']=component(n,edges);assert not cy.account_id.duplicated().any();c=c.merge(cy[['account_id','cygroup']],on='account_id',how='left',validate='one_to_one')
 # Overall union of documented owner, Fan-in's owner groups, and Cycle strong group.
 ix=np.arange(len(c),dtype=np.int32);grp=component(len(c),[grouping_edges(c.owner,ix),grouping_edges(c.cygroup,ix)]);c['overall_group']=grp
 specs=[('OVERALL','label',np.ones(len(c),bool),'overall_group',5),('FANIN_PATTERN','fanin_center',c.fanin.to_numpy(),'owner',5),('CYCLE_PATTERN','cycle_pattern',c.cycle3.to_numpy(),'cygroup',4)];out=[];summ={}
 for name,ycol,mask,gcol,k in specs:
  z=c.loc[mask,['account_id',ycol,gcol]].copy();unknown=int(z[ycol].isna().sum());z=z[z[ycol].notna()].sort_values('account_id').reset_index(drop=True);z['label']=z[ycol].astype(int);groups=z[gcol].astype(str).to_numpy();yy=z.label.to_numpy();counts=z.groupby(gcol).label.agg(['size','sum']);feas=[];fold=np.zeros(len(z),np.int8)
  if counts['sum'].gt(0).sum()>=k and (counts['size']-counts['sum']).gt(0).sum()>=k:
   for i,(tr,va) in enumerate(StratifiedGroupKFold(k,shuffle=True,random_state=SEED).split(np.zeros(len(z)),yy,groups),1):
    assert not set(groups[tr])&set(groups[va]);fold[va]=i;feas.append({'fold':i,'train_n':len(tr),'train_positive':int(yy[tr].sum()),'valid_n':len(va),'valid_positive':int(yy[va].sum()),'valid_negative':int(len(va)-yy[va].sum())})
  valid=bool(len(feas)==k and all(min(x['train_positive'],x['train_n']-x['train_positive'],x['valid_positive'],x['valid_negative'])>0 for x in feas));z['group_id']=groups;z['fold']=fold;z['task']=name;out.append(z[['task','account_id','label','group_id','fold']]);summ[name]={'eligible':len(z),'unknown':unknown,'positive':int(yy.sum()),'negative':int(len(yy)-yy.sum()),'groups':len(counts),'positive_bearing_groups':int(counts['sum'].gt(0).sum()),'largest_positive_group':int(counts['sum'].max()) if len(counts) else 0,'largest_group':int(counts['size'].max()) if len(counts) else 0,'folds':k,'seed':SEED,'feasible':valid,'fold_counts':feas,'reason':None if valid else 'Insufficient positive/negative groups or class missing in fixed original-fold policy; no reseeding'}
 pd.concat(out).to_parquet(OUT/'SPLITS.parquet',index=False);(OUT/'SUMMARY.json').write_text(json.dumps(summ,indent=2,ensure_ascii=False)+'\n');(OUT/'SHA256.json').write_text(json.dumps({p.name:sha(p) for p in OUT.iterdir() if p.is_file()},indent=2)+'\n');print(json.dumps(summ,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
