#!/usr/bin/env python3
"""Freeze owner/account/overlapping-route groups and one 5-fold Fan-in CV plan."""
from __future__ import annotations
import collections
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/amlworld_phase3_first_paired_v1'
ACCOUNTS=ROOT/'data/amlworld/HI-Small_accounts.csv'
SEED=20260807

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class DSU:
    def __init__(self,items):self.p={x:x for x in items}
    def find(self,x):
        while self.p[x]!=x:
            self.p[x]=self.p[self.p[x]]
            x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.p[max(a,b)]=min(a,b)

def main():
    candidates=pd.read_parquet(OUT/'candidates.parquet')
    truth=pd.read_parquet(OUT/'candidate_truth.parquet')
    routes=pd.read_parquet(OUT/'cycle_incident_routes.parquet')
    manifest=json.loads((OUT/'manifest.json').read_text())
    if digest(OUT/'candidates.parquet')!=manifest['candidate_file_sha256']:
        raise ValueError('Frozen candidate file changed')
    if (OUT/'split_assignment.parquet').exists():
        raise FileExistsError('Split already frozen')
    accounts=pd.read_csv(ACCOUNTS,dtype=str)
    accounts['account_id']=accounts['Bank ID'].map(lambda x:x.lstrip('0') or '0')+':'+accounts['Account Number']
    owners=accounts.set_index('account_id')['Entity ID']
    joined=candidates[['candidate_id','account_id','typology']].merge(truth,on='candidate_id',validate='one_to_one')
    if len(joined)!=len(candidates) or joined.label.isna().any():
        raise ValueError('Truth coverage incomplete')
    if joined.account_id.map(owners).isna().any():
        raise ValueError('Missing owner entity')
    nodes=sorted(joined.account_id.unique())
    dsu=DSU(nodes)
    by_owner=collections.defaultdict(list)
    for account in nodes:by_owner[owners[account]].append(account)
    for group in by_owner.values():
        for account in group[1:]:dsu.union(group[0],account)
    for _,group in routes.groupby('route_id'):
        members=group.account_id.tolist()
        for account in members[1:]:dsu.union(members[0],account)
    joined['owner_entity_id']=joined.account_id.map(owners)
    joined['group_id']=joined.account_id.map(dsu.find)
    fold=pd.Series(pd.array([pd.NA]*len(joined),dtype='Int64'),index=joined.index)
    fan=joined.loc[joined.typology.eq('fan_in')].copy()
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    stats=[]
    for n,(train_idx,valid_idx) in enumerate(cv.split(fan,fan.label,fan.group_id),1):
        train,valid=fan.iloc[train_idx],fan.iloc[valid_idx]
        if set(train.group_id)&set(valid.group_id):
            raise ValueError('Owner/route group leakage')
        for role,frame in [('train',train),('validation',valid)]:
            counts=frame.label.value_counts()
            stats.append({'typology':'fan_in','fold':n,'role':role,'rows':len(frame),
                          'positive':int(counts.get(1,0)),'negative':int(counts.get(0,0)),
                          'groups':frame.group_id.nunique()})
            if min(counts.get(1,0),counts.get(0,0))==0:
                raise ValueError(f'Invalid Fan-in {n} {role} class balance')
        fold.loc[valid.index]=n
    if fold.loc[fan.index].isna().any() or fold.loc[fan.index].duplicated().all():
        raise ValueError('Incomplete Fan-in fold assignment')
    cycle=joined.loc[joined.typology.eq('cycle_5hop')]
    group_classes=cycle.groupby('group_id').label.max()
    positive_groups=int(group_classes.sum())
    negative_groups=int((group_classes==0).sum())
    # A valid paired CV needs both classes in every validation fold.
    cycle_max_folds=min(positive_groups,negative_groups)
    cycle_status=('blocked_insufficient_independent_negative_groups' if cycle_max_folds<2
                  else 'eligible_for_group_cv')
    result=joined[['candidate_id','account_id','typology','owner_entity_id','group_id']].copy()
    result['validation_fold']=fold
    result.to_parquet(OUT/'split_assignment.parquet',index=False)
    pd.DataFrame(stats).to_csv(OUT/'fan_in_fold_counts.csv',index=False)
    report={'status':'fan_in_5fold_frozen_cycle_split_blocked' if cycle_max_folds<2 else 'group_splits_frozen',
            'seed':SEED,'folds_requested':5,'group_rule':'Candidates linked by identical account, common owner Entity ID, or any shared/incident 5-hop route are one indivisible connected group; owner/route links are transitive.',
            'fan_in':{'rows':len(fan),'groups':fan.group_id.nunique(),'folds':5,'fold_counts_file':'fan_in_fold_counts.csv'},
            'cycle_5hop':{'rows':len(cycle),'groups':cycle.group_id.nunique(),
                          'positive_groups':positive_groups,'negative_groups':negative_groups,
                          'maximum_folds_with_both_classes':cycle_max_folds,'status':cycle_status},
            'candidate_file_sha256':manifest['candidate_file_sha256'],
            'truth_file_sha256':digest(OUT/'candidate_truth.parquet'),
            'split_file_sha256':digest(OUT/'split_assignment.parquet'),
            'no_model_training':True}
    (OUT/'split_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
