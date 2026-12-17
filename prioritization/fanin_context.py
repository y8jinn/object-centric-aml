#!/usr/bin/env python3
"""Build the final ten Fan-in Context columns for frozen AMLworld candidates.

Only the AMLworld adapter is new. The Stage050/073 feature meanings, episode
priorities and OCP aggregation formulas are retained, with whole-minute bundles.
No truth or Pattern file is read. Output includes every frozen Fan-in candidate.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/amlworld_phase3_first_paired_v1'
GRAPH=ROOT/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'
POLICY=ROOT/'config/amlworld_fanin_context_policy_v1.json'
CURRENCY=ROOT/'config/amlworld_phase3_currency_policy_v1.json'
FANIN_NAMES=json.loads((ROOT/'config/context_names.json').read_text())['representations']['fan_in_added']
ORIGIN=pd.Timestamp('2022-09-01 00:00:00')
START=pd.Timestamp('2022-09-02 00:00:00')
END=pd.Timestamp('2022-09-18 16:19:00')
WINDOWS=(360,720,1440)
POST=720

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def whole_minute_groups(steps):
    change=np.r_[0, np.flatnonzero(steps[1:]!=steps[:-1])+1, len(steps)]
    return [(int(change[i]),int(change[i+1]),int(steps[change[i]])) for i in range(len(change)-1)]

def select_050(steps,senders,tie_amount,windows=WINDOWS):
    """Stage050 start-anchored episode, evaluating complete minute bundles."""
    groups=whole_minute_groups(steps)
    best=None
    for width in windows:
        counter=collections.Counter();total=0.0;right=0
        for left,(lb,le,start) in enumerate(groups):
            while right<len(groups) and groups[right][2]<=start+width:
                rb,re,_=groups[right]
                for j in range(rb,re):counter[senders[j]]+=1
                total+=float(np.sum(tie_amount[rb:re]))
                right+=1
            rr=groups[right-1][1]
            end=groups[right-1][2]
            key=(len(counter),rr-lb,float(total),-(end-start),-start,-width)
            if best is None or key>best['key']:
                best={'key':key,'left':lb,'right':rr,'start':start,'end':end,
                      'window':width,'senders':set(senders[lb:rr])}
            for j in range(lb,le):
                counter[senders[j]]-=1
                if counter[senders[j]]==0:del counter[senders[j]]
            total-=float(np.sum(tie_amount[lb:le]))
    return best

def select_073(steps,senders,tie_amount,windows=WINDOWS):
    """Stage073 end-anchored episode, evaluating complete minute bundles."""
    groups=whole_minute_groups(steps)
    best=None
    for width in windows:
        counter=collections.Counter();total=0.0;left=0
        for right,(rb,re,end) in enumerate(groups):
            for j in range(rb,re):counter[senders[j]]+=1
            total+=float(np.sum(tie_amount[rb:re]))
            while left<=right and end-groups[left][2]>width:
                lb,le,_=groups[left]
                for j in range(lb,le):
                    counter[senders[j]]-=1
                    if counter[senders[j]]==0:del counter[senders[j]]
                total-=float(np.sum(tie_amount[lb:le]))
                left+=1
            if len(counter)<3:continue
            lb=groups[left][0];start=groups[left][2]
            score=(len(counter),re-lb,float(total),-(end-start))
            if best is None or score>best['score']:
                best={'score':score,'left':lb,'right':re,'start':start,'end':end,
                      'window':width,'senders':set(senders[lb:re]),
                      'tx_count':re-lb,'amount':float(total)}
    return best

def median(values):
    return float(np.median(values)) if len(values) else np.nan

def iqr(values):
    return float(np.percentile(values,75)-np.percentile(values,25)) if len(values) else np.nan

def pair(a,b):
    return (a,b) if a<=b else (b,a)

def minute_string(step):
    return str(ORIGIN+pd.Timedelta(minutes=int(step)))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outdir',type=Path,default=BASE/'fan_in_context_v1')
    args=ap.parse_args();out=args.outdir.resolve()
    if out.exists():raise FileExistsError(out)
    started=time.monotonic()
    policy=json.loads(POLICY.read_text())
    frozen=json.loads((BASE/'manifest.json').read_text())
    graph_meta=json.loads((GRAPH.parent/'manifest.json').read_text())
    if policy['episode_window_minutes']!=list(WINDOWS) or policy['post_outflow_window_minutes']!=POST:
        raise ValueError('Time policy changed')
    if graph_meta.get('max_events_development_only') is not None or graph_meta['graph_edge_count']!=5078345:
        raise ValueError('Full graph required')
    if frozen['candidate_file_sha256']!=digest(BASE/'candidates.parquet'):
        raise ValueError('Frozen candidate list changed')
    candidates=pd.read_parquet(BASE/'candidates.parquet')
    candidates=candidates.loc[candidates.typology.eq('fan_in'),['candidate_id','account_id','observation_start','observation_end']].copy()
    if len(candidates)!=60663 or candidates.account_id.duplicated().any():
        raise ValueError('Unexpected frozen Fan-in candidates')
    if not (candidates.observation_start.eq(START)&candidates.observation_end.eq(END)).all():
        raise ValueError('Candidate observation scope changed')
    candidate_ids=set(candidates.account_id)
    medians={k:float(v['median_received']) for k,v in json.loads(CURRENCY.read_text())['medians'].items()}
    t0=time.monotonic()
    graph=pd.read_parquet(GRAPH,columns=['txid','minute','source','target','received','rcurrency'])
    if graph.rcurrency.isna().any() or not set(graph.rcurrency)<=set(medians):
        raise ValueError('Unknown receiving currency')
    graph['step']=((graph.minute-ORIGIN).dt.total_seconds()/60).astype('int32')
    graph['currency_median']=graph.rcurrency.map(medians).astype(float)
    graph['tie_amount']=graph.received/graph.currency_median
    if not np.isfinite(graph.tie_amount).all() or (graph.tie_amount<0).any():
        raise ValueError('Invalid relative amount')
    target=graph.loc[(graph.minute>=START)&(graph.minute<END)]
    nonself=target.loc[target.source.ne(target.target)]
    inbound=nonself.loc[nonself.target.isin(candidate_ids)].copy()
    ocp_inbound=target.loc[target.target.isin(candidate_ids)].copy()
    outbound=nonself.loc[nonself.source.isin(candidate_ids)].copy()
    if len(inbound)!=1293733:
        raise ValueError(f'Frozen Fan-in incoming TX scope mismatch: {len(inbound)}')
    incoming_groups=inbound.groupby('target',sort=False).indices
    ocp_groups=ocp_inbound.groupby('target',sort=False).indices
    outgoing_groups=outbound.groupby('source',sort=False).indices
    read_seconds=time.monotonic()-t0
    print(f'GRAPH_READ target_inbound={len(inbound)} candidate_accounts={len(candidates)} seconds={read_seconds:.1f}',flush=True)
    rows=[];diag=[];evidence=[];ocp_episodes={};need_pairs=set()
    end_step=int((END-ORIGIN).total_seconds()/60)
    t0=time.monotonic()
    for n,account in enumerate(candidates.account_id,1):
        idx=incoming_groups.get(account)
        if idx is None or len(idx)==0:raise ValueError(f'Candidate missing incoming transactions: {account}')
        z=inbound.iloc[idx].sort_values(['step','txid'],kind='stable')
        steps=z.step.to_numpy(np.int32)
        senders=z.source.astype(str).to_numpy()
        tie=z.tie_amount.to_numpy(float)
        ep=select_050(steps,senders,tie)
        ocp_z=ocp_inbound.iloc[ocp_groups[account]].sort_values(['step','txid'],kind='stable')
        ocp=select_073(ocp_z.step.to_numpy(np.int32),ocp_z.source.astype(str).to_numpy(),
                       ocp_z.tie_amount.to_numpy(float))
        selected=z.iloc[ep['left']:ep['right']]
        whole_unique=len(set(senders))
        fi_t04=len(ep['senders'])/whole_unique
        currencies=z.rcurrency.nunique()
        total_native=float(z.received.sum())
        if currencies!=1:
            fi_a01=np.nan;a01_reason='mixed_currency'
        elif total_native<=0:
            fi_a01=np.nan;a01_reason='zero_total_received'
        else:
            fi_a01=float(selected.received.sum())/total_native;a01_reason='defined'
        out_idx=outgoing_groups.get(account)
        if out_idx is None:
            post=np.asarray([],dtype=np.int32)
        else:
            post=outbound.iloc[out_idx].step.to_numpy(np.int32)
            post=post[(post>ep['end'])&(post<=ep['end']+POST)]
        full_post=ep['end']+POST<end_step
        if len(post):
            fi_f02=1.0;fi_f03=float(post.min()-ep['end']);post_reason='observed_outflow'
        elif full_post:
            fi_f02=0.0;fi_f03=float(POST+1);post_reason='complete_no_outflow'
        else:
            fi_f02=np.nan;fi_f03=np.nan;post_reason='incomplete_no_outflow'
        row={'account_id':account,'FI_T04':float(fi_t04),'FI_F02':fi_f02,'FI_F03':fi_f03,'FI_A01':fi_a01}
        if ocp is not None:
            ocp_episodes[account]=ocp
            for sender in ocp['senders']:need_pairs.add(pair(account,sender))
        diag.append({'account_id':account,'fi_episode_start':minute_string(ep['start']),
                     'fi_episode_end':minute_string(ep['end']),'fi_episode_window_minutes':ep['window'],
                     'fi_episode_unique_senders':len(ep['senders']),
                     'fi_episode_tx_count':ep['right']-ep['left'],
                     'fi_episode_tie_amount_relative_sum':float(selected.tie_amount.sum()),
                     'fi_episode_native_received_sum':float(selected.received.sum()),
                     'whole_native_received_sum':total_native,
                     'receiving_currency_count':currencies,'fi_a01_reason':a01_reason,
                     'post_window_complete':bool(full_post),'post_reason':post_reason,
                     'ocp_episode_reason':'defined' if ocp is not None else 'no_local_three_sender_episode',
                     'ocp_episode_start':minute_string(ocp['start']) if ocp else None,
                     'ocp_episode_end':minute_string(ocp['end']) if ocp else None,
                     'ocp_episode_window_minutes':ocp['window'] if ocp else None})
        for tx in selected[['txid','minute','received','rcurrency','currency_median','tie_amount']].itertuples(index=False,name=None):
            evidence.append((account,*tx))
        rows.append(row)
        if n%10000==0:print(f'EPISODES {n}/{len(candidates)} elapsed_s={time.monotonic()-t0:.1f}',flush=True)
    episode_seconds=time.monotonic()-t0
    print(f'EPISODES_COMPLETE needed_pairs={len(need_pairs)} seconds={episode_seconds:.1f}',flush=True)
    # Scan all history, including September 1, but retain only pairs needed by
    # selected OCP episodes. Per-candidate cutoff is applied below.
    t0=time.monotonic()
    histories=collections.defaultdict(list)
    for src,dst,step in graph[['source','target','step']].itertuples(index=False,name=None):
        key=pair(src,dst)
        if key in need_pairs:histories[key].append(int(step))
    for values in histories.values():values.sort()
    history_seconds=time.monotonic()-t0
    print(f'HISTORY_COLLECT pairs={len(histories)} seconds={history_seconds:.1f}',flush=True)
    t0=time.monotonic()
    for row,diagnostic in zip(rows,diag):
        account=row['account_id'];ep=ocp_episodes.get(account)
        if ep is None:
            for feature in FANIN_NAMES[:6]:row[feature]=np.nan
            diagnostic['recency_reason']='no_local_three_sender_episode'
            continue
        start=ep['start'];end=ep['end']
        ages=[];prior_counts=[];recency=[];new=0
        for sender in ep['senders']:
            values=histories.get(pair(account,sender),[])
            if not values:raise ValueError(f'Missing OCP pair history: {account},{sender}')
            before=int(np.searchsorted(values,start,side='left'))
            ages.append(float(start-values[0]) if values[0]<start else 0.0)
            prior_counts.append(before)
            if before==0:new+=1
            else:recency.append(float(start-values[before-1]))
        row['ocp_fi_new_sender_ratio']=new/len(ep['senders'])
        row['ocp_fi_relationship_age_median']=median(ages)
        row['ocp_fi_relationship_age_iqr']=iqr(ages)
        row['ocp_fi_prior_interaction_count_median']=median(prior_counts)
        row['ocp_fi_established_sender_recency_median']=median(recency)
        row['ocp_fi_established_sender_recency_iqr']=iqr(recency)
        diagnostic['recency_reason']='defined' if recency else 'no_established_sender_prior_history'
    ocp_seconds=time.monotonic()-t0
    context=pd.DataFrame(rows)[['account_id']+FANIN_NAMES]
    context.insert(1,'observation_start',START)
    context.insert(2,'observation_end',END)
    context.insert(3,'feature_available_at',END)
    if len(context)!=len(candidates) or context.account_id.duplicated().any() or set(context.account_id)!=candidate_ids:
        raise ValueError('Context candidate coverage invalid')
    if not (context.observation_start.eq(START)&context.observation_end.eq(END)&context.feature_available_at.eq(END)).all():
        raise ValueError('Context scope or availability invalid')
    diagnosis=pd.DataFrame(diag)
    expected_nan={'FI_A01':diagnosis.fi_a01_reason.ne('defined').sum(),
                  'FI_F02':diagnosis.post_reason.eq('incomplete_no_outflow').sum(),
                  'FI_F03':diagnosis.post_reason.eq('incomplete_no_outflow').sum()}
    for feature,number in expected_nan.items():
        if context[feature].isna().sum()!=number:
            raise ValueError(f'Unexpected missingness for {feature}')
    for feature in FANIN_NAMES[:6]:
        allowed=diagnosis.ocp_episode_reason.ne('defined')
        if feature.startswith('ocp_fi_established_sender_recency'):
            allowed|=diagnosis.recency_reason.ne('defined')
        if (context[feature].isna() & ~allowed).any():
            raise ValueError(f'Unexplained {feature} missingness')
    out.mkdir(parents=True,exist_ok=False)
    context.to_parquet(out/'fanin_context.parquet',index=False)
    diagnosis.to_parquet(out/'context_diagnostics.parquet',index=False)
    pd.DataFrame(evidence,columns=['account_id','txid','minute','received','rcurrency','frozen_currency_median','received_over_median']).to_parquet(out/'fi_episode_tx_evidence.parquet',index=False)
    missing={name:int(context[name].isna().sum()) for name in FANIN_NAMES}
    result={'status':'complete','candidate_source':str(BASE/'candidates.parquet'),
            'candidate_file_sha256':frozen['candidate_file_sha256'],
            'policy':str(POLICY),'policy_sha256':digest(POLICY),
            'currency_policy':str(CURRENCY),'currency_policy_sha256':digest(CURRENCY),
            'graph':str(GRAPH),'rows':len(context),'feature_columns':FANIN_NAMES,'feature_count':10,
            'candidate_missing_rows':0,'observation_start':str(START),'observation_end':str(END),
            'feature_available_at':str(END),'missing_by_feature':missing,
            'fi_a01_reasons':diagnosis.fi_a01_reason.value_counts().to_dict(),
            'post_reasons':diagnosis.post_reason.value_counts().to_dict(),
            'ocp_episode_reasons':diagnosis.ocp_episode_reason.value_counts().to_dict(),
            'ocp_recency_reasons':diagnosis.recency_reason.value_counts().to_dict(),
            'selected_fi_episode_tx_rows':len(evidence),'time_unit':'minutes',
            'labels_or_patterns_read':False,
            'runtime_seconds':{'graph_read_and_subset':read_seconds,'episode_selection_and_fi_features':episode_seconds,
                               'history_collection':history_seconds,'ocp_features':ocp_seconds,
                               'total_to_output':time.monotonic()-started}}
    (out/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'rows':len(context),'missing':missing,'a01_reasons':result['fi_a01_reasons'],
                      'post_reasons':result['post_reasons'],'runtime_seconds':result['runtime_seconds']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
