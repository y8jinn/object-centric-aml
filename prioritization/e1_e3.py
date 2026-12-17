"""Frozen-definition AMLWorld development pilot; no network or independent test access."""
import argparse
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from runpy import run_path
from time import monotonic

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
P3 = O / "amlworld_phase3_first_paired_v1"
NATIVE = O / "amlworld_account_event_ocel_v1/full"
GRAPH = NATIVE / "transaction_edges.parquet"
SRC_ACCT = ROOT / "data/amlworld/HI-Small_accounts.csv"
CONTEXT = P3 / "fan_in_context_v1"
FI = CONTEXT / "fi_episode_tx_evidence.parquet"
VIEW = P3 / "fan_in_model_views_v1/proposed.parquet"
OLD = P3 / "fan_in_first_compare_v1"
TRUTH = P3 / "candidate_truth.parquet"
SPLIT = P3 / "split_assignment.parquet"
OUT = O / "amlworld_e1_e3_development_pilot_v1"
ORIGIN, START, END = "2022-09-01 00:00:00", "2022-09-02 00:00:00", "2022-09-18 16:19:00"
SEED = 20260807
COLS = [
    "E1_sender_entity_compression",
    "E1_multiaccount_owner_inbound_tx_fraction",
    "E2_unique_eligible_outbound_tx_count",
    "E2_shared_physical_outbound_fraction",
    "E3_strict_relay_anchor_fraction",
    "E3_reverse_role_anchor_fraction",
    "E3_same_minute_ambiguous_anchor_fraction",
]
DEFINITIONS = [
    "1 - distinct documented sender Entities / distinct sender Accounts in frozen FI episode",
    "Fraction of frozen FI anchor physical TX from Entities represented by at least two distinct sender Accounts in this episode",
    "Distinct nonself focal outbound physical TX having an eligible preceding FI anchor at 1..120 min",
    "Among those distinct outbounds, fraction referenced by at least two distinct anchors; NULL if no eligible outbound",
    "Share of anchors with both a third-party receipt to the anchor sender at 1..720 min before and a nonself focal outbound at 1..120 min after",
    "Share of anchors with a strict leg and endpoint-compatible inverted opposite leg: receipt at +1..+120 with strict outbound OR outbound at -120..-1 with strict receipt",
    "Share of anchors with a strict leg and a same-minute opposite endpoint-compatible leg; ties are not ordered",
]
PROXIES = ["FI_T04", "FI_F02", "FI_F03", "FI_A01", "ocp_fi_new_sender_ratio",
           "ocp_fi_prior_interaction_count_median", "ocp_fi_established_sender_recency_median"]


def req(cond, text):
    if not cond:
        raise ValueError(text)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
        f.write("\n")


def ratio(n,d):
    return n/d if d else np.nan


def protocol(out):
    out.mkdir(parents=True,exist_ok=False)
    save(out/"FROZEN_PROTOCOL.json",dict(
        scope="full-period retrospective AMLWorld HI-Small Fan-in DEVELOPMENT; not independent",
        features=dict(zip(COLS,DEFINITIONS)),bounds=dict(archive_start=ORIGIN,start=START,end=END),
        anchors="All physical nonself inbound TX from frozen FI episode; no episode recomputation",
        coverage="Authoritative archive only; requested full intervals are required for model counts/fractions; NULL if incomplete. Same-minute order is unknown; Entity is documentary ownership only.",
        sensitivity="Same validation fold; before training remove complete frozen groups of any training candidate with a direct nonself target-period TX to a validation candidate; no inference of indirect graph independence",
        model="Identical 344/043 XGBoost settings, fold IDs, seed, class weighting from train partition, no tuning, no early stopping",
        labels="Only candidate-level frozen development label, accessed after feature contract, derivation and label-free diagnostics freeze; no transaction labels or Patterns.txt",
        advance="Promising only when pooled delta AP > 0, net positive selection > 0 at K=3033, AP improves in >=3/5 original folds and purged AP is nonnegative if valid; mixed gains descriptive, no iterative feature/window edits. If both pooled AP and net positive delta are nonpositive, do not advance this feature set.",
        graph_interpretation="One shared evidence vector. Predictive effect cannot be attributed uniquely to OCPM.",api_calls=0))


class Track:
    def __init__(self, cols, size):
        self.t=cols["t"]; self.tx=cols["tx"]; self.peer=cols["peer"]
        v=cols["v"]
        self.ends=np.r_[0,np.cumsum(np.bincount(v,minlength=size),dtype=np.int64)]

    def get(self,v):
        lo,hi=self.ends[v:v+2]
        return self.t[lo:hi],self.tx[lo:hi],self.peer[lo:hi]


def one(t, tx, peer, lo, hi, exclude=None, recent=False):
    l=bisect_left(t,lo); r=bisect_left(t,hi,l)
    idx=range(r-1,l-1,-1) if recent else range(l,r)
    for i in idx:
        if exclude is None or peer[i]!=exclude:
            return int(tx[i])
    return 0


def calculate(db, out):
    start=monotonic()
    db.execute("SET threads=4")
    db.execute("SET memory_limit='4GB'")
    db.execute("""CREATE TEMP TABLE acc AS WITH x AS
        (SELECT CAST("Bank ID" AS BIGINT)::VARCHAR || ':' || "Account Number" AS acct,
         "Entity ID" AS entity FROM read_csv(?, all_varchar=true))
        SELECT acct,entity,(row_number() OVER(ORDER BY acct)-1)::INT AS vid FROM x""",[str(SRC_ACCT)])
    aa=db.execute("SELECT acct,entity FROM acc ORDER BY vid").fetchnumpy()
    accounts=aa["acct"]; owner=aa["entity"]; size=len(accounts)
    req(size==518581 and len(set(accounts))==size,"account key contract changed")
    db.execute("""CREATE TEMP TABLE edge AS
        SELECT e.txid::INT AS tx,date_diff('minute',TIMESTAMP '2022-09-01',e.minute)::INT AS t,s.vid AS s,d.vid AS d
        FROM read_parquet(?) e JOIN acc s ON e.source=s.acct JOIN acc d ON e.target=d.acct
        WHERE e.minute>=TIMESTAMP '2022-09-01' AND e.minute<TIMESTAMP '2022-09-18 16:19:00'""",[str(GRAPH)])
    req(db.execute("SELECT count(*) FROM edge").fetchone()[0]==5078345,"graph scope")
    db.execute("""CREATE TEMP TABLE foc AS SELECT a.vid,c.account_id,c.candidate_id,
         f.validation_fold::INT AS fold,f.group_id FROM read_parquet(?) c JOIN read_parquet(?) f
         USING(account_id,candidate_id) JOIN acc a ON c.account_id=a.acct WHERE c.typology='fan_in'""",
         [str(P3/"candidates.parquet"),str(SPLIT)])
    req(db.execute("SELECT count(*), count(DISTINCT vid) FROM foc").fetchone()==(60663,60663),"candidate join")
    db.execute("""CREATE TEMP TABLE anchor AS SELECT e.tx,e.t,e.s,e.d,fo.account_id
        FROM read_parquet(?) f JOIN edge e ON f.txid=e.tx JOIN foc fo ON e.d=fo.vid AND fo.account_id=f.account_id
        WHERE f.minute=TIMESTAMP '2022-09-01'+e.t*INTERVAL '1 minute' AND e.t>=1440 AND e.s<>e.d""",[str(FI)])
    req(db.execute("SELECT count(*),count(DISTINCT tx),count(DISTINCT d) FROM anchor").fetchone()==(381083,381083,60663),"FI anchor scope")
    req(db.execute("""SELECT count(*) FROM (SELECT f.vid FROM foc f JOIN
      (SELECT d,count(*) AS n,max(t) AS z,min(t) AS a FROM anchor GROUP BY d) x ON f.vid=x.d
      JOIN read_parquet(?) y USING(account_id) WHERE x.n<>y.fi_episode_tx_count
      OR TIMESTAMP '2022-09-01'+x.z*INTERVAL '1 minute'<>y.fi_episode_end::TIMESTAMP
      OR TIMESTAMP '2022-09-01'+x.a*INTERVAL '1 minute'<>y.fi_episode_start::TIMESTAMP)""",
      [str(CONTEXT/"context_diagnostics.parquet")]).fetchone()[0]==0,"FI boundaries differ")
    anchors=Track(db.execute("SELECT d AS v,t,tx,s AS peer FROM anchor ORDER BY v,t,tx").fetchnumpy(),size)
    outs=Track(db.execute("SELECT s AS v,t,tx,d AS peer FROM edge JOIN foc f ON s=f.vid WHERE s<>d ORDER BY v,t,tx").fetchnumpy(),size)
    ins=Track(db.execute("""SELECT d AS v,t,tx,edge.s AS peer FROM edge
        JOIN (SELECT DISTINCT s FROM anchor) a ON edge.d=a.s WHERE edge.s<>edge.d ORDER BY v,t,tx""").fetchnumpy(),size)
    end_min=int((pd.Timestamp(END)-pd.Timestamp(ORIGIN)).total_seconds()//60)
    candidates=db.execute("SELECT vid,account_id,candidate_id,fold,group_id FROM foc ORDER BY candidate_id").df()
    rows=[]; aw=[]; ow=[]
    for f in candidates.vid.to_numpy():
        at,aid,send=anchors.get(f); ot,oid,_=outs.get(f)
        accs=np.unique(send)
        account_owners=owner[accs]
        full_owner=not any(x is None or pd.isna(x) or x=="" for x in account_owners)
        per_owner=Counter(account_owners) if full_owner else {}
        full_post=int(at[-1])+120<end_min
        full_prior=int(at[0])-720>=0
        e1a=1-len(per_owner)/len(accs) if full_owner else np.nan
        e1b=sum(per_owner[owner[i]]>1 for i in send)/len(at) if full_owner else np.nan
        left=np.searchsorted(at,ot-120,"left"); right=np.searchsorted(at,ot,"left")
        members=right-left
        keep=np.flatnonzero(members)
        e2a=len(keep) if full_post else np.nan
        e2b=ratio(int((members[keep]>1).sum()),len(keep)) if full_post else np.nan
        for i in keep:
            ow.append((int(f),int(oid[i]),int(members[i]),int(aid[left[i]]),int(aid[right[i]-1])))
        strict=rev=tied=0
        for t,ix,s in zip(at,aid,send):
            t=int(t); it,iid,isrc=ins.get(s)
            op=one(ot,oid,None,t+1,t+121)
            om=one(ot,oid,None,t-120,t)
            oz=one(ot,oid,None,t,t+1)
            pb=one(it,iid,isrc,t-720,t,f,recent=True)
            pa=one(it,iid,isrc,t+1,t+121,f)
            pz=one(it,iid,isrc,t,t+1,f)
            strict+=bool(pb and op)
            rev+=bool((op and pa) or (pb and om))
            tied+=bool((op and pz) or (pb and oz))
            aw.append((int(f),int(ix),pb,pa,pz,op,om,oz))
        e3=[x/len(at) if full_post and full_prior else np.nan for x in (strict,rev,tied)]
        rows.append((int(f),len(at),len(accs),len(per_owner) if full_owner else None,
                     full_owner,full_prior,full_post,*[e1a,e1b,e2a,e2b,*e3]))
    ev=pd.DataFrame(rows,columns=["vid","fi_anchor_count","fi_sender_count","fi_documented_entity_count","owner_complete","prior_complete","post_complete",*COLS])
    aw=pd.DataFrame(aw,columns=["vid","anchor_tx","prior_strict","prior_reversed","prior_same_minute","out_strict","out_reversed","out_same_minute"])
    # 0 is internal-only 'no witness'; published citations are nullable physical TX IDs.
    for c in aw.columns[2:]:
        aw[c]=aw[c].astype("Int32").mask(aw[c].eq(0))
    ow=pd.DataFrame(ow,columns=["vid","out_tx","anchor_references","first_anchor_tx","last_anchor_tx"])
    req(ev.vid.is_unique and len(ev)==60663 and len(aw)==381083 and not ow.duplicated(["vid","out_tx"]).any(),"bad evidence keys")
    audit=verify_sql(db,ev,aw,ow)
    ev=ev.merge(candidates[["vid","account_id","candidate_id"]],on="vid",validate="one_to_one")
    ev["feature_available_at"]=pd.Timestamp(END)
    ev.drop(columns="vid").to_parquet(out/"PROCESS_EVIDENCE.parquet",index=False)
    for w,name in ((aw,"ANCHOR_WITNESSES"),(ow,"OUTBOUND_MEMBERSHIP")):
        w.merge(candidates[["vid","account_id"]],on="vid",validate="many_to_one").drop(columns="vid").to_parquet(out/(name+".parquet"),index=False)
    purge=db.execute("""WITH r AS (SELECT a.fold AS af,b.fold AS bf,a.group_id AS ag,b.group_id AS bg
        FROM edge e JOIN foc a ON e.s=a.vid JOIN foc b ON e.d=b.vid WHERE e.t>=1440 AND a.fold<>b.fold),
        ban AS (SELECT af AS validation_fold,bg AS group_id FROM r UNION SELECT bf,ag FROM r)
        SELECT * FROM ban ORDER BY validation_fold,group_id""").df()
    purge.to_parquet(out/"PURGED_GROUPS.parquet",index=False)
    save(out/"FEATURE_VERIFICATION.json",dict(independent=audit,counts=dict(
        accounts=len(ev),anchor_rows=len(aw),distinct_outbound_membership_rows=len(ow),
        covered_owner=int(ev.owner_complete.sum()),covered_prior=int(ev.prior_complete.sum()),covered_post=int(ev.post_complete.sum())),
        nulls=ev[COLS].isna().sum().to_dict(),zeroes=ev[COLS].eq(0).sum().to_dict(),
        purged_groups_per_fold=purge.validation_fold.value_counts().sort_index().to_dict(),
        wall_seconds=monotonic()-start,labels_accessed=False))
    print("FEATURES_FROZEN",len(ev),len(aw),len(ow),audit,flush=True)
    return ev,purge


def verify_sql(db, ev, aw, ow):
    chosen=set(ev.sample(n=64,random_state=465).vid)
    for c in COLS:
        chosen.update(ev.nlargest(3,c).vid)
        chosen.update(ev.loc[ev[c].eq(0),"vid"].head(2))
    db.register("audit_foc",pd.DataFrame({"vid":sorted(chosen)}))
    db.execute("CREATE TEMP TABLE audit_a AS SELECT a.* FROM anchor a JOIN audit_foc x ON a.d=x.vid")
    rv=db.execute("""SELECT a.tx AS anchor_tx,
        count(x.tx) FILTER(WHERE x.t<a.t)>0 AS prior_strict,
        count(x.tx) FILTER(WHERE x.t>a.t)>0 AS prior_reversed,
        count(x.tx) FILTER(WHERE x.t=a.t)>0 AS prior_same_minute
        FROM audit_a a LEFT JOIN edge x ON x.d=a.s AND x.s<>a.s AND x.s<>a.d AND x.t BETWEEN a.t-720 AND a.t+120
        GROUP BY a.tx ORDER BY 1""").df().set_index("anchor_tx")
    rr=db.execute("""SELECT a.tx AS anchor_tx,
        count(x.tx) FILTER(WHERE x.t>a.t)>0 AS out_strict,
        count(x.tx) FILTER(WHERE x.t<a.t)>0 AS out_reversed,
        count(x.tx) FILTER(WHERE x.t=a.t)>0 AS out_same_minute
        FROM audit_a a LEFT JOIN edge x ON x.s=a.d AND x.d<>a.d AND x.t BETWEEN a.t-120 AND a.t+120
        GROUP BY a.tx ORDER BY 1""").df().set_index("anchor_tx")
    vv=rv.join(rr,validate="one_to_one")
    a=aw.loc[aw.vid.isin(chosen)].set_index("anchor_tx").sort_index()
    req(vv.equals(a[vv.columns].notna()),"independent SQL anchor predicates disagree")
    ob=db.execute("""SELECT a.d AS vid,x.tx AS out_tx,count(*) AS anchor_references,
        arg_min(a.tx,struct_pack(t := a.t,tx := a.tx)) AS first_anchor_tx,
        arg_max(a.tx,struct_pack(t := a.t,tx := a.tx)) AS last_anchor_tx
        FROM audit_a a JOIN edge x ON x.s=a.d AND x.d<>a.d AND x.t BETWEEN a.t+1 AND a.t+120 GROUP BY 1,2
        ORDER BY 1,2""").df()
    z=ow.loc[ow.vid.isin(chosen)].sort_values(["vid","out_tx"]).reset_index(drop=True)
    req(np.array_equal(ob.to_numpy(),z[ob.columns].to_numpy()),"independent SQL outbound membership disagrees")
    own=db.execute("""WITH g AS (SELECT a.d AS vid,u.entity,count(DISTINCT a.s) AS sn,count(*) AS tx
        FROM audit_a a JOIN acc u ON a.s=u.vid GROUP BY 1,2)
        SELECT vid,1-count(*)::DOUBLE/sum(sn) AS compression,
        sum(CASE WHEN sn>=2 THEN tx ELSE 0 END)::DOUBLE/sum(tx) AS multiaccount FROM g GROUP BY 1 ORDER BY 1""").df()
    idx=ev.set_index("vid")
    req(np.allclose(own[["compression","multiaccount"]],idx.loc[own.vid,COLS[:2]].to_numpy(),equal_nan=True),"E1 independent SQL failed")
    for v,r in a.groupby("vid"):
        b=vv.loc[r.index]
        oo=ob.loc[ob.vid.eq(v)]
        q=[len(oo),ratio(int(oo.anchor_references.gt(1).sum()),len(oo)),
           (b.prior_strict&b.out_strict).mean(),
           ((b.prior_reversed&b.out_strict)|(b.prior_strict&b.out_reversed)).mean(),
           ((b.prior_same_minute&b.out_strict)|(b.prior_strict&b.out_same_minute)).mean()]
        req(np.allclose(q,idx.loc[v,COLS[2:]].to_numpy(dtype=float),equal_nan=True),"independent feature aggregation failed")
    # All persisted TX citations, not just the SQL sample, must obey roles and integer lag.
    db.register("witnesses",aw)
    r=db.execute("""WITH z AS (UNPIVOT witnesses ON prior_strict,prior_reversed,prior_same_minute,
        out_strict,out_reversed,out_same_minute INTO NAME leg VALUE witness)
        SELECT count(*) AS n,count(*) FILTER (WHERE x.tx IS NULL OR
        CASE WHEN starts_with(z.leg,'prior') THEN x.d<>a.s OR x.s IN (a.s,a.d) ELSE x.s<>a.d OR x.d=a.d END
        OR CASE z.leg
        WHEN 'prior_strict' THEN x.t-a.t NOT BETWEEN -720 AND -1
        WHEN 'prior_reversed' THEN x.t-a.t NOT BETWEEN 1 AND 120
        WHEN 'out_strict' THEN x.t-a.t NOT BETWEEN 1 AND 120
        WHEN 'out_reversed' THEN x.t-a.t NOT BETWEEN -120 AND -1
        ELSE x.t<>a.t END) AS invalid
        FROM z JOIN anchor a ON z.anchor_tx=a.tx AND a.d=z.vid LEFT JOIN edge x ON z.witness=x.tx""").fetchone()
    req(r[1]==0 and r[0]==int(aw.iloc[:,2:].notna().sum().sum()),"invalid raw TX witness")
    return dict(independent_sql_accounts=len(chosen),independent_sql_anchor_rows=len(a),independent_sql_outbound_rows=len(ob),
                all_witness_references=r[0],invalid_witness_references=r[1],mismatches=0)


def correlate(X, Z, names, ev, old_score, out):
    # Label-free: exact vector equality plus all-870 Pearson on joint observations.
    exact={}; rows=[]; designated=[]
    for j,key in enumerate(COLS):
        z=Z[:,j]
        mz=np.isfinite(z)
        duplicate=[]
        for i,n in enumerate(names):
            x=X[:,i]
            if np.array_equal(x,z,equal_nan=True):
                duplicate.append(n)
            m=mz & np.isfinite(x)
            if m.sum()<3:
                continue
            a=x[m].astype(np.float64); b=z[m].astype(np.float64)
            a-=a.mean(); b-=b.mean()
            denom=np.linalg.norm(a)*np.linalg.norm(b)
            if denom:
                rows.append(dict(evidence=key,feature=n,pearson=np.dot(a,b)/denom,paired_rows=int(m.sum())))
        exact[key]=duplicate
        controls={n:X[:,names.index(n)] for n in PROXIES}
        controls.update({n:ev[n].to_numpy(dtype=float) for n in ["fi_anchor_count","fi_sender_count"]})
        controls["original_GC_OOF_score"]=old_score
        controls.update({n:Z[:,k] for k,n in enumerate(COLS) if n!=key})
        for n,a in controls.items():
            m=mz&np.isfinite(a)
            if m.sum()>2 and np.ptp(a[m]) and np.ptp(z[m]):
                rho=spearmanr(a[m],z[m]).statistic
                designated.append(dict(evidence=key,feature=n,spearman=float(rho),paired_rows=int(m.sum())))
    a=pd.DataFrame(rows)
    a.to_csv(out/"OVERLAP_ALL_870_PEARSON.csv",index=False)
    pd.DataFrame(designated).to_csv(out/"OVERLAP_DESIGNATED_SPEARMAN.csv",index=False)
    top=a.assign(abs_r=a.pearson.abs()).sort_values(["evidence","abs_r","feature"],ascending=[True,False,True]).groupby("evidence").head(5).drop(columns="abs_r")
    save(out/"OVERLAP_SUMMARY.json",dict(exact_float32_duplicates=exact,top_absolute_pearson=top.to_dict("records"),
         note="Descriptive proxies and finite pair overlap; correlation is neither full redundancy nor conditional predictive evidence. No feature removed or altered."))


def top_metrics(y,p,ids,k=None):
    k=max(1,int(np.floor(0.05*len(y)))) if k is None else k
    req(set(y)=={0,1},"both classes required")
    order=np.lexsort((ids,-p.astype(float)))
    hits=int(y[order[:k]].sum())
    return dict(ap=average_precision_score(y,p),k=k,hits=hits,precision=hits/k,recall=hits/int(y.sum()),
                n=len(y),positive=int(y.sum())),order


def selection(y, a,b,k):
    a,b=set(a[:k]),set(b[:k])
    added=np.array(sorted(b-a),dtype=int)
    removed=np.array(sorted(a-b),dtype=int)
    req(len(added)==len(removed),"changed K")
    p=int(y[added].sum()); m=int(y[removed].sum())
    return dict(new_accounts=len(added),removed_accounts=len(removed),new_positive=p,lost_positive=m,
                new_negative=len(added)-p,lost_negative=len(removed)-m,
                retained_positive=int(y[list(a&b)].sum()),net_positive=p-m)


def train(out, ev, purge, modeldata, old_score, names, input_hashes):
    from xgboost import __version__ as xgb_version
    model_spec=read(OLD/"manifest.json")["model_spec"]
    factory=run_path(str(ROOT/"src/gfp_account_projection_baseline.py"))["make_gfp_booster"]
    req(sha(TRUTH)==read(P3/"split_manifest.json")["truth_file_sha256"],"frozen truth lineage mismatch")
    # First development label access, after evidence + feature contract have been hashed.
    truth=pd.read_parquet(TRUTH,columns=["candidate_id","label"])
    m=modeldata[["candidate_id","account_id"]].merge(truth,on="candidate_id",validate="one_to_one")
    split=pd.read_parquet(SPLIT,columns=["candidate_id","group_id","validation_fold"])
    m=m.merge(split,on="candidate_id",validate="one_to_one")
    req(len(m)==60663 and m.candidate_id.equals(modeldata.candidate_id) and m.label.notna().all(),"label/split mismatch")
    y=m.label.to_numpy(dtype=np.int8)
    ids=m.account_id.to_numpy(dtype=str)
    f=m.validation_fold.to_numpy(dtype=int)
    g=m.group_id.to_numpy(dtype=str)
    X=modeldata[names].to_numpy(dtype=np.float32)
    Z=ev[COLS].to_numpy(dtype=np.float32)
    Y=np.column_stack((X,Z))
    req(np.array_equal(X,Y[:,:len(names)],equal_nan=True),"baseline fields altered")
    req(int(y.sum())==1865 and set(f)==set(range(1,6)),"frozen cohort altered")
    output=m[["candidate_id","account_id","validation_fold"]].copy()
    scores={}; rows=[]; gains=[]; foldrows=[]; result={}
    for mode in ("PRIMARY","DIRECT_GROUP_PURGE"):
        tr_plan={}
        for n in range(1,6):
            train_mask=f!=n
            blocked=set()
            if mode=="DIRECT_GROUP_PURGE":
                blocked=set(purge.loc[purge.validation_fold.eq(n),"group_id"])
                train_mask &= ~np.isin(g,list(blocked))
            tr=np.flatnonzero(train_mask); va=np.flatnonzero(f==n)
            req(not (set(g[tr])&set(g[va])) and not(set(g[tr])&blocked),"group separation failed")
            tr_plan[n]=(tr,va,len(blocked))
        if any(set(y[tr])!={0,1} or set(y[va])!={0,1} for tr,va,_ in tr_plan.values()):
            req(mode!="PRIMARY","primary fold lacks class")
            result[mode]=dict(status="SKIPPED_CLASS_SUPPORT",class_support=[
                dict(fold=k,train=len(tr),train_positive=int(y[tr].sum()),valid=len(va),valid_positive=int(y[va].sum()))
                for k,(tr,va,_) in tr_plan.items()])
            continue
        scores[mode]={a:np.full(len(y),np.nan) for a in ("GC","GC_E123")}
        for n,(tr,va,nb) in tr_plan.items():
            for arm,mat in (("GC",X),("GC_E123",Y)):
                start=monotonic()
                model,spec=factory("xgboost",SEED+n,y[tr])
                req(spec==model_spec,"historical XGBoost setting changed")
                model.fit(mat[tr],y[tr])
                pred=model.predict_proba(mat[va])[:,1]
                req(np.isfinite(pred).all(),"nonfinite prediction")
                scores[mode][arm][va]=pred
                fold_metric,order=top_metrics(y[va],pred,ids[va])
                rows.append(dict(mode=mode,fold=n,arm=arm,train=len(tr),train_positive=int(y[tr].sum()),
                    purged_rows=int((f!=n).sum()-len(tr)),purged_groups=nb,train_groups=len(set(g[tr])),
                    validation_groups=len(set(g[va])),fit_seconds=monotonic()-start,**fold_metric))
                if arm=="GC_E123":
                    boost=model.get_booster()
                    d,gm=boost.get_score(importance_type="weight"),boost.get_score(importance_type="gain")
                    for j,c in enumerate(COLS):
                        key=f"f{len(names)+j}"
                        gains.append(dict(mode=mode,fold=n,feature=c,split_count=int(d.get(key,0)),average_gain=float(gm.get(key,0))))
                print("FIT",mode,n,arm,len(tr),"AP",round(fold_metric["ap"],6),flush=True)
            b,p=[scores[mode][q][va] for q in ("GC","GC_E123")]
            am,ao=top_metrics(y[va],b,ids[va]); bm,bo=top_metrics(y[va],p,ids[va])
            foldrows.append(dict(mode=mode,fold=n,delta_ap=bm["ap"]-am["ap"],delta_precision=bm["precision"]-am["precision"],
                 delta_recall=bm["recall"]-am["recall"],k=am["k"],**selection(y[va],ao,bo,am["k"])))
        b,p=[scores[mode][q] for q in ("GC","GC_E123")]
        a,ao=top_metrics(y,b,ids,3033); z,zo=top_metrics(y,p,ids,3033)
        delta={k:z[k]-a[k] for k in ("ap","precision","recall","hits")}
        swaps=selection(y,ao,zo,3033)
        req(swaps["net_positive"]==delta["hits"],"hit difference")
        result[mode]=dict(status="COMPLETE",baseline=a,evidence=z,delta=delta,selection=swaps,
           folds_positive_delta_ap=sum(x["delta_ap"]>0 for x in foldrows if x["mode"]==mode))
        for arm in ("GC","GC_E123"):
            output[mode+"_"+arm]=scores[mode][arm]
    pd.DataFrame(rows).to_csv(out/"FOLD_METRICS.csv",index=False)
    pd.DataFrame(foldrows).to_csv(out/"FOLD_DELTAS.csv",index=False)
    pd.DataFrame(gains).to_csv(out/"FEATURE_USE_BY_FOLD.csv",index=False)
    output.to_parquet(out/"OOF_PREDICTIONS.parquet",index=False)
    bas=scores["PRIMARY"]["GC"]
    result["historical_baseline_reproduction"]=dict(exact=bool(np.array_equal(old_score,bas)),
         differing_rows=int(np.count_nonzero(old_score!=bas)),max_absolute_delta=float(np.max(np.abs(old_score-bas))))
    p=result["PRIMARY"]
    s=result["DIRECT_GROUP_PURGE"]
    strong=p["delta"]["ap"]>0 and p["selection"]["net_positive"]>0 and p["folds_positive_delta_ap"]>=3
    gate=("DO_NOT_ADVANCE" if p["delta"]["ap"]<=0 and p["selection"]["net_positive"]<=0 else
          "PROMISING_FOR_EXTERNAL_VALIDATION" if strong and (s["status"]!="COMPLETE" or s["delta"]["ap"]>=0) else "MIXED_DEVELOPMENT_SIGNAL")
    result.update(decision=gate,xgboost=xgb_version,feature_count_by_arm=dict(GC=870,GC_E123=877),
          input_hashes=input_hashes,api_calls=0,independent_test_access=False)
    save(out/"SUMMARY.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    out=p.parse_args().output.resolve()
    protocol(out)
    inputs=[GRAPH,SRC_ACCT,FI,SPLIT,VIEW,OLD/"manifest.json",OLD/"oof_predictions.parquet",
            P3/"candidates.parquet",CONTEXT/"context_diagnostics.parquet",P3/"split_manifest.json"]
    before={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    m=read(NATIVE/"manifest.json")
    req(before[str(GRAPH.relative_to(ROOT))]==m["graph_sha256"] and before[str(SRC_ACCT.relative_to(ROOT))]==m["account_master_sha256"],"graph source mismatch")
    req(before[str(SPLIT.relative_to(ROOT))]==read(P3/"split_manifest.json")["split_file_sha256"],"fold hash mismatch")
    db=duckdb.connect()
    ev,purge=calculate(db,out)
    db.close()
    manifest=read(OLD/"manifest.json")
    names=manifest["feature_columns_baseline"]+manifest["feature_columns_context"]
    req(len(names)==870 and len(set(names))==870,"baseline schema changed")
    data=pd.read_parquet(VIEW,columns=["candidate_id","account_id",*names])
    req(data.candidate_id.is_unique and data.candidate_id.equals(ev.candidate_id) and data.account_id.equals(ev.account_id),"same order/rows required")
    old=pd.read_parquet(OLD/"oof_predictions.parquet",columns=["candidate_id","proposed_score"])
    req(old.candidate_id.equals(data.candidate_id),"legacy OOF order")
    X=data[names].to_numpy(dtype=np.float32)
    Z=ev[COLS].to_numpy(dtype=np.float32)
    req(not np.isinf(X).any() and not np.isinf(Z).any(),"unexpected infinity")
    correlate(X,Z,names,ev,old.proposed_score.to_numpy(),out)
    del X,Z
    fs={f.name:sha(f) for f in sorted(out.iterdir())}
    save(out/"PRELABEL_SHA256.json",dict(outputs=fs,code_sha256=sha(__file__),nonlabel_inputs=before))
    print("PRELABEL_FROZEN",len(fs),flush=True)
    train(out,ev,purge,data,old.proposed_score.to_numpy(),names,before)
    req(all(sha(p)==before[str(p.relative_to(ROOT))] for p in inputs),"historical input changed")
    req(sha(TRUTH)==read(P3/"split_manifest.json")["truth_file_sha256"],"truth changed")
    req(all(sha(out/name)==v for name,v in fs.items()),"prelabel artifact changed")


if __name__=="__main__":
    main()
