"""Exact typed graph comparison for observed AMLworld execution structures."""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import pairwise
from functools import lru_cache
import json
import sys
from statistics import median

import networkx as nx


VERSION = "exact-oc-execution-v1"
ORDER = "strictly earlier observed minute on the same Account; selected witnesses only"
RELATIONS = ("anchor", "sender_receipt", "focal_other_receipt", "focal_dispatch")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def lag(a, b):
    delta = datetime.fromisoformat(b) - datetime.fromisoformat(a)
    seconds = delta.days * 86400 + delta.seconds
    require(not delta.microseconds and seconds % 60 == 0, "timestamp outside minute precision")
    return seconds // 60


def role(account, event):
    if account == event["source"] == event["target"]:
        return "Self"
    return "Send" if account == event["source"] else "Receive" if account == event["target"] else None


def graph(events, event_roles, focal, owners):
    """Each physical TX is a single Event node. Keys are local identity, never equality colors."""
    require(set(event_roles) == set(events) and any(x == "anchor" for x in event_roles.values()), "bad membership")
    require(all(x in RELATIONS for x in event_roles.values()), "bad execution role")
    accounts = {x[k] for x in events.values() for k in ("source", "target")}
    require(focal in accounts, "no focal Account")
    g = nx.DiGraph()
    dates = defaultdict(set)
    for a in sorted(accounts):
        g.add_node(("A", a), color="ACCOUNT_FOCAL" if a == focal else "ACCOUNT", family="A")
        if owners.get(a) is not None:
            entity = ("E", owners[a])
            g.add_node(entity, color="ENTITY", family="E")
            g.add_edge(entity, ("A", a), relation="OWNS")
    for i, x in sorted(events.items()):
        require(x["txid"] == i, "physical identity mismatch")
        stamp = datetime.fromisoformat(x["minute"])
        require(stamp.second == stamp.microsecond == 0 and stamp.tzinfo is None, "bad minute")
        s, r, t = x["source"], x["target"], x["minute"]
        if event_roles[i] == "anchor":
            require(r == focal and s != r, "not a focal non-self anchor")
        e = ("T", i)
        g.add_node(e, color="EVENT:" + event_roles[i], family="T")
        g.add_edge(e, ("A", s), relation="SENDER")
        g.add_edge(("A", r), e, relation="RECEIVER")
        g.add_node(("M", t), color="SAME_MINUTE_GROUP", family="M")
        g.add_edge(e, ("M", t), relation="AT_MINUTE")
        for a in sorted({s, r}):
            bundle = ("B", a, t)
            g.add_node(bundle, color="ACCOUNT_MINUTE_BUNDLE", family="B")
            g.add_edge(("A", a), bundle, relation="ACCOUNT_TRACE")
            g.add_edge(e, bundle, relation="IN_ACCOUNT_BUNDLE")
            dates[a].add(t)
    for a, times in sorted(dates.items()):
        for t, u in pairwise(sorted(times)):
            require(lag(t, u) > 0, "invalid partial order")
            g.add_edge(("B", a, t), ("B", a, u), relation="NEXT_SELECTED")
    return g


def project(g, families, drop=()):
    h = nx.DiGraph()
    h.add_nodes_from((n, d) for n, d in g.nodes(data=True) if d["family"] in families)
    h.add_edges_from((a, b, d) for a, b, d in g.edges(data=True)
                     if a in h and b in h and d["relation"] not in drop)
    return h


@lru_cache(maxsize=65_536)
def refine(color, incoming, outgoing):
    return digest((color,incoming,outgoing))


def prepare(g):
    # WL-style filters are necessary invariants, not equivalence proofs.
    colors = {n:d["color"] for n, d in g.nodes(data=True)}
    counts = (sorted(Counter(colors.values()).items()), sorted(Counter(
        d["relation"] for _, _, d in g.edges(data=True)).items()))
    for _ in range(4):
        colors = {n:refine(colors[n],
                          tuple(sorted((g[a][n]["relation"], colors[a]) for a in g.predecessors(n))),
                          tuple(sorted((g[n][b]["relation"], colors[b]) for b in g.successors(n))))
                  for n in g}
    nx.set_node_attributes(g, colors, "filter")
    return digest((counts, sorted(Counter(colors.values()).items())))


class SearchLimit(Exception):
    pass


def bounded_bijection(g, h, partitions, counter, limit):
    """Exact directed edge-labelled search over necessary color partitions."""
    group_index = {n:i for i,n in enumerate(h)}
    choices = {k:tuple(v) for k,v in partitions.items()}
    choices_set = {k:set(v) for k,v in choices.items()}
    # Start with distinguished nodes, then high-degree nodes in ambiguous classes.
    order = sorted(g,key=lambda a:(len(choices[g.nodes[a]["filter"]]),-g.degree(a)))
    pred_g = {a:{x:d["relation"] for x,d in g.pred[a].items()} for a in g}
    succ_g = {a:{x:d["relation"] for x,d in g.succ[a].items()} for a in g}
    pred_h = {a:{x:d["relation"] for x,d in h.pred[a].items()} for a in h}
    succ_h = {a:{x:d["relation"] for x,d in h.succ[a].items()} for a in h}
    mapping, used = {}, set()

    def walk(i):
        if i==len(order):
            return True
        a = order[i]
        req_in = {mapping[x]:r for x,r in pred_g[a].items() if x in mapping}
        req_out = {mapping[x]:r for x,r in succ_g[a].items() if x in mapping}
        c = g.nodes[a]["filter"]
        pivots = [succ_h[x] for x in req_in] + [pred_h[x] for x in req_out]
        pivot = min(pivots,key=len) if pivots else None
        pool = (sorted((x for x in pivot if x in choices_set[c]),key=group_index.__getitem__)
                if pivot is not None and len(pivot)<len(choices[c]) else choices[c])
        for b in pool:
            if b in used:
                continue
            counter["candidate_node_checks"] += 1
            if counter["candidate_node_checks"] > limit:
                raise SearchLimit
            if (g.nodes[a]["color"]!=h.nodes[b]["color"]
                or pred_g[a].get(a)!=pred_h[b].get(b)
                or req_in!={x:r for x,r in pred_h[b].items() if x in used}
                or req_out!={x:r for x,r in succ_h[b].items() if x in used}):
                continue
            mapping[a]=b
            used.add(b)
            if walk(i+1):
                return True
            used.remove(b)
            del mapping[a]
        return False

    prev=sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(prev,len(order)+500))
        return mapping if walk(0) else None
    finally:
        sys.setrecursionlimit(prev)


def exact(g, h, gh, hh, stats, *, max_checks=250_000, max_nodes=2500):
    if gh != hh:
        stats["invariant_rejections"] += 1
        return False, "DISTINGUISHED_BY_INVARIANT"
    def checked(m):
        return (set(m) == set(g) and set(m.values()) == set(h)
                and all(g.nodes[n]["color"] == h.nodes[m[n]]["color"] for n in g)
                and {(m[a], m[b], d["relation"]) for a,b,d in g.edges(data=True)}
                == {(a,b,d["relation"]) for a,b,d in h.edges(data=True)})

    if max_checks > 0:
        # Posit a map within filtered partitions; accept it only when the
        # original node types and all directed typed edges match exactly.
        groups = []
        for graph in (g,h):
            partitions = defaultdict(list)
            for n,d in graph.nodes(data=True):
                partitions[d["filter"]].append(n)
            groups.append(partitions)
        a,b = groups
        if a.keys()==b.keys() and all(len(a[k])==len(b[k]) for k in a):
            guessed = {x:y for k in a for x,y in zip(a[k],b[k])}
            if checked(guessed):
                stats["direct_bijections"] += 1
                return True, "CHECKED_BIJECTION"
    if max(len(g), len(h)) > max_nodes:
        stats["unresolved_node_limit"] += 1
        return None, "NODE_LIMIT"
    stats["exact_backtracking_searches"] += 1
    checks = Counter()
    try:
        groups = defaultdict(list)
        for n,d in h.nodes(data=True):
            groups[d["filter"]].append(n)
        # Equal graph filter hashes can collide. Reject mismatching partitions
        # independently before the complete search, rather than trusting the hash.
        if Counter(d["filter"] for _,d in g.nodes(data=True)) != Counter({k:len(v) for k,v in groups.items()}):
            stats["invariant_rejections"] += 1
            return False,"DISTINGUISHED_BY_INVARIANT"
        witness = bounded_bijection(g,h,groups,checks,max_checks)
        match = witness is not None
        if match:
            require(checked(witness), "invalid exact bijection")
        stats["exact_isomorphic" if match else "exact_nonisomorphic"] += 1
        return match, "CHECKED_BIJECTION" if match else "EXACT_SEARCH_EXHAUSTED"
    except (SearchLimit, RecursionError) as e:
        stats["unresolved_search"] += 1
        return None, type(e).__name__
    finally:
        stats["candidate_node_checks"] += checks["candidate_node_checks"]


PROJECTIONS = {
    "event_actor_roles_and_reuse": ("TA", ()),
    "ownership_with_actor_roles": ("TAE", ()),
    "same_minute_event_groups": ("TM", ()),
    "actor_bundle_membership_unordered": ("TAB", ("NEXT_SELECTED",)),
    "actor_bundle_membership_and_order": ("TAB", ()),
    "joint_structure_without_ownership": ("TABM", ()),
    "joint_structure_without_order": ("TABME", ("NEXT_SELECTED",)),
    "joint_structure_without_global_same_minute": ("TABE", ()),
}


def prepared_projections(g):
    output = {}
    for name, (families, drop) in PROJECTIONS.items():
        a = project(g, families, drop)
        output[name] = a, prepare(a)
    return output


def projection_results(g, h, stats, *, prepared=None):
    left, right = prepared if prepared is not None else (prepared_projections(g), prepared_projections(h))
    result = {}
    for name in PROJECTIONS:
        a, gh = left[name]
        b, hh = right[name]
        value, method = exact(a, b, gh, hh, stats)
        result[name] = dict(equivalent=value, method=method)
    val = {k: v["equivalent"] for k, v in result.items()}
    reasons = [k for k, v in val.items() if v is False and not k.startswith("joint_")]
    if val["joint_structure_without_ownership"] is True:
        reasons.append("ownership_required_to_distinguish_full_graphs")
    if val["joint_structure_without_order"] is True:
        reasons.append("order_required_to_distinguish_full_graphs")
    if val["joint_structure_without_global_same_minute"] is True:
        reasons.append("global_same_minute_required_to_distinguish_full_graphs")
    if val["event_actor_roles_and_reuse"] is True and val["ownership_with_actor_roles"] is False:
        reasons.append("ownership_partition_differs_given_same_actor_incidence")
    if val["actor_bundle_membership_unordered"] is True and val["actor_bundle_membership_and_order"] is False:
        reasons.append("order_differs_given_same_unordered_actor_bundles")
    if not reasons:
        reasons.append("joint_typed_structure_differs_or_partial_probe_unresolved")
    return reasons, result


def summary(xs):
    return dict(n=len(xs), min=min(xs), median=median(xs), max=max(xs)) if xs else None


def description(events, focal, owners, roles, anchor_ids, source_coverage, *, source_minutes=None):
    by_account = defaultdict(lambda:defaultdict(list))
    for i, e in sorted(events.items()):
        for a in sorted({e["source"], e["target"]}):
            by_account[a][e["minute"]].append(dict(txid=i, role=role(a,e)))
    timelines = {}
    transitions = defaultdict(list)
    for a, ms in sorted(by_account.items()):
        minutes = sorted(ms)
        source = (source_minutes or {}).get(a)
        pos = {t:i for i,t in enumerate(source)} if source is not None else None
        edges = []
        for t, u in pairwise(minutes):
            delay = lag(t,u)
            require(delay > 0, "same minute forced into a transition")
            starts, ends = ({x["role"] for x in ms[k]} for k in (t,u))
            skipped = pos[u] - pos[t] - 1 if pos is not None else None
            edges.append(dict(from_minute=t,to_minute=u,gap_minutes=delay,
                              skipped_source_bundles=skipped,
                              next_observed_in_retained_source=(skipped == 0 if skipped is not None else None)))
            for r in sorted(starts):
                for q in sorted(ends):
                    transitions[(a,r,q)].append(delay)
        timelines[a] = dict(owner_entity=owners.get(a),
                            source_coverage=source_coverage.get(a,"UNKNOWN_NO_HISTORY"),
                            bundles=[dict(minute=t, unordered_entries=ms[t]) for t in minutes],
                            next_selected=edges)
    ordered = sorted(e["minute"] for e in events.values())
    inbound = [e for e in events.values() if role(focal,e) == "Receive"]
    from_first = sorted(lag(ordered[0],e["minute"]) for e in inbound)
    right = 0
    peak = 0
    for left, minute in enumerate(from_first):
        while right < len(from_first) and from_first[right] < minute + 15:
            right += 1
        peak = max(peak,right-left)
    senders = Counter(e["source"] for e in inbound)
    profile = dict(observed_span_minutes=lag(ordered[0],ordered[-1]),
        first_minute=ordered[0],last_minute=ordered[-1],focal_nonself_inbound=len(inbound),
        focal_inbound_peak_15m_half_open=peak if inbound else None,
        repeating_focal_inbound_senders=sum(v>1 for v in senders.values()),
        focal_waiting_minutes=summary([x["gap_minutes"] for x in timelines[focal]["next_selected"]]),
        role_transition_gap_minutes=[dict(account=a,from_role=r,to_role=q,minutes=summary(v))
                                     for (a,r,q),v in sorted(transitions.items())],
        offsets_from_anchors={str(i):{str(j):lag(events[i]["minute"],e["minute"])
                                      for j,e in sorted(events.items())} for i in sorted(anchor_ids)})
    groups = defaultdict(list)
    for i,e in sorted(events.items()):
        groups[e["minute"]].append(i)
    return dict(physical_txids=sorted(events), event_roles=roles, focal=focal,
        anchor_txids=sorted(anchor_ids), timelines=timelines,
        same_minute_unordered_groups=[dict(minute=t,txids=ids) for t,ids in sorted(groups.items()) if len(ids)>1],
        temporal_profile=profile, partial_order=ORDER)
