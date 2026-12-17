#!/usr/bin/env python3
"""Synthetic tests for focal rotation, shared physical identities and ties."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
assert len(sys.argv)==2
binary=Path(sys.argv[1]).resolve()
def run(n,edges,roots,budget=None):
 with tempfile.TemporaryDirectory() as d:
  p=Path(d);edges=sorted(edges,key=lambda x:(x[0],x[2],x[3]));counts=np.bincount([x[0] for x in edges],minlength=n);off=np.r_[0,np.cumsum(counts)].astype('uint64')
  for name,a in [('o',off),('d',np.array([x[1] for x in edges],dtype='uint32')),('m',np.array([x[2] for x in edges],dtype='int32')),('t',np.array([x[3] for x in edges],dtype='int64')),('e',np.arange(1,n+1,dtype='uint32')),('r',np.array(roots,dtype='uint32'))]:a.tofile(p/name)
  subprocess.run([str(binary),*[str(p/x) for x in ['o','d','m','t','e','r','out']],*([str(budget)] if budget else [])],check=True,timeout=20);return [json.loads(x) for x in (p/'out').read_text().splitlines()]
e=[(0,1,30,1),(1,2,10,2),(2,0,20,3)];r=run(3,e,[0,1,2]);assert all(x['complete'] and x['hops'][1]['count_lower_bound']==1 for x in r);assert all(set(x['hops'][1]['best_txids'])=={1,2,3} for x in r)
r=run(2,[(0,1,10,4),(1,0,10,5)],[0]);assert r[0]['complete'] and r[0]['same_minute_candidates_skipped'] and r[0]['hops'][0]['count_lower_bound']==0
e=[(i,(i+1)%7,10+i,100+i) for i in range(7)];r=run(7,e,[0,3]);assert all(x['hops'][5]['count_lower_bound']==1 for x in r)
r=run(1,[(0,0,i,i) for i in range(6)],[0],5);assert not r[0]['complete']
print('PASS: root rotation, physical TX identity, 7-hop, equal-minute uncertainty, search cap')
