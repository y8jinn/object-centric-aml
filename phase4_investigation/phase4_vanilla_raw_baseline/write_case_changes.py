#!/usr/bin/env python3
"""Produce per-case comparisons only from the post-freeze linked review file."""
import csv,json
from pathlib import Path
O=Path(__file__).resolve().parent
rows=json.loads((O/'THREE_ARM_LINKED_REVIEWS_V2.json').read_text());idx={(x['type'],x['case'],x['arm']):x for x in rows}
eligible={(x['type'],x['case']):x['eligible_claim_ids'] for x in json.loads((O/'RETENTION_ELIGIBILITY.json').read_text())}
manifest=json.loads((O/'REQUEST_MANIFEST.json').read_text())
definitions={'materiality':({'M1','M2'},{'M0'},False),'unsupported_suspicion':({'YES'},{'NO'},False),'unjustified_exclusion':({'YES'},{'NO'},False),'counter_evidence':({'PASS'},{'PARTIAL','FAIL'},True),'investigation_action':({'PASS'},{'PARTIAL','FAIL'},True)}
def change(a,b,positive,negative,good_positive):
 if a not in positive|negative or b not in positive|negative:return 'NOT_COMPARABLE'
 av=a in positive;bv=b in positive
 if av==bv:return 'UNCHANGED_BINARY'
 return 'IMPROVED' if (bv and good_positive) or (not bv and not good_positive) else 'WORSENED'
with (O/'CASE_METRIC_CHANGES_V2.csv').open('x',newline='') as f:
 w=csv.writer(f);w.writerow(['type','case_id','metric','A_status','B_status','C_status','A_to_B','B_to_C','A_to_C'])
 for e in manifest:
  typ=e['type'];case=e['case_id'];rr={arm:idx.get((typ,case,arm)) for arm in ('A','B','C')}
  for metric,(pos,neg,good) in definitions.items():
   s={arm:(rr[arm]['statuses'].get(metric,'NOT_ASSESSABLE') if rr[arm] else 'NOT_ASSESSABLE') for arm in rr}
   w.writerow([typ,case,metric,s['A'],s['B'],s['C'],change(s['A'],s['B'],pos,neg,good),change(s['B'],s['C'],pos,neg,good),change(s['A'],s['C'],pos,neg,good)])
  opportunities={arm:{x['claim_id']:x['status'] for x in rr[arm]['retention']} if rr[arm] else {} for arm in rr}
  for claim in eligible[typ,case]:
   s={arm:opportunities[arm].get(claim,'NOT_ASSESSABLE') for arm in rr};pos={'RETAINED'};neg={'OMITTED'}
   w.writerow([typ,case,'retention:'+claim,s['A'],s['B'],s['C'],change(s['A'],s['B'],pos,neg,True),change(s['B'],s['C'],pos,neg,True),change(s['A'],s['C'],pos,neg,True)])
print('CASE_METRIC_CHANGES_WRITTEN',len(manifest),'cases')
