#!/usr/bin/env python3
"""Meaningful regression tests for chronological, deduplicated cycle evidence."""
import importlib.util
from pathlib import Path
import pandas as pd
s=importlib.util.spec_from_file_location('cx',Path(__file__).with_name('cycle_execution_evidence.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def e(i,t,a,b,c='USD',v=10):return {'txid':i,'minute':pd.Timestamp('2022-09-02')+pd.Timedelta(minutes=t),'source':a,'target':b,'pcurrency':c,'rcurrency':c,'paid':v,'received':v}
def main():
 owners={'A':'E1','B':'E2','C':'E3'};p=[e(1,1,'A','B'),e(2,2,'B','C'),e(3,3,'C','A')];paths,_,stop=m.enum_paths('A',list(reversed(p)));assert len(paths)==1 and not stop;f=m.calculate('A',paths,True,owners);assert f['cyx_focal_SR_pair_count_lower']==1 and f['cyx_focal_RS_pair_count_lower']==0 and f['cyx_peer_RS_pair_count_lower']==2 and f['cyx_focal_SR_gap_median_min']==2;assert f['cyx_peer_same_currency_fraction']==1
 middle=m.calculate('B',paths,True,owners);assert middle['cyx_focal_RS_pair_count_lower']==1 and middle['cyx_focal_SR_pair_count_lower']==0
 ties=[e(1,1,'A','B'),e(2,1,'B','C'),e(3,3,'C','A')];assert m.enum_paths('A',ties)[0]==[]
 _,_,stopped=m.enum_paths('A',p,edge_cap=0);assert stopped
 partial=m.calculate('A',paths,False,owners);assert partial['cyx_observed_path_count_lower']==1 and partial['cyx_focal_SR_pair_fraction'] is None and partial['cyx_peer_same_currency_fraction'] is None
 fx=[e(1,1,'A','B','USD'),e(2,2,'B','C','EUR'),e(3,3,'C','A','EUR')];q=m.calculate('A',[fx],True,owners);assert q['cyx_peer_same_currency_fraction']==0.5 and q['cyx_peer_comparable_amount_ratio_median']==1
 p2=[e(4,4,'A','B'),e(5,5,'B','C'),e(6,6,'C','A')];assert m.nonoverlap([p,p2])==2;assert m.calculate('A',[p,p2],True,owners)['cyx_same_variant_disjoint_windows']==1
 overlap=[e(7,2,'A','B'),e(8,3,'B','C'),e(9,4,'C','A')];assert m.nonoverlap([p,overlap])==1 and m.calculate('A',[p,overlap],True,owners)['cyx_same_variant_disjoint_windows'] is None
 renamed=[e(101,31,'X','Y'),e(102,32,'Y','Z'),e(103,33,'Z','X')];assert m.variant(p,'A',owners)==m.variant(renamed,'X',{'X':'j','Y':'k','Z':'l'});assert m.variant(p,'A',owners)!=m.variant(p,'A',{'A':'E1','B':'E1','C':'E3'})
 print('PASS: chronological cycle, focal closure/relay, same-minute uncertainty, cap, nonoverlap, currency, and ID-invariant path variants')
if __name__=='__main__':main()
