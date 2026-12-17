#!/usr/bin/env python3
"""Check generalized Cycle context on synthetic transfer histories."""
import importlib.util,runpy,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[1];s=importlib.util.spec_from_file_location('cy',R/'src/cycle_generalized_context.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);legacy=runpy.run_path(str(R/'src/evaluate_cycle_5hop_context.py'));names=__import__('json').loads((R/'config/cycle_5hop_context_protocol_v1.json').read_text())['context_features']
class TestContext(unittest.TestCase):
 def history(self,n):
  r=tuple(chr(65+i) for i in range(n));h={}
  for i in range(n):h[(r[i],r[(i+1)%n])]=([1500+i,1510+i,1510+i],[2.+i,3.+i,5.+i])
  return r,h
 def test_fivehop_matches_original(self):
  r,h=self.history(5);new,_,_=m.calc(r,h,names);old=legacy['route_values'](r,h,1440)
  for n in names:self.assertAlmostEqual(new[n],old[n])
 def test_rotation_and_same_minute_permutation(self):
  for n in (2,3,5):
   r,h=self.history(n);a,_,_=m.calc(r,h,names);rot=r[1:]+r[:1];b,_,_=m.calc(rot,h,names)
   perm={p:(s, [v[0],v[2],v[1]]) for p,(s,v) in h.items()};c,_,_=m.calc(r,perm,names)
   for k in names:self.assertAlmostEqual(a[k],b[k]);self.assertAlmostEqual(a[k],c[k])
 def test_target_anchor_and_no_future(self):
  r,h=self.history(2);h[(r[0],r[1])]=([30,1400,1500,9999],[1,2,3,99]);v,a,st=m.calc(r,h,names);self.assertEqual(a,1501);self.assertEqual(st,[1500,1501]);self.assertNotIn(9999,st)
if __name__=='__main__':unittest.main(verbosity=2)
