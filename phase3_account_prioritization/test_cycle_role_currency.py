#!/usr/bin/env python3
"""Check account roles and currency comparisons on selected Cycle transfers."""
import importlib.util
from pathlib import Path
import pandas as pd
s=importlib.util.spec_from_file_location('candidate',Path(__file__).with_name('cycle_role_currency.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def main():
 assert len(m.FEATURES)==len(set(m.FEATURES))==7 and all(x.startswith('cyx_') for x in m.FEATURES)
 rows=[{'outer_fold':1,'inner_fold':i,'candidate':name,'valid_positives':n,'AP':score} for i,n in [(1,3),(2,7)] for name,score in [('BASE_CONTEXT',.7),('ROLE_MONEY',.7)]];data=pd.DataFrame(rows);choice,v=m.choose_inner(data,1);assert choice=='BASE_CONTEXT' and v['BASE_CONTEXT']==v['ROLE_MONEY'];data.loc[(data.candidate=='ROLE_MONEY')&(data.inner_fold==2),'AP']=.8;choice,_=m.choose_inner(data,1);assert choice=='ROLE_MONEY'
 try:m.choose_inner(data[data.inner_fold==1],1)
 except AssertionError:pass
 else:raise AssertionError('missing inner fold must stop selection')
 print('PASS: fixed seven pre-existing Cycle features, inner-only weighting, baseline tie, incomplete inner-fold stop')
if __name__=='__main__':main()
