#!/usr/bin/env python3
"""Train the prespecified HI-Medium sensitivity arms on retained rows."""
import gc,hashlib,json,os,psutil,resource,runpy,shutil,sys,threading,time,types
from pathlib import Path
import numpy as np,pandas as pd,xgboost as xgb
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;B=R/'outputs/amlworld_hi_medium_validation_v1';SRC=R/'src/li_overall_supervised.py'; D=B/'13_overall_models'; CO=O/'COHORT_AND_PURGE.parquet'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def guard(mode):
 proc=psutil.Process(os.getpid())
 def watch():
  while True:
   rss=proc.memory_info().rss;free=psutil.virtual_memory().available;disk=shutil.disk_usage(O).free
   if rss>90*1024**3 or free<32*1024**3 or disk<12*1024**3:
    save(O/f'RESOURCE_STOP_{mode}.json',{'rss':rss,'host_available':free,'disk_free':disk,'max_rss':90*1024**3,'min_host_available':32*1024**3,'min_disk':12*1024**3});os._exit(75)
   time.sleep(2)
 threading.Thread(target=watch,daemon=True).start()
def main(mode):
 assert mode in ('TIME_REDUCED','DIRECT_WITNESS_PURGE','TIME_REDUCED_PLUS_DIRECT_WITNESS_PURGE');v=json.loads((O/'MEMBERSHIP_VALIDATION.json').read_text());assert v['status']=='PASS' and sha(CO)==v['output_sha256']
 ct=json.loads((O/'CONTRACT.json').read_text());assert sha(SRC)==ct['input_sha256'][str(SRC.relative_to(R))]
 for p,h in ct['input_sha256'].items():assert sha(R/p)==h,p
 traincontract=O/'TRAIN_CONTRACT.json';spec={'source':sha(SRC),'this_script':sha(Path(__file__)),'experiment_contract':sha(O/'CONTRACT.json'),'membership':sha(CO),'validation':sha(O/'MEMBERSHIP_VALIDATION.json'),'source_features':sha(D/'FEATURES.json'),'models':{'M0':860,'M2':883,'M3':995},'modes':['TIME_REDUCED','DIRECT_WITNESS_PURGE','TIME_REDUCED_PLUS_DIRECT_WITNESS_PURGE'],'train':'original 200 trees depth 6 learning rate .1, fold seed, train-only scale_pos_weight','no_early_stopping':True,'raw_minute_features_removed_in_time_modes':[0,1,2,3],'memory_guard_rss_gib':90,'min_host_avail_gib':32,'min_disk_gib':12,'cohort_and_features':'posthoc subset and original full-network features; not independently isolated'}
 if traincontract.exists():assert json.loads(traincontract.read_text())==spec
 else:save(traincontract,spec)
 guard(mode);text=SRC.read_text()
 for a,b in [('amlworld_li_small_validation_v1','amlworld_hi_medium_validation_v1'),('LI-Small','HI-Medium'),('2022-09-17 15:29','2022-09-28 15:59'),('540566','1671263'),('4864','40528')]:text=text.replace(a,b)
 m=types.ModuleType('medium_819_sensitivity');m.__file__=str(SRC);m.__name__='medium_819_sensitivity';exec(compile(text,str(SRC),'exec'),m.__dict__);u,X=m.assemble(True);c=pd.read_parquet(CO);assert len(u)==1671263 and np.array_equal(u.account_id.to_numpy(),c.account_id.to_numpy()) and np.array_equal(u.fold.to_numpy(),c.fold.to_numpy()) and np.array_equal(u.label.to_numpy(),c.label.to_numpy())
 if mode!='DIRECT_WITNESS_PURGE':X[:,0:4]=np.nan
 y=u.label.to_numpy(int);fold=u.fold.to_numpy(int);eligible=c.eligible.to_numpy(bool);bad=c.bad_fold_bits.to_numpy(np.uint8);groups=u.group_id.to_numpy(str);factory=runpy.run_path(str(R/'src/gfp_account_projection_baseline.py'))['make_gfp_booster'];assert xgb.__version__=='3.2.0'; print('READY',mode,'shape',X.shape,'rss_mib',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),flush=True)
 for f in range(1,6):
  train=(fold!=f); valid=(fold==f)
  if mode!='DIRECT_WITNESS_PURGE':train &= eligible;valid &= eligible
  if mode!='TIME_REDUCED':train &= (bad & (1<<(f-1)))==0
  tr=np.flatnonzero(train);va=np.flatnonzero(valid);assert y[tr].sum()>0 and y[va].sum()>0 and not (set(groups[tr])&set(groups[va]))
  for arm,width in spec['models'].items():
   tag=f'{mode}_{arm}_F{f}';mp=O/f'MODEL_{tag}.json';pp=O/f'PRED_{tag}.npy';rp=O/f'RUN_{tag}.json'
   if rp.exists():
    row=json.loads(rp.read_text());assert sha(mp)==row['model_sha256'] and sha(pp)==row['prediction_sha256'];print('RESUME',tag,flush=True);continue
   if mp.exists() or pp.exists():raise RuntimeError('Incomplete checkpoint requires inspection: '+tag)
   start=time.monotonic();mod,model_spec=factory('xgboost',20260807+f,y[tr]);mod.fit(X[tr,:width],y[tr]);pred=mod.predict_proba(X[va,:width])[:,1];assert np.isfinite(pred).all() and len(pred)==len(va);mod.save_model(str(mp));np.save(pp,pred,allow_pickle=False)
   replay=xgb.XGBClassifier();replay.load_model(str(mp));delta=float(np.max(np.abs(pred-replay.predict_proba(X[va,:width])[:,1])));assert delta<=1e-7
   row={'condition':mode,'model':arm,'fold':f,'train':int(len(tr)),'train_positive':int(y[tr].sum()),'valid':int(len(va)),'valid_positive':int(y[va].sum()),'seed':20260807+f,'model_spec':model_spec,'seconds':round(time.monotonic()-start,2),'peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),'replay_max_diff':delta,'model_sha256':sha(mp),'prediction_sha256':sha(pp)};save(rp,row);print('FIT',tag,'seconds',row['seconds'],'rss_mib',row['peak_rss_mib'],flush=True);del mod,replay,pred;gc.collect()
 save(O/f'COMPLETE_{mode}.json',{'status':'PASS','runs':15,'membership_sha256':sha(CO),'train_contract_sha256':sha(traincontract)})
if __name__=='__main__':main(sys.argv[1])
