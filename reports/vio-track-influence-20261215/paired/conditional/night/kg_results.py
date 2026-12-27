"""Populate the original experiment plans from audited public summary files on the project VM."""
import csv
from pathlib import Path
root='results/track-influence-20261215/paired/conditional/night'
d=Path(root)
def load(k):return list(csv.DictReader((d/(k+'.csv')).open()))
def read(k,**filters):return next(r for r in load(k) if all(r[x]==str(y) for x,y in filters.items()))
records=load('results')
r={(x['ds'],x['variant']):x for x in records}
def v(ds,variant,field='ape_m'):return float(r[ds,variant][field])
def get(m):return v('m3ed',m)
def raw(key,filename):return '- {kind: '+key+", uri: 'proj://"+root+'/'+filename+"'}\n"
links=raw('runs','results.csv')+raw('report','twig-spatial.pdf')+raw('source','twig-spatial-sources.zip')
todo={}
def plan(name,numbers,summary,detail='overview'):
 p=Path('kg/nodes/exp/twig-spatial-'+name+'-20261216.md')
 s=p.read_text()
 assert 'status: planned' in s
 block='metrics:\n'+''.join(f'  {k}: {round(val,7)}\n' for k,val in numbers.items())+'raw:\n'+links+raw('detail',detail+'.csv')
 todo[p]=s.replace('status: planned','status: done',1).replace('\n---\n','\n'+block+'---\n',1).rstrip()+'\n\n'+summary+'\n'
B,U,G,H='balanced','singleNormalized','singleGuard','dualGuard'
scenes=['m3ed','sand','ponds']
near=read('neighbors',position='source',px=20,matching='q+location+flow',subset='all')
plan('capture',dict(m3ed_pairs=int(near['n']),near=float(near['near']),control=float(near['control']),gap_low=float(near['lo']),gap_high=float(near['hi']),same_direction=float(near['sign_given_bad'])), 'Matched nearest neighbors among observations with >2 px epipolar discrepancy. Same frame pair, q bin, comparable flow magnitude and radius from image center. A proxy rather than labeled point tracks. See detrend.csv for removal of a frame-wise field.','neighbors')
plan('peers',{m:get(m) for m in ['peergate','gate85','count','shuffled','peersoft']},'The nearest peer rule did not beat the simpler threshold on Tree Tunnel.')
plan('field',{m:get(m) for m in ['field','fieldgate','fieldperm','individual','fieldscalar','shared']},'A fitted block displacement did not improve the prior shared model. The controlled perturbation test in local.csv is a separate fixed-rotation diagnostic.','local')
plan('rays',dict(gate85_m=get('gate85'),raysoft_m=get('raysoft'),**{ds+'_auc':float(read('transfer',ds=ds,px=2,method='rays')['auc']) for ds in scenes}),'The geometry feature transfers as an epipolar-discrepancy classifier. High AUC does not establish a trajectory gain.','transfer')
plan('density',{m:get(m) for m in ['singleDensity','singleNormalized','singleScalar','singleShuffle0','singleShuffle1','singleShuffle2','singleShuffle3']},'APE on development Tree Tunnel. A diagonal redistribution was more effective here than decreasing all weights together.')
plan('normalized',{ds+'_m':v(ds,U) for ds in ['m3ed','rosario','summer','winter','garden','park','grass1','grass2','rough','sand','ponds']},'Always-on discount harms summer and park. Raw M3ED Sand and Ponds use uncorrected SGBM. Check stereocontrol for the calibration comparison.')
plan('adaptive',dict(ape_balanced=get(B),ape_single=get(G),ape_dual=get(H),ape_unit=get('dualUnit'),ape_shuffle=get('dualShuffle'),same_step_shuffle=float(read('crossed',ds='m3ed',A='dualShuffle',B=H)['ape_m']),dual_fps=v('m3ed',H,'fps'),updates_share=v('m3ed',G,'activated')),'Tree Tunnel control on an identical step stream preserved the large orientation gain. Dual vs single branches have small numerical discrepancies. Other routes show no consistent gain. dualSoft was not run.','crossed')
plan('rgbd',{ds+'_'+key:v(ds,k,m) for ds in ('grass1','grass2','rough') for key,k,m in [('ape',B,'ape_m'),('trigger',G,'activated'),('single_fps',G,'fps'),('dual_fps',H,'fps')]},'Zero triggered updates on all three. Every third input RGB-D image, predecoded, zero evaluation lever assumed. Rough Road misses input rate in dual mode. Not a Scout deployment.')
for ds,k in [('sand','transfer'),('ponds','ponds')]:
 plan(k,dict(poses=int(r[ds,B]['poses']),raw_ape_m=v(ds,B),raw_dual_m=v(ds,H),calibrated_ape_m=v(ds+'Cal',B),pair_gain_nats=float(read('logscore',ds=ds,limit=80)['diagonal']),active=v(ds,G,'activated')),'Raw and calibrated comparisons kept separate. The original Tree Tunnel stereo correction was keyed to the exact input manifest.','logscore')
plan('direction',{ds+'_'+key:float(read('direction_control',ds=ds,method=key)['mean']) for ds in scenes for key in ['standard','correlated','mean_permutation','global']},'Mean unsigned axis error in degrees with gyro rotation. The spatial kernel does not beat shuffled correlations. A post-hoc shared image shift improved the axis estimate in isolation.','direction_control')
plan('commonmode',{ds+'_'+m:float(read('replay',ds=ds,source=m,age=3,variant='common')['ape_m']) for ds in scenes for m in [B,H]},'Reorienting two published steps increased APE in the three primary raw-series tests. Offline replay with capture observations.','replay')
w=[f'warm{i:02d}Cal' for i in [0,1,2,9,10,19,20]]
plan('restarts',dict(starts=len(w),min_dual=min(v(ds,H) for ds in w),max_dual=max(v(ds,H) for ds in w),wins=sum(v(ds,H)<v(ds,B) for ds in w),min_gain_pct=min(100*(1-v(ds,H)/v(ds,B)) for ds in w),max_gain_pct=max(100*(1-v(ds,H)/v(ds,B)) for ds in w)),'Seven overlapping starts of one route, same 993 scored poses. Original shortened manifests lacked the historical correction. The warmXXCal repeats isolate initialization sensitivity.','camera')
plan('stereocontrol',dict(raw_tunnel=v('warm00',B),cal_tunnel=v('warm00Cal',B),raw_sand=v('sand',B),cal_sand=v('sandCal',B),noise_sand=v('sandNoise',B),raw_ponds=v('ponds',B),cal_ponds=v('pondsCal',B),noise_ponds=v('pondsNoise',B)),'Preserved historical +1.5px correction only for the same rectified stereo setup. Distinguish correction from the transfer of nominal gyro noise and from the effect of spatial weights.','camera')
plan('offset',{ds+'_'+m:v(ds+'Rolling',m) for ds in scenes for m in [B,H]},'Two-pass experiment using earlier logged observations, raw gyro and raw SGBM alone to construct a lagged median trace. Timing excludes precomputation.','offsets')
assert len(todo)==15
def finding(name,claim,refs,body):
 p=Path('kg/nodes/finding/twig-'+name+'-20261216.md')
 assert not p.exists()
 s="---\nstatus: tentative\nreview: draft\nauthor: codex\ndate: 2026-12-16\nclaim: '"+claim+"'\nevidence:\n"
 for ref in refs:s+="- {id: exp/twig-spatial-"+ref+"-20261216, rel: supports}\n"
 todo[p]=s+'raw:\n'+links+'---\n'+body+'\n'
finding('conditional-density','На Tree Tunnel перераспределение весов влияет на ориентацию при фиксированных шагах. Перенос выигрыша на другие маршруты пока не подтверждён.',['normalized','adaptive','restarts','rgbd','transfer','ponds'],'M3ED Tree Tunnel 2.087 to 1.607 m versus Balanced. A fixed B transport with shuffled A gives 1.884 m. The primary condition never triggered on the three M3DGR records. Retain Balanced as a reference.')
finding('spatial-errors','На трёх записях M3ED отклонения соседних точек от эпиполярной линии зависимы. Более точное описание этой зависимости само по себе не гарантирует улучшения траектории.',['capture','direction','commonmode','rays','field','peers','density'],'The common-mode hypothesis helped direction estimation relative to standard ray intersection. Direct rotation of emitted steps failed in the first test. With fixed stereo correction the gains on Sand and Ponds were small.')
finding('rig-offset','Калибровка диспаратности Tree Tunnel зависит от хеша полного манифеста. Изменение начала записи может незаметно выключить поправку, сильно меняя ошибку масштаба.',['stereocontrol','restarts','offset'],'Keep stereo corrections explicit and check camera identity. Do not apply a stereo correction to Scout RGB-D. See camera.csv for matched APE controls.')
for p,s in todo.items():p.write_text(s)
print('Updated',len(todo))
