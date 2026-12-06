"""GT length substitution, preserving saved displacement directions; CPU diagnostic."""
import hashlib,json,subprocess,time
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/m3ed-length-oracle-20261206'
SAVED=ROOT/'results/m3ed-sparse-stereo-20261205'
LIVE=ROOT/'results/depth-research-5h-20261204/gpu/jobs/m3ed/live_all/full'
GT=ROOT/'results/baseline-suite-20261127/depth_matrix/prepared/m3ed-lk/gt_tum.txt'
VARIANTS=['baseline','native_step','chord_1s','chord_3s','chord_9s']
SOURCES=['first_proposal','raw','dynamic']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def interp(t,p,q):return np.column_stack([np.interp(q,t,p[:,i]) for i in range(3)])
def score(p,g):
 x=p-p.mean(0);y=g-g.mean(0);u,_,vt=np.linalg.svd(x.T@y)
 rot=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
 x=x@rot;error=x-y;scale=float(np.sum(x*y)/np.sum(x*x))
 return dict(APE_m=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),Sim3_m=float(np.sqrt(np.mean(np.sum((scale*x-y)**2,axis=1)))),global_GT_scale=scale)
def nodepath(source,variant):return ROOT/'kg/nodes/exp'/f'm3ed-length-oracle-{source.replace("_","-")}-{variant.replace("_","-")}-20261206.md'
def register():
 OUT.mkdir(exist_ok=True)
 files=[GT,LIVE/'gyro_online/heading/matched_position_eval.txt']+[SAVED/f'scale-replay-{s}.txt' for s in SOURCES]
 config=dict(where='User Mac CPU numpy; GPU not used',code='tools/m3ed_root_cause/length_oracle.py',data='M3ED full saved causal SP/CT3 gyro-heading;1027 input frames,993 output poses;123.12s recording',inputs='Saved trajectories, original rectified stereo SGBM depth and gyro used by original method; accelerometer OFF. GT only enters this diagnostic.',method='Replace displacement norm by GT chord norm, retaining its original direction. Native pose intervals or nonoverlapping1/3/9s windows. Window boundaries split native segments; common positive gain per window. No GT endpoint resets.',eval='Same1191 GT stamps; original full GT interpolation, no extrapolation; one SE3 whole route fixed scale1. Baseline/globalSim3 diagnostic included.',limits='Local CPU only; n1; GT oracle is not an estimator, not a strict APE bound; scale cannot fix directions. All variants fixed before scoring.',authorization='User daвай following proposal to replace local lengths with GT lengths on M3ED')
 setup=dict(config=config,sources=SOURCES,variants=VARIANTS,input_SHA256={str(p.relative_to(ROOT)):sha(p) for p in files},code_SHA256=sha(Path(__file__)),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),registered_unix=time.time())
 (OUT/'setup.json').write_text(json.dumps(setup,indent=2,ensure_ascii=False))
 for s in SOURCES:
  for v in VARIANTS:
   node=dict(status='planned',review='draft',date='2026-12-06',author='codex',config=dict(config,source=s,variant=v),based_on=['finding/m3ed-fixed-gain-prefix-matches-dynamic-20261205'],raw=[dict(kind='setup',uri='proj://results/m3ed-length-oracle-20261206/setup.json')])
   p=nodepath(s,v);assert not p.exists(),p
   p.write_text('---\n'+yaml.safe_dump(node,sort_keys=False,allow_unicode=True)+'---\nPreregistered GT diagnostic. No estimator changes.\n')
 print('Registered15 CPU variants before scores')
def run():
 setup=json.loads((OUT/'setup.json').read_text())
 for rel,h in setup['input_SHA256'].items():assert sha(ROOT/rel)==h
 assert sha(Path(__file__))==setup['code_SHA256']
 started=time.perf_counter();gt=np.loadtxt(GT);matched=np.loadtxt(LIVE/'gyro_online/heading/matched_position_eval.txt')[:,:7]
 ts=matched[:,0];truth=matched[:,4:7];np.testing.assert_allclose(interp(gt[:,0],gt[:,1:4],ts),truth,atol=2e-6)
 results=[];checks=[]
 for s in SOURCES:
  tr=np.loadtxt(SAVED/f'scale-replay-{s}.txt');t=tr[:,0];p=tr[:,1:4]
  assert t[0]<=ts[0] and ts[-1]<=t[-1]
  # Native output extends slightly past GT at the end. Split at the first/last
  # matched GT stamps, preserving every matched evaluation position exactly.
  support=np.unique(np.r_[ts[0],t[(t>ts[0])&(t<ts[-1])],ts[-1]])
  p=interp(t,p,support);t=support
  assert gt[0,0]<=t[0] and t[-1]<=gt[-1,0]
  baseline=score(interp(t,p,ts),truth)
  expected=json.loads((SAVED/'scale-diagnostic.json').read_text())['replays'][s]['APE_m']
  assert abs(baseline['APE_m']-expected)<2e-6,(s,baseline,expected)
  for v in VARIANTS:
   assert nodepath(s,v).exists()
   boundaries=t if v in ('baseline','native_step') else np.r_[np.arange(t[0],t[-1],float(v.split('_')[1][:-1])),t[-1]]
   q=np.unique(np.r_[t,boundaries]);positions=interp(t,p,q);steps=np.diff(positions,axis=0)
   gains=[];windows=[]
   for a,b in zip(boundaries[:-1],boundaries[1:]):
    e=interp(t,p,[a,b]);g=interp(gt[:,0],gt[:,1:4],[a,b]);en=float(np.linalg.norm(e[1]-e[0]));gn=float(np.linalg.norm(g[1]-g[0]))
    assert en>1e-12 or gn<1e-8,'Cannot recover a direction from a zero estimated chord'
    gain=1. if v=='baseline' else gn/en if en>1e-12 else 1.
    gains.append(gain);windows.append(dict(start_s=float(a),end_s=float(b),GT_chord_m=gn,estimated_chord_m=en,gain=gain))
   ids=np.searchsorted(boundaries,(q[:-1]+q[1:])*.5,side='right')-1
   corrected=steps*np.asarray(gains)[ids,None]
   assert np.all(np.asarray(gains)>=0)
   np.testing.assert_allclose(np.cross(steps,corrected),0,atol=1e-12)
   out=np.r_[positions[:1],positions[:1]+np.cumsum(corrected,axis=0)]
   m=score(interp(q,out,ts),truth)
   row=dict(source=s,variant=v,**m,GT_used=len(ts),GT_total=len(gt),gain_min=min(gains),gain_max=max(gains),gain_median=float(np.median(gains)),RMSE_reduction_percent=100*(1-m['APE_m']/baseline['APE_m']),MSE_reduction_percent=100*(1-(m['APE_m']/baseline['APE_m'])**2))
   results.append(row)
   np.savetxt(OUT/f'{s}--{v}.txt',np.c_[q,out],fmt='%.12f',header='time_s x y z; GT-diagnostic, not estimator output')
   (OUT/f'{s}--{v}-windows.json').write_text(json.dumps(windows,indent=2))
   checks.append(dict(source=s,variant=v,direction_preserved=True,no_extrapolation=True,no_GT_position_resets=True,baseline_APE_reproduced=True))
 data=dict(results=results,checks=checks,GT_used=len(ts),GT_total=len(gt),GT_span=[float(ts[0]),float(ts[-1])],native_span=[float(t[0]),float(t[-1])],wall_s=time.perf_counter()-started,scope='Offline GT length oracle. Same1191GT, oneSE3,scale1; native directions preserved including split boundaries. No new frontend/inference; n1. GTchord-window correction is not a strict APE lower bound; no position resets.',setup_SHA256=sha(OUT/'setup.json'))
 (OUT/'analysis.json').write_text(json.dumps(data,indent=2))
 for r in results:print(r['source'],r['variant'],round(r['APE_m'],6),round(r['MSE_reduction_percent'],2))
if __name__=='__main__':
 import sys
 register() if '--register' in sys.argv else run()
