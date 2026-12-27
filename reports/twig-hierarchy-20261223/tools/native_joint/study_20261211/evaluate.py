"""One method versus saved visual reference, never used to fit estimator parameters."""
import argparse,sys,json,hashlib
from pathlib import Path
import numpy as np,yaml
p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--out',required=True);p.add_argument('--reference-snapshot',required=True);p.add_argument('--repo',required=True);a=p.parse_args()
reference_root=Path(a.reference_snapshot);sys.path.insert(0,a.repo)
from tools.native_joint.evaluation import evaluate_case,sensor_positions
from tools.native_joint.qualification import qualify
s=Path(a.snapshot);out=Path(a.out);out.mkdir(parents=True,exist_ok=False);rows=[]
for p in sorted((s/'runs').glob('*/state.json')):
 state=json.loads(p.read_text());name=state['case'];case=state['parent_case']
 if state['status']!='done' and state.get('error')!='ValueError: Complete finite native trajectory required':
  limited=bool(state.get('timed_out')) or str(state.get('error','')).startswith('SystemExit: Original three-hour')
  rows.append(dict(case=name,status='resource_limited' if limited else state['status'],error=state.get('error'),reason='time_budget' if limited else state.get('reason')));continue
 stats=json.loads((p.parent/'vo/run_stats.json').read_text());trajectory=p.parent/'vo'/state.get('trajectory','traj_tum.txt');tr=np.loadtxt(trajectory,ndmin=2)
 if not stats.get('gyro_bias_ba'):stats['gyro_bias_ba']=json.loads((p.parent/'vo/gyro_bias_ba_summary.json').read_text())['summary']
 iterations=[json.loads(line) for line in (p.parent/'vo/gyro_bias_ba_iterations.jsonl').read_text().splitlines() if line]
 qualification=qualify(stats,tr,iterations,state['planned_frames'])
 qualification['original_runner_qualified']=state.get('qualified',False)
 (out/(name+'-qualification.json')).write_text(json.dumps(qualification,indent=2,allow_nan=False))
 refs=reference_root/'references'/case;cal=yaml.safe_load((refs/'intrinsics.yaml').read_text());qualified=True
 if case=='m3ed':lever=np.zeros(3);gtpath=refs/'gt_tum.txt';sensor='IMU body'
 elif case in ['winter','summer']:lever=np.array(cal['lever_GT_in_imu']);gtpath=refs/'reference/gt.txt';sensor='FoMo base_link position with estimated-body rotation lever'
 else:lever=np.array(yaml.safe_load((refs/'lever.yaml').read_text())['prism']['position_in_imu']);gtpath=refs/'gt_tum.txt';sensor='GPS antenna' if case=='rosario' else 'total station prism; recorded lever sign UNVERIFIED';qualified=case=='rosario'
 trajectories={'joint':tr};sources={'joint':dict(root='snapshot',path=str(trajectory.relative_to(s)))}
 if name in ['m3ed','winter','summer','rosario','garden','park','m3ed-restored-full']:
  baseline=s/'late-restoration/baseline-visual.tum' if name=='m3ed-restored-full' else reference_root/'captures'/case/'vo/traj_tum.txt';b=np.loadtxt(baseline,ndmin=2)
  sources['visual']=dict(root='snapshot' if name=='m3ed-restored-full' else 'reference',path=str(baseline.relative_to(s if name=='m3ed-restored-full' else reference_root)))
  trajectories['visual']=b
 gt=np.loadtxt(gtpath,ndmin=2);metric=evaluate_case(gt,trajectories,lever);metric.update(case=name,parent_case=case,sensor_point=sensor,sensor_convention_qualified=qualified,source_SHA256={'joint':hashlib.sha256(trajectory.read_bytes()).hexdigest(),'GT':hashlib.sha256(gtpath.read_bytes()).hexdigest()},scope='single method; saved visual reference only; no parameter tuning against GT')
 if 'visual' in trajectories:metric['source_SHA256']['visual']=hashlib.sha256(baseline.read_bytes()).hexdigest()
 metric['trajectory_sources']=sources
 (out/(name+'.json')).write_text(json.dumps(metric,indent=2,allow_nan=False))
 values=metric['primary']['variants'];v=values.get('visual',{}).get('ape_rmse_m');j=values['joint']['ape_rmse_m']
 rows.append(dict(case=name,status='evaluated',frames=stats['frames'],retained_poses=len(tr),clip_s=float(tr[-1,0]-tr[0,0]),sensor_convention_qualified=qualified,tracker=stats.get('tracker'),trajectory_file=state.get('trajectory','traj_tum.txt'),common_samples=metric['primary']['common_samples'],visual_APE_m=v,joint_APE_m=j,change_pct=None if v is None else 100*(j/v-1),wall_s=stats['wall_s'],joint_steps=qualification['joint_steps'],accepted_steps=qualification['accepted_joint_steps'],bias=qualification['latest_bias'],clearml_task_id=state['clearml_task_id']))
expected={};recorded={row['case'] for row in rows};coordinator_rows={}
for filename in ['run-plan.json','resume-plan.json','long-plan.json','park-budget-plan.json']:
 path=s/filename
 if path.exists():
  for case in json.loads(path.read_text())['cases']:expected[case['id']]=case
for filename in ['results.json','resume-results.json','long-results.json','park-budget-results.json']:
 path=s/filename
 if path.exists():
  for row in json.loads(path.read_text()):coordinator_rows[row['case']]=row
superseded=json.loads((s/'PARK_BUDGET_HANDOFF.json').read_text()).get('superseded_case_ids',[]) if (s/'PARK_BUDGET_HANDOFF.json').exists() else []
for name in sorted(set(expected)-recorded):
 state=coordinator_rows.get(name,{})
 rows.append(dict(case=name,status=state.get('status','not_run'),reason='superseded_by_budgeted_long_prefix' if name in superseded else state.get('reason','No actual run state; inspect frozen coordinator plans'),error=state.get('error')))
result=dict(metric='Translation APE SE3, scale1; unique nearest common timestamps .08 s, offset0; no GT orientation',rows=rows)
(out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
