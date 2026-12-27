"""Local CPU audit of15s monitoring on frozen uncorrected visual trajectories.

No inference, no GT in estimator, no output trajectory modification. GT is read
only after schedule creation, as an oracle diagnostic per completed window.
"""
from pathlib import Path
import sys,json,hashlib,time,math
import numpy as np,yaml
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'eval'))
from adaptive_scale import ScaleConfig,ScaleSchedule,window_observations
from soft_scale import replay_snapshot
from ba_audit import replay
from camera_shape_eval import evaluate as shape_evaluate
from frontends import dataset_identity


def main(ds,out):
 from clearml import Task
 out=Path(out);out.mkdir(parents=True,exist_ok=True);h=out.parent
 old=ROOT/'results/leapvo-frontends-20261106';prior=ROOT/'results/leapvo-transfer-analysis-20261107'
 trajectory=old/'metadata-detba'/ds/'full/cotracker_superpoint/traj_tum.txt';refs=old/'references'/ds
 config=ScaleConfig(**json.loads((h/'config.json').read_text()));scope=json.loads((h/'scope.json').read_text())
 task=Task.init(project_name='vio-bench',task_name=f'leapvo/{ds}/adaptive_scale15_cpu_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
 task.add_tags(['cpu-only','HIG-115','review-draft','uncertainty-prototype']);(out/'clearml_task_id.txt').write_text(task.id)
 setup=dict(kg_exp_id=f'exp/leapvo-adaptive-scale-20261107-{ds}',config=vars(config),scope=scope,trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),source_SHA256={n:hashlib.sha256((ROOT/'methods/leapvo'/n).read_bytes()).hexdigest() for n in ('adaptive_scale.py','soft_scale.py','run_adaptive_scale_audit.py','inertial_scale.py','leap_stereo.py')})
 task.connect(setup);(out/'setup.json').write_text(json.dumps(setup,ensure_ascii=False,indent=2))
 failed=False
 try:
  start=time.monotonic();est=np.loadtxt(trajectory);I=yaml.safe_load((refs/'intrinsics.yaml').read_text());Tbc=np.asarray(I['T_imu_rect']);tbc=Tbc[:3,3];rot=Rotation.from_quat(est[:,4:8]);pc=est[:,1:4]+rot.apply(tbc)
  # Read only raw IMU from prior fixture; do not use its GT-aligned visual poses.
  with np.load(prior/ds/'diagnostic_inputs.npz') as z:imu=z['imu'].copy()
  observations=window_observations(est[:,0],pc,est[:,4:8],tbc,imu[:,[0,4,5,6]],config)
  payload=dict(schema=1,reference='uncorrected_frozen_stereo',config=vars(config),records=observations,dataset_identity=dataset_identity(refs),input_stride=1,origin_absolute_s=float(est[0,0]),reference_trajectory_sha256=setup['trajectory_sha256'],limitation='Chronological observations of offline-smoothed baseline. No corrected-trajectory feedback, no online-VO claim.')
  (out/'schedule.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2));schedule=ScaleSchedule(payload)
  # GT is used exclusively below, after inference schedule is frozen.
  gt=np.loadtxt(refs/'gt_tum.txt');arm=np.asarray(yaml.safe_load((refs/'lever.yaml').read_text())['prism']['position_in_imu']) if (refs/'lever.yaml').exists() else np.zeros(3);Tcb=np.linalg.inv(Tbc);lever=Tcb[:3,:3]@arm+Tcb[:3,3]
  camera=np.c_[est[:,0],pc,(rot*Rotation.from_matrix(Tbc[:3,:3])).as_quat()];oracle=[]
  for rec in observations:
   m=(est[:,0]-est[0,0]>=rec['support_start_s'])&(est[:,0]-est[0,0]<=rec['support_end_s'])
   try:
    metric,_=shape_evaluate(camera[m],gt,lever,.5 if ds=='rosario' else .3)
    oracle.append(dict(window_end_s=rec['support_end_s'],scale=metric['scale_fitted_using_gt'],metrics=metric))
   except (ValueError,KeyError) as e:oracle.append(dict(window_end_s=rec['support_end_s'],error=str(e)))
  curves=[schedule.at(float(t)) for t in np.arange(0,est[-1,0]-est[0,0],1.)]
  # One existing real BA snapshot: frozen-step algebra, not trajectory quality.
  snap=np.load(h/(ds+'-window128.npz'));ts=float(snap['timestamps'][-1]-snap['timestamps'][0]);packet=schedule.at(ts);base=replay(snap)
  soft=None
  if packet['apply']:
   soft=replay_snapshot(snap,0.,packet['fused_log_mean'],packet['fused_log_sigma'])
   soft=dict(delta_log_scale=soft['delta_log_scale'],translation_step_change_m=float(np.linalg.norm(soft['delta_pose'][:,:3]-base['delta_pose'][:,:3])),rotation_step_change_rad=float(np.linalg.norm(soft['delta_pose'][:,3:]-base['delta_pose'][:,3:])),depth_step_change_l2=float(np.linalg.norm(soft['delta_depth']-base['delta_depth'])),scope='Frozen local linearization only; no end-to-end accuracy claim')
  ages=[]
  if observations:
   end=observations[-1]['available_s'];ages=[schedule.at(end+dt) for dt in (0,15,30,60)]
  accepted=[r for r in observations if r['accepted']]
  result=dict(dataset=ds,config=vars(config),records=observations,oracle=oracle,curve=curves,aging_example=ages,frozen_BA_step=soft,wall_s=time.monotonic()-start,summary=dict(windows=len(observations),accepted=len(accepted),rejected=len(observations)-len(accepted),median_confidence=float(np.median([r['confidence'] for r in observations])),last_scale=observations[-1]['scale'] if observations else 1.,maximum_confidence=max([r['confidence'] for r in observations],default=0.)),new_GPU_runs=0,limitations=['Confidence score and noise/model floors uncalibrated, constants preregistered before results','Offline reference poses depend on future; causal monitor consumption is not online VO validation','GT only oracle after schedule; no adaptive trajectory APE/speed measured','One frozen BA step validates algebra only; full cached replay needs separate GPU grant'])
  (out/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(ds,json.dumps(result['summary']),flush=True)
  for name,v in result['summary'].items():task.get_logger().report_single_value(name,v)
  for r in observations:
   for key in ('scale','confidence','fused_log_mean','fused_log_sigma'):
    task.get_logger().report_scalar('scale15',key,value=r[key],iteration=int(r['support_end_s']))
  task.get_logger().report_single_value('CPU_wall_s',result['wall_s'])
 except BaseException:
  import traceback
  failed=True
  (out/'error.txt').write_text(traceback.format_exc());raise
 finally:
  for f in list(out.iterdir())+[ROOT/'methods/leapvo'/n for n in ('adaptive_scale.py','soft_scale.py','run_adaptive_scale_audit.py')]:
   if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
  task.flush(wait_for_uploads=True);task.close()
  if failed:Task.get_task(task_id=task.id).mark_failed(force=True)

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
