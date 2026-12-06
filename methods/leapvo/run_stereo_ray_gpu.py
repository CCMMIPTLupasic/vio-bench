"""Authorized Rosario stereo-ray isolation, serialized cached BA/ClearML."""
from pathlib import Path
import argparse,os,json,sys,time,math,traceback
from run_frontend_batch import sha,run_child
from run_imu_batch import ready_small_cached_job
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);a=p.parse_args();grant=json.loads((a.work/'grant.json').read_text());cap=grant['agent_GPU_safety_cap_s']
 if grant['user_instruction']!='давай запускай' or cap!=300 or grant['datasets']!=['rosario/sequence03'] or grant['paid_resources']:raise ValueError('Unexpected grant')
 os.umask(0o007)
 if (a.work/'ledger.json').exists() or (a.work/'inflight.json').exists():raise RuntimeError('Existing run; preserve/reconcile before retry')
 if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
 from clearml import Task
 import numpy as np
 from run_upstream import verify_upstream,WEIGHTS
 leap=a.assets.parent/'leapvo';weights=a.assets.parent/'weights/leap_kernel.pth';verify_upstream(leap)
 if sha(weights)!=WEIGHTS:raise ValueError('Model SHA mismatch')
 source_SHA256={str(f.relative_to(ROOT)):sha(f) for folder in ['methods/leapvo','eval','landmarks'] for f in (ROOT/folder).glob('*.py')};calpath=a.work/'ray-calibration.json';cal=json.loads(calpath.read_text());spent=0.;ledger=[];inflight=a.work/'inflight.json';failed=set()
 for stage in ['smoke','full']:
  for variant in ['weights_gate_control','corrected']:
   if variant in failed:continue
   if (a.work/'STOP').exists():raise RuntimeError('User STOP')
   if cap-spent<30:raise RuntimeError('GPU ceiling leaves no safe child')
   out=a.work/variant/stage;out.mkdir(parents=True);prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/rosario/sequence03');cache=a.assets/'runs-detba/rosario/full/cotracker_superpoint'
   cmd=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),'--leap',str(leap),'--weights',str(weights),'--asl',str(prep),'--out',str(out),'--mode','stereo','--fp16','--stride','1','--seed','0','--cpu-threads','4','--initial-depth-seed','0','--deterministic-ba','--tracker','cached','--select','cached','--track-filter','common','--points-in',str(cache/'query_points'),'--cache-in',str(cache/'track_cache'),'--cuda-memory-limit-mib','1024','--stereo-ray-calibration',str(calpath),'--stereo-ray-mode',variant]
   if stage=='smoke':cmd+=['--stop-after-seconds','22']
   task=Task.init(project_name='vio-bench',task_name=f'leapvo/rosario/sequence03/stereo_rays_{variant}_{stage}_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False);task.add_tags(['HIG-115','stereo-ray-calibration','cached-no-neural-inference',stage,variant,'review-draft']);(out/'clearml_task_id.txt').write_text(task.id)
   setup=dict(command=cmd,grant=grant,source_SHA256=source_SHA256,ray_calibration=cal,source_task=(cache/'clearml_task_id.txt').read_text().strip(),upstream='7667cf31acc62e27e9278940ce093c6fc95b952a',kg_exp_id=f'exp/leapvo-stereo-rays-20261107-rosario-{variant}-{stage}',runtime_revision='stereo-rays-v1',limits='300s allchildren; cached shared GPU allocator1024MiB/free>=3072MiB; no source/GT/image uploads',eval='Same SE3 metric/noGTscale and3s chord speed; ordinarySim3 on same matchedGTpoints; GT only after inference',preflight='15 CPU checks, including actual init_motion hook default parity and same gate/weights controls')
   (out/'setup.json').write_text(json.dumps(setup,ensure_ascii=False,indent=2));task.connect(setup);elapsed=0.;failure=None;metrics=None;status='failed'
   try:
    task.connect(ready_small_cached_job(time.monotonic()+600,a.work/'STOP',1024),name='resource_snapshot');print('RAY_GPU_START',variant,stage,'remaining',cap-spent,flush=True)
    rc,elapsed,reason=run_child(cmd,out,cap-spent,inflight,spent);spent+=elapsed
    if rc:raise RuntimeError(f'Child exit{rc}: {reason}')
    from score_frontend import evaluate
    metrics=evaluate(prep,out,'rosario');stats=json.loads((out/'run_stats.json').read_text());ray=stats['stereo_ray_calibration']
    if stats['frontend']['tracker_calls']!=0 or stats['joint_imu'] is not None or stats['stereo_depth_scale']!=1 or not ray or ray['variant']!=variant:raise RuntimeError('Mode/cache invariant failed')
    if stage=='full' and metrics['coverage']!=1:raise RuntimeError('Incomplete full output')
    z=np.loadtxt(out/'matched_position_eval.txt');x=z[:,1:4];y=z[:,4:7];xc=x-x.mean(0);yc=y-y.mean(0);u,s,vt=np.linalg.svd(xc.T@yc/len(x));D=np.ones(3);D[-1]=np.linalg.det(vt.T@u.T);R=vt.T@np.diag(D)@u.T;k=float(np.sum(s*D)/np.mean(np.sum(xc*xc,axis=1)));err=k*xc@R.T-yc;metrics['sim3']=dict(APE_Sim3_m=float(np.sqrt(np.mean(np.sum(err*err,axis=1)))),scale=k,n=len(x),protocol='Ordinary positive Sim3 on same matched estimatedGTpoint; diagnostic only');(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    logger=task.get_logger()
    for key in ['ape_se3_rmse_m','coverage']:logger.report_single_value(key,metrics[key])
    logger.report_single_value('speed3_error',metrics['speed']['3s']['rel_med']);logger.report_single_value('APE_Sim3_m',metrics['sim3']['APE_Sim3_m']);logger.report_single_value('Sim3_scale',k)
    trace=[json.loads(s) for s in (out/'stereo_ray_diagnostics.jsonl').read_text().splitlines()]
    for r in trace[::max(1,len(trace)//100)]:
     for key in ['common_valid','removed_nonphysical','depth_ratio_median','precision_ratio_median']:
      if r[key] is not None:logger.report_scalar('stereo_rays',key,value=r[key],iteration=r['frame'])
    status='done';print('RAY_GPU_DONE',variant,stage,elapsed,metrics['ape_se3_rmse_m'],metrics['speed']['3s']['rel_med'],metrics['sim3'],flush=True)
   except BaseException as e:failure=e;failed.add(variant);(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
   finally:
    for name in ['setup.json','metrics.json','run_stats.json','traj_tum.txt','stereo_ray_diagnostics.jsonl','process.log','error.txt']:
     if (out/name).exists():task.upload_artifact(name,artifact_object=str(out/name))
    task.get_logger().report_single_value('GPU_child_wall_s',elapsed);task.get_logger().report_single_value('series_GPU_child_wall_s',spent);task.flush(wait_for_uploads=True);tid=task.id;task.close()
    if failure:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(failure)[:180])
    ledger.append(dict(variant=variant,stage=stage,status=status,task_id=tid,gpu_child_wall_s=elapsed,gpu_child_wall_s_cumulative=spent,metrics=metrics,error=str(failure) if failure else None));(a.work/'ledger.json').write_text(json.dumps(ledger,indent=2))
    if inflight.exists():inflight.unlink()
 print('RAY_SERIES_FINISHED',spent,'of',cap,flush=True)
if __name__=='__main__':main()
