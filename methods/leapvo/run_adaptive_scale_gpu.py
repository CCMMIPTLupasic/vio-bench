"""Explicitly authorized cached adaptive-scale replay; one GPU child at a time.

Smoke covers >15s so the soft factor actually activates. Full cache identities
remain intact; --stop-after-seconds changes only processing length. Per-job
ClearML, immutable source snapshot, independent watchdog and cumulative budget.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,math,os,sys,time,traceback,zipfile,subprocess
from run_frontend_batch import sha,run_child
from run_imu_batch import ready_small_cached_job
ROOT=Path(__file__).resolve().parents[2]


def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--grant',type=Path,required=True);p.add_argument('--previous-ledger',type=Path);a=p.parse_args()
 grant=json.loads(a.grant.read_text());cap=grant['agent_safety_ceiling_s']
 if grant.get('experiment_kind')!='ctsp_adaptive15_soft_scale' or not grant.get('user_explicit_GPU_authorization') or not 0<cap<=1200:raise ValueError('Wrong explicit run grant')
 if set(grant.get('datasets',[]))!={'rosario/sequence03','m3ed/tree_tunnel'}:raise ValueError('Unexpected datasets')
 os.umask(0o007);a.work.mkdir(parents=True,exist_ok=True)
 if (a.work/'ledger.json').exists() or (a.work/'inflight.json').exists():raise ValueError('Existing attempt; preserve and reconcile before retry')
 if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
 from clearml import Task
 import numpy as np
 from run_upstream import verify_upstream,WEIGHTS
 leap=a.assets.parent/'leapvo';weights=a.assets.parent/'weights/leap_kernel.pth';verify_upstream(leap)
 if sha(weights)!=WEIGHTS:raise ValueError('Unexpected pinned model file')
 files=[f for folder in ('methods/leapvo','eval','landmarks') for f in (ROOT/folder).glob('*.py')]+list((ROOT/'methods/leapvo').glob('*.md'))
 hashes={str(f.relative_to(ROOT)):sha(f) for f in files};sources=a.work/'source_code.zip'
 with zipfile.ZipFile(sources,'w',zipfile.ZIP_DEFLATED) as z:
  for f in files:z.write(f,str(f.relative_to(ROOT)))
 ledger=json.loads(a.previous_ledger.read_text()) if a.previous_ledger else [];spent=max([r['gpu_child_wall_s_cumulative'] for r in ledger]+[0.]);inflight=a.work/'inflight.json'
 provenance=dict(grant=grant,source_SHA256=hashes,python=sys.version,upstream='7667cf31acc62e27e9278940ce093c6fc95b952a',BLAS={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},runtime_revision=grant['runtime_revision'])
 (a.work/'provenance.json').write_text(json.dumps(provenance,indent=2))
 failed_smokes=set()
 for stage in ('smoke','full'):
  for ds,seq in [('m3ed','tree_tunnel'),('rosario','sequence03')]:
   if stage=='full' and ds in failed_smokes:continue
   if cap-spent<30:raise RuntimeError('Cumulative GPU safety limit leaves no safe new child')
   if (a.work/'STOP').exists():raise RuntimeError('User STOP requested')
   prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/ds/seq;source=a.assets/'runs-detba'/ds/'full/cotracker_superpoint'
   schedule_path=a.work/'schedules'/(ds+'.json');schedule=json.loads(schedule_path.read_text())
   if sha(source/'traj_tum.txt')!=schedule['reference_trajectory_sha256']:raise ValueError('Reference trajectory SHA differs')
   out=a.work/ds/stage;out.mkdir(parents=True)
   cmd=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),'--leap',str(leap),'--weights',str(weights),'--asl',str(prep),'--out',str(out),'--mode','stereo','--fp16','--stride','1','--seed','0','--cpu-threads','4','--initial-depth-seed','0','--deterministic-ba','--tracker','cached','--select','cached','--track-filter','common','--points-in',str(source/'query_points'),'--cache-in',str(source/'track_cache'),'--adaptive-scale-schedule',str(schedule_path),'--cuda-memory-limit-mib','1024']
   if stage=='smoke':cmd+=['--stop-after-seconds','22']
   variant=grant.get('variant','adaptive15_soft_scale')
   task=Task.init(project_name='vio-bench',task_name=f'leapvo/{ds}/{seq}/{variant}_{stage}_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
   task.add_tags(['HIG-115','ssh-5060ti','cached-no-neural-inference','adaptive15-soft-scale',stage,'review-draft']);(out/'clearml_task_id.txt').write_text(task.id)
   setup=dict(kg_exp_id=f"exp/{grant.get('kg_prefix','leapvo-adaptive15-gpu-20261107')}-{ds}-{stage}",provenance=provenance,command=cmd,schedule_SHA256=sha(schedule_path),source_CTSP_task=(source/'clearml_task_id.txt').read_text().strip(),inputs=json.loads((prep/'PREP_COMPLETE.json').read_text()),scale_config=schedule['config'],backend_mode=schedule.get('backend_mode','joint_soft'),evaluation='Metric SE3 APE and3s chord speed, shape GT-scale diagnostic only; GT read after inference',resource='Serialized shared GPU, allocator1024MiB/free>=3072MiB; cumulative1200s child wall; no NN calls; no paid resources',online=False)
   (out/'setup.json').write_text(json.dumps(setup,indent=2));task.connect(setup);task.upload_artifact('source_code.zip',artifact_object=str(sources));task.upload_artifact('scale_schedule.json',artifact_object=str(schedule_path))
   failure=None;elapsed=0.;metrics=None;status='failed'
   try:
    resources=ready_small_cached_job(time.monotonic()+600,a.work/'STOP',1024);task.connect(resources,name='resource_snapshot');print('ADAPTIVE_GPU_START',ds,stage,'remaining_s',cap-spent,flush=True)
    os.environ['VIO_SOFT_SCALE_DEBUG_DIR']=str(out)
    rc,elapsed,reason=run_child(cmd,out,cap-spent,inflight,spent);spent+=elapsed
    if rc:raise RuntimeError(f'Child exit {rc}: {reason}')
    from score_frontend import evaluate
    metrics=evaluate(prep,out,ds);stats=json.loads((out/'run_stats.json').read_text())
    if stats['frontend']['tracker_calls']!=0 or stats['joint_imu'] is not None or stats['stereo_depth_scale']!=1:raise ValueError('Unexpected method/NN calls')
    if stage=='full' and metrics['coverage']!=1.:raise ValueError('Incomplete full trajectory')
    iterations=[json.loads(s) for s in (out/'adaptive_scale_iterations.jsonl').read_text().splitlines()]
    if not iterations or not all(math.isfinite(s['log_scale_after']) for s in iterations):raise ValueError('Soft scale never activated or became nonfinite')
    diag=dict(iterations=len(iterations),first_frame=iterations[0]['frame'],final_scale=math.exp(iterations[-1]['log_scale_after']),min_scale=min(math.exp(s['log_scale_after']) for s in iterations),max_scale=max(math.exp(s['log_scale_after']) for s in iterations),min_prior_sigma=min(s['fused_log_sigma'] for s in iterations),active_frames=len({s['frame'] for s in iterations}))
    (out/'adaptive_diagnostics.json').write_text(json.dumps(diag,indent=2))
    for k in ('ape_se3_rmse_m','coverage','n_gt_matched'):task.get_logger().report_single_value(k,metrics[k])
    for k,v in metrics.get('speed',{}).get('3s',{}).items():
     if math.isfinite(v):task.get_logger().report_single_value('speed3_'+k,v)
    for k,v in diag.items():task.get_logger().report_single_value(k,v)
    # Time series use one final BA iteration per frame, preserving the raw log.
    last={s['frame']:s for s in iterations}
    for frame,s in last.items():
     for label,value in [('scale',math.exp(s['log_scale_after'])),('confidence',s['confidence']),('prior_center',math.exp(s['fused_log_mean']))]:task.get_logger().report_scalar('adaptive_scale',label,value=value,iteration=frame)
    status='done';print('ADAPTIVE_GPU_DONE',ds,stage,elapsed,json.dumps(metrics),flush=True)
   except BaseException as e:
    failure=e;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
   finally:
    for f in out.iterdir():
     if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
    task.get_logger().report_single_value('child_wall_s',elapsed);task.flush(wait_for_uploads=True)
    tid=task.id;task.close()
    if failure:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(failure)[:200])
    ledger.append(dict(dataset=ds,stage=stage,status=status,task_id=tid,gpu_child_wall_s=elapsed,gpu_child_wall_s_cumulative=spent,metrics=metrics,error=str(failure) if failure else None,runtime_revision=grant['runtime_revision']));(a.work/'ledger.json').write_text(json.dumps(ledger,indent=2))
    if inflight.exists():inflight.unlink()
   if failure:
    if not grant.get('continue_independent_datasets_on_failure'):raise failure
    if stage=='smoke':failed_smokes.add(ds)
 print('ADAPTIVE_SERIES_FINISHED',spent,'of',cap,'failed_jobs',sum(r['status']=='failed' for r in ledger),flush=True)

if __name__=='__main__':main()
