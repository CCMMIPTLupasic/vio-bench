"""Bounded, authorized cached joint-IMU comparison; serialized per-job ClearML.

Uploads derived run outputs only. Exact source hashes and a frozen local/server
source tree preserve provenance; raw source/GT archives are not uploaded.
"""
from pathlib import Path
import argparse,json,os,sys,time,math,traceback
from run_frontend_batch import sha,run_child
from run_imu_batch import ready_small_cached_job
ROOT=Path(__file__).resolve().parents[2]

def main():
 p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--scope',type=Path,required=True);a=p.parse_args()
 scope=json.loads(a.scope.read_text());cap=scope['agent_GPU_safety_cap_s']
 if scope['user_instruction']!='окей, давай; можешь запускать прогоны' or not 0<cap<=1200 or scope['paid_resources'] or scope['new_NN_inference']:raise ValueError('Unexpected grant')
 a.work.mkdir(parents=True,exist_ok=True);os.umask(0o007)
 if (a.work/'ledger.json').exists() or (a.work/'inflight.json').exists():raise RuntimeError('Preserve existing attempt before retry')
 if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
 from clearml import Task
 from run_upstream import verify_upstream,WEIGHTS
 verify_upstream(a.assets.parent/'leapvo');weights=a.assets.parent/'weights/leap_kernel.pth'
 if sha(weights)!=WEIGHTS:raise ValueError('Unexpected model weights')
 files=[f for folder in ['methods/leapvo','eval','landmarks'] for f in (ROOT/folder).glob('*.py')]
 hashes={str(f.relative_to(ROOT)):sha(f) for f in files};ledger=[];spent=0.;inflight=a.work/'inflight.json';failed=set()
 # Both technical smokes precede full evaluation; no GT-driven configuration changes.
 for stage in ['smoke','full']:
  for variant in ['profile','window_local']:
   for ds,seq in [('m3ed','tree_tunnel'),('rosario','sequence03')]:
    if (ds,variant) in failed:continue
    if (a.work/'STOP').exists():raise RuntimeError('User STOP')
    if cap-spent<30:raise RuntimeError('Series GPU budget exhausted')
    out=a.work/ds/variant/stage;out.mkdir(parents=True)
    prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/ds/seq;cache=a.assets/'runs-detba'/ds/'full/cotracker_superpoint';cfgpath=a.work/'configs'/f'{ds}-{variant}.json';cfg=json.loads(cfgpath.read_text())
    if cfg.get('auxiliary_policy')!='profile' or cfg.get('boundary_policy','conditional_history')!=('window_local' if variant=='window_local' else 'conditional_history'):raise ValueError('Unexpected policy')
    cmd=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),'--leap',str(a.assets.parent/'leapvo'),'--weights',str(weights),'--asl',str(prep),'--out',str(out),'--mode','stereo_imu','--imu-config',str(cfgpath),'--fp16','--stride','1','--seed','0','--cpu-threads','4','--initial-depth-seed','0','--deterministic-ba','--tracker','cached','--select','cached','--track-filter','common','--points-in',str(cache/'query_points'),'--cache-in',str(cache/'track_cache'),'--cuda-memory-limit-mib','1024']
    if stage=='smoke':cmd+=['--stop-after-seconds','22']
    t=Task.init(project_name='vio-bench',task_name=f'leapvo/{ds}/{seq}/imu_consistency_{variant}_{stage}_20261107',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False);t.add_tags(['HIG-115','imu-consistency','cached-no-neural-inference',stage,variant,'review-draft']);(out/'clearml_task_id.txt').write_text(t.id)
    setup=dict(command=cmd,scope=scope,config=cfg,source_SHA256=hashes,upstream='7667cf31acc62e27e9278940ce093c6fc95b952a',runtime_revision='imu-consistency-v1',kg_exp_id=f'exp/leapvo-imu-consistency-20261107-{ds}-{variant}-{stage}',data=json.loads((prep/'PREP_COMPLETE.json').read_text()),cache_task=(cache/'clearml_task_id.txt').read_text().strip(),cache_reference_traj_SHA256=sha(cache/'traj_tum.txt'),environment=dict(python=sys.version,BLAS={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}),limits='1200s total children incl retries; shared GPU allocator1024MiB/free>=3072MiB; no paid resources',evaluation='SE3/noGTscale and3s chord speed; GT read only after inference; n1; no online-VIO claim')
    (out/'setup.json').write_text(json.dumps(setup,indent=2));t.connect(setup);elapsed=0.;metrics=None;failure=None;status='failed'
    try:
     t.connect(ready_small_cached_job(time.monotonic()+600,a.work/'STOP',1024),name='resource_snapshot');print('IMU_CONSISTENCY_START',ds,variant,stage,'remaining',cap-spent,flush=True)
     rc,elapsed,reason=run_child(cmd,out,cap-spent,inflight,spent);spent+=elapsed
     if rc:raise RuntimeError(f'Child exit{rc}: {reason}')
     from score_frontend import evaluate
     metrics=evaluate(prep,out,ds);stats=json.loads((out/'run_stats.json').read_text())
     if stats['frontend']['tracker_calls']!=0 or stats['stereo_depth_scale']!=1 or not stats['joint_imu'] or stats['joint_imu']['steps']<=0:raise RuntimeError('Mode/cache invariant failed')
     if stage=='full' and metrics['coverage']!=1:raise RuntimeError('Incomplete full trajectory')
     traces=[json.loads(s) for s in (out/'imu_iterations.jsonl').read_text().splitlines()]
     if not traces or any(not math.isfinite(r['pose_step_norm']) for r in traces):raise RuntimeError('Nonfinite/empty IMU trace')
     if any(r['boundary_policy']!=cfg.get('boundary_policy','conditional_history') or r['auxiliary_LM'] for r in traces):raise RuntimeError('Solve policy invariant failed')
     logger=t.get_logger()
     for k in ['ape_se3_rmse_m','coverage','n_gt_matched']:logger.report_single_value(k,metrics[k])
     for k,v in metrics['speed']['3s'].items():
      if math.isfinite(v):logger.report_single_value('speed3_'+k,v)
     for r in traces[::max(1,len(traces)//150)]:
      for k in ['imu_chi2','delta_from_visual_norm','visual_quadratic_change','pose_step_norm']:logger.report_scalar('joint_diagnostics',k,value=r[k],iteration=r['step'])
      for k,v in r['block_chi2'].items():logger.report_scalar('IMU_block_chi2',k,value=v,iteration=r['step'])
     status='done';print('IMU_CONSISTENCY_DONE',ds,variant,stage,elapsed,metrics['ape_se3_rmse_m'],flush=True)
    except BaseException as e:
     failure=e;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True);failed.add((ds,variant))
    finally:
     # Explicitly exclude matched_position_eval.txt (contains GT samples), raw
     # sensor/measurement snapshots, source trees, datasets and model files.
     for name in ['setup.json','run_stats.json','metrics.json','traj_tum.txt','imu_config.json','imu_state.npz','imu_iterations.jsonl','process.log','error.txt']:
      if (out/name).exists():t.upload_artifact(name,artifact_object=str(out/name))
     t.get_logger().report_single_value('GPU_child_wall_s',elapsed);t.get_logger().report_single_value('series_GPU_child_wall_s',spent);t.flush(wait_for_uploads=True);tid=t.id;t.close()
     if failure:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(failure)[:180])
     ledger.append(dict(dataset=ds,variant=variant,stage=stage,status=status,task_id=tid,gpu_child_wall_s=elapsed,gpu_child_wall_s_cumulative=spent,metrics=metrics,error=str(failure) if failure else None));(a.work/'ledger.json').write_text(json.dumps(ledger,indent=2))
     if inflight.exists():inflight.unlink()
 print('IMU_CONSISTENCY_FINISHED',spent,'of',cap,flush=True)
if __name__=='__main__':main()
