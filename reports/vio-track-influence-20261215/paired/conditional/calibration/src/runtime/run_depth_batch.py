"""Night cached-depth controls, serialized after the main series, same total grant."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile
from run_frontend_batch import sha,ready_gpu,run_child,archive_folder

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--main-work',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--grant',type=Path,required=True)
    p.add_argument('--previous-ledger',type=Path,help='later ledger whose cumulative GPU time supersedes main series')
    p.add_argument('--optimizer-six-only',action='store_true',help='one optional Rosario convergence control after prior trials')
    a=p.parse_args()
    grant=json.loads(a.grant.read_text());budget=grant['gpu_wall_budget_s']
    if budget!=7200:raise ValueError('This follow-up preserves the original 120-minute ceiling')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    a.work.mkdir(parents=True,exist_ok=True);previous=json.loads((a.main_work/'ledger.json').read_text())
    carried_rows=json.loads(a.previous_ledger.read_text()) if a.previous_ledger else previous
    carried=max(x['gpu_wall_s_cumulative'] for x in carried_rows)
    prior_path=a.work/'previous_ledger.json'
    if prior_path.exists() and json.loads(prior_path.read_text())!=carried_rows:raise ValueError('Carried ledger changed since previous follow-up')
    prior_path.write_text(json.dumps(carried_rows,indent=2))
    ledger_path=a.work/'ledger.json';ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    spent=max([r['gpu_wall_s_cumulative'] for r in ledger]+[carried]);inflight=a.work/'inflight.json'
    if inflight.exists():raise RuntimeError('Inspect interrupted depth child before any resume; GPU time must be reconciled')
    from clearml import Task
    source_files=[ROOT/'methods/leapvo'/n for n in ('run_depth_batch.py','run_frontend_batch.py','leap_stereo.py',
        'frontends.py','depth_policy.py','score_frontend.py','ba_audit.py','run_upstream.py')]
    source_files+=[ROOT/n for n in ('eval/camera_shape_eval.py','eval/speed_eval.py','landmarks/flowcache.py','landmarks/cams.py')]
    source_hashes={str(f.relative_to(ROOT)):sha(f) for f in source_files}
    deadline=time.monotonic()+45*60
    cases=[(ds,'smoke',policy) for ds in ('rosario','m3ed') for policy in ('baseline','lr1','random_lr1','min_disp4','robust1')]
    cases+=[(ds,'full',policy) for policy in ('lr1','random_lr1','min_disp4','robust1') for ds in ('rosario','m3ed')]
    if a.optimizer_six_only:
        cases=[('rosario','smoke','iters6'),('rosario','full','iters6')] if budget-spent>=180 else []
        if not cases:print('SKIP_OPTIMIZER_BUDGET',budget-spent,flush=True)
    allow_robust_pair=None
    for ds,stage,policy in cases:
        key=f'{ds}/{stage}/{policy}'
        if any(r['key']==key and r['status']=='done' for r in ledger):continue
        # Full default-cache parity must already be verified before using a pool.
        baseline=a.main_work/ds/'full/cache_identity'
        verified=next((r for r in previous if r['key']==f'{ds}/full/cache_identity' and r['status']=='done'),None)
        if not verified or json.loads((baseline/'metrics.json').read_text()).get('cache_position_max_abs_m',math.inf)>.001:
            print('SKIP_SOURCE_NOT_VERIFIED',key,flush=True);continue
        if spent>=budget-15:break
        if policy=='robust1' and stage=='full':
            if allow_robust_pair is None:allow_robust_pair=budget-spent>=360
            if not allow_robust_pair:
                print('SKIP_OPTIONAL_ROBUST_PAIR_BUDGET',key,flush=True);continue
        if policy=='min_disp4' and stage=='full' and budget-spent<180:
            print('SKIP_OPTIONAL_BUDGET',key,flush=True);continue
        out=a.work/ds/stage/policy
        if out.exists():
            attempt=1
            while out.with_name(policy+f'-attempt{attempt}').exists():attempt+=1
            out.rename(out.with_name(policy+f'-attempt{attempt}'))
        out.mkdir(parents=True,exist_ok=True)
        seq='sequence03' if ds=='rosario' else 'tree_tunnel'
        prep=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/ds/seq
        source=a.main_work/ds/stage/'cotracker_superpoint'
        cmd=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),'--leap',str(a.assets.parent/'leapvo'),
            '--weights',str(a.assets.parent/'weights/leap_kernel.pth'),'--asl',str(prep),'--out',str(out),
            '--mode','stereo','--fp16','--stride','1','--seed','0','--cpu-threads','4','--initial-depth-seed','0',
            '--deterministic-ba','--tracker','cached','--select','cached','--track-filter','common',
            '--points-in',str(source/'query_points'),'--cache-in',str(source/'track_cache'),
            '--depth-prior-policy','baseline' if policy=='iters6' else policy]
        if policy=='iters6':cmd+=['--ba-iters','6']
        if stage=='smoke':cmd+=['--max-frames','40']
        else:cmd+=['--dump-ba-every','256']
        task=Task.init(project_name='vio-bench',task_name=f'leapvo/{ds}/{seq}/cached_depth_{policy}_{stage}_20261106',
            reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
        task.add_tags(['night','depth-prior-control','HIG-115','ssh-5060ti',stage,policy])
        (out/'clearml_task_id.txt').write_text(task.id)
        setup=dict(command=cmd,policy=policy,source_task=(source/'clearml_task_id.txt').read_text().strip(),
            baseline_task=verified['task_id'],source_hashes=source_hashes,prior_ledger_sha256=sha(prior_path),
            gpu_wall_s_carried=carried,gpu_total_ceiling_s=budget,grant=grant,
            kg_exp_id=f'exp/leapvo-depth-20261106-{ds}-{stage}-{policy.replace("_","-")}',
            night_scope=json.loads((a.assets/'night-scope.json').read_text()),
            evaluation='3s chord speed + metric SE3 APE; GT scale diagnostic only, no GT in inference')
        (out/'setup.json').write_text(json.dumps(setup,indent=2));task.connect(setup)
        with zipfile.ZipFile(out/'source_code.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in source_files:z.write(f,str(f.relative_to(ROOT)))
        elapsed=0.;status='failed';error=None
        try:
            ready_gpu(deadline,a.work/'STOP')
            rc,elapsed,reason=run_child(cmd,out,min(budget-spent,600),inflight,spent);spent+=elapsed
            if rc:raise RuntimeError(f'Child exited {rc}, {reason}')
            from score_frontend import evaluate
            metrics=evaluate(prep,out,ds)
            if stage=='full' and metrics['coverage']!=1.:raise ValueError('Incomplete full sequence')
            if policy=='baseline':
                import numpy as np
                x=np.loadtxt(source/'traj_tum.txt');y=np.loadtxt(out/'traj_tum.txt');difference=float(np.max(abs(x[:,1:4]-y[:,1:4])))
                metrics['cache_position_max_abs_m']=difference
                if difference>.001:raise ValueError('New default path failed strict cache parity')
            if policy=='random_lr1':
                rows=lambda path:[(v['frame'],v['candidates'],v['kept']) for v in (json.loads(line) for line in path.read_text().splitlines())]
                if rows(out/'depth_prior_counts.jsonl')!=rows(a.work/ds/stage/'lr1/depth_prior_counts.jsonl'):
                    raise ValueError('Random prior count did not match LR gate per source frame')
            (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
            logger=task.get_logger()
            for k in ('ape_se3_rmse_m','coverage','cache_position_max_abs_m'):
                if k in metrics:logger.report_single_value(k,metrics[k])
            for k,v in metrics.get('speed',{}).get('3s',{}).items():
                if math.isfinite(v):logger.report_single_value('speed3_'+k,v)
            logger.report_single_value('child_wall_s',elapsed);logger.report_single_value('combined_gpu_wall_s',spent)
            status='done';print('DEPTH_DONE',key,'wall_s',elapsed,'speed3',metrics.get('speed',{}).get('3s'),'APE',metrics['ape_se3_rmse_m'],flush=True)
        except BaseException as e:error=str(e);(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
        finally:
            for folder in ('ba_audit','tracking_audit'):
                if (out/folder).exists():archive_folder(out/folder,out/(folder+'.zip'))
            for f in out.iterdir():
                if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
            task.flush(wait_for_uploads=True)
            if status=='done' and not {'setup.json','run_stats.json','metrics.json','traj_tum.txt'}<=set(Task.get_task(task_id=task.id).artifacts):
                status='failed';error='Required depth artifacts unverified'
            tid=task.id;task.close()
            if status=='failed':Task.get_task(task_id=tid).mark_failed(force=True,status_reason=error[:150])
            ledger.append(dict(key=key,status=status,task_id=tid,gpu_child_wall_s=elapsed,gpu_wall_s_cumulative=spent,error=error))
            ledger_path.write_text(json.dumps(ledger,indent=2))
            if inflight.exists():inflight.unlink()
        if status=='failed':raise SystemExit(1)
    print('DEPTH_BATCH_FINISHED',json.dumps(dict(total_gpu_child_s=spent,ceiling_s=budget,jobs=len(ledger))),flush=True)


if __name__=='__main__':main()
