"""Authorized frontend series. One GPU child at a time, total 120-minute ceiling.

The parent never imports torch. It waits for foreign GPU work to finish, writes
per-job ClearML records before launch, preserves failures, and resumes only
completed jobs. Common raw datasets and source checkouts remain read-only.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile

ROOT=Path(__file__).resolve().parents[2]
VARIANTS=('leap_native','leap_common','cotracker_original','cotracker_superpoint','cache_identity','cache_random50','cache_information50')
PINS={'cotracker':'82e02e8029753ad4ef13cf06be7f4fc5facdda4d','superpoint':'1fda796addba9b6f8e79d586a3699700a86b1cea'}
WEIGHTS={'cotracker':'2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834','superpoint':'52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e'}

# Source snapshots, reference positions and input images stay on the server.
# This allowlist is for new comparisons that publish derived results only.
RESULT_ARTIFACTS=frozenset(('setup.json','metrics.json','run_stats.json',
    'traj_tum.txt','process.log','error.txt','clearml_task_id.txt'))


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def ready_gpu(deadline,stopfile):
    notified=0
    while True:
        if stopfile.exists():raise RuntimeError('STOP requested before GPU launch')
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        pids=[line for line in active.splitlines() if line.strip().isdigit()]
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if not pids and free>=8000:return
        if time.monotonic()>deadline:raise TimeoutError('Existing GPU workloads did not finish within wait deadline')
        if time.monotonic()-notified>60:
            print('WAIT_GPU',json.dumps({'foreign_compute_processes':len(pids),'free_mib':free}),flush=True);notified=time.monotonic()
        time.sleep(10)


def run_child(command,out,limit,inflight,spent):
    if limit<15:raise TimeoutError('Too little granted GPU time remains')
    timeout=shutil.which('timeout')
    if not timeout:raise RuntimeError('Independent coreutils timeout watchdog missing')
    start=time.monotonic()
    with (out/'process.log').open('w') as log:
        # The external watchdog survives loss of the SSH/parent session.
        guarded=[timeout,'--signal=TERM','--kill-after=2s',str(int(limit)-10),*command]
        p=subprocess.Popen(guarded,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        inflight.write_text(json.dumps({'start_monotonic':start,'limit_s':limit,'spent_before':spent,'pid':p.pid,'command':guarded},indent=2))
        while p.poll() is None:
            if (inflight.parent/'STOP').exists():
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                return p.returncode,time.monotonic()-start,'STOP requested'
            if time.monotonic()-start>=limit:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                return p.returncode,time.monotonic()-start,'GPU child wall limit'
            time.sleep(2)
        return p.returncode,time.monotonic()-start,None


def archive_folder(path,outname):
    with zipfile.ZipFile(outname,'w',zipfile.ZIP_STORED) as z:
        for f in sorted(path.rglob('*')):
            if f.is_file():z.write(f,str(f.relative_to(path)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--leap',type=Path,required=True);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--grant',type=Path,required=True);p.add_argument('--budget-seconds',type=int,default=7200)
    p.add_argument('--wait-minutes',type=int,default=90);p.add_argument('--smoke-only',action='store_true')
    p.add_argument('--deterministic-ba',action='store_true')
    p.add_argument('--previous-ledger',type=Path,help='account for all GPU time in an earlier technical revision')
    p.add_argument('--case-spec',type=Path,help='explicit prepared dataset cases; default is the original two-sequence protocol')
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--kg-prefix',help='registered experiment prefix for an extended comparison')
    p.add_argument('--series-date',default='20261106',help='date label for new ClearML tasks')
    p.add_argument('--result-artifacts-only',action='store_true',
        help='upload only derived results/logs; keep source, GT and caches on the server')
    p.add_argument('--prepared-stride',type=int,choices=(1,2),default=1,
        help='sample every N frames of the raw-stride3 prepared cache; N=2 gives effective raw stride6')
    a=p.parse_args()
    grant=json.loads(a.grant.read_text())
    if a.budget_seconds>grant['gpu_wall_budget_s'] or a.budget_seconds<=0:raise ValueError('Budget exceeds explicit grant')
    a.work.mkdir(parents=True,exist_ok=True);os.umask(0o007)
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    from clearml import Task
    from run_upstream import verify_upstream,WEIGHTS as LEAP_WEIGHTS
    verify_upstream(a.leap)
    if sha(a.weights)!=LEAP_WEIGHTS:raise ValueError('LEAP checkpoint hash mismatch')
    for name,pin in PINS.items():
        repo=a.assets/'vendor'/name
        if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=pin:raise ValueError('Wrong pinned model checkout')
    cw=a.assets/'weights/scaled_offline.pth';sw=a.assets/'vendor/superpoint/superpoint_v1.pth'
    if sha(cw)!=WEIGHTS['cotracker'] or sha(sw)!=WEIGHTS['superpoint']:raise ValueError('Checkpoint hash mismatch')
    provenance={'python':sys.version,'platform':platform.platform(),'torch':importlib.metadata.version('torch'),
        'upstream_commit':'7667cf31acc62e27e9278940ce093c6fc95b952a','model_commits':PINS,'weights_sha256':WEIGHTS,
        'leap_weights_sha256':LEAP_WEIGHTS,
        'sources':{str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'methods/leapvo'/n for n in ('leap_stereo.py','frontends.py','information_selector.py','score_frontend.py','run_frontend_batch.py','run_upstream.py','ba_audit.py')]}}
    previous=json.loads(a.previous_ledger.read_text()) if a.previous_ledger else []
    if a.previous_ledger and not previous:raise ValueError('Previous ledger must contain accounted attempts')
    carried=max([x['gpu_wall_s_cumulative'] for x in previous]+[0.])
    provenance['deterministic_ba']=a.deterministic_ba
    provenance['previous_ledger_sha256']=sha(a.previous_ledger) if a.previous_ledger else None
    provenance['gpu_wall_s_carried']=carried
    ledger_path=a.work/'ledger.json';ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    for row in ledger:
        setup=a.work/row['key']/'setup.json'
        if setup.exists():
            old=json.loads(setup.read_text())['command']
            if int(old[old.index('--stride')+1])!=a.prepared_stride:raise ValueError('Use a separate work directory for another prepared stride')
    spent=max([x['gpu_wall_s_cumulative'] for x in ledger]+[carried]);wait_deadline=time.monotonic()+a.wait_minutes*60
    inflight=a.work/'inflight.json'
    if inflight.exists():
        record=json.loads(inflight.read_text());conservative=min(max(0,time.monotonic()-record['start_monotonic']),record['limit_s'])
        spent=max(spent,record['spent_before']+conservative)
        raise RuntimeError(f'Interrupted child needs inspection before resume; conservative spent={spent:.1f}s, PID {record["pid"]}')
    stopped=False
    cases=json.loads(a.case_spec.read_text()) if a.case_spec else [dict(key=ds,dataset=ds,sequence=seq,
        prepared_path=str(Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1')/ds/seq))
        for ds,seq in [('rosario','sequence03'),('m3ed','tree_tunnel')]]
    if len({c['key'] for c in cases})!=len(cases):raise ValueError('Dataset output keys must be unique')
    for stage in (('smoke',) if a.smoke_only else ('smoke','full')):
      for case in cases:
       ds,seq,dataset=case['key'],case['sequence'],case['dataset']
       prep=Path(case['prepared_path'])
       inputs=json.loads((prep/'PREP_COMPLETE.json').read_text())
       for variant in a.variants:
        key=f'{ds}/{stage}/{variant}'
        if any(x['key']==key and x['status']=='done' for x in ledger):continue
        if spent>=a.budget_seconds:stopped=True;break
        out=a.work/ds/stage/variant
        if out.exists():
            count=1
            while out.with_name(variant+f'-attempt{count}').exists():count+=1
            out.rename(out.with_name(variant+f'-attempt{count}'))
        out.mkdir(parents=True,exist_ok=True)
        native=a.work/ds/stage/'leap_native';source=a.work/ds/stage/'cotracker_superpoint'
        cmd=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),'--leap',str(a.leap),'--weights',str(a.weights),
            '--asl',str(prep),'--out',str(out),'--mode','stereo','--fp16','--stride',str(a.prepared_stride),'--seed','0','--cpu-threads','4',
            '--initial-depth-seed','0','--save-front-cache']
        if stage=='smoke':cmd+=['--max-frames','40']
        if a.deterministic_ba:cmd+=['--deterministic-ba']
        if variant=='leap_native':cmd+=['--track-filter','native']
        else:cmd+=['--track-filter','common']
        if variant in ('leap_common','cotracker_original'):cmd+=['--select','cached','--points-in',str(native/'query_points')]
        if variant.startswith('cotracker'):
            cmd+=['--tracker','cotracker3','--cotracker',str(a.assets/'vendor/cotracker'),'--cotracker-weights',str(cw)]
        if variant=='cotracker_superpoint':
            cmd+=['--select','superpoint','--superpoint',str(a.assets/'vendor/superpoint'),'--superpoint-weights',str(sw)]
        if variant.startswith('cache_'):
            cmd+=['--tracker','cached','--select','cached','--points-in',str(source/'query_points'),'--cache-in',str(source/'track_cache')]
            if variant!='cache_identity':cmd+=['--ba-selection','random' if variant=='cache_random50' else 'information','--ba-points-per-frame','50']
        if stage=='full' and variant in ('cotracker_superpoint','cache_random50','cache_information50'):
            cmd+=['--dump-ba-every','128']
        revision='detba_' if a.deterministic_ba else ''
        if a.prepared_stride!=1:revision+=f'raws{inputs["raw_stride"]*a.prepared_stride}_'
        kg_id=(f'exp/{a.kg_prefix}-{ds}-'+('smoke-' if stage=='smoke' else '')+variant.replace('_','-')) if a.kg_prefix else f'exp/leapvo-fe-{revision.replace("_","-")}20261106-{ds}-{stage}-{variant.replace("_","-")}'
        task=Task.init(project_name='vio-bench',task_name=f'leapvo/{dataset}/{seq}/{revision}{variant}_{stage}_{a.series_date}',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
        task.add_tags(['HIG-115','frontend-series',stage,variant,'ssh-5060ti']);(out/'clearml_task_id.txt').write_text(task.id)
        if a.prepared_stride!=1:task.add_tags(['cadence-comparison',f'rawstride{inputs["raw_stride"]*a.prepared_stride}'])
        task.connect({'command':cmd,'variant':variant,'dataset':dataset,'case':case,'seed':0,'raw_stride':inputs['raw_stride']*a.prepared_stride,'prepared_stride':a.prepared_stride,'gpu_budget_s':a.budget_seconds,'grant':grant,
            'kg_exp_id':kg_id},name='run')
        task.connect(provenance,name='provenance');task.connect(inputs,name='inputs')
        (out/'setup.json').write_text(json.dumps({'command':cmd,'provenance':provenance,'inputs':inputs,'grant':grant},indent=2))
        if a.previous_ledger:shutil.copy2(a.previous_ledger,out/'previous_ledger.json')
        with zipfile.ZipFile(out/'source_code.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name in provenance['sources']:z.write(ROOT/name,name)
            for name in ('eval/camera_shape_eval.py','eval/speed_eval.py','landmarks/flowcache.py','landmarks/cams.py'):z.write(ROOT/name,name)
        for name in ('intrinsics.yaml','lever.yaml'):
            if (prep/name).exists():shutil.copy2(prep/name,out/name)
        shutil.copy2(a.leap/'configs/demo.yaml',out/'upstream_demo.yaml')
        status='failed';error=None;elapsed=0.;metrics=None
        try:
            ready_gpu(wait_deadline,a.work/'STOP')
            # Estimate before committing to a full sequence; never silently run
            # only a prefix and label it a full quality result.
            smoke=[x for x in ledger if x['key']==f'{ds}/smoke/{variant}' and x['status']=='done']
            if stage=='full' and smoke:
                selected=(inputs['selected_frames']+a.prepared_stride-1)//a.prepared_stride
                forecast=smoke[-1].get('forecast_wall_s',smoke[-1]['gpu_child_wall_s'])/40*selected*1.2
                if forecast>a.budget_seconds-spent:
                    status='skipped_budget';print('SKIP_BUDGET',key,forecast,a.budget_seconds-spent,flush=True);stopped=True
            if not stopped:
                print('GPU_START',key,'remaining_s',a.budget_seconds-spent,flush=True)
                rc,elapsed,reason=run_child(cmd,out,a.budget_seconds-spent,inflight,spent);spent+=elapsed
                if rc:raise RuntimeError(f'Child exit {rc}: {reason}; see process.log')
                from score_frontend import evaluate
                metrics=evaluate(prep,out,dataset,input_stride=a.prepared_stride)
                if variant=='cache_identity':
                    import numpy as np
                    control=np.loadtxt(source/'traj_tum.txt');cached=np.loadtxt(out/'traj_tum.txt')
                    error_max=float(np.max(np.abs(control[:,1:4]-cached[:,1:4])))
                    metrics['cache_position_max_abs_m']=error_max
                    if error_max>.001:raise ValueError(f'Cached BA replay failed trajectory identity: {error_max} m')
                logger=task.get_logger()
                for name in ('ape_se3_rmse_m','coverage','n_gt_matched','orientation_rmse_deg','cache_position_max_abs_m'):
                    if name in metrics:logger.report_single_value(name,metrics[name])
                for name,value in metrics.get('speed',{}).get('3s',{}).items():
                    if math.isfinite(value):logger.report_single_value('speed3_'+name,value)
                for name,value in metrics.get('sim3',{}).items():
                    if isinstance(value,(int,float)) and math.isfinite(value):
                        logger.report_single_value('sim3_'+name,value)
                stats=json.loads((out/'run_stats.json').read_text())
                logger.report_single_value('child_wall_s',elapsed);logger.report_single_value('combined_gpu_wall_s',spent)
                for name in ('t_net_s','t_ba_s','s_per_frame','max_mem_gb'):logger.report_single_value(name,stats[name])
                status='done';print('GPU_DONE',key,'wall_s',elapsed,'APE',metrics['ape_se3_rmse_m'],flush=True)
        except BaseException as e:
            error=str(e);(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
        finally:
            (out/'metrics.json').write_text(json.dumps(metrics,indent=2)) if metrics else None
            for folder in (() if a.result_artifacts_only else ('query_points','track_cache','ba_audit','tracking_audit')):
                if (out/folder).exists():archive_folder(out/folder,out/(folder+'.zip'))
            for f in sorted(out.iterdir()):
                if f.is_file() and (not a.result_artifacts_only or f.name in RESULT_ARTIFACTS):
                    task.upload_artifact(f.name,artifact_object=str(f))
            task.flush(wait_for_uploads=True)
            names=set(Task.get_task(task_id=task.id).artifacts)
            if status=='done' and not {'run_stats.json','traj_tum.txt','metrics.json','setup.json'}<=names:
                status='failed';error='Required artifact upload unverified'
            tid=task.id;task.close()
            if status=='failed':Task.get_task(task_id=tid).mark_failed(status_reason=error or 'failed',force=True)
            row=dict(key=key,status=status,task_id=tid,gpu_child_wall_s=elapsed,gpu_wall_s_cumulative=spent,error=error)
            ledger.append(row);ledger_path.write_text(json.dumps(ledger,indent=2))
            if inflight.exists():inflight.unlink()
        if status=='failed':raise SystemExit(1)
        if stopped:break
       if stopped:break
      if stopped:break
    print('FRONTEND_BATCH_FINISHED',json.dumps({'gpu_spent_s':spent,'budget_s':a.budget_seconds,'budget_stopped':stopped,'jobs':len(ledger)}),flush=True)


if __name__=='__main__':main()
