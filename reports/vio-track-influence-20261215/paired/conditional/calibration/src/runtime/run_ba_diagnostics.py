"""Granted two-sequence BA capture. Single GPU, 3600 s combined child wall ceiling.

Existing source datasets stay read-only. CPU conversion uses temporary RAM;
reusable rectified stride-3 inputs live in the shared dataset directory.
Each smoke/full job starts ClearML before preparation and uploads snapshots.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def command(cmd,log,deadline):
    print('COMMAND',cmd,flush=True)
    with open(log,'w') as f:
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        previous=0
        while p.poll() is None:
            if time.monotonic()>deadline:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
                raise TimeoutError('Granted time ceiling reached')
            text=Path(log).read_text(errors='replace')
            if len(text)>previous:print(text[previous:],end='',flush=True);previous=len(text)
            time.sleep(5)
        rc=p.wait()
    text=Path(log).read_text(errors='replace')
    if len(text)>previous:print(text[previous:],end='',flush=True)
    if rc:raise RuntimeError(f'Process exit {rc}: {cmd[1:3]}')


def prepare(ds,work,shared,deadline):
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    seq='tree_tunnel' if ds=='m3ed' else 'sequence03'
    out=shared/ds/seq
    complete=out/'PREP_COMPLETE.json'
    if complete.exists():return out,json.loads(complete.read_text())
    temp=work/'conversion'/ds
    temp.mkdir(parents=True,exist_ok=True)
    source=Path('/srv/mlteam/workspace')
    if ds=='m3ed':
        h=source/'m3ed/car_forest_tree_tunnel'
        # Limit the existing converter's PNG encoder pool to four workers.
        snippet="import sys,functools,cv2;cv2.setNumThreads(1);sys.path.insert(0,sys.argv[1]);import m3ed_to_asl as m;m.write_cam=functools.partial(m.write_cam,workers=4);sys.argv=sys.argv[2:];m.main()"
        cmd=[sys.executable,'-c',snippet,str(ROOT/'tools/m3ed'),'m3ed_to_asl.py',
             '--data-h5',str(h/'car_forest_tree_tunnel_data.h5'),'--pose-h5',str(h/'car_forest_tree_tunnel_pose_gt.h5'),
             '--out',str(temp),'--right']
    else:
        r=source/'rosario_v1/sequence_03'
        cmd=[sys.executable,str(ROOT/'tools/rosario/rosario_to_asl.py'),'--bag',str(r/'sequence03.bag'),
             '--calib',str(r/'calibration03.yaml'),'--gt',str(r/'sequence03_gt.txt'),'--out',str(temp)]
    command(cmd,work/f'convert_{ds}.log',deadline)
    out.mkdir(parents=True,exist_ok=True)
    # Check the size projection from actual source frames before writing the
    # shared derived copy. Original input directories are never removed.
    raw=list((temp/'asl/mav0/cam0/data').glob('*.png'))
    projected=sum(f.stat().st_size for f in raw)/max(len(raw),1)*((len(raw)+2)//3)*2
    if ds=='m3ed':projected*=.5  # target has one quarter of the raw pixels
    if shutil.disk_usage(out).free<projected+512*1024**2:
        raise RuntimeError('Insufficient shared-disk space for selected rectified inputs')
    command([sys.executable,str(ROOT/'tools/m3ed/stereo_rect.py'),str(temp),'--out',str(out),
             '--stride','3','--scale','.5' if ds=='m3ed' else '1',
             '--defaults',str(ROOT/'methods/dbafusion/configs/rover_t265.yaml')],work/f'rectify_{ds}.log',deadline)
    for name in ('gt_tum.txt','lever.yaml','calib.yaml','manifest.json'):
        if (temp/name).exists():shutil.copy2(temp/name,out/name)
    rows=[line.split(',') for line in (out/'mav0/cam0/data.csv').read_text().splitlines() if line and not line.startswith('#')]
    h=hashlib.sha256()
    for ns,name in rows:
        img=cv2.imread(str(out/'mav0/cam0/data'/name),cv2.IMREAD_GRAYSCALE)
        if img is None or not (out/'mav0/cam1/data'/name).exists():raise ValueError('Incomplete stereo preparation')
        h.update(img.tobytes())
    manifest=dict(dataset=ds,sequence=seq,raw_stride=3,runner_stride=1,selected_frames=len(rows),
                  input_pixels_sha256=h.hexdigest(),intrinsics_sha256=digest(out/'intrinsics.yaml'),
                  frames_sha256=digest(out/'mav0/cam0/data.csv'),source_root=str(source),prepared_path=str(out))
    complete.write_text(json.dumps(manifest,indent=2))
    # Only this invocation's private intermediate conversion is disposable.
    # Rectification and hash verification have both finished before cleanup.
    shutil.rmtree(temp)
    return out,manifest


def replay_windows(out,prep):
    import numpy as np
    from ba_audit import replay,compare_drop,normal_system
    records=[]
    height=int(__import__('yaml').safe_load((prep/'intrinsics.yaml').read_text())['height'])
    for f in sorted((out/'ba_audit').glob('*.npz')):
        s=np.load(f);base=replay(s);ref=s['delta_pose_gpu']
        parity=bool(np.allclose(base['delta_pose'],ref,rtol=.005,atol=1e-5))
        if not parity:raise ValueError(f'CPU/GPU replay mismatch: {f.name}; max={np.max(abs(base["delta_pose"]-ref))}')
        top=s['point_ids'][s['point_uvrho'][:,1]<.2*height]
        row=dict(window=f.name,frame=int(s['frame']),cpu_gpu_max_abs=float(np.max(abs(base['delta_pose']-ref))),
                 top20_count=len(top),total_points=len(s['point_ids']),top20=compare_drop(s,top))
        rng=np.random.default_rng(int(s['frame']))
        row['random_equal_count']=compare_drop(s,rng.choice(s['point_ids'],len(top),replace=False))
        full=normal_system(s);drop=normal_system(s,top)
        it=np.arange(len(full['y'])).reshape(-1,6)[:,:3].ravel();ir=np.arange(len(full['y'])).reshape(-1,6)[:,3:].ravel()
        for name,index in [('translation',it),('rotation',ir)]:
            total=float(np.diag(full['S'])[index].sum());removed=total-float(np.diag(drop['S'])[index].sum())
            row[f'top20_{name}_schur_trace_share']=removed/max(total,1e-20)
        records.append(row)
    if not records:raise ValueError('No BA snapshots were produced')
    result=dict(windows=len(records),cpu_gpu_parity_passed=True,
                translation_update_change_median=float(np.median([x['top20']['translation_update_change'] for x in records])),
                rotation_update_change_rad_median=float(np.median([x['top20']['rotation_update_change_rad'] for x in records])),
                local_only=True,records=records)
    (out/'replay_summary.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--leap',type=Path,required=True)
    ap.add_argument('--weights',type=Path,required=True)
    ap.add_argument('--baseline-state',type=Path,required=True)
    ap.add_argument('--shared-prep',type=Path,default=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1'))
    a=ap.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    os.umask(0o007)
    from clearml import Task
    state=json.loads(a.baseline_state.read_text())
    ledger_path=a.work/'ledger.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    gpu_spent=max([r.get('gpu_wall_s_cumulative',0) for r in ledger]+[0.])
    if hasattr(os,'sched_setaffinity'):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    # A stricter total wall stop also bounds preparation and upload delays.
    deadline=time.monotonic()+90*60
    from run_upstream import verify_upstream,WEIGHTS
    verify_upstream(a.leap)
    if digest(a.weights)!=WEIGHTS:raise ValueError('Weights digest mismatch')
    for ds in ('rosario','m3ed'):
        prep=None
        for stage in ('smoke','full'):
            if any(r['dataset']==ds and r['stage']==stage and r['ok'] for r in ledger):
                print('RESUME_SKIP_DONE',ds,stage,flush=True)
                continue
            seq='sequence03' if ds=='rosario' else 'tree_tunnel'
            out=a.work/ds/stage
            if out.exists():
                attempt=1
                while out.with_name(f'{stage}-attempt{attempt}').exists():attempt+=1
                out.rename(out.with_name(f'{stage}-attempt{attempt}'))
            out.mkdir(parents=True,exist_ok=True)
            task=Task.init(project_name='vio-bench',task_name=f'leapvo/{ds}/{seq}/stereo_fp16_s3_ba_diagnostic_{stage}_20261105',
                           reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
            task.add_tags(['ssh-5060ti','ba-diagnostic','HIG-115',stage])
            (out/'clearml_task_id.txt').write_text(task.id)
            task.connect(dict(seed=0,mode='stereo',precision='fp16',raw_stride=3,prepared_stride=1,
                              dump_ba_every_processed=16,combined_gpu_wall_budget_s=3600,
                              shared_inputs_readonly=True,filters_applied=False,weights_sha256=WEIGHTS),name='run')
            error=None
            try:
                if prep is None:prep,meta=prepare(ds,a.work,a.shared_prep,deadline)
                else:meta=json.loads((prep/'PREP_COMPLETE.json').read_text())
                expected=state['jobs'][f'{ds}-full']['run_stats']['input_pixels_sha256']
                if meta['input_pixels_sha256']!=expected:raise ValueError('Prepared left frames differ from granted baseline inputs')
                (out/'input_manifest.json').write_text(json.dumps(meta,indent=2));task.connect(meta,name='inputs')
                if gpu_spent>=3600:raise TimeoutError('Combined GPU time grant exhausted')
                cmd=[sys.executable,'-u',str(ROOT/'methods/leapvo/leap_stereo.py'),'--leap',str(a.leap),
                     '--weights',str(a.weights),'--asl',str(prep),'--out',str(out),'--mode','stereo',
                     '--fp16','--stride','1','--seed','0','--cpu-threads','4','--dump-ba-every','16']
                if stage=='smoke':cmd+=['--max-frames','40']
                task.connect({'command':cmd,'code_sha256':digest(ROOT/'methods/leapvo/leap_stereo.py'),
                              'audit_sha256':digest(ROOT/'methods/leapvo/ba_audit.py')},name='provenance')
                t0=time.monotonic()
                try:command(cmd,out/'process.log',min(deadline,t0+3600-gpu_spent))
                finally:gpu_spent+=time.monotonic()-t0
                result=replay_windows(out,prep)
                task.get_logger().report_single_value('captured_windows',result['windows'])
                task.get_logger().report_single_value('combined_gpu_child_wall_s',gpu_spent)
                print('REPLAY_OK',ds,stage,result['windows'],'windows; GPU wall used',gpu_spent,flush=True)
            except BaseException as exc:
                error=exc;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
            finally:
                for f in sorted(out.rglob('*')):
                    if f.is_file():task.upload_artifact(str(f.relative_to(out)).replace('/','__'),artifact_object=str(f))
                task.flush(wait_for_uploads=True)
                fresh=Task.get_task(task_id=task.id)
                required={'error.txt'} if error else {'run_stats.json','traj_tum.txt','replay_summary.json','input_manifest.json'}
                if not required.issubset(fresh.artifacts):error=RuntimeError('Required diagnostic artifact upload not verified')
                tid=task.id;task.close()
                if error:Task.get_task(task_id=tid).mark_failed(status_reason=str(error)[:200],force=True)
                ledger.append(dict(dataset=ds,stage=stage,task_id=tid,ok=error is None,gpu_wall_s_cumulative=gpu_spent,error=str(error) if error else None))
                (a.work/'ledger.json').write_text(json.dumps(ledger,indent=2))
            if error:raise SystemExit(1)
    print('DIAGNOSTIC_BATCH_DONE',json.dumps(ledger),flush=True)


if __name__=='__main__':main()
