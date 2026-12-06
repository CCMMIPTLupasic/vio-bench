"""CPU-only, resumable ROVER T265 stride-3 source and rectified shared cache.

Selected original PNG bytes are CRC-verified and kept persistently in shared
storage. No full ZIP, personal duplicate, GPU import, or source cleanup.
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
SOURCE=Path('/srv/mlteam/workspace/datasets/ROVER/t265-stride3-source')
PREP=Path('/srv/mlteam/workspace/datasets/vio-bench/leapvo-rect-s3-v1/rover')
SEQS=('garden_large_day_2024-05-29_1','park_2023-07-31')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(name):
    token=Path(name).stem.split('_')[-1];a,_,b=token.partition('.')
    return int(a)*10**9+int((b+'0'*9)[:9])


def worker(seq):
    import numpy as np,cv2,yaml
    cv2.setNumThreads(1)
    sys.path.insert(0,str(ROOT/'tools/rover'))
    import fetch_subset as fetch
    import rovercalib as rc
    base=SOURCE/seq;raw=base/'raw';raw.mkdir(parents=True,exist_ok=True,mode=0o2770)
    out=PREP/seq;out.mkdir(parents=True,exist_ok=True,mode=0o2770)
    if (out/'PREP_COMPLETE.json').exists():print('ALREADY_PREPARED',seq);return
    src=fetch.make_source(seq,'hf');size,entries=fetch.read_central_directory(src)
    groups=fetch.select(entries);pp=raw/'progress.json';progress=json.loads(pp.read_text()) if pp.exists() else {}
    fetch.fetch_group(src,str(base),groups['text'],'text',progress,size,jobs=2)
    rows=[x.split(',') for x in (raw/'imu.txt').read_text().splitlines() if x and not x.startswith('#')]
    def ns(s):
        a,_,b=s.partition('.');return int(a)*10**9+int((b+'0'*9)[:9])
    ti=np.asarray([ns(r[0]) for r in rows],dtype=np.int64);vals=np.asarray([[float(v) for v in r[1:7]] for r in rows])
    assert np.all(np.diff(ti)>0)
    thinned=[0]
    for k in range(1,len(ti)):
        if ti[k]-ti[thinned[-1]]>=2_500_000:thinned.append(k)
    ti=ti[thinned];vals=vals[thinned]
    left={stamp(e['name']):e for e in groups['cam_left']};right={stamp(e['name']):e for e in groups['cam_right']}
    rk=np.array(sorted(right),dtype=np.int64);pairs=[]
    for t in sorted(left):
        if not ti[0]<=t<=ti[-1]:continue
        j=int(np.searchsorted(rk,t));c=min((i for i in (j-1,j) if 0<=i<len(rk)),key=lambda i:abs(int(rk[i])-t),default=None)
        if c is not None and abs(int(rk[c])-t)<2_000_000:pairs.append((t,int(rk[c])))
    pairs=pairs[::3]
    if len(pairs)<100:raise ValueError('Too few selected stereo pairs')
    selected={'cam_left':[left[t] for t,_ in pairs],'cam_right':[right[r] for _,r in pairs]}
    selection_hash=hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
    manifest=dict(sequence=seq,source_urls=src.parts,raw_stride=3,selection_sha256=selection_hash,
        selected_pairs=len(pairs),full_left_frames=len(left),selected_members=selected,
        source_kind='original CRC-verified T265 PNG bytes, selected AFTER IMU overlap and stereo pairing; persistent shared subset',
        calibration_sha256=sha(ROOT/'tools/rover/calib/calib_t265.yaml'))
    mp=base/'source_manifest.json'
    if mp.exists() and json.loads(mp.read_text())['selection_sha256']!=selection_hash:raise ValueError('Existing source selection differs')
    mp.write_text(json.dumps(manifest,indent=2))
    projected=sum(e['usize'] for group in selected.values() for e in group)+len(pairs)*2*350_000
    if shutil.disk_usage(base).free<projected+8*1024**3:raise ValueError('Insufficient space including reserve; no files deleted')
    for key,group in selected.items():
        ordered=sorted(group,key=lambda e:e['off'])
        fetch.fetch_group(src,str(base),ordered,key,progress,size,jobs=2)
    c=rc.load();g=rc.stereo_rectified(c,(640,480),100.);P=np.array([[g['fx'],0,g['cx']],[0,g['fy'],g['cy']],[0,0,1.]])
    maps={}
    for key,R in [('cam0',g['R0']),('cam1',g['R1'])]:
        cam=c[key];fx,fy,cx,cy=cam['intrinsics'];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        maps[key]=cv2.fisheye.initUndistortRectifyMap(K,np.asarray(cam['distortion']),R,P,(640,480),cv2.CV_16SC2)
        (out/'mav0'/key/'data').mkdir(parents=True,exist_ok=True,mode=0o2770)
    from concurrent.futures import ThreadPoolExecutor
    def rectify(pair):
        t,r=pair
        for key,entry,group in [('cam0',left[t],'cam_left'),('cam1',right[r],'cam_right')]:
            target=out/'mav0'/key/'data'/f'{t}.png'
            if target.exists():continue
            image=cv2.imread(str(raw/group/Path(entry['name']).name),0)
            if image is None:raise ValueError('Unreadable source PNG')
            image=cv2.remap(image,*maps[key],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            temp=target.with_name(target.stem+'.tmp.png')
            if not cv2.imwrite(str(temp),image):raise ValueError('PNG write failed')
            temp.replace(target)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(rectify,pairs)):
            if i%500==0:print('RECTIFIED',seq,i,len(pairs),flush=True)
    csv='#timestamp [ns],filename\n'+''.join(f'{t},{t}.png\n' for t,_ in pairs)
    for key in maps:(out/'mav0'/key/'data.csv').write_text(csv)
    (out/'mav0/imu0').mkdir(exist_ok=True)
    with (out/'mav0/imu0/data.csv').open('w') as f:
        f.write('#timestamp [ns],wx,wy,wz,ax,ay,az\n')
        for t,row in zip(ti,vals):f.write(str(t)+','+','.join(f'{x:.9f}' for x in np.r_[row[3:6],row[:3]])+'\n')
    gt=[x.split() for x in (raw/'groundtruth.txt').read_text().splitlines() if x and not x.startswith('#')]
    (out/'gt_tum.txt').write_text(''.join(f'{ns(r[0])/1e9:.9f} {r[1]} {r[2]} {r[3]} 0 0 0 1\n' for r in gt))
    shutil.copy2(ROOT/'tools/rover/calib/calib_t265.yaml',out/'lever.yaml')
    info=dict(model='pinhole',width=640,height=480,fx=g['fx'],fy=g['fy'],cx=g['cx'],cy=g['cy'],
        baseline_m=g['baseline'],T_imu_rect=g['T_imu_rect'].tolist(),R_rect_cam0=g['R0'].tolist(),R_rect_cam1=g['R1'].tolist(),
        distortion=[0,0,0,0],note='same rovercalib.stereo_rectified geometry as historical T265 benchmark; both cameras use common P')
    (out/'intrinsics.yaml').write_text(yaml.safe_dump(info))
    digest=hashlib.sha256()
    for t,_ in pairs:
        image=cv2.imread(str(out/'mav0/cam0/data'/f'{t}.png'),0)
        if image is None or image.shape!=(480,640) or not (out/'mav0/cam1/data'/f'{t}.png').exists():raise ValueError('Incomplete derived pair')
        digest.update(image.tobytes())
    complete=dict(dataset='rover',sequence=seq,raw_stride=3,runner_stride=1,selected_frames=len(pairs),
        input_pixels_sha256=digest.hexdigest(),intrinsics_sha256=sha(out/'intrinsics.yaml'),frames_sha256=sha(out/'mav0/cam0/data.csv'),
        source_root=str(base),source_manifest_sha256=sha(mp),prepared_path=str(out),cpu_only=True)
    (out/'PREP_COMPLETE.json').write_text(json.dumps(complete,indent=2));print('PREP_COMPLETE',json.dumps(complete),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=SEQS);p.add_argument('--work',type=Path);a=p.parse_args()
    if a.worker:return worker(a.worker)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU preparation requires CUDA disabled')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-4:])
    from clearml import Task
    a.work.mkdir(parents=True,exist_ok=True);os.umask(0o007);deadline=time.monotonic()+90*60
    for seq in SEQS:
        task=Task.init(project_name='vio-bench',task_name=f'leapvo/rover/{seq}/prepare_shared_t265_s3_20261106',
                       reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
        task.add_tags(['cpu-only','dataset-preparation','HIG-115','all4-frontends'])
        job=a.work/seq;job.mkdir(exist_ok=True);(job/'clearml_task_id.txt').write_text(task.id)
        task.connect(dict(source=str(SOURCE/seq),derived=str(PREP/seq),raw_stride=3,no_GPU=True,
                          source_cleanup=False,code_sha256=sha(__file__),total_timeout_s=5400))
        error=None;child=None
        try:
            remaining=int(deadline-time.monotonic())
            if remaining<60:raise TimeoutError('Total CPU prep window exhausted')
            command=['timeout','--signal=TERM','--kill-after=3s',str(remaining-10),sys.executable,'-u',__file__,'--worker',seq]
            with (job/'process.log').open('w') as f:child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            rc=child.wait(timeout=remaining)
            if rc:raise RuntimeError(f'Preparation worker exit {rc}; shared partial source is preserved')
            complete=json.loads((PREP/seq/'PREP_COMPLETE.json').read_text())
            task.get_logger().report_single_value('selected_frames',complete['selected_frames'])
        except BaseException as e:
            error=e
            if child and child.poll() is None:os.killpg(child.pid,signal.SIGKILL);child.wait()
            (job/'error.txt').write_text(traceback.format_exc())
        finally:
            for f in job.iterdir():
                if f.is_file():task.upload_artifact(f.name,artifact_object=str(f))
            for f in [Path(__file__),SOURCE/seq/'source_manifest.json']+[PREP/seq/n for n in ('intrinsics.yaml','lever.yaml','gt_tum.txt','PREP_COMPLETE.json')]:
                if f.exists():task.upload_artifact('source_'+f.name,artifact_object=str(f))
            task.flush(wait_for_uploads=True);tid=task.id;task.close()
            if error:Task.get_task(task_id=tid).mark_failed(force=True,status_reason=str(error)[:150])
        if error:raise error


if __name__=='__main__':main()
