"""Exact fixed translation replay; archived causal orientations, not new GPU timing."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml
from clearml import Task
from heading import midpoint

H=Path(__file__).resolve().parent

def poses(rows):
    T=np.repeat(np.eye(4)[None],len(rows),axis=0);T[:,:3,:3]=Rotation.from_quat(rows[:,4:]).as_matrix();T[:,:3,3]=rows[:,1:4];return T

def evaluate_case(p,c,out):
    sys.path[:0]=[p['code_root'],str(Path(p['code_root'])/'methods/leapvo')]
    if c['key']=='terrasentia':from tools.tracked_depth_bench.terra_evaluation import evaluate
    else:from score_frontend import evaluate
    result={}
    for name in ('visual','heading','full_gyro'):
        folder=out/'online'/name;m=evaluate(Path(c['prepared']),folder,c['dataset'])
        if c['key']=='park':
            gt=np.loadtxt(H/'common-gt.txt');gt=gt[np.argsort(gt[:,0],kind='stable')];gt=gt[np.r_[True,np.diff(gt[:,0])>0]]
            ic=np.array(json.loads(Path(c['imu_sidecar']).read_text())['T_imu_cam']);arm=np.array(yaml.safe_load((Path(c['prepared'])/'lever.yaml').read_text())['prism']['position_in_imu']);lever=ic[:3,:3].T@(arm-ic[:3,3])
            d=np.loadtxt(folder/'traj_tum.txt');r=Rotation.from_quat(d[:,4:]);pc=d[:,1:4]+r.apply(ic[:3,3]);rc=r*Rotation.from_matrix(ic[:3,:3]);g=gt[(gt[:,0]>=d[0,0])&(gt[:,0]<=d[-1,0])]
            pp=np.column_stack([np.interp(g[:,0],d[:,0],x) for x in pc.T])+Slerp(d[:,0],rc)(g[:,0]).apply(lever)
            u,_,vt=np.linalg.svd((pp-pp.mean(0)).T@(g[:,1:4]-g[:,1:4].mean(0)));A=u@np.diag([1,1,np.sign(np.linalg.det(u@vt))])@vt;aligned=(pp-pp.mean(0))@A+g[:,1:4].mean(0)
            m.update(common_gt_ape_se3_m=float(np.sqrt(np.mean(np.sum((aligned-g[:,1:4])**2,axis=1)))),common_gt_used=len(g),common_gt_total=len(gt))
            np.savetxt(folder/'common_gt_aligned.txt',np.column_stack([g[:,0],aligned,g[:,1:4],np.linalg.norm(aligned-g[:,1:4],axis=1)]))
        else:
            original=json.loads((Path.home()/'vb/online-vio-20261127'/(c['key']+'-full')/'result.json').read_text())['methods'][name]
            m.update(common_gt_ape_se3_m=m['ape_se3_rmse_m'],common_gt_used=m.get('n_gt_matched',len(m.get('matched_GPS',[]))),common_gt_total=original['common_gt_total'])
        result[name]=m
    assert len({m['common_gt_used'] for m in result.values()})==1
    return result

def run_case(p,c):
    key=c['key'];old=Path.home()/'vb/online-vio-20261127'/(key+'-full');out=H/'cpu_replay'/key;out.mkdir(parents=True,exist_ok=True)
    task=Task.init(project_name='vio-bench',task_name=f'online-spct3/{key}/fixed-emitted-translation-CPU/ebae023',reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False)
    task.connect(dict(upstream='ebae023b0fbfa33164e0f9cf1e3b470e8002113d',source=str(old),method='Fixed integration between consecutive emitted visual poses; archived causal gyro orientations unchanged',inputs='as-emitted camera/IMU poses only, no final-revised history; accelOFF; original gyro startup unchanged',measurement='CPU postprocess wall only, no SP/CT3 inference timing or GPU peak claim',evaluation='same original common GT support, one globalSE3scale1; Terra planarGPS caveat',authorization='27Nov user asks recompute published fix'))
    (out/'task.json').write_text(json.dumps(dict(id=task.id)))
    start=time.perf_counter()
    try:
        rows={k:np.loadtxt(old/'online'/k/'traj_tum.txt') for k in ('visual','heading','full_gyro')}
        assert all(np.array_equal(x[:,0],rows['visual'][:,0]) for x in rows.values())
        ic=np.array(json.loads(Path(c['imu_sidecar']).read_text())['T_imu_cam']);ci=np.linalg.inv(ic)
        data={k:poses(v) for k,v in rows.items()}
        if c['output_frame']=='camera':data={k:v@ci for k,v in data.items()}
        V=data['visual'];rv=Rotation.from_matrix(V[:,:3,:3]);local=np.array([midpoint(rv[i-1],rv[i]).inv().apply(V[i,:3,3]-V[i-1,:3,3]) for i in range(1,len(V))])
        check=V[0,:3,3]+np.cumsum(np.array([midpoint(rv[i-1],rv[i]).apply(local[i-1]) for i in range(1,len(V))]),axis=0)
        np.testing.assert_allclose(check,V[1:,:3,3],atol=1e-9)
        for name in ('visual','heading','full_gyro'):
            folder=out/'online'/name;folder.mkdir(parents=True,exist_ok=True)
            if name=='visual':shutil.copyfile(old/'online'/name/'traj_tum.txt',folder/'traj_tum.txt');continue
            T=data[name].copy();r=Rotation.from_matrix(T[:,:3,:3]);T[0,:3,3]=V[0,:3,3]
            for i in range(1,len(T)):T[i,:3,3]=T[i-1,:3,3]+midpoint(r[i-1],r[i]).apply(local[i-1])
            if c['output_frame']=='camera':T=T@ic
            np.savetxt(folder/'traj_tum.txt',np.column_stack([rows[name][:,0],T[:,:3,3],Rotation.from_matrix(T[:,:3,:3]).as_quat()]),fmt='%.10f')
        metrics=evaluate_case(p,c,out)
        result=dict(status='done',kind='CPU replay of as-emitted outputs; full fresh GPU recomputation queued separately',CPU_wall_s=time.perf_counter()-start,methods=metrics,frames=len(V),task_id=task.id,source_sha256={k:hashlib.sha256((old/'online'/k/'traj_tum.txt').read_bytes()).hexdigest() for k in rows})
        (out/'result.json').write_text(json.dumps(result,indent=2))
        for k,m in metrics.items():task.get_logger().report_single_value(k+'_APE_SE3_m',m['common_gt_ape_se3_m'])
    except BaseException:(out/'error.txt').write_text(traceback.format_exc());raise
    finally:
        for f in out.rglob('*'):
            if f.is_file():task.upload_artifact(str(f.relative_to(out)),artifact_object=str(f),wait_on_upload=True)
        task.upload_artifact('source',artifact_object=str(Path(__file__)),wait_on_upload=True)
        if (out/'result.json').exists():task.mark_completed()
        else:task.mark_failed(status_reason='see preserved error')
        task.close()

if __name__=='__main__':
    p=json.loads((H/'source-plan.json').read_text())
    for c in p['cases']:run_case(p,c)
