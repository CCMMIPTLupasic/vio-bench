"""Preregistered local CPU transfer of causal stereo output-scale policies."""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/scale-freeze-transfer-20261205'
UP = ROOT / 'results/upstream-review-20261203/tools/scale_anchor'
sys.path.insert(0, str(UP))
from anchor_replay import Anchor, interpolate, replay, rigid_rmse

CASES = ('park', 'garden', 'rosario', 'terrasentia')
ARMS = dict(park=[.07057006986554,.1742628514738404,-.40500919218331277],
            garden=[.07057006986554,.1742628514738404,-.40500919218331277],
            rosario=[.5219154005394766,.01451421133306469,-.2859836755324583],
            terrasentia=[.06,-.01,-.37])
POLICIES = [('raw', None, 'raw')] + [(f'g{int(100*g):03d}_{m}', g, m)
    for g in (1., .35) for m in ('dynamic', 'first_proposal', 'freeze_after5')]


def sources(case):
    folder = ROOT / 'results/depth-scale-trials-20261203/gpu/jobs' / case / 'all/full'
    anchors = ROOT / 'results/depth-scale-trials-20261203/anchor-inputs' / f'{"terra" if case=="terrasentia" else case}-p9-c240-phase0.csv'
    return folder, anchors


def node_id(case, policy):
    return f'exp/scale-freeze-transfer-{case}-{policy.replace("_", "-")}-20261205'


def write_node(path, obj, body):
    text = '---\n' + yaml.safe_dump(obj, sort_keys=False, allow_unicode=True) + '---\n' + body + '\n'
    assert len(text.encode()) <= 3000
    path.write_text(text)


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    setups = []
    for case in CASES:
        folder, anchors = sources(case)
        for policy, gate, mode in POLICIES:
            setup = dict(case=case, policy=policy, mode=mode, min_chord_m=gate,
                where='User Mac CPU, numpy/scipy; no GPU or fresh image inference',
                code=commit+' + tools/scale_freeze_transfer/run.py (source SHA captured at execution)',
                method='Saved SP/CT3 all-depth BA + live gyro-heading; accelerometer OFF; output increments only',
                data=str(folder.relative_to(ROOT)), anchors=str(anchors.relative_to(ROOT)),
                sensors='Saved rectified stereo metric windows, raw gyro in heading/stereo; no accelerometer. Dataset rig from source setup.',
                availability='Anchor end + measured CPU cost, centered pose reference needs already observed right neighbor; apply future increments only',
                correction='Existing alpha=.5 log-smoother, clip proposal [.8,1.25]; first_proposal freezes clipped first accepted proposal directly; freeze_after5 retains dynamic warmup',
                eval='Same saved common GT per dataset, one global SE(3), scale=1, unchanged lever/association. GT only scoring and diagnostic 3s chord histograms.',
                repeats=1, limits='Local saved-data replay only, expected <5min total; zero billed resources; GPU memory N/A',
                selection='Both gates 1m and .35m fixed before scores; .35m already evaluated in source. No best-policy selection by GT.',
                fallback='No accepted update => identity; fewer than 5 => freeze_after5 remains dynamic, report not frozen',
                authorization='User05Dec: изучи такой подход на других датасетах; exclude Scout')
            path = OUT / case / policy
            path.mkdir(parents=True, exist_ok=True)
            (path/'setup.json').write_text(json.dumps(setup, indent=2, ensure_ascii=False))
            node = ROOT/'kg/nodes'/f'{node_id(case,policy)}.md'
            assert not node.exists(), node
            config={k:v for k,v in setup.items() if k not in ('case','policy','mode','anchors')}
            config['variant']=policy
            write_node(node, dict(review='draft', author='codex', date='2026-12-05', status='planned', config=config,
                based_on=['finding/m3ed-fixed-gain-prefix-matches-dynamic-20261205'],
                raw=[dict(kind='setup',uri='proj://'+str((path/'setup.json').relative_to(ROOT)))]),
                'Registered before transfer scores. Same inputs and support for every policy; n=1.')
            setups.append(setup)
    (OUT/'preregistered.json').write_text(json.dumps(setups, indent=2, ensure_ascii=False))
    print('Registered',len(setups),'CPU replays before scoring')


def apply_policy(ts, xyz, anchors, gate, mode):
    if mode=='raw':return xyz.copy(),np.ones(len(ts)-1),[]
    dynamic, gains, audit = replay(ts, xyz, anchors, center_reference=True, min_chord_m=gate)
    if mode=='dynamic':return dynamic,gains,audit
    if mode=='first_proposal':
        gains=np.ones(len(ts)-1)
        if audit:gains[ts[:-1]>=audit[0][0]-1e-10]=np.clip(audit[0][5],.8,1.25)
    elif mode=='freeze_after5':
        if len(audit)>=5:gains[ts[:-1]>=audit[4][0]-1e-10]=audit[4][6]
    else:raise ValueError(mode)
    out=xyz.copy()
    out[1:]=out[0]+np.cumsum(np.diff(xyz,axis=0)*gains[:,None],axis=0)
    return out,gains,audit


def marker_positions(case, tr, times, xyz):
    if case=='terrasentia':
        arm=interpolate(tr[:,0],Rotation.from_quat(tr[:,4:8]).apply(ARMS[case]),times)
    else:arm=Slerp(tr[:,0],Rotation.from_quat(tr[:,4:8]))(times).apply(ARMS[case])
    return interpolate(tr[:,0],xyz,times)+arm


def rigid_transform(x,y):
    a=x-x.mean(0);b=y-y.mean(0);u,_,v=np.linalg.svd(a.T@b)
    rot=u@np.diag([1,1,np.linalg.det(u@v)])@v
    return (x-x.mean(0))@rot+y.mean(0)


def local_windows(times, est, gt):
    rows=[]
    for start in np.arange(times[0],times[-1]-3+1e-8,3):
        ep=interpolate(times,est,[start,start+3]);gp=interpolate(times,gt,[start,start+3])
        a=float(np.linalg.norm(ep[1]-ep[0]));b=float(np.linalg.norm(gp[1]-gp[0]))
        rows.append(dict(start_s=float(start),center_s=float(start+1.5),end_s=float(start+3),
            estimated_chord_m=a,GT_chord_m=b,valid=b>=1 and a>=.1,
            required_scale_GT_diagnostic=b/a if b>=1 and a>=.1 else None))
    return rows


def run():
    assert (OUT/'preregistered.json').exists()
    rows=[];checks=[]
    for case in CASES:
        folder, afile=sources(case)
        tr=np.loadtxt(folder/'gyro_online/heading/traj_tum.txt',ndmin=2)
        mfile=folder/'gyro_online/heading'/('common_gt_aligned.txt' if case=='park' else 'matched_position_eval.txt')
        matched=np.loadtxt(mfile,ndmin=2)[:,:7]
        source=json.loads((folder/'result.json').read_text())
        assert np.isfinite(tr).all() and (np.diff(tr[:,0])>0).all()
        assert matched[0,0]>=tr[0,0] and matched[-1,0]<=tr[-1,0]
        before=marker_positions(case,tr,matched[:,0],tr[:,1:4])
        frame_residual=rigid_rmse(before,matched[:,1:4]);assert frame_residual<.001,(case,frame_residual)
        baseline=rigid_rmse(before,matched[:,4:7])
        assert abs(baseline-source['methods']['heading']['common_gt_ape_se3_m'])<2e-5,(case,baseline)
        with afile.open() as stream:
            anchor_rows=list(csv.DictReader(stream))
        anchors=[Anchor(float(a['start_s']),float(a['end_s']),float(a['metric_chord_m']),
                        float(a['available_s'])+float(a['cpu_wall_s']))
                 for a in anchor_rows if a['metric_chord_m']]
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (folder/'gyro_online/heading/traj_tum.txt',mfile,afile,folder/'result.json',Path(__file__),UP/'anchor_replay.py')}
        for policy,gate,mode in POLICIES:
            dest=OUT/case/policy;assert (dest/'setup.json').exists()
            start=time.perf_counter();xyz,gains,audit=apply_policy(tr[:,0],tr[:,1:4],anchors,gate,mode);wall=time.perf_counter()-start
            for cut in (len(tr)//3,2*len(tr)//3):
                prefix,_,_=apply_policy(tr[:cut,0],tr[:cut,1:4],anchors,gate,mode)
                np.testing.assert_allclose(prefix,xyz[:cut],rtol=0,atol=2e-8)
            # Independent incremental reconstruction; no retroactive re-scaling.
            iterative=xyz.copy();iterative[0]=tr[0,1:4]
            for k in range(len(tr)-1):iterative[k+1]=iterative[k]+gains[k]*(tr[k+1,1:4]-tr[k,1:4])
            np.testing.assert_allclose(iterative,xyz,rtol=0,atol=2e-8)
            marker=marker_positions(case,tr,matched[:,0],xyz)
            aligned=rigid_transform(marker,matched[:,4:7]);ape=rigid_rmse(marker,matched[:,4:7])
            frozen_index=0 if mode=='first_proposal' else 4 if mode=='freeze_after5' else None
            frozen=frozen_index is not None and len(audit)>frozen_index
            result=dict(case=case,policy=policy,mode=mode,min_chord_m=gate,APE_m=float(ape),baseline_APE_m=float(baseline),
                GT=len(matched),GT_total=source['methods']['heading']['common_gt_total'],poses=len(tr),input_frames=source['processed_frames'],recording_s=source['duration_s'],
                accepted_windows=len(audit),applied_updates=(min(len(audit),1) if mode=='first_proposal' else min(len(audit),5) if mode=='freeze_after5' else len(audit)),
                frozen=bool(frozen),freeze_timestamp_s=float(audit[frozen_index][0]) if frozen else None,
                freeze_time_from_first_pose_s=float(audit[frozen_index][0]-tr[0,0]) if frozen else None,
                final_gain=float(gains[-1]),gain_min=float(gains.min()),gain_max=float(gains.max()),filter_CPU_wall_s=wall,
                CPU_process_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,GPU_MiB=None,
                prefix_invariant=True,marker_frame_RMS_m=frame_residual,input_SHA256=hashes,
                scope='CPU causal replay, cached stereo; excludes image/tracker/BA time, no new GPU measurement')
            out=tr.copy();out[:,1:4]=xyz;np.savetxt(dest/'traj_tum.txt',out,fmt='%.10f')
            np.savetxt(dest/'matched_aligned.txt',np.column_stack([matched[:,0],aligned,matched[:,4:7]]),fmt='%.10f')
            np.savetxt(dest/'gain.csv',np.column_stack([tr[:-1,0],gains]),delimiter=',',header='timestamp_s,applied_gain',comments='',fmt='%.10f')
            windows=local_windows(matched[:,0],aligned,matched[:,4:7]);(dest/'windows.json').write_text(json.dumps(windows,indent=2))
            (dest/'audit.json').write_text(json.dumps([dict(zip(('applied_after','start_s','end_s','own_m','metric_m','proposal','smoothed_gain'),a)) for a in audit],indent=2))
            (dest/'result.json').write_text(json.dumps(result,indent=2));rows.append(result)
            print(case,policy,f'{baseline:.6f} -> {ape:.6f}',len(audit),'windows',flush=True)
        checks.append(dict(case=case,baseline_reproduced=True,marker_frame_RMS_m=frame_residual,GT=len(matched),all_policies_prefix_invariant=True))
    (OUT/'summary.json').write_text(json.dumps(dict(runs=rows,checks=checks),indent=2))
    return rows


if __name__=='__main__':
    if sys.argv[1:] == ['--register']:register()
    else:run()
