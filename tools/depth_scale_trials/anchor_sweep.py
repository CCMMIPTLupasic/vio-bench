"""Paired CPU replay with fixed settings; no stereo/network inference here."""
import csv,hashlib,json,sys,time,resource
from pathlib import Path
import numpy as np
from anchor_filter import apply
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'results/depth-scale-trials-20261203'
UP=ROOT/'results/upstream-review-20261203'
sys.path.insert(0,str(UP/'tools/scale_anchor'))
from anchor_replay import Anchor,replay,score_matched

def inputs():
    base=ROOT/'results/baseline-suite-20261127/native_lk_e0b9'
    for case in ('m3ed','rosario','park','garden','terrasentia'):
        if case=='m3ed':folder=UP/'replay-data/heading';file=UP/'replay-data/stereo-240-every9s.csv'
        else:
            profile='ct3' if case=='terrasentia' else 'lk'
            folder=ROOT/f'results/baseline-suite-20261127/lk-tracker-suite/{profile}/{case}-full/gyro_online/heading'
            file=D/'anchor-inputs'/f'{"terra" if case=="terrasentia" else case}-p9-c240-phase0.csv'
        yield case,folder,file

def main():
    rows=[]
    for case,folder,file in inputs():
        tr=np.loadtxt(folder/'traj_tum.txt',ndmin=2)
        matched_file=folder/('common_gt_aligned.txt' if case=='park' else 'matched_position_eval.txt')
        matched=np.loadtxt(matched_file,ndmin=2)
        raw=list(csv.DictReader(file.open()))
        anchors=[Anchor(float(r['start_s']),float(r['end_s']),float(r['metric_chord_m']),float(r['available_s'])+float(r['cpu_wall_s'])) for r in raw if r['metric_chord_m']]
        for mode in ('original','innovation','information'):
            out=D/'anchor-results'/case/mode;out.mkdir(parents=True,exist_ok=True)
            assert (out/'setup.json').exists(),'Write setup before launch'
            start=time.perf_counter()
            if mode=='original':xyz,gains,audit=replay(tr[:,0],tr[:,1:4],anchors,center_reference=True)
            else:xyz,gains,audit=apply(tr[:,0],tr[:,1:4],anchors,mode=mode)
            wall=time.perf_counter()-start
            # Prefix identity at two cut points, with future measurements retained:
            # a correct filter must ignore every unavailable future anchor.
            for cut in (len(tr)//3,2*len(tr)//3):
                if mode=='original':prefix,_,_=replay(tr[:cut,0],tr[:cut,1:4],anchors,center_reference=True)
                else:prefix,_,_=apply(tr[:cut,0],tr[:cut,1:4],anchors,mode=mode)
                np.testing.assert_allclose(prefix,xyz[:cut],rtol=0,atol=1e-9)
            before,after=score_matched(matched,tr[:,0],tr[:,1:4],xyz) if case=='m3ed' else score(case,tr,xyz,matched)
            result=dict(case=case,mode=mode,baseline_APE_m=float(before),APE_m=float(after),GT=len(matched),poses=len(tr),duration_s=float(np.ptp(tr[:,0])),updates=len(audit),gain_min=float(gains.min()),gain_max=float(gains.max()),filter_CPU_wall_s=wall,CPU_process_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,prefix_invariant=True,scope='CPU filter replay; cached stereo and SP/tracker/BA excluded; no new GPU memory measurement',input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'traj_tum.txt',matched_file,file)})
            corrected=tr.copy();corrected[:,1:4]=xyz
            np.savetxt(out/'traj_tum.txt',corrected,fmt='%.10f')
            (out/'audit.json').write_text(json.dumps(audit,indent=2));(out/'result.json').write_text(json.dumps(result,indent=2));rows.append(result)
            print(case,mode,round(before,4),'->',round(after,4),'updates',len(audit),flush=True)
    (D/'anchor-summary.json').write_text(json.dumps(rows,indent=2))

def score(case,tr,xyz,m):
    from scipy.spatial.transform import Rotation,Slerp
    from anchor_replay import interpolate,rigid_rmse
    arms=dict(park=[.07057006986554,.1742628514738404,-.40500919218331277],garden=[.07057006986554,.1742628514738404,-.40500919218331277],rosario=[.5219154005394766,.01451421133306469,-.2859836755324583],terrasentia=[.06,-.01,-.37])
    arm=Slerp(tr[:,0],Rotation.from_quat(tr[:,4:8]))(m[:,0]).apply(arms[case])
    if case=='terrasentia':
        # Original evo evaluator applies the lever arm before linear XYZ
        # interpolation; match that order exactly for archived GPS support.
        arm=interpolate(tr[:,0],Rotation.from_quat(tr[:,4:8]).apply(arms[case]),m[:,0])
    before=interpolate(tr[:,0],tr[:,1:4],m[:,0])+arm
    after=interpolate(tr[:,0],xyz,m[:,0])+arm
    # Association and body-origin check independent from the new filter.
    assert rigid_rmse(before,m[:,1:4])<.001,'Marker/body frame mismatch'
    return rigid_rmse(before,m[:,4:7]),rigid_rmse(after,m[:,4:7])

if __name__=='__main__':main()
