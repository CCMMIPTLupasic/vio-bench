"""Fixed published causal stereo anchors on the three new CT3 M3ED outputs."""
import json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/depth-scale-trials-20261203'
UP=ROOT/'results/upstream-review-20261203'
sys.path.insert(0,str(UP/'tools/scale_anchor'))
from anchor_replay import readanchors,replay,score_matched

def main():
    anchors=readanchors(UP/'replay-data/stereo-240-every9s.csv',charge_cpu=True);rows=[]
    for mode in ('all','drop','late'):
        out=D/'ct3-scale'/mode;assert (out/'setup.json').exists()
        h=D/'gpu/jobs/m3ed'/mode/'full/gyro_online/heading'
        a=np.loadtxt(h/'traj_tum.txt',ndmin=2);m=np.loadtxt(h/'matched_position_eval.txt',ndmin=2)
        start=time.perf_counter();xyz,gain,audit=replay(a[:,0],a[:,1:4],anchors,center_reference=True);elapsed=time.perf_counter()-start
        for cut in (len(a)//3,2*len(a)//3):
            p,_,_=replay(a[:cut,0],a[:cut,1:4],anchors,center_reference=True)
            np.testing.assert_allclose(p,xyz[:cut],rtol=0,atol=1e-9)
        before,after=score_matched(m,a[:,0],a[:,1:4],xyz)
        r=dict(variant=mode,baseline_APE_m=float(before),corrected_APE_m=float(after),GT=len(m),updates=len(audit),gain_min=float(gain.min()),gain_max=float(gain.max()),filter_CPU_wall_s=elapsed,scope='causal replay with cached measured stereo windows; no fresh NN/stereo inference or live resource claim',prefix_invariant=True)
        corrected=a.copy();corrected[:,1:4]=xyz;np.savetxt(out/'traj_tum.txt',corrected)
        (out/'result.json').write_text(json.dumps(r,indent=2));(out/'audit.json').write_text(json.dumps(audit,indent=2));rows.append(r)
    (D/'ct3-scale-summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
