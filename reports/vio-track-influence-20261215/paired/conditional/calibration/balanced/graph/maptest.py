from probe import *
from dynamic import factors
import maptilt as mod
import sys
def simulate(a,variant):
    x=a['course']
    args=factors(a,x);e,up,v,dt=args
    tau=1+14*(1-1/(1+(v/3)**4))
    state=mod.JointStepper(a['K'],a['T'],mod.PacketNoise(anchor_distance=5.,cross_track_px=1.2,preferred_tracks=32),x[0])
    state.variant=variant
    y=x.copy(); g=Rotation.from_quat(a['gyro'])
    for k in range(0,len(x)-2,2):
        sl=slice(k,k+3)
        state.up=up[k];state.tau=tau[k+2]
        valid=a['covered'][sl].all()
        y[k+1:k+3],h=state.step(x[sl],g[sl],a['obs'][k].astype(float) if valid else None)
    if len(x)%2==0:y[-1,1:4]+=y[-2,1:4]-x[-2,1:4]
    return y
if __name__=='__main__':
    n=sys.argv[1];a=inputs(n);results=[]
    for tag in ('memory','full','half','1','10','0.1'):
        y=simulate(a,tag)
        r=evaluate_run(a,y)
        results.append(dict(ds=n,variant=tag,**r))
        print(n,tag,*[round(r[f],5) for f in ('ape','settled','end','vector10')],flush=True)
        with (root/(n+'-map.csv')).open('w') as f:
            w=csv.DictWriter(f,results[0]);w.writeheader();w.writerows(results)
