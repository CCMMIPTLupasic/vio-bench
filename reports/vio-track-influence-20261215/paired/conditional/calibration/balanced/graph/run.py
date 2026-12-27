from probe import *
from tools.native_joint import joint_packet as jp
import direction as side
import sys,time
def solve(a,mod,**kw):
    noise=mod.PacketNoise(**dict(dict(anchor_distance=5.,cross_track_px=1.2,preferred_tracks=32),**kw))
    x=a['course']
    return mod.refine_joint(x,a['ids'][:len(x)],Rotation.from_quat(a['gyro']),a['covered'],lambda k:a['obs'][k].astype(float),a['K'],a['T'],noise)
def run(n):
    a=inputs(n);ts=time.time()
    results=[]
    def record(label,y):
        r=evaluate_run(a,y)
        print(n,label,*[round(r[f],5) for f in ('ape','settled','end','across10')],round(time.time()-ts,1),flush=True)
        results.append(dict(ds=n,variant=label,**r))
        with (root/(n+'-side.csv')).open('w') as f:
            w=csv.DictWriter(f,results[0]);w.writeheader();w.writerows(results)
    record('current',a['raw'])
    for k in (.02,.005,.05):
        y,h=solve(a,side,lateral=k)
        record('side'+str(k),y)
    for m in (jp,side):
        y,h=solve(a,m,cross_track_px=2.4)
        record(m.__name__+'-wider',y)
if __name__=='__main__':run(sys.argv[1])
