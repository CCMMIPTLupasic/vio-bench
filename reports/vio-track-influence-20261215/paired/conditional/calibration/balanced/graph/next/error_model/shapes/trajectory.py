"""Replay the three response laws on the same streaming TWIG postprocessor."""
import sys
from scipy.spatial.transform import Rotation
from models import *
from tools.native_joint.streaming import CourseStream
from run_stream import replay
from score import score

def trial(a,obs,kind,mode):
    normal=CourseStream._interval
    axis=a['T'][:3,1]
    origin=a['native'][0,0]
    coeff=[]
    used=0
    def interval(self,t0,t):
        nonlocal used
        raw,packet,heading=normal(self,t0,t)
        if self.anchor is None:return raw,packet,heading
        residual=mode=='after_bias'
        if len(coeff)==0 or coeff[-1][0]!=self.changed_at:
            avail=obs[obs[:,1]<=self.changed_at-origin+1.e-7][-1024:]
            assert len(avail)>=10
            shift=float(self.bias@axis) if residual else 0.
            p=solve(avail[:,2]-shift,avail[:,3]+shift,kind)
            coeff.append((self.changed_at,p))
        dt=t-t0
        h=heading.as_rotvec()
        x=float((h if residual else raw.as_rotvec())@axis)/dt
        new=(x+predict(coeff[-1][1],x))*dt
        used+=1
        return raw,packet,Rotation.from_rotvec(h+(new-h@axis)*axis)
    CourseStream._interval=interval
    try:
        p,y,h=replay(a,'balanced-turn',turn=False)
    finally:
        CourseStream._interval=normal
    return p,y,coeff,used

def run(n,variant):
    a=load(n,variant)
    obs=graph(a)
    out=[]; history=[]
    ref=np.load(root/(n+'-'+variant+'-combined.npz'))['p']
    for mode,kinds in [('reference',['native','checked']),('raw',models),('after_bias',['prop','linear','quad'])]:
        for kind in kinds:
            if kind=='native':
                p,y,h=replay(a,'balanced-turn',turn=False)
                if variant=='main':
                    np.testing.assert_allclose(p,np.load(root/(n+'-main-ray.npz'))['p'],atol=2.e-7,rtol=0.)
                used=0
            elif kind=='checked':
                f=np.load(folder.parent/(n+'-'+variant+'-checked.npz'))
                p,y=f['p'],f['y'];used=''
            else:
                p,y,params,used=trial(a,obs,kind,mode)
                for t,c in params:
                    history.append(dict(ds=n,variant=variant,mode=mode,model=kind,t=t-a['native'][0,0],b=c[0],k=c[1],q=c[2]))
            np.testing.assert_array_equal(p[:,0],ref[:,0])
            assert np.isfinite(p).all()
            r,trace=score(n,a,p,y)
            if not out: raw_time=trace[:,0]
            np.testing.assert_array_equal(trace[:,0],raw_time)
            out.append(dict(ds=n,variant=variant,mode=mode,model=kind,applied=used,**r))
            print(n,variant,mode,kind,round(r['ape'],6),flush=True)
    write(n+'-'+variant+'-ape.csv',out)
    write(n+'-'+variant+'-fit.csv',history)
if __name__=='__main__':run(*sys.argv[1:])
