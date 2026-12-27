"""Cross-sequence transfer of fixed k, q with the target's usual bias."""
import sys
from models import *
from tools.native_joint.turn_gain import TurnGain
from tools.native_joint.streaming import CourseStream
from run_stream import replay
from score import score
peer={'winter':'summer','summer':'winter','garden':'park','park':'garden'}
def stream(a,curve):
    base_interval=CourseStream._interval
    base_correct=TurnGain.correct
    def record(self,t0,t):
        self.turn.dt=t-t0
        return base_interval(self,t0,t)
    def correct(self,anchor,increment,up,forward):
        w=increment.as_rotvec()@self.axes[:,1]/self.dt
        old=self.gain
        self.gain=float(np.clip(curve[1]+curve[2]*w,-.1,.1))
        try:return base_correct(self,anchor,increment,up,forward)
        finally:self.gain=old
    try:
        CourseStream._interval=record
        TurnGain.correct=correct
        return replay(a,'balanced-turn')
    finally:
        CourseStream._interval=base_interval
        TurnGain.correct=base_correct

def run(n):
    source=peer[n]
    b=load(source,'main')
    datasets=[graph(b),pnp(b,source)]
    rows=[]
    for mode in ['main','wide']:
        a=load(n,mode)
        assert all(np.array_equal(a[z],b[z]) for z in ('K','T'))
        ref=np.load(folder.parent/(n+'-'+mode+'-checked.npz'))['p']
        for kind in ['prop','linear','quad']:
            c=np.mean([solve(*x[:,2:].T,kind) for x in datasets],axis=0)
            p,y,h=stream(a,c)
            np.testing.assert_array_equal(p[:,0],ref[:,0])
            r,_=score(n,a,p,y)
            rows.append(dict(ds=n,source=source,mode=mode,model=kind,k=c[1],q=c[2],**r))
            print(n,mode,kind,round(r['ape'],6),flush=True)
    write(n+'-transfer.csv',rows)
if __name__=='__main__':run(sys.argv[1])
