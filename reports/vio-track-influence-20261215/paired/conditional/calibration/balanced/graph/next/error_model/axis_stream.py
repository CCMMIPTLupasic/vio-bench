"""Research alternative. Replace the monitor only within a replay process."""
import sys
import cv2
from angular import *
from tools.native_joint import turn_check
from tools.native_joint.turn_gain import TurnGain, _fit
from run_stream import replay
from score import score
class AxisCheck(turn_check.CheckedTurn):
    def __init__(self,*args):
        super().__init__(*args)
        self.pending=0.
    def observe(self,pose,raw):
        if pose[0]-self.last>1.:self.pending=0.
        count=len(self.history)
        super().observe(pose,raw)
        if len(self.history)>count:
            g,e=self.history[-1]
            e[1]+=self.fault*(g[1]+e[1])
    def packet(self,pose,raw,points):
        previous=self.start
        self.start=pose.copy(),raw
        if previous is None or points is None or len(points)==0:return
        before,gyro=previous
        dt=pose[0]-before[0]
        if dt<=0 or np.linalg.norm(pose[1:4]-before[1:4])<=.15*dt:return
        rows=np.asarray(points,dtype=float)
        motion=[]
        for i in [0,1]:
            q=turn_check._rotation(rows[(rows[:,0]==i)&(rows[:,1]==i+1)],self.K)
            if q is None:return
            motion.append(q)
        v=(motion[1]*motion[0]).inv().as_rotvec()/dt
        g=(gyro.inv()*raw).as_rotvec()@self.axes/dt
        self.samples.append((g[:2],v[:2]-g[:2]))
    def update(self):
        TurnGain.update(self)
        k=0.
        if self.gain and len(self.samples)>=10:
            x=np.asarray(self.samples)
            mx,sx=_fit(x[:,0,0],x[:,1,0])
            m,sd=_fit(x[:,0,1],x[:,1,1])
            if abs(m)-abs(mx)>=2*np.hypot(sx,sd):
                k=turn_check.confirmed_gain(self.gain,m,sd)
        self.gain=k if k*self.pending>0 else 0.
        self.pending=k
def test(n):
    old=turn_check.CheckedTurn
    try:
        turn_check.CheckedTurn=AxisCheck
        for mode in ('main','wide'):
            a=load(n,mode)
            for d in ([0.,.03] if n=='park' else [0.]):
                AxisCheck.fault=d
                p,y,h=replay(a,'balanced-turn-check')
                ref=np.load(root/(n+'-'+mode+'-combined.npz'))['p']
                np.testing.assert_array_equal(p[:,0],ref[:,0])
                q,_=score(n,a,p,y)
                if not np.any(h[:,-1]):np.testing.assert_allclose(p,ref,rtol=0.,atol=1.e-7)
                yield dict(ds=n,mode=mode,graph_delta=d,updates=np.count_nonzero(h[:,-1]),ape=q['ape'],end=q['end'])
    finally:turn_check.CheckedTurn=old
if __name__=='__main__':
    cv2.setNumThreads(1)
    n=sys.argv[1]
    result=list(test(n));save(n+'-axes.csv',result)
    for r in result:print(n,r['mode'],r['graph_delta'],r['updates'],round(r['ape'],5))
