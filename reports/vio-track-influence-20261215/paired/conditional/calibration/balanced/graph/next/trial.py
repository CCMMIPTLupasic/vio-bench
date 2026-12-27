from gate import *
from full import replay
from score import score
from tools.native_joint.streaming import CourseStream
import csv,sys
original=CourseStream._interval
def run(a,n,gains):
 def replacement(self,t0,t):
    raw,packet,h=original(self,t0,t)
    if self.anchor is not None:
        gain=gains[max(k for k in gains if k<=t0)]
        if gain:
            fwd=self.T[:3,2]
            before=self.anchor.apply(fwd);after=(self.anchor*h).apply(fwd)
            before-=self.up*(self.up@before);after-=self.up*(self.up@after)
            turn=np.arctan2(np.cross(before,after)@self.up,before@after)
            h=Rotation.from_rotvec(self.anchor.inv().apply(self.up)*(gain*turn))*h
    return raw,packet,h
 CourseStream._interval=replacement
 try:
    p,y,d=replay(a,'balanced-tilt')
 finally:CourseStream._interval=original
 return score(n,a,p,y)[0]
def schedule(a,f,idx=3.,persistence=2,freeze=None):
 gains={-np.inf:0.}
 success=0
 for end,kx,sx,ky,sy,comp,sig in f:
    t=a['native'][end,0]
    if freeze is not None and t>a['native'][0,0]+freeze:break
    success=success+1 if (idx==0 or (comp>=idx and sig>=idx and abs(ky)>abs(kx))) else 0
    gains[t]=ky if success>=persistence else 0.
 return gains
def test(n,mode):
 a=case(n,mode);f=list(fits(a))
 for tag,kw in [('nogate',dict(idx=0,persistence=1)),('gate',{}),('hold',dict(freeze=100))]:
    gains=schedule(a,f,**kw)
    if any(gains.values()):r=run(a,n,gains)
    else:r=score(n,a,a['p'],a['y'])[0]
    print(n,mode,tag,sum(v!=0 for v in gains.values()),round(r['ape'],6),round(r['end'],5),flush=True)
    yield dict(ds=n,mode=mode,variant=tag,**r)
if __name__=='__main__':
 n=sys.argv[1]
 out=[r for mode in ('main','wide') for r in test(n,mode)]
 with open(n+'-trial.csv','w') as stream:
    w=csv.DictWriter(stream,out[0]);w.writeheader();w.writerows(out)
