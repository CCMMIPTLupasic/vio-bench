"""Diagnostic only. Positive milliseconds mean sampling the gyro later."""
from physics import *
from scipy.spatial.transform import Rotation
from tools.native_joint.streaming import CourseStream
from run_stream import replay
from score import score
import sys
def resample(a,ms,interp):
    t=a['native'][:,0]+ms*.001
    return integrate(t,a['stamps'],a['rates'],interpolation=interp)
def compare(a,n):
    t=a['native'][:,0]
    sets={'graph':graph(a),'pnp':pnp(a,n)}
    rows=[]
    for interp,shifts in [('hold',[-4.5,0,2.5,4.5,6.5,9]),('linear',[-2,0,1,2,3,4,5,7])]:
        for ms in shifts:
            R=resample(a,ms,interp)
            for name,data in sets.items():
                lo,hi,x,r=data.T
                i,j=t.searchsorted(lo+t[0]-1.e-6),t.searchsorted(hi+t[0]-1.e-6)
                np.testing.assert_allclose(t[i]-t[0],lo,atol=1.e-6,rtol=0.)
                np.testing.assert_allclose(t[j]-t[0],hi,atol=1.e-6,rtol=0.)
                raw=(R[i].inv()*R[j]).as_rotvec()
                y=np.einsum('ij,j->i',raw,a['T'][:3,1])/(hi-lo)
                if ms==0 and interp=='hold':np.testing.assert_allclose(x,y,atol=1.e-7)
                errors=[]
                for b in [2,3,4]:
                    cut=np.ptp(t)/5
                    fit_mask=hi<=b*cut
                    test=(lo>=b*cut)&(hi<=(b+1)*cut+1.e-6)
                    diff=x+r-y
                    p=solve(y[fit_mask],diff[fit_mask],'linear')
                    errors.append(diff[test]-predict(p,y[test],'linear'))
                rows.append(dict(ds=n,source=name,interp=interp,ms=ms,**metrics(np.concatenate(errors))))
    write(n+'-clock.csv',rows)
    for name in sets:
        for interp in ['hold','linear']:
            print(n,name,interp,[(r['ms'],round(r['mae'],4)) for r in rows if r['source']==name and r['interp']==interp],flush=True)

def heading(a,n,variant,ms,interp):
    # Replace only the relative rotation in the course predictor.
    # Preserve the existing bias increment and the packet stream.
    R=resample(a,ms,interp)
    dR=R[:-1].inv()*R[1:]
    normal=CourseStream._interval
    t=a['native'][:,0]
    def shifted(self,t0,t1):
        raw,packet,h=normal(self,t0,t1)
        idx=t.searchsorted(t0)
        assert t[idx]==t0 and t[idx+1]==t1
        return raw,packet,dR[idx]*(raw.inv()*h)
    CourseStream._interval=shifted
    try:p,y,h=replay(a,'balanced-turn',turn=False)
    finally:CourseStream._interval=normal
    ref=np.load(folder.parent/(n+'-'+variant+'-checked.npz'))['p']
    np.testing.assert_array_equal(p[:,0],ref[:,0])
    if ms==0 and interp=='hold':np.testing.assert_allclose(p,ref,rtol=0.,atol=1.e-6)
    r,_=score(n,a,p,y)
    print(n,variant,interp,ms,round(r['ape'],6),round(r['end'],6),flush=True)
    return dict(ds=n,variant=variant,interp=interp,ms=ms,**r)
if __name__=='__main__':
    n=sys.argv[1]
    a=load(n,'main')
    compare(a,n)
    rows=[]
    for variant in ['main','wide']:
        a=load(n,variant)
        for interp,ms in [('hold',0),('hold',4.5),('linear',0),('linear',2)]:
            rows.append(heading(a,n,variant,ms,interp))
    write(n+'-heading.csv',rows)
