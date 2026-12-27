from gravity import *
from klt_heading import KLTHeading
from time import perf_counter_ns

def check(n):
    w=Replay(n,[421]);inc=np.load(OLD/f'result/{n}-angles.npz')['base']
    z=np.load('checks/'+n+'.npz')
    F=ForceIntegral(w.ref['stamps'],w.ref['acc'])
    filt=KLTHeading();a=[];times=[];info=[]
    for i,pose in enumerate(w.b):
        F.advance(pose[0],R.from_quat(pose[4:]))
        args=pose,w.ref['pre'][i,1:4],w.raw[i-1] if i else None,inc[i-1] if i else None,F.impulse,F.second
        t=perf_counter_ns()
        out=filt.advance(*args)
        times.append((perf_counter_ns()-t)*1.e-6)
        a.append(out);info.append(filt.info)
    a=np.array(a);b=z['b']
    angle=(R.from_quat(a[:,4:])*R.from_quat(b[:,4:]).inv()).magnitude().max()
    pos=abs(a[:,1:4]-b[:,1:4]).max()
    np.testing.assert_allclose(np.array(info[1:]),z['logs'],atol=1.e-8)
    assert angle<1.e-8 and pos<1.e-6
    row=dict(route=n,steps=len(times)-1,max_rad=angle,max_m=pos,mean_ms=np.mean(times[1:]),p95_ms=np.percentile(times[1:],95))
    print(row,flush=True)
    return row

def missing():
    unit=np.r_[0.,0.,0.,1.]
    def pose(t):return np.r_[t,t,0.,0.,unit]
    s=KLTHeading()
    for i in range(12):
        t=i/10
        p=pose(t)
        out=s.advance(p,p[1:4],np.ones(3)*.0001 if i%2 else None,None,np.array([0.,-9.81*t,0.]),np.zeros(3))
        np.testing.assert_allclose(out,p,atol=1.e-10)
    try:s.advance(p,p[1:4],None,None,np.zeros(3),np.zeros(3))
    except ValueError:return
    raise AssertionError("Repeated timestamp accepted")

if __name__=='__main__':
    missing()
    save('stream.csv',list(map(check,ALL)))
