"""Finite differences, Monte Carlo covariance and online causality tests."""
import numpy as np
from clock_model import prefix,at,delay,retime
import engine; from joint_window import tri
from validate_state import check
from stream_clock import RelativeClock
from signals import data,ALL,SPOT
from scipy.spatial.transform import Rotation as R

def vary_clock():
    ds=.0005;s=np.arange(0,4.,ds)
    t=np.arange(.125,3.8,.12)
    w=np.stack([np.sin(s*4),np.cos(8*s),s*.13],axis=1)
    G=prefix(s,w,True)
    def pair_at(d):
        x=at(t+d,s,w,G,True);return x[:-1].inv()*x[1:]
    width=1.e-6
    D=(pair_at(width)*pair_at(-width).inv()).as_rotvec()/(2*width)
    sample=np.stack([np.sin(t*4),np.cos(8*t),t*.13],axis=1)
    J=pair_at(0.).apply(sample[1:])-sample[:-1]
    err=np.max(abs(D-J))
    print('Time Jacobian max rad/s',err)
    assert err<2.e-6
    shifts=delay(t,s,w,pair_at(.006).as_rotvec())
    assert abs(shifts[-1,0]-.006)<.00001
    print('Clock on synthetic +6 ms',shifts[-1,0])
    c=RelativeClock();c.observe(1.,1.1,s,w,None)
    assert c.count==0
    try:c.observe(1.,1.1,s,w,None)
    except ValueError:pass
    else:raise AssertionError
def noise():
    rng=np.random.default_rng(42);n=100000
    dt=np.array([.12,.195,.133,.10]);A=tri(dt,True)
    acc=[]
    for h in dt:
        x=rng.normal(size=(n,40))*np.sqrt(h/40)
        u=(np.arange(40)+.5)/40
        acc.append([np.einsum('ij,j->i',x,u),np.einsum('ij,j->i',x,1-u)])
    y=np.array([acc[i][0]+acc[i+1][1] for i in range(len(dt)-1)])
    D=np.cov(y)
    np.testing.assert_allclose(D,A,atol=.0015,rtol=.01)
    print('Triangular integral max covariance difference',abs(D-A).max())
    np.testing.assert_allclose(tri(np.ones(6))[0,1],.25)
def consistency():
    for n in ALL+SPOT:
        a=data(n);s=a['stamps'];w=a['rates'];t=a['t'];f=a['acc']
        if t[0]<s[0]:t=t[2:]
        T=at(t+.005,s,w,prefix(s,w))
        st,r,_=retime(t,s,w,f,np.full(len(t)-1,.005))
        P=at(t,st,r,prefix(st,r))
        err=(T[:-1].inv()*T[1:]*P[1:].inv()*P[:-1]).magnitude().max()
        print('Fixed shift',n,err)
        assert err<5e-6
if __name__=='__main__':check();vary_clock();noise();consistency()
