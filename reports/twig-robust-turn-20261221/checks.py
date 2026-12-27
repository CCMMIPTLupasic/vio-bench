"""Consistency of isolated module, causality and quantitative claims."""
from full import *
from continuous import Continuous
from robust_turn import RobustTurn
from epipolar import linearize,solve
from scipy.spatial.transform import Rotation as RR
from prior import CAL
def verify(n):
    raw=dict(np.load('inputs/'+n+'-ref.npz'))
    src={k:raw[k] for k in ('pre','native','gyro','acc','stamps')}
    inc=np.load('result/'+n+'-angles.npz')['base']
    z=np.load('result/'+n+'-new.npz')
    q=value()
    u,ang=poses(src,inc,RobustTurn(rate_correction=q))
    np.testing.assert_allclose(np.rad2deg(ang),z['continuous_angle'],rtol=0,atol=1.e-9)
    for count in (23,2*(len(inc)//4)+1):
        t=src['pre'][count-1,0];i=src['stamps'].searchsorted(t,side='right')
        clip={k:v[:i if k in ('stamps','acc') else count] for k,v in src.items()}
        part,y=poses(clip,inc[:count-1],RobustTurn(rate_correction=q))
        np.testing.assert_allclose(part,u[:count],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(y,ang[:count],atol=1.e-10,rtol=0)
    print(n,'module and prefixes OK')
def epi():
    rng=np.random.default_rng(921)
    X=np.c_[rng.normal(0,.3,(250,2)),np.ones(250)]
    Y=X+rng.normal(0,.05,X.shape);v=np.array([.16,.11,1.]);f=520.
    _,J=linearize(X,Y,v,f)
    Z=X*6+v
    U=RR.from_rotvec([.02,-.04,.01])
    K=np.array([[f,0.,320.],[0.,f,200.],[0.,0.,1.]])
    uv=lambda x: x[:,:2]/x[:,2:]*f+K[:2,2]
    r,P=solve(uv(X),uv(U.apply(X)*6+v),K,U.as_matrix(),v)
    assert (r*U.inv()).magnitude()<1.e-8
    for i in range(6):
        d=np.eye(6)[i]*1.e-7
        def num(h):
            return np.sum(Y*np.cross(v+h[3:],RR.from_rotvec(h[:3]).apply(X)),1)
        w=f/np.sqrt(1.e-12+.5*((np.cross(v,X)[:,:2]**2+np.cross(Y,v)[:,:2]**2).sum(1)))
        np.testing.assert_allclose((num(d)-num(-d))*w/2.e-7,J[:,i],atol=2.e-5)
    print('Epipolar Jacobian and exact projection OK')
if __name__=='__main__':
    epi()
    assert not set(CAL).intersection(ROUTES)
    for n in ROUTES:verify(n)
    for name in ['gauss','continuous','fixed','base']:
        vals=read('additional')+read('full')+[r for r in read('archive') if r['model']=='base']
        for route in ROUTES:
            x=[r for r in vals if r['model']==name and r['route']==route and float(r['start'])==0]
            assert len(x)==8
            np.testing.assert_allclose(np.mean([float(r['ape']) for r in x]),float(next(r['ape'] for r in read('comparison') if r['model']==name and r['route']==route)))
    print('All checks passed')
