from joint import estimate_bias,MODES
from correlations import *
from trajectory import poses
from joint_turn import JointTurn
from robust_turn import RobustTurn
from prior import value
def check(n):
    o=read_obs(n);s=np.load('result/'+n+'-sigma.npy')
    for name,tau in MODES.items():
        a=estimate_bias(o,s,tau)
        assert np.isfinite(a).all()
        if not tau:assert (a[:,2]==0.).all()
        for k in (96,2*(len(s)//4)):
            b=estimate_bias({l:v[:k] for l,v in o.items()},s[:k],tau)
            np.testing.assert_array_equal(a[:k],b)
            alt={l:v.copy() for l,v in o.items()}
            alt['klt'][k:]+=.05;alt['graph'][k:]-=.03
            q=estimate_bias(alt,s,tau)
            np.testing.assert_array_equal(q[:k+2,2],a[:k+2,2])
    ref=dict(np.load('inputs/'+n+'-ref.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    z=np.zeros_like(s)
    a=poses(ref,inc,JointTurn(z+value(),z,z,False))
    b=poses(ref,inc,RobustTurn(rate_correction=value()))
    for x,y in zip(a,b):np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0.)
    print(n,'passed',flush=True)
if __name__=='__main__':
    for n in ROUTES:check(n)
