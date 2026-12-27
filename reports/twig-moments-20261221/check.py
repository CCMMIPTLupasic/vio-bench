from full_est import *
from prior import value
from robust_turn import RobustTurn
from controls import controls
from bounded import controls as bounded
from signals import observations
def check(n):
    obs=read_obs(n)
    a=dict(np.load('inputs/'+n+'-ref.npz'))
    b=np.load('result/'+n+'-epi.npz')
    inc=np.load('result/'+n+'-angles.npz')['base']
    for k in (127,len(inc)//2):
        cut=observations(b['gyro'][:k],a['pre'][:k+1],a['native'][:k+1],a['gyro'][:k+1],a['stamps'],a['acc'],inc[:k],b['epi'][:k])
        for key in obs:np.testing.assert_allclose(cut[key],obs[key][:len(cut[key])],atol=1.e-10)
        for kw in ({},{'tau':1.},{'diffusion':0.},{'tau':5.}):
            x=estimate(obs,**kw)
            np.testing.assert_array_equal(x[:k],estimate(cut,**kw))
            assert ((x[:,4]*x[:,5])**2-x[:,6]**2>=-1.e-18).all()
    for val in (0.,value()):
        p1,tr1=poses(a,inc,AdaptiveTurn(np.full(len(inc),val)))
        p2,tr2=poses(a,inc,RobustTurn(rate_correction=val))
        np.testing.assert_allclose(p1,p2,atol=1e-10)
    path=np.load('result/'+n+'-est.npz')
    for tag,policy in configs(obs):
        u,tr=poses(a,inc,policy)
        np.testing.assert_allclose(np.rad2deg(tr),path[tag+'_angle'],atol=1e-10)
    print(n,'passed',flush=True)
if __name__=='__main__':
    print(value())
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(check,ROUTES))
