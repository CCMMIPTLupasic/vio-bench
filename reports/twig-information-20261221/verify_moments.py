from moments import *
from state import read_obs
from replay import ROUTES,save
from null_control import NullMoments
from itertools import product
from predict import reference,R

def checks():
    # The null expectation is exact for a fixed sequence of magnitudes.
    q=NullMoments(1)
    t=[.08,.1,.11,.08,.13];g=np.arange(1.,6.);w=np.linspace(-.3,.5,5)
    for args in zip(t,g,w):r=q.push(*args)
    weights=[]
    for signs in product([-1.,1.],repeat=5):
        h=Moments(1,1)
        for args in zip(t,g*signs,w):v=h.push(*args)
        weights.append(v)
    np.testing.assert_allclose(np.mean(weights,axis=0),r)
    for n in ROUTES:
        obs=read_obs(n)
        np.testing.assert_allclose(track(obs,'control')[:,:2],estimate(obs)[:,:2],rtol=0.,atol=1.e-12)
        for mode in MODES+('null','null_long','null_output'):
            x=track(obs,mode)
            assert np.isfinite(x[:,:7]).all()
            assert np.all((x[:,2:4]>=0.) & (x[:,2:4]<=1.+1.e-12))
            assert np.all(x[:,4]*x[:,5]>=x[:,6]**2-1.e-18)
            for k in (211,len(x)//2):
                prefix={key:v[:k] for key,v in obs.items()}
                np.testing.assert_array_equal(x[:k],track(prefix,mode))
        print(n,'passed',flush=True)
def experiment(n):
    obs=read_obs(n)
    out=[]
    for m in ['control','null','null_long','null_output','equal','dual','long','output']:
        x=track(obs,m)
        ok=np.isfinite(obs['graph'])
        out.append(dict(route=n,model=m,mean_bias=x[ok,2].mean(),mean_scale=x[ok,3].mean(),median_bias=np.median(x[ok,2]),median_scale=np.median(x[ok,3]),end_scale_pct=x[-1,1]*100))
    return out
if __name__=='__main__':
    checks()
    save('weights.csv',sum(map(experiment,ROUTES),[]))
