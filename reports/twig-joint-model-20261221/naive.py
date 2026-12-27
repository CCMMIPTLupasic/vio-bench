"""Pedagogical 1D analogue of one block of the proposed TWIG objective.
All angles in degrees. The whole sequence is optimized offline. No real data.
"""
import numpy as np
N=60
M=8
K=6
dt=.1
nu=4.
sv=.22
sg=.07
prior_bias=.5
tau=.9
phi=.82
lap=.012
block=np.arange(N)//K
L=N//K

def simulate(seed,spike=True,variable=True):
    rng=np.random.default_rng(seed)
    x=.6*np.sin(np.arange(N)*.19)+.2
    bias=.18
    vis=np.where((block>=2)&(block<4),3.,1.)
    imu=np.where((block>=6)&(block<8),3.,1.)
    if not variable:vis=imu=np.ones_like(x)
    z=x[:,None]+sv*vis[:,None]*rng.standard_t(nu,(N,M))
    u=x+dt*bias+sg*imu*rng.normal(size=N)
    z[31,0]+=3.
    if spike:u[49]-=1.6
    return x,bias,z,u

def loss(a,z,u,adaptive=True,sparse=True):
    x=a[:N];bias=a[N]
    ell=a[N+1:].reshape(2,L)
    pv,pg=ell[:,block] if adaptive else np.zeros((2,N))
    V=sv**2*np.exp(pv[:,None]);G=sg**2*np.exp(pg)
    rv=x[:,None]-z
    cost=.5*np.sum(M*pv+(nu+1)*np.sum(np.log1p(rv**2/(nu*V)),axis=1))
    w=(nu+1)/(nu*V+rv**2)
    dx=np.sum(w*rv,axis=1)
    dv=.5*(M-np.sum(w*rv**2,axis=1))
    r=x+dt*bias-u
    c=np.sign(r)*np.maximum(0.,abs(r)-G/lap) if sparse else np.zeros_like(r)
    e=r-c
    cost+=np.sum(.5*(pg+e**2/G)+abs(c)/lap)+.5*(bias/prior_bias)**2
    dx+=e/G
    db=dt*np.sum(e/G)+bias/prior_bias**2
    dg=.5*(1-e**2/G)
    de=np.zeros_like(ell)
    if adaptive:
        de=np.array([np.bincount(block,weights=v,minlength=L) for v in (dv,dg)])
    innovations=ell[:,1:]-phi*ell[:,:-1]
    q=tau*tau*(1-phi**2)
    cost+=.5*np.sum(ell[:,0]**2)/tau**2+.5*np.sum(innovations**2)/q
    de[:,0]+=ell[:,0]/tau**2;de[:,1:]+=innovations/q;de[:,:-1]-=phi*innovations/q
    return cost,np.r_[dx,db,de.ravel()]

def check():
    x,b,z,u=simulate(7)
    a=np.r_[x,0.2,np.linspace(-.3,.3,2*L)]
    for flags in [(True,True),(False,True),(True,False)]:
        f=lambda params:loss(params,z,u,*flags)
        analytic=f(a)[1];h=1e-6
        numeric=np.array([(f(a+h*v)[0]-f(a-h*v)[0])/(2*h) for v in np.eye(len(a))])
        assert max(abs(analytic-numeric))<1e-5
        print('max gradient error',flags,max(abs(analytic-numeric)))
    # Scalar covariance block alone. Minimum when 1 + 2 ell/tau^2 = r^2 exp(-ell).
    from scipy.optimize import brentq
    prev=-np.inf
    for r in [0.,1.,3.,10.,100.]:
        ell=brentq(lambda t:1-r*r*np.exp(-t)+2*t/tau**2,-10,20)
        E=.5*(ell+r*r*np.exp(-ell)+(ell/tau)**2)
        assert np.isfinite(ell) and E>prev
        prev=E
        print('r, sigma, loss',np.round([r,np.exp(.5*ell),E],3))
if __name__=='__main__':
    check()
