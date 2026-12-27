import numpy as np
from split import choose,stratified
from change import competing,posterior
from tools.native_joint.rank_support import fused_flow
from tools.native_joint.latent import latent_step
from tools.native_joint.joint_packet import PacketNoise
from synthetic import trial


def test_selections():
    rng=np.random.default_rng(42)
    a=rng.random((100,7))
    used=rng.random(100)>.73
    for kind in ('all','used','rest','random','pred','both'):
        m=choose(kind,used,np.ones(100),a[:,0],np.zeros(100),PacketNoise(),rng)
        if kind=='rest':assert np.array_equal(m,~used)
        if kind in ('pred','random','used'):assert m.sum()==used.sum()
    assert stratified(a,32).sum()==32


def test_projection():
    u=np.array([[1.,-2.],[.2,0.]])
    r=np.array([[5.,1.4],[2.,-3.]])
    h=latent_step(u,r,.5,.7)
    np.testing.assert_allclose(np.sum((r-u*h[:,None])*u,axis=1)/.7**2,h/.5**2)
    a=1.5
    k=fused_flow(1.,0.,a)
    np.testing.assert_allclose(k*.7**2,(1-k)*(a*.5)**2)


def test_integrated_likelihood():
    # Compare both online formulas with a direct marginal Gaussian model on tiny data.
    X=np.column_stack([np.ones(8),np.linspace(-1.,1.,8)])
    y=np.array([.01,.12,.08,.04,.57,.45,.62,.48])
    prior=np.eye(2)*4.
    def system(t):return prior+100*X[:t].T@X[:t],100*X[:t].T@y[:t]
    info,vec=system(8)
    C=np.linalg.inv(info)
    mu=C@vec
    history=[system(i)for i in range(1,8)]
    a=posterior([[M[0,0],M[0,1],v[0]] for M,v in history],mu,C)
    b=competing(history,mu,C)
    def evidence(D):
        V=.01*np.eye(len(y))+.25*D@D.T
        w=np.exp(-.5*(np.linalg.slogdet(V)[1]+y@np.linalg.solve(V,y)))
        return w,.25*D.T@np.linalg.solve(V,y)
    null=evidence(X)[0]
    weights=np.zeros(2);average=0.
    for i in range(1,8):
        for size in (1,2):
            D=np.column_stack([X,X[:,:size]*(np.arange(8)>=i)[:,None]])
            w,m=evidence(D)
            weights[size-1]+=w/7
            if size==1:average+=m[2]*w/7
    np.testing.assert_allclose(a,np.array([average,weights[0]])/(null+weights[0]))
    np.testing.assert_allclose(b,np.array([average,*weights])/(null+weights.sum()))


def test_exact_scene():
    for r in trial(0,0.,0.,steps=5):
        assert abs(r['b'])<1.e-9 and abs(r['s'])<1.e-9
