from track_weight import estimate_pair,motion_weights
from angles import *
from compare_diag import both
def one(n):
    D,K,T,C,t,obs=setup(n)
    v=both(n)
    pre=np.load('inputs/'+n+'-ref.npz')['pre']
    rot=R.from_quat(pre[:,4:]);cam=rot*C
    p=pre[:,1:4]+rot.apply(T[:3,3])
    count=0
    for k in np.flatnonzero(v['ok_base']):
        U,pts=pairs(k,D,T,t,obs)
        q,valid=estimate_pair([x[:,2:7] for x in pts],K,C,U,cam[k+1].inv().apply(p[k]-p[k+1]),cam[k].inv().apply(p[k+1]-p[k]),FB[n],v['base'][k])
        np.testing.assert_allclose(q,v['softpoint'][k],rtol=0.,atol=1.e-9)
        assert bool(valid)==bool(v['ok_softpoint'][k])
        count+=1
    print(n,count,'passed',flush=True)
if __name__=='__main__':
    a=np.ones((20,2))
    w,r=motion_weights(a,a+2.,np.ones(20),np.eye(3),np.eye(3),np.zeros(3),1.)
    np.testing.assert_array_equal(w,1.);np.testing.assert_array_equal(r,0.)
    with ProcessPoolExecutor(max_workers=2)as pool:list(pool.map(one,ROUTES))
